#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
iterative linear system solver

uses only products with A, G, and the Hessians of the cones or their inverses, so A and G can be
linear operators, and nothing is factorized here

solves the 6x6 system in common.jl by first eliminating s, kap, and tau as for SymIndef in
symindef.jl, then z. With W_k = mu*H_k (pr bar) or inv(mu*H_k) (du bar), and zrhs_k that of the 3x3
system multiplied by W_k as in qrchol.jl,
z = W*G*x - zrhs
and the system in (x, y) is
H*x + A'*y = xrhs + G'*zrhs, where H = G'*W*G
A*x = yrhs
so z has only rounding errors, and the residuals of an inaccurate solution are those of the two
equations that determine x and y

H is positive semidefinite for every cone, so x minimizes the energy
x'*H*x/2 - (xrhs + G'*zrhs)'*x
subject to A*x = yrhs. Conjugate gradients do this if they start from a solution of A*x = yrhs and
all their directions are in the kernel of A. For this, each residual r of the first equation is
projected onto the kernel: r - A'*v for the v that makes this smallest, which is also the residual
for y + v instead of y. LSQR solves these least squares problems, also if rows of A are dependent

rounding errors make the residual that conjugate gradients update differ from that of their
solution, and move the solution away from A*x = yrhs. So an outer loop repeats:
- correct x if the residual of A*x = yrhs is too large, then compute z from x, and y from both
- compute the residuals xrhs - A'*y - G'*z and yrhs - A*x from this solution. End if they are small
  enough, or not smaller than the last time
- run conjugate gradients from this solution, until the residual that they update is small enough
  or rounding errors dominate. End if they do not change x

the result is the solution with the smallest computed residuals. If these are not small enough, for
example because there is no solution, it is still used, and the refinement of the direction can
improve it, as for the other system solvers

TODO precondition H
=#

mutable struct Indirect{T <: Real} <: BlockSolver{T}
    # A with scaled rows for LSQR, so the v above is multiplied by row_scale before it is added to y
    scaled_A::Any
    row_scale::Vector{T}
    # products
    Gx::Vector{T}
    WGx::Vector{T}
    H_dir::Vector{T}
    Indirect{T}() where {T <: Real} = new{T}()
end

const SymIndefIndirectSystemSolver{T} = SymIndefSystemSolver{T, Indirect{T}}

function load(block_solver::Indirect{T}, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A) = model
    if A isa AbstractMatrix
        # LSQR needs fewer steps if the rows have norm 1, and only one if they are also orthogonal.
        # A zero row is not scaled, nor one for which the sum of squares overflows or underflows
        scale = vec(inv.(sqrt.(sum(abs2, A, dims = 2))))
        block_solver.row_scale = ifelse.(0 .< scale .< Inf, scale, one(T))
        block_solver.scaled_A = Diagonal(block_solver.row_scale) * A
    else
        block_solver.row_scale = ones(T, p)
        block_solver.scaled_A = A
    end
    block_solver.Gx = zeros(T, q)
    block_solver.WGx = zeros(T, q)
    block_solver.H_dir = zeros(T, n)
    return
end

# there is nothing to update for the products, so this only solves for the right-hand side
# (-c, b, h), starting from the solution at the last point
function update_lhs(
    syssolver::SymIndefIndirectSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    (; model, point) = solver
    (; rhs_const, sol_const) = syssolver
    for (k, cone_k) in enumerate(model.cones)
        @views h_k = model.h[model.cone_idxs[k]]
        block_hess_prod!(rhs_const.z_views[k], h_k, cone_k)
    end
    # the direction includes this solution multiplied by the change of tau, which is not known yet,
    # so we use tau
    solve_iterative(syssolver.block_solver, solver, sol_const, rhs_const, point.tau[])
    return true
end

function solve_subsystem3(
    syssolver::SymIndefIndirectSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    fill!(sol.vec, 0)
    solve_iterative(syssolver.block_solver, solver, sol, rhs, one(T))
    return sol
end

#=
solve the system starting from the x and y in sol, until the residuals multiplied by tau are at
most half of the largest ones that the refinement allows for the direction, which is the sum of two
solutions. Return the largest ratio of a residual of sol to this limit, which is at most 1 if this
succeeds. If z or the residuals of the start are not finite, then sol is NaN, and the ratio is
infinite
=#
function solve_iterative(
    block_solver::Indirect{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
    tau::T,
) where {T <: Real}
    (; scaled_A, row_scale) = block_solver
    (; model, max_res) = solver
    x = copy(sol.x)
    y = copy(sol.y)
    max_x_res = max_res.x ./ (2 * tau)
    max_y_res = max_res.y ./ (2 * tau)

    fill!(sol.vec, NaN)
    best_ratio = T(Inf)
    while true
        y_res = rhs.y - model.A * x
        if max_ratio(y_res, max_y_res) > 1
            x .+= least_squares(scaled_A, row_scale .* y_res)
            y_res = rhs.y - model.A * x
        end
        z = mul_WG!(block_solver, model, x) - rhs.z
        x_rhs = mul!(copy(rhs.x), model.G', z, -1, true)
        r = x_rhs - model.A' * y
        project!(r, y, block_solver)
        # r still has the rounding errors for the y before the projection
        x_res = (isempty(y) ? r : x_rhs - model.A' * y)

        ratio = max(max_ratio(x_res, max_x_res), max_ratio(y_res, max_y_res))
        (ratio < best_ratio && all(isfinite, z)) || break
        best_ratio = ratio
        @. sol.x = x
        @. sol.y = y
        @. sol.z = z
        ratio <= 1 && break

        conjugate_gradients!(x, y, r, max_x_res, block_solver, solver)
        x == sol.x && break
    end
    return best_ratio
end

#=
update x and y, and their residual r, until r is small enough. This ends before if
- the time limit is reached, which is not checked during the steps of LSQR
- the curvature dir'*H*dir or the length of the step is zero, not finite, or too small to be
  accurate, for example because the energy has no minimum along dir
- r is below the rounding errors of H*x, so a smaller r does not show that x is more accurate. If
  the system has no solution, this happens because x diverges
- r'*dir is large after a step along dir. It would be zero without rounding errors and with exact
  projections
there is no proof that one of these tests ends this after some number of steps. A larger r is no
reason to end, since r can increase for many steps, although the energy decreases in every step
=#
function conjugate_gradients!(
    x::Vector{T},
    y::Vector{T},
    r::Vector{T},
    max_r::Vector{T},
    block_solver::Indirect{T},
    solver::Solver{T},
) where {T <: Real}
    (; H_dir) = block_solver
    (; model) = solver
    dir = copy(r)
    r_sqr = sum(abs2, r)
    # the largest norm(H * dir) / norm(dir) and norm(x) so far
    H_norm = zero(T)
    x_norm = zero(T)

    while max_ratio(r, max_r) > 1
        mul!(H_dir, model.G', mul_WG!(block_solver, model, dir))
        curvature = dot(dir, H_dir)
        alpha = r_sqr / curvature
        is_late = (time() - solver.solve_time >= solver.time_limit)
        (curvature >= floatmin(T) && 0 < alpha < Inf && !is_late) || break

        H_norm = max(H_norm, norm(H_dir) / norm(dir))
        x_norm = max(x_norm, norm(x))
        norm(r) <= eps(H_norm) * x_norm && break

        axpy!(alpha, dir, x)
        axpy!(-alpha, H_dir, r)
        project!(r, y, block_solver)
        r_sqr_prev = r_sqr
        r_sqr = sum(abs2, r)
        abs(dot(r, dir)) > r_sqr / 2 && break
        @. dir = r + r_sqr / r_sqr_prev * dir
    end
    return
end

# project a residual r onto the kernel of A, and change y such that it is the residual for y
function project!(r::Vector{T}, y::Vector{T}, block_solver::Indirect{T}) where {T <: Real}
    isempty(y) && return
    (; scaled_A, row_scale) = block_solver
    v = least_squares(scaled_A', r)
    @. y += row_scale * v
    mul!(r, scaled_A', v, -1, true)
    return
end

# the smallest v that minimizes norm(M * v - rhs). If rows or columns are dependent except for
# rounding errors, LSQR must stop before it treats them as independent, which would make v huge. The
# tolerance is the default of init_tol_qr, which is for the ranks in the preprocessing
function least_squares(M, rhs::Vector{T}; tol::T = 1000 * eps(T)) where {T <: Real}
    iszero(rhs) && return zeros(T, size(M, 2))
    return IterativeSolvers.lsqr(M, rhs; atol = tol, btol = 0, conlim = 0)
end

# W*G*x, without products for the usual start of a solve, which is zero
function mul_WG!(
    block_solver::Indirect{T},
    model::Models.Model{T},
    x::Vector{T},
) where {T <: Real}
    (; Gx, WGx) = block_solver
    iszero(x) && return fill!(WGx, 0)
    mul!(Gx, model.G, x)
    for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
        @views block_hess_prod!(WGx[idxs_k], Gx[idxs_k], cone_k)
    end
    return WGx
end

# largest ratio of an entry to its limit. It is not finite only if an entry is not, and zero for a
# zero entry, even if the limit is zero. Solutions with ratios above floatmax count as equally bad,
# so the first of them is kept
function max_ratio(res::Vector{T}, max_res::Vector{T}) where {T <: Real}
    return maximum(zip(res, max_res); init = zero(T)) do (r, max_r)
        (iszero(r) || !isfinite(r)) && return abs(r)
        return min(abs(r) / max_r, floatmax(T))
    end
end
