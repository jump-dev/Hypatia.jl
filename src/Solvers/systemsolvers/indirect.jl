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

H is positive semidefinite for every cone, so if the system has a solution, x minimizes the energy
x'*H*x/2 - (xrhs + G'*zrhs)'*x
subject to A*x = yrhs. Conjugate gradients do this from a solution of A*x = yrhs with directions in
the kernel of A. So each residual r of the first equation is projected onto this kernel: LSQR finds
the v that makes r - A'*v smallest, which is also the residual for y + v instead of y

rounding errors move x away from A*x = yrhs, and r away from the residual of x and y. So an outer
loop corrects x, computes z from it and then the residuals of these two equations, and restarts
conjugate gradients, until the residuals are small enough or stop decreasing. The best solution is
used even if its residuals are too large, since the refinement of the direction can improve it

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
    (block_solver.scaled_A, block_solver.row_scale) = (A, ones(T, p))
    if A isa AbstractMatrix
        # LSQR needs one step if the rows are orthonormal. Norms of 1 save over 90% of the products
        # with A for matrix completion, up to a third for network flows, and nothing for most small
        # models. A zero row is not scaled, nor one whose sum of squares overflows or underflows
        scale = vec(inv.(sqrt.(sum(abs2, A, dims = 2))))
        block_solver.row_scale = ifelse.(0 .< scale .< Inf, scale, one(T))
        block_solver.scaled_A = Diagonal(block_solver.row_scale) * A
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

# solve the system from the x and y in sol, until the residuals multiplied by tau are at most half
# of the largest ones allowed for the direction, which is the sum of two solutions. Return the
# largest ratio of a residual to this limit, or Inf and a sol of NaN if the start is not finite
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
        y_res = residual(rhs.y, model.A, x)
        if max_ratio(y_res, max_y_res) > 1
            x .+= least_squares(scaled_A, row_scale .* y_res)
            y_res = residual(rhs.y, model.A, x)
        end
        z = mul_WG!(block_solver, model, x) - rhs.z
        x_rhs = residual(rhs.x, model.G', z)
        r = residual(x_rhs, model.A', y)
        project!(r, y, block_solver)
        # r still has the rounding errors for the y before the projection
        x_res = (isempty(y) ? r : residual(x_rhs, model.A', y))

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

# update x and y, and their residual r, until r is small enough, the time limit is reached (not
# checked in LSQR), or rounding errors dominate: the curvature dir'*H*dir or the step is inaccurate,
# r is below the rounding errors of H*x, or r is not orthogonal to dir after a step along it. These
# tests do not bound the number of steps. A larger r is no reason to end, since even with exact
# projections, only the energy decreases in every step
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
        (curvature >= floatmin(T) && 0 < alpha < Inf) || break
        time() - solver.solve_time >= solver.time_limit && break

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

# rhs - M * v, with the number type of rhs, which can differ from that of an operator M. Adding the
# terms of the product to rhs instead can have larger rounding errors
function residual(rhs::AbstractVector, M, v::AbstractVector)
    prod = mul!(similar(rhs), M, v)
    return prod .= rhs .- prod
end

# the smallest v that minimizes norm(M * v - rhs). The tolerance is relative to the norm of M and
# equals the default of init_tol_qr, since LSQR must not treat rows or columns that only differ by
# rounding errors as independent
function least_squares(M, rhs::Vector{T}; tol::T = 1000 * eps(T)) where {T <: Real}
    v = zeros(T, size(M, 2))
    iszero(rhs) && return v
    return IterativeSolvers.lsqr!(v, M, rhs; atol = tol, btol = 0, conlim = 0)
end

# W*G*x, without products for the usual start of a solve, which is zero
function mul_WG!(block_solver::Indirect, model::Models.Model, x::Vector)
    (; Gx, WGx) = block_solver
    iszero(x) && return fill!(WGx, 0)
    mul!(Gx, model.G, x)
    for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
        @views block_hess_prod!(WGx[idxs_k], Gx[idxs_k], cone_k)
    end
    return WGx
end

# largest ratio of an entry to its limit, at most floatmax if all entries are finite, and 0 / 0 is 0
function max_ratio(res::Vector{T}, max_res::Vector{T}) where {T <: Real}
    return maximum(zip(res, max_res); init = zero(T)) do (r, max_r)
        (iszero(r) || !isfinite(r)) && return abs(r)
        return min(abs(r) / max_r, floatmax(T))
    end
end
