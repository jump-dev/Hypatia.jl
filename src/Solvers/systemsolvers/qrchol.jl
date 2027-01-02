#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
QR+Cholesky linear system solver
requires a model without equalities, which the setup eliminates by a QR factorization of A' if the
system solver is a QRCholSystemSolver

solves the 6x6 system in common.jl by first eliminating s, kap, and tau as for
SymIndef in symindef.jl, and then z, so that the system for x has the matrix G'*inv(W)*G, where W_k
is the inverse of mu*H_k (pr bar) or mu*H_k (du bar). This is the primal form. Together with the
elimination of the equalities, it is similar to the procedure described by S10.3 of
http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf

QRCholDenseSystemSolver can use a dual form instead. With tau = 0 and kap eliminated, the system is
G'*z = xrhs
G*x + s = -zrhs
with the equations of the cones. The setup has the QR factorization G[:, perm] = [U1 U2]*[R; 0], so
the solutions of the first equation are z = U1*(R'\xrhs[perm]) - U2*v for any v. A change of z by
-U2*v changes s by W*U2*v. So, with s for v = 0,
v = (U2'*W*U2)\(U2'*(-zrhs - s))
and with the final s, x[perm] = R\(U1'*(-zrhs - s)). The matrix to factorize has side q - n, and that
of the primal form G'*inv(W)*G has side n. We use the form with the smaller matrix

TODO iterative refinement for 3x3 solution
=#

abstract type QRCholSystemSolver{T <: Real} <: SystemSolver{T} end

# per-cone part of the subsystem 3 right-hand side, separate so the cone has a concrete type
function setup_rhs3_k(
    ::Union{QRCholSystemSolver{T}, SymIndefIndirectSystemSolver{T}},
    cone_k::Cones.Cone{T},
    k::Int,
    rhs::Point{T},
    sol::Point{T},
    rhs_sub::Point{T},
) where {T <: Real}
    rhs_z_k = rhs.z_views[k]
    rhs_s_k = rhs.s_views[k]
    rhs_sub_z_k = rhs_sub.z_views[k]
    if Cones.use_dual_barrier(cone_k)
        z_temp_k = sol.z_views[k]
        @. z_temp_k = -rhs_z_k - rhs_s_k
        Cones.inv_hess_prod!(rhs_sub_z_k, z_temp_k, cone_k)
    else
        Cones.hess_prod!(rhs_sub_z_k, rhs_z_k, cone_k)
        axpby!(-1, rhs_s_k, -1, rhs_sub_z_k)
    end
    return
end

function solve_subsystem3(
    syssolver::QRCholSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    model = solver.model
    copyto!(sol.vec, rhs.vec)
    (; x, z) = sol

    if !isempty(x)
        copyto!(syssolver.xGz, x)
        mul!(syssolver.xGz, model.G', z, true, true)
        ldiv!(x, syssolver.fact, syssolver.xGz)
    end

    mul!(syssolver.Gx, model.G, x)
    for (k, cone_k) in enumerate(model.cones)
        block_hess_prod_k!(syssolver.HGx_k, syssolver.Gx_k, k, cone_k)
    end

    axpby!(true, syssolver.HGx, -1, z)
    return sol
end

# the dual form weights the cones with the inverses of the matrices of the primal form
function block_hess_prod!(
    prod_k::AbstractVecOrMat{T},
    arr_k::AbstractVecOrMat{T},
    cone_k::Cones.Cone{T},
    is_dual::Bool = false,
) where {T <: Real}
    if Cones.use_dual_barrier(cone_k) != is_dual
        Cones.inv_hess_prod!(prod_k, arr_k, cone_k)
    else
        Cones.hess_prod!(prod_k, arr_k, cone_k)
    end
    return
end

# block_hess_prod! on the k-th views, taking the vectors of views so that the views
# are not allocated to pass them to a call that dispatches on the cone type
function block_hess_prod_k!(
    prods::Vector{<:AbstractMatrix{T}},
    arrs::Vector{<:AbstractMatrix{T}},
    k::Int,
    cone_k::Cones.Cone{T},
    is_dual::Bool = false,
) where {T <: Real}
    block_hess_prod!(prods[k], arrs[k], cone_k, is_dual)
    return
end

#=
direct dense
=#

# rows of a dense matrix for one cone
const BlockView{T} =
    SubArray{T, 2, Matrix{T}, Tuple{UnitRange{Int}, Base.Slice{Base.OneTo{Int}}}, false}

mutable struct QRCholDenseSystemSolver{T <: Real} <: QRCholSystemSolver{T}
    const use_dual_form::Union{Nothing, Bool} # nothing for the form with the smaller matrix
    is_dual::Bool
    G_fact::IndependentQR{T} # only for the dual form
    G_perm::Vector{Int}

    lhs_sub::Symmetric{T, Matrix{T}}
    lhs_sub_fact::Symmetric{T, Matrix{T}}
    fact::Factorization{T}

    rhs_sub::Point{T}
    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}

    use_sqrt_hess_cones::Vector{Bool}
    G::Matrix{T} # U2 in the dual form
    HG::Matrix{T}
    xGz::Vector{T}
    Gx::Vector{T}
    HGx::Vector{T}
    HG_k::Vector{BlockView{T}}
    G_k::Vector{BlockView{T}}
    HGx_k::Vector{BlockView{T}}
    Gx_k::Vector{BlockView{T}}

    function QRCholDenseSystemSolver{T}(;
        use_dual_form::Union{Nothing, Bool} = nothing,
    ) where {T <: Real}
        syssolver = new{T}(use_dual_form)
        return syssolver
    end
end

function load(syssolver::QRCholDenseSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    (n, q) = (model.n, model.q)
    cone_idxs = model.cone_idxs
    # the setup eliminates the equalities only if solver.used_syssolver is a QRCholSystemSolver
    @assert iszero(model.p)

    syssolver.is_dual = !iszero(n) && something(syssolver.use_dual_form, q - n < n)
    if syssolver.is_dual
        # the setup has factorized G
        (G_fact, syssolver.G_perm) = independent_qr(solver.AG_fact, n)
        syssolver.G_fact = IndependentQR{T}(block_reflectors(G_fact.Q), G_fact.R)
        U2 = zeros(T, q, q - n)
        U2[diagind(U2, -n)] .= 1
        syssolver.G = lmul!(syssolver.G_fact.Q, U2)
    else
        syssolver.G = model.G
    end

    dim = size(syssolver.G, 2)
    syssolver.lhs_sub = Symmetric(zeros(T, dim, dim), :U)
    syssolver.lhs_sub_fact = zero(syssolver.lhs_sub)

    syssolver.use_sqrt_hess_cones = falses(length(cone_idxs))

    syssolver.HG = zeros(T, q, dim)
    syssolver.xGz = zeros(T, n)
    syssolver.Gx = zeros(T, q)
    syssolver.HGx = zeros(T, q)
    syssolver.HG_k = [view(syssolver.HG, idxs, :) for idxs in cone_idxs]
    syssolver.G_k = [view(syssolver.G, idxs, :) for idxs in cone_idxs]
    syssolver.HGx_k = [view(syssolver.HGx, idxs, :) for idxs in cone_idxs]
    syssolver.Gx_k = [view(syssolver.Gx, idxs, :) for idxs in cone_idxs]

    setup_point_sub(syssolver, model)
    if syssolver.is_dual
        # the dual form also solves for s
        syssolver.sol_sub = Point(model)
        syssolver.sol_const = Point(model)
        syssolver.rhs_const = Point(model)
        set_point_sub_rhs(syssolver, model)
    end

    return syssolver
end

function update_lhs(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    model = solver.model

    # update LHS and factorization
    if !isempty(syssolver.lhs_sub)
        update_lhs_fact(syssolver, solver) || return false
    end

    # update solution for fixed c,b,h part
    rhs_const = syssolver.rhs_const
    if syssolver.is_dual
        @. rhs_const.z = -model.h
        solve_dual_form(syssolver, solver, syssolver.sol_const, rhs_const)
        return true
    end
    @inbounds for (k, cone_k) in enumerate(model.cones)
        @views h_k = model.h[model.cone_idxs[k]]
        block_hess_prod!(rhs_const.z_views[k], h_k, cone_k)
    end
    solve_subsystem3(syssolver, solver, syssolver.sol_const, rhs_const)

    return true
end

function update_lhs_fact(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
) where {T <: Real}
    model = solver.model
    lhs = syssolver.lhs_sub.data
    cones = model.cones
    (; is_dual, use_sqrt_hess_cones, HG, G_k, HG_k) = syssolver

    dim = size(lhs, 1)
    @inbounds for k in eachindex(cones)
        use_sqrt_hess_cones[k] = Cones.use_sqrt_hess_oracles(dim, cones[k])
    end

    # sqrt cones
    if any(use_sqrt_hess_cones)
        idx = 1
        @inbounds for k in eachindex(cones)
            use_sqrt_hess_cones[k] || continue
            cone_k = cones[k]
            arr_k = G_k[k]
            q_k = length(model.cone_idxs[k])
            @views prod_k = HG[idx:(idx + q_k - 1), :]
            if Cones.use_dual_barrier(cone_k) != is_dual
                Cones.inv_sqrt_hess_prod!(prod_k, arr_k, cone_k)
            else
                Cones.sqrt_hess_prod!(prod_k, arr_k, cone_k)
            end
            idx += q_k
        end
        @views outer_prod!(HG[1:(idx - 1), :], lhs, true, false)
    else
        fill!(lhs, 0)
    end

    # not sqrt cones
    @inbounds for k in eachindex(cones)
        use_sqrt_hess_cones[k] && continue
        arr_k = G_k[k]
        prod_k = HG_k[k]
        block_hess_prod!(prod_k, arr_k, cones[k], is_dual)
        mul!(lhs, arr_k', prod_k, true, true)
    end

    # TODO try equilibration, iterative refinement etc like posvx/sysvx
    solver.time_upfact += @elapsed syssolver.fact =
        posdef_fact_copy!(syssolver.lhs_sub_fact, syssolver.lhs_sub, true, is_dual)

    return issuccess(syssolver.fact)
end

uses_dual_form(syssolver::QRCholDenseSystemSolver) = syssolver.is_dual

# solve for x, z, and s with tau = 0 by the dual form
function solve_dual_form(
    syssolver::QRCholDenseSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    (; model) = solver
    (; G_fact, G_perm) = syssolver
    U2 = syssolver.G
    (; x, z, s) = sol

    # z and s for v = 0
    fill!(z, 0)
    z[1:(model.n)] = G_fact.R' \ rhs.x[G_perm]
    lmul!(G_fact.Q, z)
    for (k, cone_k) in enumerate(model.cones)
        solve_s_k(sol, rhs, syssolver.rhs_sub.z_views[k], k, cone_k)
    end

    if !isempty(U2)
        v = ldiv!(syssolver.fact, U2' * (-rhs.z - s))
        # change s by a product with v. If we computed it from the new z, then the rounding error of
        # z would be multiplied by large Hessians or their inverses. If s for v = 0 is much larger than
        # the final s, then digits cancel, which the refinement of the directions corrects
        mul!(syssolver.Gx, U2, v)
        z .-= syssolver.Gx
        for (k, cone_k) in enumerate(model.cones)
            block_hess_prod_k!(syssolver.HGx_k, syssolver.Gx_k, k, cone_k, true)
        end
        s .+= syssolver.HGx
    end

    x[G_perm] = G_fact \ (-rhs.z - s)
    return sol
end

# s of a cone from its equation, given z
function solve_s_k(
    sol::Point{T},
    rhs::Point{T},
    temp_k::AbstractVector{T},
    k::Int,
    cone_k::Cones.Cone{T},
) where {T <: Real}
    (s_k, z_k, srhs_k) = (sol.s_views[k], sol.z_views[k], rhs.s_views[k])
    if Cones.use_dual_barrier(cone_k)
        Cones.hess_prod!(temp_k, z_k, cone_k)
        @. s_k = srhs_k - temp_k
    else
        @. temp_k = srhs_k - z_k
        Cones.inv_hess_prod!(s_k, temp_k, cone_k)
    end
    return
end
