#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
linear system solver subroutines

6x6 nonsymmetric system in (x, y, z, tau, s, kap):
A'*y + G'*z + c*tau = xrhs
-A*x + b*tau = yrhs
-G*x + h*tau - s = zrhs
-c'*x - b'*y - h'*z - kap = taurhs
(pr bar) z_k + mu*H_k*s_k = srhs_k
(du bar) mu*H_k*z_k + s_k = srhs_k
mu/(taubar^2)*tau + kap = kaprhs

each system solver has methods for
- load: set up for a model
- update_lhs: factorize the system at the current point, and return whether that succeeded,
  which does not mean that the factors are finite
- solve_system: solve for a right-hand side, after update_lhs succeeded
=#

# calculate residual on 6x6 linear system
function apply_lhs(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    model = solver.model
    dir = stepper.dir
    res = stepper.temp
    tau_dir = dir.tau[]
    kap_dir = dir.kap[]

    # A'*y + G'*z + c*tau
    copyto!(res.x, model.c)
    mul!(res.x, model.G', dir.z, true, tau_dir)
    # -G*x + h*tau - s
    @. res.z = model.h * tau_dir - dir.s
    mul!(res.z, model.G, dir.x, -1, true)
    # -c'*x - b'*y - h'*z - kap
    res.tau[] = -dot(model.c, dir.x) - dot(model.h, dir.z) - kap_dir
    # if p = 0, ignore A, b, y
    if !iszero(model.p)
        # A'*y + G'*z + c*tau
        mul!(res.x, model.A', dir.y, true, true)
        # -A*x + b*tau
        copyto!(res.y, model.b)
        mul!(res.y, model.A, dir.x, -1, tau_dir)
        # -c'*x - b'*y - h'*z - kap
        res.tau[] -= dot(model.b, dir.y)
    end

    # s
    for (k, cone_k) in enumerate(model.cones)
        apply_lhs_k(cone_k, k, res, dir)
    end

    tau = solver.point.tau[]
    res.kap[] = solver.mu / tau * tau_dir / tau + kap_dir

    return res
end

# per-cone part of apply_lhs, a separate method so that the cone has a concrete type
function apply_lhs_k(
    cone_k::Cones.Cone{T},
    k::Int,
    res::Point{T},
    dir::Point{T},
) where {T <: Real}
    # (du bar) mu*H_k*z_k + s_k
    # (pr bar) z_k + mu*H_k*s_k
    s_res_k = res.s_views[k]
    Cones.hess_prod_slow!(s_res_k, dir.primal_views[k], cone_k)
    @. s_res_k += dir.dual_views[k]
    return
end

include("symindef.jl")
include("indirect.jl")
include("qrchol.jl")
include("choice.jl")

# whether the solver uses the dual form of qrchol.jl, which solves for x, z, and s together
uses_dual_form(::SystemSolver) = false

# whether the 3x3 subsystem has shifts in the blocks of the cones
shifts_cones(::SystemSolver) = false

# eliminate s, kap, and tau, and solve the 3x3 subsystem in (x, y, z)
function solve_system(
    syssolver::Union{SymIndefSystemSolver{T}, QRCholSystemSolver{T}},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    model = solver.model
    rhs_sub = syssolver.rhs_sub
    sol_sub = syssolver.sol_sub

    if uses_dual_form(syssolver)
        solve_dual_form(syssolver, solver, sol_sub, rhs)
    else
        @. rhs_sub.x = rhs.x
        @. rhs_sub.y = -rhs.y
        for (k, cone_k) in enumerate(model.cones)
            setup_rhs3_k(syssolver, cone_k, k, rhs, sol, rhs_sub)
        end
        solve_subsystem3(syssolver, solver, sol_sub, rhs_sub)
    end

    # lift to get tau
    sol_const = syssolver.sol_const
    tau_num = rhs.tau[] + rhs.kap[] + dot_obj(model, sol_sub)
    taubar = solver.point.tau[]
    tau_denom = solver.mu / taubar / taubar - dot_obj(model, sol_const)
    tau = tau_num / tau_denom

    sub_idxs = eachindex(sol_sub.vec)
    @. sol.vec[sub_idxs] = sol_sub.vec + tau * sol_const.vec
    sol.tau[] = tau

    # lift to get s and kap
    if shifts_cones(syssolver)
        # with s = -G*x + h*tau - zrhs, the equation of a cone with a primal barrier would have the
        # error that the shifts cause in s, multiplied by the Hessian
        for (k, cone_k) in enumerate(model.cones)
            lift_s_k(syssolver, cone_k, k, rhs, sol)
        end
    elseif !uses_dual_form(syssolver)
        # s = -G*x + h*tau - zrhs
        @. sol.s = model.h * tau - rhs.z
        mul!(sol.s, model.G, sol.x, -1, true)
    end

    # kap = -mu/taubar^2*tau + kaprhs
    sol.kap[] = -solver.mu / taubar / taubar * tau + rhs.kap[]

    return sol
end

function setup_point_sub(
    syssolver::Union{SymIndefSystemSolver{T}, QRCholSystemSolver{T}},
    model::Models.Model{T},
) where {T <: Real}
    syssolver.sol_sub = point_sub(model)
    syssolver.rhs_sub = point_sub(model)
    syssolver.rhs_const = point_sub(model)
    syssolver.sol_const = point_sub(model)
    set_point_sub_rhs(syssolver, model)
    return
end

# point of the subsystem in (x, y, z)
function point_sub(model::Models.Model{T}) where {T <: Real}
    (n, p, q) = (model.n, model.p, model.q)
    point = Point{T}()
    point.vec = zeros(T, n + p + q)
    @views point.x = point.vec[1:n]
    @views point.y = point.vec[n .+ (1:p)]
    @views point.z = point.vec[n + p .+ (1:q)]
    point.z_views = [view(point.z, idxs) for idxs in model.cone_idxs]
    return point
end

function set_point_sub_rhs(
    syssolver::Union{QRCholSystemSolver{T}, SymIndefSystemSolver{T}},
    model::Models.Model{T},
) where {T <: Real}
    rhs_const = syssolver.rhs_const
    @. rhs_const.x = -model.c
    @. rhs_const.y = model.b
    @. rhs_const.z = model.h
    # SymIndefIndirect starts from the last solution, which should be one of the same solve
    fill!(syssolver.sol_const.vec, 0)
    return
end

function dot_obj(model::Models.Model, point::Point)
    return dot(model.c, point.x) + dot(model.b, point.y) + dot(model.h, point.z)
end
