#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
iterative refinement of the solutions of the 6x6 linear systems for the directions
=#

# workspace for iterative refinement of the directions
struct Refinement{T <: Real}
    best::Vector{T} # direction with the smallest residual so far
    sol::Vector{T} # refined direction
    res::Vector{T} # residual for the refined direction
    Z::Matrix{T} # corrections to the direction
    W::Matrix{T} # products of the LHS and the corrections, which are orthonormal

    function Refinement{T}(dim::Int, max_steps::Int) where {T <: Real}
        return new{T}(
            zeros(T, dim),
            zeros(T, dim),
            zeros(T, dim),
            zeros(T, dim, max_steps),
            zeros(T, dim, max_steps),
        )
    end
end

# calculate direction given rhs, and apply iterative refinement until the residual is
# below the cutoff or decreases slowly; return whether the direction can be used
function get_directions(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    dir = stepper.dir
    best = stepper.refinement.best

    solve_system(solver.syssolver, solver, dir, stepper.rhs)
    iszero(solver.max_ref_steps) && return true
    copyto!(best, dir.vec)
    res_norm = update_residual(stepper, solver)
    if !isfinite(res_norm)
        @warn("residual of the search direction is not finite; terminating")
        solver.status = NumericalFailure
        return false
    end

    is_slow = false
    while res_norm > solver.res_norm_cutoff && !is_slow
        refine_direction(stepper, solver)
        res_norm_new = update_residual(stepper, solver)
        if !(res_norm_new < res_norm)
            copyto!(dir.vec, best)
            break
        end
        copyto!(best, dir.vec)
        is_slow = (res_norm_new > res_norm / 10)
        res_norm = res_norm_new
    end

    solver.worst_dir_res = max(solver.worst_dir_res, res_norm)

    return true
end

# calculate the residual for the direction, and return its norm
function update_residual(stepper::Stepper, solver::Solver)
    res = stepper.refinement.res
    apply_lhs(stepper, solver)
    @. res = stepper.rhs.vec - stepper.temp.vec
    return norm(res, Inf)
end

# cycle of the generalized conjugate residual method, preconditioned by the system solver:
# add to the best direction the combination of the corrections that minimizes the Euclidean
# norm of the residual. Unlike fixed point refinement, this can converge when the solves
# are inaccurate.
function refine_direction(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    dir = stepper.dir
    temp = stepper.temp
    (; best, sol, res, Z, W) = stepper.refinement
    copyto!(sol, best)

    @views for j in axes(Z, 2)
        (z, w) = (Z[:, j], W[:, j])
        copyto!(temp.vec, res)
        solve_system(solver.syssolver, solver, dir, temp)
        apply_lhs(stepper, solver)
        copyto!(z, dir.vec)
        copyto!(w, temp.vec)

        # orthogonalize twice for accuracy
        for _ in 1:2, i in 1:(j - 1)
            coeff = dot(W[:, i], w)
            axpy!(-coeff, W[:, i], w)
            axpy!(-coeff, Z[:, i], z)
        end
        w_norm = norm(w)
        (isfinite(w_norm) && w_norm > 0) || break
        z ./= w_norm
        w ./= w_norm

        coeff = dot(w, res)
        axpy!(coeff, z, sol)
        axpy!(-coeff, w, res)
        norm(res, Inf) < solver.res_norm_cutoff && break
    end

    copyto!(dir.vec, sol)
    return dir
end
