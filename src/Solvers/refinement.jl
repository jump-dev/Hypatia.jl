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
    V::Matrix{T} # orthonormal basis of the Krylov subspace
    Z::Matrix{T} # solutions given by the system solver for the columns of V
    H::Matrix{T} # triangular factor of the Hessenberg matrix V' * LHS * Z
    rotations::Vector{LinearAlgebra.Givens{T}} # orthogonal factor of the Hessenberg matrix
    coeffs::Vector{T} # coefficients of the columns of Z

    function Refinement{T}(dim::Int, max_steps::Int) where {T <: Real}
        return new{T}(
            zeros(T, dim),
            zeros(T, dim, max_steps),
            zeros(T, dim, max_steps),
            zeros(T, max_steps + 1, max_steps),
            LinearAlgebra.Givens{T}[],
            zeros(T, max_steps + 1),
        )
    end
end

# calculate direction given rhs, and apply iterative refinement until the residual is
# below the cutoff or decreases slowly
function get_directions(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    dir = stepper.dir
    best = stepper.refinement.best

    solve_system(solver.syssolver, solver, dir, stepper.rhs)
    iszero(solver.max_ref_steps) && return dir
    copyto!(best, dir.vec)
    res_norm = update_residual(stepper, solver)
    @assert !isnan(res_norm) # TODO error instead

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

    return dir
end

# set the first column of V to the residual for the direction, and return its norm
function update_residual(stepper::Stepper, solver::Solver)
    apply_lhs(stepper, solver)
    v = view(stepper.refinement.V, :, 1)
    @. v = stepper.rhs.vec - stepper.temp.vec
    return norm(v, Inf)
end

# cycle of flexible GMRES, preconditioned by the system solver: add to the best direction
# the combination of the columns of Z that minimizes the Euclidean norm of the residual.
# Unlike fixed point refinement, this can converge when the solves are inaccurate.
function refine_direction(stepper::Stepper{T}, solver::Solver{T}) where {T <: Real}
    dir = stepper.dir
    res = stepper.temp
    w = res.vec
    (; best, V, Z, H, rotations, coeffs) = stepper.refinement
    empty!(rotations)
    H .= 0
    coeffs .= 0
    v1 = view(V, :, 1)
    coeffs[1] = norm(v1)
    v1 ./= coeffs[1]
    num_cols = 0

    @views for j in axes(Z, 2)
        copyto!(w, V[:, j])
        solve_system(solver.syssolver, solver, dir, res)
        copyto!(Z[:, j], dir.vec)
        apply_lhs(stepper, solver)

        # orthogonalize twice for accuracy
        h = H[:, j]
        for _ in 1:2, i in 1:j
            h_i = dot(V[:, i], w)
            h[i] += h_i
            axpy!(-h_i, V[:, i], w)
        end
        w_norm = h[j + 1] = norm(w)
        isfinite(w_norm) || break

        # update the QR factorization of the Hessenberg matrix
        foreach(rotation -> lmul!(rotation, h), rotations)
        (rotation, pivot) = givens(h[j], h[j + 1], j, j + 1)
        iszero(pivot) && break
        h[j] = pivot
        push!(rotations, rotation)
        lmul!(rotation, coeffs)
        num_cols = j

        # the last coefficient is the residual norm, up to sign
        (abs(coeffs[j + 1]) < solver.res_norm_cutoff || iszero(w_norm)) && break
        j < size(Z, 2) && (@. V[:, j + 1] = w / w_norm)
    end

    @views begin
        y = coeffs[1:num_cols]
        ldiv!(UpperTriangular(H[1:num_cols, 1:num_cols]), y)
        mul!(copyto!(dir.vec, best), Z[:, 1:num_cols], y, true, true)
    end
    return dir
end
