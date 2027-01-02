#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
preprocessing and initial point finding functions for interior point algorithms
=#

# Q factor of a sparse QR factorization A[prow, pcol] = Q R, with the row permutation
# included so that it is used like the Q factor of a dense A[:, p] = Q R
struct RowPermutedQ{T <: Real, F <: LinearAlgebra.AbstractQ{T}, I <: Integer} <:
       LinearAlgebra.AbstractQ{T}
    Q::F
    prow::Vector{I}
end

Base.size(Q::RowPermutedQ) = size(Q.Q)

function LinearAlgebra.lmul!(Q::RowPermutedQ, x::AbstractVecOrMat)
    x[Q.prow, :] = lmul!(Q.Q, copy(x))
    return x
end

function LinearAlgebra.lmul!(
    Qt::LinearAlgebra.AdjointQ{<:Real, <:RowPermutedQ},
    x::AbstractVector,
)
    return copyto!(x, lmul!(Qt.Q.Q', x[Qt.Q.prow]))
end

# G Q, where a very inefficient method is used for sparse G and sparse QR
# see https://github.com/JuliaLang/julia/issues/31124#issuecomment-501540818
mul_G_Q(G, Q) = G * Q
mul_G_Q(G::AbstractMatrix, Q::RowPermutedQ) = G[:, Q.prow] * Q.Q

# Q factor and column permutation of a pivoted QR factorization
get_Q_piv(qr_fact::QRPivoted) = (qr_fact.Q, qr_fact.p)

# Q as products I - V W V' of 32 reflectors I - tau v v', where inv(W) is upper triangular with the
# diagonal 1 / tau and the other entries of V'V. LAPACK would compute each W again in each product
block_reflectors(Q) = Q
function block_reflectors(
    Q::LinearAlgebra.QRPackedQ{T, Matrix{T}},
) where {T <: LinearAlgebra.BlasReal}
    W = zeros(T, min(32, length(Q.τ)), length(Q.τ))
    for idxs in Iterators.partition(eachindex(Q.τ), 32)
        V = tril!(Q.factors[idxs[1]:end, idxs])
        V[diagind(V)] .= 1
        W[eachindex(idxs), idxs] =
            inv(UpperTriangular(triu!(V' * V, 1) + Diagonal(inv.(Q.τ[idxs]))))
    end
    return LinearAlgebra.QRCompactWYQ(Q.factors, W)
end

@static if USE_GPL_LIBS
    function get_Q_piv(qr_fact::SparseArrays.SPQR.QRSparse)
        return (RowPermutedQ(qr_fact.Q, qr_fact.prow), qr_fact.pcol)
    end
end

# QR factorization of the independent columns of a matrix M, with M[:, idxs] = Q [R; 0]
struct IndependentQR{T <: Real} <: Factorization{T}
    Q::LinearAlgebra.AbstractQ{T}
    R::UpperTriangular{T, <:AbstractMatrix{T}}
end

# from a pivoted QR factorization of M and its rank, also returning the column indices
function independent_qr(qr_fact::Factorization{T}, rank::Integer) where {T <: Real}
    (Q, col_piv) = get_Q_piv(qr_fact)
    R = UpperTriangular(qr_fact.R[1:rank, 1:rank])
    return (IndependentQR{T}(Q, R), col_piv[1:rank])
end
independent_qr(F::IndependentQR, rank::Integer) = (F, 1:rank)

# least squares solution
function Base.:\(F::IndependentQR{T}, b::Vector{T}) where {T <: Real}
    Qb = lmul!(F.Q', copy(b))
    return ldiv!(F.R, Qb[axes(F.R, 1)])
end

# whether a solution may violate equalities with the right-hand side r by this much
function is_allowed(solver::Solver{T}, violation::T, r::Vector{T}) where {T <: Real}
    return violation <= solver.tol_feas * (1 + norm(r, Inf))
end

# find a contradiction in the equalities M' v = r, where M consists of blocks of rows Ms and F is
# the QR factorization of its independent columns idxs. If the removed equality j that is violated
# most by a solution v of the others is violated by more than a solution may be, return a multiple
# e of the combination of the equalities with e[j] = 1 and M e = 0, up to rounding errors, so that
# r'e < 0 contradicts it. Otherwise return nothing
function find_contradiction(
    solver::Solver{T},
    Ms::Tuple,
    r::Vector{T},
    F::IndependentQR{T},
    idxs::AbstractVector{<:Integer},
) where {T <: Real}
    # v = Q [R' \ r[idxs]; 0] is the solution of least norm
    v = zeros(T, sum(size(M, 1) for M in Ms))
    @views v1 = v[eachindex(idxs)]
    @views copyto!(v1, r[idxs])
    ldiv!(F.R', v1)
    lmul!(F.Q, v)

    res = -r
    offset = 0
    for M in Ms
        @views mul!(res, M', v[offset .+ axes(M, 1)], true, true)
        offset += size(M, 1)
    end
    res[idxs] .= 0
    (violation, j) = findmax(abs, res)
    is_allowed(solver, violation, r) && return nothing
    solver.verbose && println("one of them is violated by $violation if the others hold")

    # the second step reduces the rounding errors
    e = zero(r)
    e[j] = 1
    for _ in 1:2
        e[idxs] -= F \ reduce(vcat, map(M -> M * e, Ms))
    end
    return lmul!(-sign(dot(r, e)), e)
end

# the same for the equalities M v = r, with M'e = 0 and r'e < 0, but from products with M. If e gives
# a certificate, as the part result_e of the result, save it with its status and return true
function prove_contradiction(
    solver::Solver{T},
    M,
    r::Vector{T},
    result_e::AbstractVector{T},
) where {T <: Real}
    # M'e = 0 and r'e = -e'e for a least squares solution v
    e = M * least_squares(M, r) - r
    iszero(e) && return false
    norm_e = norm(e)
    e ./= norm(e, Inf)
    # the equality with the largest entry of e is violated by |r'e| / |e_i| if the others hold
    violation = norm_e * norm(e)
    is_allowed(solver, violation, r) && return false
    solver.verbose && println("one of them is violated by $violation if the others hold")

    # M'e is at first only small relative to r, which can be much larger than e, and each step
    # reduces it. But a step can also lose e if M'e is only rounding errors, so test e every time
    for step in 1:3
        step == 1 || (e -= M * least_squares(M, e; tol = zero(T)))
        solver.result.vec .= 0
        result_e .= e
        save_certificate(solver) && return true
    end
    solver.result.vec .= 0
    return false
end

# find the initial x and y for SymIndefIndirect as the functions below do, but from products with A
# and G, which keeps dependent equalities. Return nothing if the equalities contradict each other
function setup_iterative(
    solver::Solver{T},
    init_z::Vector{T},
    init_s::Vector{T},
) where {T <: Real}
    (; model, result) = solver
    (; c, A, b, G, h) = model
    (solver.x_keep_idxs, solver.y_keep_idxs) = (1:(model.n), 1:(model.p))
    AG = (isempty(b) ? G : vcat(LinearMaps.LinearMap(A), LinearMaps.LinearMap(G)))

    if solver.preprocess
        solver.verbose && println("looking for contradictions in the equality constraints")
        prove_contradiction(solver, A, b, result.y) && return nothing
        prove_contradiction(solver, AG', c, result.x) && return nothing
    end

    init_x = IterativeSolvers.lsqr(AG, vcat(b, h - init_s))
    init_y = IterativeSolvers.lsqr(A', mul!(copy(c), G', init_z, -1, -1))
    return (init_x, init_y)
end

# largest absolute values in the columns (dims = 1) or rows (dims = 2) of a matrix, at least
# minval, in O(nnz + rows + columns) time for a SparseMatrixCSC
function max_abs(M::AbstractMatrix, dims::Int, minval::T) where {T <: Real}
    # keep any wider entry type
    R = promote_type(T, eltype(M))
    r = fill!(Matrix{R}(undef, dims == 1 ? (1, size(M, 2)) : (size(M, 1), 1)), minval)
    return vec(maximum!(abs_float, r, M; init = false))
end

# float first since abs(typemin(Int)) is negative
abs_float(x::Real) = abs(float(x))

# largest absolute values in the columns and in the rows of [A; G]. Nothing if A or G is a linear
# operator, whose entries are not known
function data_sizes(model::Models.Model{T}) where {T <: Real}
    (; A, G) = model
    (A isa AbstractMatrix && G isa AbstractMatrix) || return nothing
    col_sizes = max.(max_abs(A, 1, zero(T)), max_abs(G, 1, zero(T)))
    return (col_sizes, vcat(max_abs(A, 2, zero(T)), max_abs(G, 2, zero(T))))
end

# whether res = M * v + u becomes zero after a change of each entry of M by at most tol times
# w[i, j], the smaller of the largest absolute values row_sizes[i] in its row and col_sizes[j] in
# its column. A row or column of zeros does not count, and if both are zero, w[i, j] is the largest
# size. Proof: with the sum d[i] of w[i, j] * |v[j]| over j, a change of M[i, j] by
# -sign(v[j]) * w[i, j] * res[i] / d[i] adds -res[i] to entry i of M * v, and it is at most
# tol * w[i, j] if |res[i]| <= tol * d[i]. If d[i] is 0, res[i] must be 0 and nothing changes
function is_zero_nearby(
    res,
    row_sizes,
    col_sizes,
    v::AbstractVector{T},
    tol::T,
) where {T <: Real}
    max_size = max(maximum(row_sizes; init = zero(T)), maximum(col_sizes; init = zero(T)))
    row_sizes = ifelse.(iszero.(row_sizes), max_size, row_sizes)
    col_sizes = ifelse.(iszero.(col_sizes), max_size, col_sizes)

    # with sorted col_sizes, the first k - 1 terms of d[i] have w[i, j] = col_sizes[j], and the
    # others have w[i, j] = row_sizes[i]
    order = sortperm(col_sizes)
    sorted_sizes = col_sizes[order]
    n = length(v)
    (first_sums, last_sums) = (zeros(T, n + 1), zeros(T, n + 1))
    for j in 1:n
        first_sums[j + 1] = first_sums[j] + sorted_sizes[j] * abs(v[order[j]])
    end
    for j in n:-1:1
        last_sums[j] = last_sums[j + 1] + abs(v[order[j]])
    end
    return all(zip(res, row_sizes)) do (res_i, row_size)
        k = searchsortedfirst(sorted_sizes, row_size)
        # a limit that overflows would allow any residual
        return abs(res_i) <= tol * (first_sums[k] + row_size * last_sums[k]) < Inf
    end
end

# Estimate the sizes of the unknowns of linear equations. Each equation has up to three parts:
# for A x = b and G x + s = h, the terms with x, the term with s, and the right side, and for
# A'y + G'z = -c, the terms with y, the terms with z, and the right side. The parts of an
# equation should be equally large, and so should the terms of a part.
#
# Let M have the absolute values of the coefficients, and of the right sides in one more column.
# Each part has weight 1, which its nonzero terms share equally. We find u and v for which the
# row and column sums of u[i] M[i, j] v[j] are those of the weights w[i, j]. They exist and the
# matrix is unique, since u and v minimize the sum, over the nonzeros of M, of
# u[i] M[i, j] v[j] - w[i, j] log(u[i] v[j]). Each summand is strictly convex in log(u[i] v[j])
# and tends to infinity with its absolute value, since w[i, j] > 0.
#
# The sizes are v divided by its entry for the right side. They change exactly as the units of
# the unknowns do, if the equations connect the unknowns with a nonzero right side. We alternate
# between u and v until no size changes by more than the factor max_change, at most 100 times.
# An unknown in no equation has size 0.
#
# mul_M!(u, v) and adj_M!(v, u) are products with M and its adjoint without the right side, and
# u_sums and v_sums are the sums of the weights
function find_sizes(
    mul_M!,
    adj_M!,
    u_sums::Vector{Int},
    v_sums::Vector{T},
    rhs::Vector{T},
    max_change::T,
) where {T <: Real}
    ratio(sum, prod) = (prod > 0 ? sum / prod : zero(T))
    (u, v, v_prev) = (zero.(rhs), one.(v_sums), zero.(v_sums))
    num_rhs = count(!iszero, rhs)
    for _ in 1:100
        mul_M!(u, v)
        u .= ratio.(u_sums, u .+ rhs)
        copyto!(v_prev, v)
        adj_M!(v, u)
        v .= ratio.(v_sums, v)
        num_rhs > 0 && (v .*= dot(rhs, u) / num_rhs)
        all(j -> abs(v[j] - v_prev[j]) <= max_change * v_prev[j], eachindex(v)) && break
    end
    return v
end

# the sizes of x, s and z in the primal and dual equations, with the types of A and G known. The
# rows of a cone share one size of s and one of z, except those of a nonnegative cone. So in the
# matrices for find_sizes, the columns of such a cone are first added to one column
function variable_sizes(
    model::Models.Model,
    A::AbstractMatrix,
    G::AbstractMatrix,
    max_change::R,
) where {R <: Real}
    (; n, p, q) = model
    (A_idxs, G_idxs) = (1:p, (p + 1):(p + q))
    is_shared = [!(cone isa Cones.Nonnegative) for cone in model.cones]
    shared_idxs = model.cone_idxs[is_shared]
    function sum_shared!(w)
        foreach(idxs -> w[idxs] .= sum(view(w, idxs)), shared_idxs)
        return w
    end
    # absolute values of the right sides
    (abs_bh, abs_c) = (abs.(R[model.b; model.h]), abs.(R.(model.c)))

    # the weights, from ones in place of the nonzeros of A and G
    num_nonzeros(M, dims) = vec(count(!iszero, M; dims))
    x_nums = [num_nonzeros(A, 2); num_nonzeros(G, 2)]
    (y_nums, z_nums) = (num_nonzeros(A, 1), num_nonzeros(G, 1))
    weights(nums) = inv.(R.(max.(nums, 1)))
    primal_row_sums = (x_nums .> 0) + (1:(p + q) .> p) + (abs_bh .> 0)
    dual_row_sums = (y_nums .> 0) + (z_nums .> 0) + (abs_c .> 0)
    (abs_A, abs_G) = (similar(A, R), similar(G, R))
    abs_A .= .!iszero.(A)
    abs_G .= .!iszero.(G)
    x_sums = abs_A' * weights(x_nums[A_idxs]) + abs_G' * weights(x_nums[G_idxs])
    primal_col_sums = [x_sums; sum_shared!(ones(R, q))]
    dual_col_sums = [abs_A * weights(y_nums); sum_shared!(abs_G * weights(z_nums))]
    abs_A .= abs.(R.(A))
    abs_G .= abs.(R.(G))

    # products for the unknowns [x; s]
    @views function mul_primal!(u, v)
        mul!(u[A_idxs], abs_A, v[1:n])
        mul!(u[G_idxs], abs_G, v[1:n])
        return u[G_idxs] .+= v[(n + 1):end]
    end
    @views function adj_primal!(v, u)
        mul!(v[1:n], abs_A', u[A_idxs])
        mul!(v[1:n], abs_G', u[G_idxs], true, true)
        v[(n + 1):end] .= u[G_idxs]
        return sum_shared!(v[(n + 1):end])
    end
    # products for the unknowns [y; z]
    @views function mul_dual!(u, v)
        mul!(u, abs_A', v[A_idxs])
        return mul!(u, abs_G', v[G_idxs], true, true)
    end
    @views function adj_dual!(v, u)
        mul!(v[A_idxs], abs_A, u)
        mul!(v[G_idxs], abs_G, u)
        return sum_shared!(v[G_idxs])
    end

    sums = (primal_row_sums, primal_col_sums)
    xs = find_sizes(mul_primal!, adj_primal!, sums..., abs_bh, max_change)
    sums = (dual_row_sums, dual_col_sums)
    yz = find_sizes(mul_dual!, adj_dual!, sums..., abs_c, max_change)
    return (xs[1:n], xs[(n + 1):end], yz[G_idxs])
end

# rescale the rows and columns of the conic data, and c, b and h by a common factor, to get an
# equivalent conic problem, from estimates of the sizes of the unknowns
function rescale_data(solver::Solver{T}) where {T <: Real}
    solver.rescale || return false
    (A, G) = (solver.model.A, solver.model.G)
    if !isa(A, AbstractMatrix) || !isa(G, AbstractMatrix)
        return false
    end
    return rescale_data(solver, A, G)
end

# separate method so that A and G have concrete types
function rescale_data(solver::Solver{T}, A, G; max_change = 0.1) where {T <: Real}
    model = solver.model
    (; c, b, h) = model
    # entries of A and G can have a wider type
    R = promote_type(T, float(eltype(A)), float(eltype(G)))
    (x, s, z) = variable_sizes(model, A, G, R(max_change))

    # mu is the geometric mean of the products of the sizes of s and z, over the cones in the
    # dual equations. Its weights are the barrier parameters, divided equally between the rows
    nus = zeros(R, model.q)
    for (cone, idxs) in zip(model.cones, model.cone_idxs)
        nus[idxs] .= R(Cones.get_nu(cone)) / length(idxs)
    end
    ks = findall(>(0), z)
    log_mu = dot(nus[ks], log.(s[ks]) + log.(z[ks])) / max(sum(nus[ks]), one(R))
    # the start is the central point with mu = 1. So we multiply c, b and h by the number for which
    # mu is one. It multiplies the solutions too
    data_scale = exp(-log_mu / 2)
    # without c, or without b and h, a common factor of the sizes of (y, z) or (x, s) is free. It
    # leaves the scaled data as they are, and decides when the gap test passes. We choose it to make
    # mu one, without a factor of c, b and h. If both are free, they change evenly
    (no_c, no_bh) = (iszero(c), iszero(b) && iszero(h))
    if no_c || no_bh
        factor = (no_c && no_bh ? data_scale : data_scale^2)
        no_c && (z .*= factor)
        no_bh && foreach(v -> v .*= factor, (x, s))
        data_scale = one(R)
    end

    to_scale(v) = (v > 0 ? T(v) : one(T)) # one for a row or column without entries
    # a cone in no dual equation gets mu / s as the size of z, and then sqrt(s / z) is s / sqrt(mu)
    h_scale = to_scale.(ifelse.(z .> 0, sqrt.(s) ./ sqrt.(z), s * data_scale))
    # the scales of x and y mainly matter for rounding errors. With x in units of its size, the
    # largest entry of each row of A becomes one, and with the factor data_scale, which b has too,
    # so does about the largest part of b. Then the largest entry of each column of [A; G] becomes
    # one
    b_scale = to_scale.(data_scale * max_abs(A * Diagonal(x), 2, zero(R)))
    # multiply by inverses, since a division by a Diagonal is an error if a scale is zero in T
    (new_A, new_G) = (Diagonal(inv.(b_scale)) * A, Diagonal(inv.(h_scale)) * G)
    c_scale = to_scale.(max.(max_abs(new_A, 1, zero(R)), max_abs(new_G, 1, zero(R))))
    rmul!(new_A, Diagonal(inv.(c_scale)))
    rmul!(new_G, Diagonal(inv.(c_scale)))
    data_scale = T(data_scale)
    # in this order, since a scale divided by data_scale can be rounded to few digits near zero
    new_c = c ./ c_scale .* data_scale
    new_b = b ./ b_scale .* data_scale
    new_h = h ./ h_scale .* data_scale

    # keep the data unchanged if the factor of the objective or its inverse would be not finite, or
    # if an entry would be zero that is not zero in T now, or its square not finite. The square is
    # a margin for the initial point, which solves linear systems with A and G
    entries(M) = (M isa SparseMatrixCSC ? nonzeros(M) : M)
    is_kept((old, new)) = isfinite(T(new)^2) && (iszero(T(old)) || !iszero(T(new)))
    all_kept(old, new) = all(is_kept, zip(entries(old), entries(new)))
    new_data = (new_c, new_b, new_h, new_A, new_G)
    is_valid = (0 < inv(data_scale^2) < Inf) && all(all_kept.((c, b, h, A, G), new_data))
    is_valid || return false

    (model.c, model.b, model.h, model.A, model.G) = new_data
    (solver.c_scale, solver.b_scale, solver.h_scale) = (c_scale, b_scale, h_scale)
    solver.data_scale = data_scale
    return true
end

function handle_dual_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    n = model.n
    solver.x_keep_idxs = 1:n
    iszero(n) && return

    (; A, G) = model
    use_sparse_fact = (USE_GPL_LIBS && T <: Float64)
    AG = (iszero(model.p) ? copy(G) : vcat(A, G))
    # after an elimination, AG is G * Q, whose rounding errors are relative to G
    tol_qr = rank_tol(solver, isnothing(solver.reduction) ? AG : solver.full_model.G)
    AG_fact =
        solver.AG_fact = if issparse(AG)
            if !use_sparse_fact
                @warn(
                    "using dense factorization of [A; G] in preprocessing and " *
                    "initial point finding because sparse factorization for number " *
                    "type $T is not supported by SparseArrays (or GPL libs are absent)",
                    maxlog = 1
                )
                qr!(Matrix(AG), ColumnNorm())
            else
                qr(AG, tol = tol_qr)
            end
        else
            qr!(AG, ColumnNorm())
        end
    AG_rank = get_rank_est(AG_fact, tol_qr)

    if !solver.preprocess || (AG_rank == n)
        if AG_rank < n
            @warn(
                "some dual equalities appear to be dependent " *
                "(possibly inconsistent); try using preprocess = true"
            )
        end
        return
    end

    # preprocess
    (AG_fact, x_keep_idxs) = independent_qr(AG_fact, AG_rank)
    solver.AG_fact = AG_fact

    if solver.verbose
        println("$(n - AG_rank) of $n dual equality constraints are dependent")
    end
    x = find_contradiction(solver, (A, G), model.c, AG_fact, x_keep_idxs)
    if !isnothing(x)
        # undo the elimination of the primal equalities, if any
        result = solver.result
        result.vec .= 0
        result.x[(end - n + 1):end] = x
        isnothing(solver.reduction) || lmul!(solver.Ap_fact.Q, result.x)
        save_certificate(solver) && return
    end

    # modify model to remove/reorder some primal variables x
    model.A = A[:, x_keep_idxs]
    model.G = G[:, x_keep_idxs]
    model.n = AG_rank
    solver.x_keep_idxs = x_keep_idxs
    return
end

# update data for b, c, h from dual equality preprocessing/reduction
# and return initial x as least squares solution to Ax = b, Gx = h - s
function update_dual_eq(solver::Solver{T}, init_s::Vector{T}) where {T <: Real}
    model = solver.model

    model.c = model.c[solver.x_keep_idxs]
    iszero(model.n) && return zeros(T, 0)

    return solver.AG_fact \ vcat(model.b, model.h - init_s)
end

function handle_primal_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    p = model.p
    solver.y_keep_idxs = 1:p
    iszero(p) && return

    # factorize A'
    A = model.A
    Ap = (issparse(A) ? sparse(A') : Matrix(A'))
    tol_qr = rank_tol(solver, Ap)
    Ap_fact =
        solver.Ap_fact = if issparse(Ap)
            if !(USE_GPL_LIBS && T <: Float64)
                @warn(
                    "using dense factorization of A' in preprocessing and initial " *
                    "point finding because sparse factorization for number type $T " *
                    "is not supported by SparseArrays (or GPL libs are absent)",
                    maxlog = 1
                )
                qr!(Matrix(Ap), ColumnNorm())
            else
                qr(Ap, tol = tol_qr)
            end
        else
            qr!(Ap, ColumnNorm())
        end
    Ap_rank = get_rank_est(Ap_fact, tol_qr)

    if !solver.preprocess
        if Ap_rank < p
            @warn(
                "some primal equalities appear to be dependent " *
                "(possibly inconsistent); try using preprocess = true"
            )
        end
        return
    end

    # preprocess
    (Ap_fact, y_keep_idxs) = independent_qr(Ap_fact, Ap_rank)
    solver.Ap_fact = Ap_fact

    if Ap_rank < p
        if solver.verbose
            println("$(p - Ap_rank) of $p primal equality constraints are dependent")
        end
        y = find_contradiction(solver, (A',), model.b, Ap_fact, y_keep_idxs)
        if !isnothing(y)
            solver.result.vec .= 0
            solver.result.y .= y
            save_certificate(solver) && return
        end
    end

    solver.y_keep_idxs = y_keep_idxs

    if !solver.config.reduce
        # not reducing
        # modify model to remove/reorder some dual variables y
        model.A = A[y_keep_idxs, :]
        model.p = Ap_rank
        return
    end

    # reduce
    model.n -= Ap_rank

    # [GQ1 GQ2] = G0 * Q
    GQ = mul_G_Q(convert(Matrix{T}, model.G), Ap_fact.Q)
    solver.reduction = Reduction{T}(GQ[:, 1:Ap_rank], zeros(T, Ap_rank), zeros(T, Ap_rank))
    # G = GQ2
    model.G = GQ[:, (Ap_rank + 1):end]

    # A is empty; b is needed until `update_primal_eq` empties it
    model.p = 0
    model.A = zeros(T, 0, model.n)
    return
end

# update data for b, c, h from primal equality preprocessing/reduction
# and return initial y as least squares solution to A'y = -c - G'z
function update_primal_eq(solver::Solver{T}, init_z::Vector{T}) where {T <: Real}
    model = solver.model
    isempty(model.b) && return zeros(T, 0) # model.p may already be zero

    if isnothing(solver.reduction)
        # not reducing
        model.b = model.b[solver.y_keep_idxs]

        return solver.Ap_fact \ mul!(copy(model.c), model.G', init_z, -1, -1)
    end

    # reduce
    # [cQ1 cQ2] = c0' * Q
    # c = cQ2
    (; GQ1, cQ1, Rpib0) = solver.reduction
    Ap_rank = length(Rpib0)
    cQ = lmul!(solver.Ap_fact.Q', copy(model.c))
    @views copyto!(cQ1, cQ[1:Ap_rank])
    model.c = cQ[(Ap_rank + 1):end]

    @views copyto!(Rpib0, model.b[solver.y_keep_idxs])
    ldiv!(solver.Ap_fact.R', Rpib0)
    # offset = offset0 + cQ1 * (R' \ b0) / data_scale^2
    model.obj_offset += dot(cQ1, Rpib0) / solver.data_scale^2

    model.b = zeros(T, 0)

    # h = h0 - GQ1 * (R' \ b0)
    model.h = mul!(copy(model.h), GQ1, Rpib0, -1, true)

    return zeros(T, 0)
end

# pivots at most this count as zero in a QR factorization of M. It is relative to the largest norm
# of a column of M
function rank_tol(solver::Solver{T}, M::AbstractMatrix{T}) where {T <: Real}
    max_norm = maximum(norm, eachcol(M); init = zero(T))
    return solver.init_tol_qr * min(max_norm, floatmax(T)) # the norm can overflow
end

# (pivoted) QR factorizations are usually rank-revealing but may be unreliable
# see http://www.math.sjsu.edu/~foster/rankrevealingcode.html
# TODO could replace this with rank(qr_fact) when available for both dense and sparse
@static if USE_GPL_LIBS
    get_rank_est(qr_fact::SparseArrays.SPQR.QRSparse, tol_qr::Real) = rank(qr_fact)
end

function get_rank_est(qr_fact::QRPivoted, tol_qr::Real)
    factors = qr_fact.factors
    rank_est = 0
    for i in diagind(factors)
        if abs(factors[i]) > tol_qr
            rank_est += 1
        end
    end
    return rank_est
end

# if the result, which was set from a contradiction in the equalities, is a certificate, save it
# with its status and return true
function save_certificate(solver::Solver)
    status = result_status(solver, false)
    isnothing(status) && return false
    solver.status = status
    postprocess(solver)
    return true
end

# set the result to the current iterate for the rescaled model with all constraints. A solution is
# divided by tau, but a certificate is not and has tau = 0. If tau is not positive, for example
# after a failed step, the iterate proves nothing and the result is NaN
function undo_preprocessing(solver::Solver{T}, is_solution::Bool) where {T <: Real}
    (; point, result, reduction, Ap_fact, x_keep_idxs, y_keep_idxs) = solver
    tau = (is_solution ? point.tau[] : zero(T))
    if point.tau[] <= 0
        result.vec .= NaN
        return
    end
    result.vec .= 0
    result.z .= point.z
    result.s .= point.s
    result.tau[] = tau
    result.kap[] = point.kap[]

    if isnothing(reduction)
        result.x[x_keep_idxs] = point.x
        result.y[y_keep_idxs] = point.y
    else
        # x = Q * [(R' \ b0) * tau, x]
        (; GQ1, cQ1, Rpib0) = reduction
        Ap_rank = length(Rpib0)
        @views @. result.x[1:Ap_rank] = Rpib0 * tau
        @views result.x[(Ap_rank + 1):end][x_keep_idxs] = point.x
        lmul!(Ap_fact.Q, result.x)

        # y = R \ (-cQ1' * tau - GQ1' * z)
        y = GQ1' * result.z
        @. y += cQ1 * tau
        ldiv!(Ap_fact.R, y)
        @views @. result.y[y_keep_idxs] = -y
    end

    is_solution && (result.vec ./= tau)
    return
end

# set the result to the last iterate if it proves no status, undo the rescaling of the result and
# set its objective values
function postprocess(solver::Solver{T}) where {T <: Real}
    (; result, full_model) = solver
    is_unproved = in(solver.status, check_near_statuses)
    is_unproved && undo_preprocessing(solver, true)
    (; c, b, h) = full_model
    offset = (solver.status in certificate_statuses ? zero(T) : full_model.obj_offset)
    primal_obj = dot(c, result.x) / solver.data_scale^2 + offset
    dual_obj = (-dot(b, result.y) - dot(h, result.z)) / solver.data_scale^2 + offset

    if solver.used_rescaling
        foreach(v -> v ./= solver.data_scale, (result.x, result.y, result.z, result.s))
        result.kap[] /= solver.data_scale^2
        result.s .*= solver.h_scale
        result.z ./= solver.h_scale
        result.y ./= solver.b_scale
        result.x ./= solver.c_scale
    end

    # if values are NaN or overflow, there is no result and no proof
    if !all(isfinite, result.vec)
        is_unproved || (solver.status = NumericalFailure)
        return
    end

    (solver.primal_obj, solver.dual_obj) = (primal_obj, dual_obj)
    solver.has_result = true
    return
end
