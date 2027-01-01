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
    violation <= solver.tol_feas * (1 + norm(r, Inf)) && return nothing
    solver.verbose && println("one of them is violated by $violation if the others hold")

    # the second step reduces the rounding errors
    e = zero(r)
    e[j] = 1
    for _ in 1:2
        e[idxs] -= F \ reduce(vcat, map(M -> M * e, Ms))
    end
    return lmul!(-sign(dot(r, e)), e)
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

# call f(i, j, a) for the entries a of [A; G], except zeros that a SparseMatrixCSC does not store
function foreach_entry(f::F, A::AbstractMatrix, G::AbstractMatrix) where {F}
    foreach_entry(f, A, 0)
    return foreach_entry(f, G, size(A, 1))
end

function foreach_entry(f::F, M::AbstractMatrix, offset::Int) where {F}
    for j in axes(M, 2), i in axes(M, 1)
        f(offset + i, j, M[i, j])
    end
end

function foreach_entry(f::F, M::SparseMatrixCSC, offset::Int) where {F}
    (rows, vals) = (rowvals(M), nonzeros(M))
    for j in axes(M, 2), k in nzrange(M, j)
        f(offset + rows[k], j, vals[k])
    end
end

# Estimate the sizes of the unknowns of linear equations. Each equation has up to three parts:
# for A x = b and G x + s = h, the terms with x, the term with s, and the right side, and for
# A'y + G'z = -c, the terms with y, the terms with z, and the right side. The parts of an
# equation should be equally large, and so should the terms of a part.
#
# foreach_term(f) calls f(i, part, j, a) for each term in equation i, where a >= 0 is the
# absolute value of the coefficient of unknown j. The last unknown is the factor of the right
# sides. Each part has weight 1, which its nonzero terms share equally. We find u and v for which
# the sums of u[i] a v[j] over each equation and over each unknown are the sums of the weights w.
# They exist and the products u[i] a v[j] are unique, since u and v minimize the sum of
# u[i] a v[j] - w log(u[i] v[j]), which is convex in log(u[i] v[j]) and tends to infinity with
# its absolute value.
#
# The sizes are v divided by its last entry. They change exactly as the units of the unknowns do,
# if the equations connect the unknowns with a nonzero right side. We alternate between u and v
# until no size changes by more than 10%. An unknown in no equation has size 0
function find_sizes(foreach_term, num_eqs::Int, num_unknowns::Int, T::Type{<:Real})
    nums = zeros(T, num_eqs, 3)
    foreach_term((i, part, j, a) -> nums[i, part] += !iszero(a))
    u_sums = vec(sum(sign, nums; dims = 2))
    v_sums = zeros(T, num_unknowns)
    foreach_term((i, part, j, a) -> iszero(a) || (v_sums[j] += inv(nums[i, part])))

    ratio(sum, prod) = (prod > 0 ? sum / prod : zero(T))
    (u, v) = (zeros(T, num_eqs), ones(T, num_unknowns))
    for _ in 1:100
        u .= 0
        foreach_term((i, part, j, a) -> u[i] += a * v[j])
        u .= ratio.(u_sums, u)
        v_prev = copy(v)
        v .= 0
        foreach_term((i, part, j, a) -> v[j] += a * u[i])
        v .= ratio.(v_sums, v)
        v[end] > 0 && (v ./= v[end])
        all(@. abs(v - v_prev) <= v_prev / 10) && break
    end
    return v
end

# rescale the rows and columns of the conic data to get an equivalent conic problem, and choose
# tau of the initial point, both from estimates of the sizes of the unknowns
function rescale_data(solver::Solver{T}) where {T <: Real}
    solver.rescale || return false
    (A, G) = (solver.model.A, solver.model.G)
    if !isa(A, AbstractMatrix) || !isa(G, AbstractMatrix)
        return false
    end
    return rescale_data(solver, A, G)
end

# separate method so that A and G have concrete types
function rescale_data(solver::Solver{T}, A, G) where {T <: Real}
    model = solver.model
    (; c, b, h, n, p, q) = model
    # entries of A and G can have a wider type
    R = promote_type(T, float(eltype(A)), float(eltype(G)))

    # groups of rows of [A; G] with a common scale: each equality, each cone, and each row of a
    # nonnegative cone. nus has the barrier parameters, and 0 for an equality
    (groups, nus) = (collect(1:p), zeros(R, p))
    for cone in model.cones
        dim = Cones.dimension(cone)
        is_split = cone isa Cones.Nonnegative
        append!(groups, length(nus) .+ (is_split ? (1:dim) : fill(1, dim)))
        append!(nus, is_split ? ones(R, dim) : R[Cones.get_nu(cone)])
    end
    num_groups = length(nus)
    rhs = abs.(R[b; h])

    function foreach_primal_term(f::F) where {F}
        foreach_entry((i, j, a) -> f(i, 1, j, abs_float(a)), A, G)
        foreach(i -> f(i, 2, n + groups[i], one(R)), (p + 1):(p + q))
        return foreach(i -> f(i, 3, n + num_groups + 1, rhs[i]), 1:(p + q))
    end
    sizes = find_sizes(foreach_primal_term, p + q, n + num_groups + 1, R)
    (x, s) = (sizes[1:n], sizes[(n + 1):(end - 1)])

    function foreach_dual_term(f::F) where {F}
        foreach_entry((i, j, a) -> f(j, (i <= p ? 1 : 2), groups[i], abs_float(a)), A, G)
        return foreach(j -> f(j, 3, num_groups + 1, R(abs(c[j]))), 1:n)
    end
    yz = find_sizes(foreach_dual_term, n, num_groups + 1, R)[1:(end - 1)]

    # mu is the mean of the product of the sizes of s and z, over the cones in the dual equations
    ks = findall(@. nus > 0 && yz > 0)
    mu = exp(dot(nus[ks], log.(s[ks]) + log.(yz[ks])) / max(sum(nus[ks]), one(R)))
    tau = inv(sqrt(mu))
    # without c, or without b and h, a common factor of the sizes of (y, z) or (x, s) is free, and
    # we make mu one
    if iszero(c) || (iszero(b) && iszero(h))
        foreach(v -> v ./= mu, (iszero(c) ? (yz,) : (x, s)))
        mu = tau = one(R)
    end
    z = @. ifelse(yz > 0, yz, mu / s)
    h_scale = sqrt.(s ./ z)[groups[(p + 1):end]]

    # the scales of x and y mainly matter for rounding errors. With x in units of its size, the
    # largest entry of each row of A becomes one, and then that of each column of [A; G]
    or_one(v) = (v > 0 ? v : one(v))
    row_max = zeros(R, p)
    foreach_entry((i, j, a) -> row_max[i] = max(row_max[i], abs_float(a) * x[j]), A, 0)
    b_scale = tau * or_one.(row_max)
    row_scale = vcat(b_scale, h_scale)
    col_max = zero(x)
    foreach_entry(
        (i, j, a) -> col_max[j] = max(col_max[j], abs_float(a) / row_scale[i]),
        A,
        G,
    )
    c_scale = or_one.(col_max)

    # if a scale is zero or not finite in T, keep the data unchanged, since a division by it
    # could turn entries into zeros, which the check of the data does not find
    (c_scale, b_scale, h_scale, tau) = (T.(c_scale), T.(b_scale), T.(h_scale), T(tau))
    all(v -> 0 < v < Inf, Iterators.flatten((c_scale, b_scale, h_scale, tau))) ||
        return false
    (solver.c_scale, solver.b_scale, solver.h_scale) = (c_scale, b_scale, h_scale)
    solver.init_tau = tau

    c_diag = Diagonal(c_scale)
    model.c = c_diag \ c
    model.A = A / c_diag
    model.G = G / c_diag
    b_diag = Diagonal(b_scale)
    model.b = b_diag \ b
    ldiv!(b_diag, model.A)
    h_diag = Diagonal(h_scale)
    model.h = h_diag \ h
    ldiv!(h_diag, model.G)

    return true
end

function handle_dual_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    n = model.n
    solver.x_keep_idxs = 1:n
    iszero(n) && return

    A = model.A
    G = model.G
    if solver.init_use_indirect || !isa(A, AbstractMatrix) || !isa(G, AbstractMatrix)
        return
    end

    # direct method
    use_sparse_fact = (USE_GPL_LIBS && T <: Float64)
    AG = (iszero(model.p) ? copy(G) : vcat(A, G))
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
                qr(AG, tol = solver.init_tol_qr)
            end
        else
            qr!(AG, ColumnNorm())
        end
    AG_rank = get_rank_est(AG_fact, solver.init_tol_qr)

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
# and return initial x as least squares solution to Ax = b tau, Gx = h tau - s
function update_dual_eq(solver::Solver{T}, init_s::Vector{T}) where {T <: Real}
    model = solver.model

    model.c = model.c[solver.x_keep_idxs]
    iszero(model.n) && return zeros(T, 0)

    tau = solver.init_tau
    rhs_x = vcat(tau * model.b, tau * model.h - init_s)

    if solver.init_use_indirect ||
       !isa(model.A, AbstractMatrix) ||
       !isa(model.G, AbstractMatrix)
        # use indirect method TODO pick lsqr or lsmr
        if iszero(model.p)
            AG = model.G
        else
            AG = vcat(LinearMaps.LinearMap(model.A), LinearMaps.LinearMap(model.G))
        end
        return IterativeSolvers.lsqr(AG, rhs_x)
    end

    return solver.AG_fact \ rhs_x
end

function handle_primal_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    p = model.p
    solver.y_keep_idxs = 1:p
    (iszero(p) || solver.init_use_indirect) && return

    # factorize A'
    A = model.A
    Ap_fact =
        solver.Ap_fact = if issparse(A)
            if !(USE_GPL_LIBS && T <: Float64)
                @warn(
                    "using dense factorization of A' in preprocessing and initial " *
                    "point finding because sparse factorization for number type $T " *
                    "is not supported by SparseArrays (or GPL libs are absent)",
                    maxlog = 1
                )
                qr!(Matrix(A'), ColumnNorm())
            else
                qr(sparse(A'), tol = solver.init_tol_qr)
            end
        else
            qr!(Matrix(A'), ColumnNorm())
        end
    Ap_rank = get_rank_est(Ap_fact, solver.init_tol_qr)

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
# and return initial y as least squares solution to A'y = -c tau - G'z
function update_primal_eq(solver::Solver{T}, init_z::Vector{T}) where {T <: Real}
    model = solver.model
    isempty(model.b) && return zeros(T, 0) # model.p may already be zero

    if isnothing(solver.reduction)
        # not reducing
        model.b = model.b[solver.y_keep_idxs]

        rhs_y = mul!(copy(model.c), model.G', init_z, -1, -solver.init_tau)
        if solver.init_use_indirect
            # use indirect method TODO pick lsqr or lsmr
            return IterativeSolvers.lsqr(model.A', rhs_y)
        end
        return solver.Ap_fact \ rhs_y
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
    # offset = offset0 + cQ1 * (R' \ b0)
    model.obj_offset += dot(cQ1, Rpib0)

    model.b = zeros(T, 0)

    # h = h0 - GQ1 * (R' \ b0)
    model.h = mul!(copy(model.h), GQ1, Rpib0, -1, true)

    return zeros(T, 0)
end

# (pivoted) QR factorizations are usually rank-revealing but may be unreliable
# see http://www.math.sjsu.edu/~foster/rankrevealingcode.html
# TODO could replace this with rank(qr_fact) when available for both dense and sparse
@static if USE_GPL_LIBS
    get_rank_est(qr_fact::SparseArrays.SPQR.QRSparse, init_tol_qr::Real) = rank(qr_fact)
end

function get_rank_est(qr_fact::QRPivoted, init_tol_qr::Real)
    factors = qr_fact.factors
    rank_est = 0
    for i in diagind(factors)
        if abs(factors[i]) > init_tol_qr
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
    primal_obj = dot(c, result.x) + offset
    dual_obj = -dot(b, result.y) - dot(h, result.z) + offset

    if solver.used_rescaling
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
