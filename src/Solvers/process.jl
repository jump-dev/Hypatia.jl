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

function LinearAlgebra.lmul!(Q::RowPermutedQ, x::AbstractVector)
    x[Q.prow] = lmul!(Q.Q, copy(x))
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
@static if USE_GPL_LIBS
    function get_Q_piv(qr_fact::SparseArrays.SPQR.QRSparse)
        return (RowPermutedQ(qr_fact.Q, qr_fact.prow), qr_fact.pcol)
    end
end

# largest residual of the equalities Σₖ Mₖ xₖ = rhs, each relative to the magnitude of its
# own right-hand side if that exceeds 1, for checking the consistency of the equalities
function max_rel_residual(
    Ms::Tuple,
    xs::Tuple,
    rhs::Vector{T},
    unreduce = identity,
) where {T <: Real}
    lhs = zero(rhs)
    for (M, x) in zip(Ms, xs)
        mul!(lhs, M, x, true, true)
    end
    (lhs, rhs) = (unreduce(lhs), unreduce(rhs))
    return maximum(abs(l - r) / max(one(T), abs(r)) for (l, r) in zip(lhs, rhs))
end

# rescale the rows and columns of the conic data to get an equivalent conic problem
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
    (c, b, h) = (model.c, model.b, model.h)

    minval = sqrt(eps(T))
    maxabsmin(v::AbstractVecOrMat) = mapreduce(abs, max, v; init = minval)
    # absolute maxima of the columns (dims = 1) or rows (dims = 2), at least minval;
    # O(nnz + rows + columns) time for a SparseMatrixCSC
    maxabsmin(v::Diagonal, ::Int, ::Int) = max.(abs.(v.diag), minval)
    function maxabsmin(v::AbstractMatrix, dims::Int, len::Int)
        # keep any wider entry type until the square root
        R = promote_type(T, eltype(v))
        r = fill!(Matrix{R}(undef, dims == 1 ? (1, len) : (len, 1)), minval)
        return vec(maximum!(abs, r, v; init = false))
    end
    A_cols = maxabsmin(A, 1, model.n)
    A_rows = maxabsmin(A, 2, model.p)
    G_cols = maxabsmin(G, 1, model.n)
    G_rows = maxabsmin(G, 2, model.q)

    @inbounds solver.c_scale =
        c_scale = T[sqrt(max(abs(c[j]), A_cols[j], G_cols[j])) for j in eachindex(c)]
    @inbounds solver.b_scale =
        b_scale = T[sqrt(max(abs(b[i]), A_rows[i])) for i in eachindex(b)]

    h_scale = solver.h_scale = ones(T, model.q)
    for (k, cone) in enumerate(model.cones)
        idxs = model.cone_idxs[k]
        if cone isa Cones.Nonnegative
            for i in idxs
                @inbounds h_scale[i] = sqrt(max(abs(h[i]), G_rows[i]))
            end
        else
            # TODO store single scale value only?
            @inbounds @views h_scale[idxs] .=
                sqrt(max(maxabsmin(h[idxs]), maxabsmin(G_rows[idxs])))
        end
    end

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
    AG = if iszero(model.p)
        # A is empty
        if issparse(G)
            G
        elseif G isa Diagonal && !solver.use_dense_model
            sparse(G)
        elseif G isa Matrix{T}
            copy(G)
        else
            Matrix(G)
        end
    else
        vcat(A, G)
    end
    AG_fact =
        solver.AG_fact = if issparse(AG)
            if !(USE_GPL_LIBS && T <: Float64)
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
    AG_rank = solver.AG_rank = get_rank_est(AG_fact, solver.init_tol_qr)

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
    solver.reuse_setup = false # consistency check below depends on c
    AG_R = solver.AG_R = UpperTriangular(AG_fact.R[1:AG_rank, 1:AG_rank])
    (AG_Q, col_piv) = get_Q_piv(AG_fact)
    x_keep_idxs = col_piv[1:AG_rank]

    # yz_sub = AG_Q * vcat((AG_R' \ c_sub), zeros(p + q - AG_rank))
    p = model.p
    yz_sub = zeros(T, p + model.q)
    yz_sub1 = view(yz_sub, 1:AG_rank)
    @views copyto!(yz_sub1, model.c[x_keep_idxs])
    ldiv!(AG_R', yz_sub1)
    lmul!(AG_Q, yz_sub)

    @views (y_sub, z_sub) = (yz_sub[1:p], yz_sub[(p + 1):end])
    # after a reduction, c can have rounding errors that are only small relative to the
    # costs of the original variables, so compare those
    unreduce(c) =
        if uses_reduction(solver) && !iszero(solver.orig_model.p)
            lmul!(solver.reduce_Ap_Q, vcat(solver.reduce_cQ1, c))
        else
            c
        end
    residual_max = max_rel_residual((A', G'), (y_sub, z_sub), model.c, unreduce)
    if residual_max > solver.tol_inconsistent
        if solver.verbose
            println(
                "some dual equality constraints are inconsistent " *
                "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
            )
        end
        solver.status = DualInconsistent
        return
    end
    if solver.verbose
        println("$(n - AG_rank) of $n dual equality constraints are dependent")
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

    rhs_x = vcat(model.b, model.h - init_s)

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

    AG_fact = solver.AG_fact
    if !solver.preprocess || (solver.AG_rank == size(AG_fact, 2))
        return AG_fact \ rhs_x
    end

    # init_x = AG_R \ ((AG_Q' * vcat(b, h - point.s))[1:AG_rank])
    (AG_Q, _) = get_Q_piv(AG_fact)
    lmul!(AG_Q', rhs_x)
    init_x = rhs_x[1:(model.n)]
    ldiv!(solver.AG_R, init_x)

    return init_x
end

# whether the primal equalities are used to reduce the number of variables
function uses_reduction(solver::Solver)
    return solver.reduce && isa(solver.model.G, AbstractMatrix)
end

function handle_primal_eq(solver::Solver{T}) where {T <: Real}
    model = solver.model
    p = model.p

    if iszero(p)
        # y is empty (no primal variables)
        solver.y_keep_idxs = Int[]
        solver.Ap_R = UpperTriangular(zeros(T, 0, 0))
        solver.Ap_Q = I
        return
    end
    solver.y_keep_idxs = 1:p

    solver.init_use_indirect && return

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
    Ap_rank = solver.Ap_rank = get_rank_est(Ap_fact, solver.init_tol_qr)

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
    (Ap_Q, col_piv) = get_Q_piv(Ap_fact)
    Ap_R = UpperTriangular(Ap_fact.R[1:Ap_rank, 1:Ap_rank])
    y_keep_idxs = col_piv[1:Ap_rank]

    if Ap_rank < p
        # some dependent primal equalities, so check if they are consistent
        solver.reuse_setup = false # consistency check depends on b
        # x_sub = Ap_Q * vcat((Ap_R' \ b_sub), zeros(n - Ap_rank))
        x_sub = zeros(T, model.n)
        @views x_sub1 = x_sub[1:Ap_rank]
        @views copyto!(x_sub1, model.b[y_keep_idxs])
        ldiv!(Ap_R', x_sub1)
        lmul!(Ap_Q, x_sub)
        residual_max = max_rel_residual((A,), (x_sub,), model.b)
        if residual_max > solver.tol_inconsistent
            if solver.verbose
                println(
                    "some primal equality constraints are inconsistent " *
                    "(relative residual $residual_max, tolerance $(solver.tol_inconsistent))",
                )
            end
            solver.status = PrimalInconsistent
            return
        end
        if solver.verbose
            p = model.p
            println("$(p - Ap_rank) of $p primal equality constraints " * "are dependent")
        end
    end

    if !uses_reduction(solver)
        # not reducing
        # modify model to remove/reorder some dual variables y
        model.A = model.A[y_keep_idxs, :]
        model.p = Ap_rank
        solver.y_keep_idxs = y_keep_idxs
        solver.Ap_R = Ap_R
        solver.Ap_Q = Ap_Q
        return
    end

    # reduce
    model.n -= Ap_rank

    # [GQ1 GQ2] = G0 * Q
    GQ = mul_G_Q(convert(Matrix{T}, model.G), Ap_Q)
    solver.reduce_GQ1 = GQ[:, 1:Ap_rank]
    # G = GQ2
    model.G = GQ[:, (Ap_rank + 1):end]

    # A and b empty
    model.p = 0
    model.A = zeros(T, 0, model.n)
    solver.reduce_Ap_R = Ap_R
    solver.reduce_Ap_Q = Ap_Q

    solver.reduce_y_keep_idxs = y_keep_idxs
    solver.Ap_R = UpperTriangular(zeros(T, 0, 0))
    solver.Ap_Q = I
    return
end

# update data for b, c, h from primal equality preprocessing/reduction
# and return initial y as least squares solution to A'y = -c - G'z
function update_primal_eq(solver::Solver{T}, init_z::Vector{T}) where {T <: Real}
    iszero(solver.orig_model.p) && return zeros(T, 0)
    model = solver.model

    if solver.init_use_indirect
        # use indirect method TODO pick lsqr or lsmr
        rhs_y = mul!(copy(model.c), model.G', init_z, -1, -1)
        return IterativeSolvers.lsqr(model.A', rhs_y)
    end

    Ap_fact = solver.Ap_fact
    if !solver.preprocess
        rhs_y = mul!(copy(model.c), model.G', init_z, -1, -1)
        return Ap_fact \ rhs_y
    end

    # preprocess
    Ap_rank = solver.Ap_rank

    if !uses_reduction(solver)
        # not reducing
        model.b = model.b[solver.y_keep_idxs]

        # init_y = Ap_R \ ((Ap_Q' * (-c - G' * z))[1:Ap_rank])
        rhs_y = mul!(copy(model.c), model.G', init_z, -1, -1)
        lmul!(solver.Ap_Q', rhs_y)
        init_y = rhs_y[1:Ap_rank]
        ldiv!(solver.Ap_R, init_y)
        return init_y
    end

    # reduce
    # [cQ1 cQ2] = c0' * Q
    # c = cQ2
    cQ = lmul!(solver.reduce_Ap_Q', copy(model.c))
    cQ1 = solver.reduce_cQ1 = cQ[1:Ap_rank]
    model.c = cQ[(Ap_rank + 1):end]

    Rpib0 = solver.reduce_Rpib0 = model.b[solver.reduce_y_keep_idxs]
    ldiv!(solver.reduce_Ap_R', Rpib0)
    # offset = offset0 + cQ1 * (R' \ b0)
    model.obj_offset += dot(cQ1, Rpib0)

    model.b = zeros(T, 0)

    GQ1 = solver.reduce_GQ1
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

# postprocess the interior point and save in result point
function postprocess(solver::Solver{T}) where {T <: Real}
    point = solver.point
    result = solver.result
    tau = point.tau[]
    if tau <= 0 || any(isnan, point.vec)
        result.vec .= NaN
        return
    end

    copyto!(result.s, point.s)
    copyto!(result.z, point.z)
    x = copy(point.x)
    y = copy(point.y)
    if !in(solver.status, infeas_statuses)
        # rescale non-infeasible certificates by 1/tau
        result.s ./= tau
        result.z ./= tau
        x ./= tau
        y ./= tau
    end

    # finalize x
    if solver.preprocess && !iszero(solver.orig_model.n)
        # unpreprocess solver's solution
        if uses_reduction(solver) && !iszero(solver.orig_model.p)
            unreduce_x(solver, x)
        else
            @views copyto!(result.x[solver.x_keep_idxs], x)
        end
    else
        copyto!(result.x, x)
    end

    # finalize y
    if solver.preprocess && !iszero(solver.orig_model.p)
        # unpreprocess solver's solution
        if uses_reduction(solver)
            unreduce_y(solver, y)
        else
            @views copyto!(result.y[solver.y_keep_idxs], y)
        end
    else
        copyto!(result.y, y)
    end

    if solver.used_rescaling
        # unscale result
        result.s .*= solver.h_scale
        result.z ./= solver.h_scale
        result.y ./= solver.b_scale
        result.x ./= solver.c_scale
    end
    solver.has_result = true

    return
end

function unreduce_x(solver::Solver{T}, x::Vector{T}) where {T <: Real}
    # x = Q * [(R' \ b0), x]
    Rpib0 = if solver.status in infeas_statuses
        zero(solver.reduce_Rpib0)
    else
        solver.reduce_Rpib0
    end
    xa = zeros(T, solver.orig_model.n - length(Rpib0))
    @views copyto!(xa[solver.x_keep_idxs], x)
    xb = vcat(Rpib0, xa)
    copyto!(solver.result.x, lmul!(solver.reduce_Ap_Q, xb))
    return
end

function unreduce_y(solver::Solver{T}, y::Vector{T}) where {T <: Real}
    # y = R \ (-cQ1' - GQ1' * z)
    ya = solver.reduce_GQ1' * solver.result.z
    if !in(solver.status, infeas_statuses)
        ya .+= solver.reduce_cQ1
    end
    if length(solver.reduce_y_keep_idxs) == 0
        return
    end
    @views ya_sub = ya[1:length(solver.reduce_y_keep_idxs)]
    ldiv!(solver.reduce_Ap_R, ya_sub)
    @views y_sub = solver.result.y[solver.reduce_y_keep_idxs]
    @. y_sub = -ya
    return
end
