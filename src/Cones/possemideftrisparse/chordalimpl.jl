#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
closed-form oracles for a chordal sparsity pattern, following
"Logarithmic barriers for sparse matrix cones" (2013) by Andersen, Dahl & Vandenberghe

The maximal cliques of the pattern form a tree (or a forest). A clique J is split into its
separator a, the vertices it shares with its parent, and its new vertices n, and each vertex
is new in exactly one clique. A sparse Hermitian matrix is stored as one block column, with
rows J and columns n, per clique. With children eliminated before parents, X = L Lᴴ has no
fill, and its block columns are [L_n; L_a]. Let S = X⁻¹, S_aa = Rᴴ R and K = L_a L_n⁻¹. Then

    S_JJ = Wᴴ W,  W = [L_n⁻¹, 0; -R K, R],  V = W⁻¹ = [L_n, 0; L_a, R⁻¹]

The barrier's conjugate at the elements of S in the pattern is, up to a constant, the sum
over cliques of logdet(S_aa) - logdet(S_JJ). Its Hessian is H⁻¹, for the Hessian H at X, so
for a sparse T

    ⟨T, H⁻¹ T⟩ = Σ (‖Vᴴ T_JJ V‖² - ‖R⁻ᴴ T_aa R⁻¹‖²)

The subtracted term is the squared norm of the (a, a) block of Vᴴ T_JJ V, so the map from T
to the block columns N = (Vᴴ T_JJ V)[:, n] is a square root of H⁻¹, for the inner product of
sparse Hermitian matrices, in which N_a counts twice. The four functions below apply this map,
its adjoint and their inverses, each in one pass over the tree.
=#

"""
$(TYPEDEF)

Implementation for the sparse positive semidefinite cone [`PosSemidefTriSparse`](@ref) with
a chordal sparsity pattern, with closed-form inverse Hessian and square root oracles. The
symbolic pattern of a sparse Cholesky factor, including fill, is chordal.
"""
struct PSDSparseChordal <: PSDSparseImpl end

# a maximal clique, with its new vertices first and then its separator
mutable struct PSDSparseClique{R <: RealOrComplex}
    const parent::Int # zero for a root
    const sep_idxs::Vector{Int} # rows of the parent clique that hold the separator
    # whether B or the front can have nonzeros: set by load_blocks! and updated by the four
    # maps. If false, B is zero, but the front can hold old data. Not meaningful after another
    # function sets B, such as update_grad; store_blocks! ignores it
    active::Bool
    const V::Matrix{R}
    const W::Matrix{R}
    const K::Matrix{R}
    const B::Matrix{R} # block column
    const front::Matrix{R} # workspace indexed by J
    const C::Matrix{R} # workspace of the size of B
    # workspace with a row for each vertex of the parent and a column for each of the separator
    const Q::Matrix{R}
end

mutable struct PSDSparseChordalCache{T <: Real, R <: RealOrComplex{T}} <:
               PSDSparseCache{T, R}
    cliques::Vector{PSDSparseClique{R}} # each after its parent
    clique_rows::Vector{Vector{Int}} # J, as positions in the elimination order
    position::Vector{Int} # of each vertex in the elimination order
    # clique, row and column in its block column, and whether conjugated, for each element of
    # the pattern
    entries::Vector{Tuple{Int, Int, Int, Bool}}
    buffer::Matrix{R} # shared workspace, large enough for any clique's Q
    PSDSparseChordalCache{T, R}() where {T <: Real, R <: RealOrComplex{T}} = new{T, R}()
end

# the cone's cache field has an abstract type
function get_cache(cone::PosSemidefTriSparse{PSDSparseChordal, T, R}) where {T, R}
    return cone.cache::PSDSparseChordalCache{T, R}
end

# maximum cardinality search ("An introduction to chordal graphs and clique trees" (1993) by
# Blair & Peyton): number the vertices from last to first, choosing a vertex with the most
# numbered neighbors. For a chordal pattern, these neighbors are all of the latest clique,
# which gains the vertex, or a part of an earlier clique, the parent of a new clique.
# Returns each vertex's position in the elimination order, the clique in which each position is
# new, and for each maximal clique its sorted positions, its parent, and the rows of the parent
# that hold its separator; or nothing if the pattern is not chordal
function clique_tree(side::Int, row_idxs::Vector{Int}, col_idxs::Vector{Int})
    neighbors = [Int[] for _ in 1:side]
    for (i, j) in zip(row_idxs, col_idxs)
        i == j && continue
        push!(neighbors[i], j)
        push!(neighbors[j], i)
    end

    position = zeros(Int, side)
    owner = zeros(Int, side) # clique in which each position is new
    cliques = Vector{Int}[]
    parents = Int[]
    separators = Vector{Int}[]
    counts = zeros(Int, side) # numbered neighbors of each vertex
    # by_count[c + 1] has the vertices with c numbered neighbors, and some that had c before
    by_count = [collect(side:-1:1)]
    for pos in side:-1:1
        while isempty(by_count[end]) || !iszero(position[last(by_count[end])])
            isempty(by_count[end]) ? pop!(by_count) : pop!(by_count[end])
        end
        v = pop!(by_count[end])

        sep = sort!([position[w] for w in neighbors[v] if !iszero(position[w])])
        if !isempty(cliques) && sep == cliques[end]
            pushfirst!(cliques[end], pos)
        else
            parent = (isempty(sep) ? 0 : owner[first(sep)])
            sep_idxs = (iszero(parent) ? Int[] : indexin(sep, cliques[parent]))
            any(isnothing, sep_idxs) && return nothing
            push!(cliques, pushfirst!(sep, pos))
            push!(parents, parent)
            push!(separators, sep_idxs)
        end

        position[v] = pos
        owner[pos] = length(cliques)
        for w in neighbors[v]
            iszero(position[w]) || continue
            counts[w] += 1
            counts[w] == length(by_count) && push!(by_count, Int[])
            push!(by_count[counts[w] + 1], w)
        end
    end
    return (position, owner, cliques, parents, separators)
end

function setup_extra_data!(
    cone::PosSemidefTriSparse{PSDSparseChordal, T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    tree = clique_tree(cone.side, cone.row_idxs, cone.col_idxs)
    if isnothing(tree)
        throw(
            ArgumentError(
                "PSDSparseChordal needs a chordal sparsity pattern; use PSDSparseDense or " *
                "PSDSparseCholmod, which take any pattern, or load CliqueTrees.jl and extend " *
                "the pattern with `Cones.chordal_extension`, where the added elements must be " *
                "zero for a sparse PSD matrix and are free for a PSD-completable matrix " *
                "(`use_dual = true`)",
            ),
        )
    end
    (position, owner, clique_rows, parents, separators) = tree

    cone.cache = cache = PSDSparseChordalCache{T, R}()
    cache.position = position
    cache.clique_rows = clique_rows
    cache.buffer = zeros(R, maximum(length, clique_rows), maximum(length, separators))
    cache.cliques = map(clique_rows, parents, separators) do J, parent, sep_idxs
        s = length(J)
        a = length(sep_idxs)
        n = s - a
        s_par = (iszero(parent) ? 0 : length(clique_rows[parent]))
        return PSDSparseClique{R}(
            parent,
            sep_idxs,
            true,
            zeros(R, s, s), # V
            zeros(R, s, s), # W
            zeros(R, a, n), # K
            zeros(R, s, n), # B
            zeros(R, s, s), # front
            zeros(R, s, n), # C
            zeros(R, s_par, a), # Q
        )
    end

    cache.entries = map(cone.row_idxs, cone.col_idxs) do i, j
        # the vertex that is eliminated first gives the block column
        (col, row) = minmax(position[i], position[j])
        k = owner[col]
        J = clique_rows[k]
        return (k, searchsortedfirst(J, row), col - J[1] + 1, position[i] < position[j])
    end

    return cone
end

use_sqrt_hess_oracles(::Int, ::PosSemidefTriSparse{PSDSparseChordal}) = true

# rows n and rows a of a block column
function split_rows(B::Matrix)
    (s, n) = size(B)
    return @views (B[1:n, :], B[(n + 1):s, :])
end

# the blocks (n, n), (a, n) and (a, a) of a matrix indexed by J
function split_blocks(clique::PSDSparseClique, F::Matrix)
    (s, n) = size(clique.B)
    return @views (F[1:n, 1:n], F[(n + 1):s, 1:n], F[(n + 1):s, (n + 1):s])
end

# set the block columns from a svec, with both triangles of the diagonal blocks
function load_blocks!(
    cone::PosSemidefTriSparse{PSDSparseChordal, T, R},
    vec::AbstractVector{T},
) where {T <: Real, R <: RealOrComplex{T}}
    @assert length(vec) == cone.dim
    (; cliques, entries) = get_cache(cone)
    idx = 1
    @inbounds for (k, i, j, conjugated) in entries
        (x, idx) = get_svec(R, vec, idx, i == j, cone.rt2)
        cliques[k].B[i, j] = (conjugated ? conj(x) : x)
    end
    for clique in cliques
        copytri!(split_rows(clique.B)[1], 'L', true)
        clique.active = !iszero(clique.B)
    end
    return cliques
end

# set a svec from the block columns
function store_blocks!(
    vec::AbstractVector{T},
    cone::PosSemidefTriSparse{PSDSparseChordal, T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    @assert length(vec) == cone.dim
    (; cliques, entries) = get_cache(cone)
    idx = 1
    @inbounds for (k, i, j, conjugated) in entries
        x = cliques[k].B[i, j]
        x = (conjugated ? conj(x) : x)
        idx = set_svec!(vec, x, idx, i == j, cone.rt2)
    end
    return vec
end

function zero_fronts!(cliques::Vector{<:PSDSparseClique})
    for clique in cliques
        fill!(clique.front, 0)
    end
    return
end

# start a pass over the children first: activate the ancestors of the active cliques, and set
# the fronts of all these cliques to zero
function start_upward!(cliques::Vector{<:PSDSparseClique})
    for clique in Iterators.reverse(cliques)
        clique.active || continue
        fill!(clique.front, 0)
        iszero(clique.parent) || (cliques[clique.parent].active = true)
    end
    return
end

# add the (a, a) block of a clique's front to its parent's front
function add_to_parent!(cliques::Vector{<:PSDSparseClique}, clique::PSDSparseClique)
    (_, _, F_aa) = split_blocks(clique, clique.front)
    F_par = cliques[clique.parent].front
    idxs = clique.sep_idxs
    @inbounds for (j, j_par) in enumerate(idxs), (i, i_par) in enumerate(idxs)
        F_par[i_par, j_par] += F_aa[i, j]
    end
    return
end

# copy the (a, a) block of a clique's front from its parent's front, which is zero if the
# parent is not active, and activate the clique if the block has a nonzero
function copy_from_parent!(cliques::Vector{<:PSDSparseClique}, clique::PSDSparseClique)
    iszero(clique.parent) && return
    (_, _, F_aa) = split_blocks(clique, clique.front)
    parent = cliques[clique.parent]
    if !parent.active
        clique.active && fill!(F_aa, 0)
        return
    end
    idxs = clique.sep_idxs
    @inbounds for (j, j_par) in enumerate(idxs), (i, i_par) in enumerate(idxs)
        F_aa[i, j] = parent.front[i_par, j_par]
    end
    clique.active = clique.active || !iszero(F_aa)
    return
end

# copy a clique's block column to its front, and its adjoint to the block row
function copy_to_front!(clique::PSDSparseClique)
    (F, B) = (clique.front, clique.B)
    @inbounds for j in axes(B, 2), i in j:size(B, 1)
        F[j, i] = conj(B[i, j])
        F[i, j] = B[i, j]
    end
    return
end

# add the block column of F + Fᴴ to a clique's block column, for its front F
function add_from_front!(clique::PSDSparseClique)
    (F, B) = (clique.front, clique.B)
    @inbounds for j in axes(B, 2), i in axes(B, 1)
        B[i, j] += F[i, j] + conj(F[j, i])
    end
    return
end

function update_feas(cone::PosSemidefTriSparse{PSDSparseChordal})
    @assert !cone.feas_updated
    cone.feas_updated = true
    cone.is_feas = false

    cliques = load_blocks!(cone, cone.point)
    zero_fronts!(cliques)
    for clique in Iterators.reverse(cliques)
        (L_n, L_a, _) = split_blocks(clique, clique.V)
        (F_n, F_a, F_aa) = split_blocks(clique, clique.front)
        (B_n, B_a) = split_rows(clique.B)
        @. L_n = B_n + F_n
        isposdef(cholesky!(Hermitian(L_n, :L), check = false)) || return false
        tril!(L_n)
        if !iszero(clique.parent)
            @. L_a = B_a + F_a
            rdiv!(L_a, LowerTriangular(L_n)')
            mul!(F_aa, L_a, L_a', -1, true)
            add_to_parent!(cliques, clique)
        end
    end

    cone.is_feas = true
    return true
end

# the dual cone's matrices have a positive definite completion if and only if their clique
# submatrices are positive definite
function is_dual_feas(cone::PosSemidefTriSparse{PSDSparseChordal})
    cliques = load_blocks!(cone, cone.dual_point)
    for clique in cliques
        clique.active || return false # a zero diagonal block
        copy_to_front!(clique)
        copy_from_parent!(cliques, clique)
    end
    # a front is overwritten only after its children have copied from it
    return all(cliques) do clique
        return isposdef(cholesky!(Hermitian(clique.front, :L), check = false))
    end
end

function update_grad(cone::PosSemidefTriSparse{PSDSparseChordal})
    @assert is_feas(cone)
    cliques = get_cache(cone).cliques

    for clique in cliques
        (; V, W, K, B, Q) = clique
        (L_n, L_a, R_inv) = split_blocks(clique, V)
        (W_n, W_a, R) = split_blocks(clique, W)
        copyto!(W_n, I)
        ldiv!(LowerTriangular(L_n), W_n)
        if !iszero(clique.parent)
            # S_aa is a submatrix of the parent's S_JJ = Wᴴ W
            copyto!(Q, view(cliques[clique.parent].W, :, clique.sep_idxs))
            copyto!(R, UpperTriangular(view(qr!(Q).factors, axes(R)...)))
            copyto!(R_inv, I)
            ldiv!(UpperTriangular(R), R_inv)
            mul!(K, L_a, W_n)
            mul!(W_a, R, K, -1, false)
        end
        mul!(B, W', view(W, :, axes(B, 2)))
    end

    store_blocks!(cone.grad, cone)
    cone.grad .*= -1

    cone.grad_updated = true
    return cone.grad
end

# the dense inverse S, from S_xn = -S_xa K for all vertices x in earlier cliques
function inv_matrix(cone::PosSemidefTriSparse{PSDSparseChordal, T, R}) where {T, R}
    @assert cone.grad_updated
    cache = get_cache(cone)
    S = zeros(R, cone.side, cone.side)
    for (clique, J) in zip(cache.cliques, cache.clique_rows)
        n = size(clique.B, 2)
        (new, sep, prev) = (J[1:n], J[(n + 1):end], (J[n] + 1):(cone.side))
        W_new = view(clique.W, :, 1:n)
        S[new, new] = W_new' * W_new
        S[prev, new] = -S[prev, sep] * clique.K
        S[new, prev] = S[prev, new]'
    end
    return S[cache.position, cache.position]
end

function update_inv_hess(cone::PosSemidefTriSparse{PSDSparseChordal})
    return update_inv_hess_from_prod(cone)
end

function hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    return apply_maps!(prod, arr, cone, _hess_root!, _hess_root_adj!)
end

function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    return apply_maps!(prod, arr, cone, _inv_hess_root!, _inv_hess_root_adj!)
end

function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    return apply_maps!(prod, arr, cone, _hess_root!)
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
)
    return apply_maps!(prod, arr, cone, _inv_hess_root!)
end

function apply_maps!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseChordal},
    maps::Vararg{Function, M},
) where {M}
    cone.grad_updated || update_grad(cone)
    for j in 1:size(arr, 2)
        cliques = load_blocks!(cone, view(arr, :, j))
        foreach(f! -> f!(cliques), maps)
        store_blocks!(view(prod, :, j), cone)
    end
    return prod
end

# the squared norm of the root's product is never negative and takes one pass
function get_proxsqr(
    cone::PosSemidefTriSparse{PSDSparseChordal, T},
    irtmu::T,
    ::Bool,
) where {T <: Real}
    g = grad(cone)
    @. cone.vec1 = irtmu * cone.dual_point + g
    return sum(abs2, inv_sqrt_hess_prod!(cone.vec2, cone.vec1, cone))
end

# With A = _hess_root!, the other three maps are Aᴴ = _hess_root_adj!, A⁻ᴴ = _inv_hess_root!
# and A⁻¹ = _inv_hess_root_adj!, so H = Aᴴ A and H⁻¹ = A⁻¹ A⁻ᴴ. Each overwrites the block
# columns B; V, W and K depend only on the point. For sparse directions, a map skips the
# inactive cliques, in which its input, its output and the updates that pass through are zero.
# _hess_root! and _inv_hess_root_adj! visit children first, and the fronts sum the updates for
# the ancestors, with a Hermitian update F + Fᴴ passed as F. _hess_root_adj! and
# _inv_hess_root! visit parents first, and the fronts are T_JJ. The Hermitian part of a scaled
# diagonal block is taken because reading only one triangle turns the skew part of the
# rounding error into an error up to cond(L_n L_nᴴ) times larger in the local norm

# D to N: D = Σ V [N_n N_aᴴ; N_a 0] Vᴴ over cliques determines N
function _hess_root!(cliques::Vector{<:PSDSparseClique})
    start_upward!(cliques)
    for clique in Iterators.reverse(cliques)
        clique.active || continue
        (; W, B, C) = clique
        add_from_front!(clique)
        update_parent!(cliques, clique, -1)
        mul!(C, W, B)
        mul!(B, C, split_blocks(clique, W)[1]')
        hermitianpart!(split_rows(B)[1])
    end
    return
end

# N to T
function _hess_root_adj!(cliques::Vector{<:PSDSparseClique})
    for clique in cliques
        copy_from_parent!(cliques, clique)
        clique.active || continue
        (; W, K, B, C) = clique
        (B_n, B_a) = split_rows(B)
        mul!(C, W', B)
        mul!(B, C, split_blocks(clique, W)[1])
        mul!(B_a, split_blocks(clique, clique.front)[3], K, -1, true)
        mul!(B_n, B_a', K, -1, true) # B_a is T_an now
        hermitianpart!(B_n)
        copy_to_front!(clique)
    end
    return
end

# T to N = (Vᴴ T_JJ V)[:, n]
function _inv_hess_root!(cliques::Vector{<:PSDSparseClique})
    for clique in cliques
        copy_from_parent!(cliques, clique)
        clique.active || continue
        (; V, B, C) = clique
        copy_to_front!(clique)
        mul!(C, clique.front, view(V, :, axes(B, 2)))
        mul!(B, V', C)
        hermitianpart!(split_rows(B)[1])
    end
    return
end

# N to D
function _inv_hess_root_adj!(cliques::Vector{<:PSDSparseClique})
    start_upward!(cliques)
    for clique in Iterators.reverse(cliques)
        clique.active || continue
        (; V, B, C) = clique
        mul!(C, V, B)
        mul!(B, C, split_blocks(clique, V)[1]')
        hermitianpart!(split_rows(B)[1])
        update_parent!(cliques, clique, 1)
        add_from_front!(clique)
    end
    return
end

# for the block column B of V [N_n N_aᴴ; N_a 0] Vᴴ, add α times its block (a, a), which is
# B_a Kᴴ + K B_aᴴ - K B_n Kᴴ, to the parent
function update_parent!(cliques::Vector{<:PSDSparseClique}, clique::PSDSparseClique, α::Int)
    iszero(clique.parent) && return
    (; K, B, C, front) = clique
    (B_n, B_a) = split_rows(B)
    (_, C_a) = split_rows(C)
    (_, _, F_aa) = split_blocks(clique, front)
    mul!(C_a, K, B_n)
    @. C_a = B_a - C_a / 2
    mul!(F_aa, C_a, K', α, true)
    add_to_parent!(cliques, clique)
    return
end

# U, the elements of S D S D S in the pattern, for a direction D. Let N = _hess_root!(D),
# T = H D and Z = Vᴴ T_JJ V = [N_n N_aᴴ; N_a Z_aa], with Z_aa = R⁻ᴴ T_aa R⁻¹. The elements of S
# in the pattern determine X = Σ (S_JJ⁻¹ - S_aa⁻¹), over cliques, with each term padded by zeros.
# For X + t D, these elements are S - t T + t² U up to O(t³), so the terms in t² of this sum
# cancel:
#
#     H⁻¹ U = Σ (V Z² Vᴴ - R⁻¹ Z_aa² R⁻ᴴ)
#
# The separator term cancels Z_aa² in the block (a, a) of Z², which leaves N_a N_aᴴ there.
# This block moves to the parent: for the parent's V and W, Q = W[:, a] R⁻¹ has orthonormal
# columns, and R⁻¹ F R⁻ᴴ, padded by zeros, is V Q F Qᴴ Vᴴ for any F. So
# U = _hess_root_adj!((Z² + M)[:, n]), where M sums Q (N_a N_aᴴ + M_aa) Qᴴ over the children, for
# the child's N_a and M_aa. Also Z_aa = Qᴴ Z Q for the parent's Z.
#
# Passing these matrices by Q avoids R⁻¹ N_a N_aᴴ R⁻ᴴ and T_aa, in the original coordinates,
# where the conditioning of X amplifies the rounding errors. It costs of the order of |J|² |a|
# per child, for the parent's J, also for sparse directions
function dder3(cone::PosSemidefTriSparse{PSDSparseChordal}, dir::AbstractVector)
    cone.grad_updated || update_grad(cone)

    cliques = load_blocks!(cone, dir)
    buffer = get_cache(cone).buffer
    _hess_root!(cliques)

    # the fronts are M, and C keeps M[:, n]
    zero_fronts!(cliques)
    for clique in Iterators.reverse(cliques)
        (; B, front, C, Q) = clique
        copyto!(C, view(front, :, axes(B, 2)))
        iszero(clique.parent) && continue
        parent = cliques[clique.parent]
        (_, N_a) = split_rows(B)
        (_, _, M_aa) = split_blocks(clique, front)
        mul!(M_aa, N_a, N_a', true, true)
        copyto!(Q, view(parent.W, :, clique.sep_idxs))
        rdiv!(Q, UpperTriangular(split_blocks(clique, clique.W)[3]))
        QM = mul!(view(buffer, axes(Q)...), Q, M_aa)
        mul!(parent.front, QM, Q', true, true)
    end

    # the fronts are Z, and C and then B are (Z² + M)[:, n]
    for clique in cliques
        (; B, front, C, Q) = clique
        copy_to_front!(clique)
        if !iszero(clique.parent)
            ZQ = mul!(view(buffer, axes(Q)...), cliques[clique.parent].front, Q)
            mul!(split_blocks(clique, front)[3], Q', ZQ)
        end
        mul!(C, front, B, true, true)
        copyto!(B, C)
        clique.active = true
    end
    _hess_root_adj!(cliques)
    return store_blocks!(cone.dder3, cone)
end
