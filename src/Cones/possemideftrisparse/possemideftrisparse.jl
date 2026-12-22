#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

An implementation type for the sparse positive semidefinite cone
[`PosSemidefTriSparse`](@ref).
"""
abstract type PSDSparseImpl end

# a cache for an implementation for the sparse positive semidefinite cone
abstract type PSDSparseCache{T <: Real, R <: RealOrComplex{T}} end

"""
$(TYPEDEF)

Real symmetric or complex Hermitian sparse positive semidefinite cone of side
dimension `side` and sparse lower triangle row and column indices `rows`, `cols`
in svec format, using the implementation `I`, a subtype of `PSDSparseImpl`. All
diagonal elements must be present, and no element can be repeated.

    $(FUNCTIONNAME){I, T, R}(side::Int, rows::Vector{Int}, cols::Vector{Int}; use_dual::Bool = false)
"""
mutable struct PosSemidefTriSparse{I <: PSDSparseImpl, T <: Real, R <: RealOrComplex{T}} <:
               Cone{T}
    use_dual_barrier::Bool
    dim::Int
    side::Int
    row_idxs::Vector{Int}
    col_idxs::Vector{Int}
    is_complex::Bool
    rt2::T

    point::Vector{T}
    dual_point::Vector{T}
    grad::Vector{T}
    dder3::Vector{T}
    vec1::Vector{T}
    vec2::Vector{T}
    feas_updated::Bool
    grad_updated::Bool
    hess_updated::Bool
    inv_hess_updated::Bool
    hess_fact_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    hess_fact::Factorization{T}
    use_hess_prod_slow::Bool
    use_hess_prod_slow_updated::Bool

    # read with get_cache, which asserts the concrete cache type
    cache::PSDSparseCache{T, R}

    function PosSemidefTriSparse{I, T, R}(
        side::Int,
        row_idxs::Vector{Int},
        col_idxs::Vector{Int};
        use_dual::Bool = false,
    ) where {I <: PSDSparseImpl, T <: Real, R <: RealOrComplex{T}}
        check_pattern(side, row_idxs, col_idxs)
        num_nz = length(row_idxs)
        cone = new{I, T, R}()
        if R <: Real
            cone.dim = num_nz
            cone.is_complex = false
        else
            cone.dim = 2 * num_nz - side
            cone.is_complex = true
        end
        @assert cone.dim >= 1
        cone.use_dual_barrier = use_dual
        cone.side = side # side dimension of sparse matrix
        cone.row_idxs = copy(row_idxs)
        cone.col_idxs = copy(col_idxs)
        cone.rt2 = sqrt(T(2))
        return cone
    end
end

# check that the elements are in the lower triangle, not repeated, and include the diagonal
function check_pattern(side::Int, row_idxs::Vector{Int}, col_idxs::Vector{Int})
    @assert length(row_idxs) == length(col_idxs)
    @assert allunique(zip(row_idxs, col_idxs))
    diag_present = falses(side)
    for (row_idx, col_idx) in zip(row_idxs, col_idxs)
        @assert 1 <= col_idx <= row_idx <= side
        if row_idx == col_idx
            diag_present[row_idx] = true
        end
    end
    @assert all(diag_present)
    return
end

function reset_data(cone::PosSemidefTriSparse)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated =
                        cone.hess_fact_updated =
                            cone.use_hess_prod_slow =
                                cone.use_hess_prod_slow_updated = false
    )
end

get_nu(cone::PosSemidefTriSparse) = cone.side

function set_initial_point!(arr::AbstractVector, cone::PosSemidefTriSparse)
    idx = 1
    incr = (cone.is_complex ? 2 : 1)
    fill!(arr, 0)
    @inbounds for (row_idx, col_idx) in zip(cone.row_idxs, cone.col_idxs)
        if row_idx == col_idx
            arr[idx] = 1
            idx += 1
        else
            idx += incr
        end
    end
    return arr
end

# for any implementation, which gives the dense inverse; the Hessian has at least as many entries
function update_hess(cone::PosSemidefTriSparse{<:PSDSparseImpl, T, T}) where {T <: Real}
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    rt2 = cone.rt2
    H = cone.hess.data
    fill!(H, 0)
    Λi = inv_matrix(cone)

    @inbounds for (idx2, (i2, j2)) in enumerate(zip(cone.row_idxs, cone.col_idxs))
        for idx1 in 1:idx2
            (i1, j1) = (cone.row_idxs[idx1], cone.col_idxs[idx1])
            H[idx1, idx2] = begin
                if (i1 == j1) && (i2 == j2)
                    abs2(Λi[i1, i2])
                elseif xor(i1 == j1, i2 == j2)
                    rt2 * Λi[i1, i2] * Λi[j1, j2]
                else
                    Λi[i1, i2] * Λi[j1, j2] + Λi[i1, j2] * Λi[j1, i2]
                end
            end
        end
    end

    cone.hess_updated = true
    return cone.hess
end

function update_hess(
    cone::PosSemidefTriSparse{<:PSDSparseImpl, T, Complex{T}},
) where {T <: Real}
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    rt2 = cone.rt2
    H = cone.hess.data
    fill!(H, 0)
    Λi = inv_matrix(cone)

    idx2 = 1
    @inbounds for (i2, j2) in zip(cone.row_idxs, cone.col_idxs)
        idx1 = 1
        if i2 == j2
            for (i1, j1) in zip(cone.row_idxs, cone.col_idxs)
                if i1 == j1
                    H[idx1, idx2] = abs2(Λi[i1, i2])
                    idx1 += 1
                else
                    c = rt2 * Λi[i2, i1] * Λi[j1, j2]
                    H[idx1, idx2] = real(c)
                    idx1 += 1
                    H[idx1, idx2] = -imag(c)
                    idx1 += 1
                end
                (idx1 > idx2) && break
            end
            idx2 += 1
        else
            for (i1, j1) in zip(cone.row_idxs, cone.col_idxs)
                if i1 == j1
                    c = rt2 * Λi[i1, i2] * Λi[j2, j1]
                    H[idx1, idx2] = real(c)
                    H[idx1, idx2 + 1] = -imag(c)
                    idx1 += 1
                else
                    b1 = Λi[i1, i2] * Λi[j2, j1]
                    b2 = Λi[j1, i2] * Λi[j2, i1]
                    c1 = b1 + b2
                    H[idx1, idx2] = real(c1)
                    H[idx1, idx2 + 1] = -imag(c1)
                    idx1 += 1
                    c2 = b1 - b2
                    H[idx1, idx2] = imag(c2)
                    H[idx1, idx2 + 1] = real(c2)
                    idx1 += 1
                end
                (idx1 > idx2) && break
            end
            idx2 += 2
        end
    end

    cone.hess_updated = true
    return cone.hess
end

# reads the matrix element stored at an index of a svec, and returns it and the next index
Base.@propagate_inbounds function get_svec(
    ::Type{R},
    vec::AbstractVector{T},
    idx::Int,
    is_diag::Bool,
    rt2::T,
) where {T <: Real, R <: RealOrComplex{T}}
    is_diag && return (convert(R, vec[idx]), idx + 1)
    R <: Real && return (vec[idx] / rt2, idx + 1)
    return (Complex(vec[idx], vec[idx + 1]) / rt2, idx + 2)
end

# writes a matrix element at an index of a svec, and returns the next index
Base.@propagate_inbounds function set_svec!(
    vec::AbstractVector{T},
    x::RealOrComplex{T},
    idx::Int,
    is_diag::Bool,
    rt2::T,
) where {T <: Real}
    vec[idx] = (is_diag ? real(x) : real(x) * rt2)
    (is_diag || x isa Real) && return idx + 1
    vec[idx + 1] = imag(x) * rt2
    return idx + 2
end

include("denseimpl.jl")
include("chordalimpl.jl")
# the implementations and their real types
@static if USE_GPL_LIBS
    include("cholmodimpl.jl")
    const PSDSparseImplList = [
        (PSDSparseDense, Real),
        (PSDSparseChordal, Real),
        (PSDSparseCholmod, LinearAlgebra.BlasReal),
    ]
else
    const PSDSparseImplList = [(PSDSparseDense, Real), (PSDSparseChordal, Real)]
end

function pretty_name(cone::PosSemidefTriSparse)
    realorcomplex = cone.is_complex ? "complex " : "real "
    dualorprimal = use_dual_barrier(cone) ? "dual " : ""
    return realorcomplex * dualorprimal * "sparse positive semidefinite"
end

include("chordalextension.jl")
