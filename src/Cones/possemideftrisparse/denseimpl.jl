#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Dense Cholesky-based implementation for the sparse positive semidefinite
cone [`PosSemidefTriSparse`](@ref).
"""
struct PSDSparseDense <: PSDSparseImpl end

mutable struct PSDSparseDenseCache{T <: Real, R <: RealOrComplex{T}} <: PSDSparseCache{T, R}
    mat::Matrix{R}
    mat2::Matrix{R}
    inv_mat::Matrix{R}
    fact_mat::Cholesky{R, Matrix{R}}
    PSDSparseDenseCache{T, R}() where {T <: Real, R <: RealOrComplex{T}} = new{T, R}()
end

# the cone's cache field has an abstract type
function get_cache(cone::PosSemidefTriSparse{PSDSparseDense, T, R}) where {T, R}
    return cone.cache::PSDSparseDenseCache{T, R}
end

function setup_extra_data!(cone::PosSemidefTriSparse{PSDSparseDense, T, R}) where {T, R}
    cone.cache = cache = PSDSparseDenseCache{T, R}()
    cache.mat = zeros(R, cone.side, cone.side)
    cache.mat2 = zero(cache.mat)
    cache.inv_mat = zero(cache.mat)
    return
end

function update_feas(cone::PosSemidefTriSparse{PSDSparseDense})
    @assert !cone.feas_updated
    cache = get_cache(cone)
    Λ = cache.mat

    svec_to_smat_sparse!(Λ, cone.point, cone)
    cache.fact_mat = cholesky!(Hermitian(Λ, :L), check = false)
    cone.is_feas = isposdef(cache.fact_mat)

    cone.feas_updated = true
    return cone.is_feas
end

function update_grad(cone::PosSemidefTriSparse{PSDSparseDense})
    @assert !cone.grad_updated && cone.is_feas
    cache = get_cache(cone)
    inv_mat = cache.inv_mat

    inv_fact!(inv_mat, cache.fact_mat)
    copytri!(inv_mat, 'L', true)
    smat_to_svec_sparse!(cone.grad, inv_mat, cone)
    cone.grad .*= -1

    cone.grad_updated = true
    return cone.grad
end

inv_matrix(cone::PosSemidefTriSparse{PSDSparseDense}) = get_cache(cone).inv_mat

function hess_prod_slow!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::PosSemidefTriSparse{PSDSparseDense},
)
    cone.use_hess_prod_slow_updated || update_use_hess_prod_slow(cone)
    @assert cone.hess_updated
    cone.use_hess_prod_slow || return hess_prod!(prod, arr, cone)
    @assert is_feas(cone)
    cache = get_cache(cone)

    @inbounds @views for j in 1:size(arr, 2)
        Λ = svec_to_smat_sparse!(cache.mat2, arr[:, j], cone)
        copytri!(Λ, 'L', true)
        ldiv!(cache.fact_mat, Λ)
        rdiv!(Λ, cache.fact_mat)
        # reading only one triangle turns the skew part of the rounding error into an
        # error up to cond(X) times larger in the local norm
        hermitianpart!(Λ)
        smat_to_svec_sparse!(prod[:, j], Λ, cone)
    end

    return prod
end

function dder3(cone::PosSemidefTriSparse{PSDSparseDense}, dir::AbstractVector)
    @assert is_feas(cone)
    cache = get_cache(cone)

    Λ = svec_to_smat_sparse!(cache.mat2, dir, cone)
    copytri!(Λ, 'L', true)
    ldiv!(cache.fact_mat.L, Λ)
    rdiv!(Λ, cache.fact_mat)
    outer_prod_vec_sparse!(cone.dder3, Λ, cone)

    return cone.dder3
end

function outer_prod_vec_sparse!(
    vec::AbstractVector{T},
    mat::AbstractMatrix{R},
    cone::PosSemidefTriSparse{PSDSparseDense, T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    @assert length(vec) == cone.dim
    idx = 1
    @inbounds for (i, j) in zip(cone.row_idxs, cone.col_idxs)
        @views x = dot(mat[:, i], mat[:, j])
        idx = set_svec!(vec, x, idx, i == j, cone.rt2)
    end
    return vec
end

function svec_to_smat_sparse!(
    mat::AbstractMatrix{R},
    vec::AbstractVector{T},
    cone::PosSemidefTriSparse{PSDSparseDense, T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    @assert length(vec) == cone.dim
    fill!(mat, 0)
    idx = 1
    @inbounds for (i, j) in zip(cone.row_idxs, cone.col_idxs)
        (mat[i, j], idx) = get_svec(R, vec, idx, i == j, cone.rt2)
    end
    return mat
end

function smat_to_svec_sparse!(
    vec::AbstractVector{T},
    mat::AbstractMatrix{R},
    cone::PosSemidefTriSparse{PSDSparseDense, T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    @assert length(vec) == cone.dim
    idx = 1
    @inbounds for (i, j) in zip(cone.row_idxs, cone.col_idxs)
        idx = set_svec!(vec, mat[i, j], idx, i == j, cone.rt2)
    end
    return vec
end
