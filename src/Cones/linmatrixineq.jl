#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

# sparse LMI cones are unsupported without CHOLMOD
const SparseCholFactor{R} =
    @static USE_GPL_LIBS ? SparseArrays.CHOLMOD.Factor{R, Int} : Factorization{R}

"""
$(TYPEDEF)

Linear matrix inequality cone parametrized by list of real symmetric or complex
Hermitian matrices `mats` of equal dimension.

    $(FUNCTIONNAME){T, R}(mats::Vector{<:Union{Matrix{R}, SparseMatrixCSC{R, Int}}}; use_dual::Bool = false)
"""
mutable struct LinMatrixIneq{T <: Real, R <: RealOrComplex{T}} <: Cone{T}
    use_dual_barrier::Bool
    is_complex::Bool
    is_sparse::Bool
    dim::Int
    side::Int
    denseAs::Vector{Matrix{R}}
    sparseAs::Vector{SparseMatrixCSC{R, Int}}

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
    hess_fact::Factorization{T}
    use_hess_prod_slow::Bool
    use_hess_prod_slow_updated::Bool

    densefact::Cholesky{R, Matrix{R}}
    sparsefact::SparseCholFactor{R}
    K::Matrix{T}
    K_copy::Matrix{T}
    K_idxs::Vector{CartesianIndex{2}}
    K_vec::Vector{T}
    mat::Matrix{R}
    mat2::Matrix{R}

    function LinMatrixIneq{T, R}(
        As::Vector{<:Union{Matrix{R}, SparseMatrixCSC{R, Int}}};
        use_dual::Bool = false,
    ) where {T <: Real, R <: RealOrComplex{T}}
        dim = length(As)
        @assert dim > 1
        side = size(first(As), 1)
        for A_i in As
            @assert size(A_i, 1) == side
            @assert ishermitian(A_i)
        end
        # necessary to ensure linear independence of As (but not sufficient)
        @assert svec_length(R, side) >= dim
        @assert isposdef(first(As))
        cone = new{T, R}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        cone.side = side
        cone.is_complex = (R <: Complex)
        cone.is_sparse = issparse(first(As))
        if cone.is_sparse
            cone.sparseAs = As
        else
            cone.denseAs = As
        end
        return cone
    end
end

function reset_data(cone::LinMatrixIneq)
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

get_nu(cone::LinMatrixIneq) = cone.side

function setup_extra_data!(cone::LinMatrixIneq{T, R}) where {T, R}
    if !cone.is_sparse
        cone.mat = zeros(R, cone.side, cone.side)
        cone.mat2 = zeros(R, cone.side, cone.side)
        cone.K = zeros(T, svec_length(R, cone.side), cone.dim)
        cone.K_vec = zeros(T, size(cone.K, 1))
    end
    return
end

function set_initial_point!(arr::AbstractVector, cone::LinMatrixIneq)
    arr .= 0
    arr[1] = 1
    return arr
end

# with S = Σᵢ xᵢ Aᵢ = L Lᴴ, the oracles use the scaled matrices L⁻¹ Aᵢ L⁻ᴴ, stored as the
# columns of K so that the Hessian is K' K
function update_feas(cone::LinMatrixIneq)
    @assert !cone.feas_updated

    if cone.is_sparse
        S = sum(xᵢ * Aᵢ for (xᵢ, Aᵢ) in zip(cone.point, cone.sparseAs))
        cone.sparsefact = cholesky(Hermitian(S); shift = false, check = false)
        cone.is_feas = isposdef(cone.sparsefact)
    else
        S = fill!(cone.mat2, 0)
        for (xᵢ, Aᵢ) in zip(cone.point, cone.denseAs)
            axpy!(xᵢ, Aᵢ, S)
        end
        cone.densefact = cholesky!(Hermitian(S); check = false)
        cone.is_feas = isposdef(cone.densefact)
    end

    cone.feas_updated = true
    return cone.is_feas
end

function update_grad(cone::LinMatrixIneq{T, R}) where {T, R}
    @assert cone.is_feas

    if cone.is_sparse
        L = cone.sparsefact.PtL
        mats = [sparse(Hermitian(L \ (L \ A_i)', :U)) for A_i in cone.sparseAs]
        @. cone.grad = -real(tr(mats))
        # only the entries stored in some scaled matrix, from both triangles
        vecs = reduce(hcat, vec.(mats))
        idxs = unique!(sort(rowvals(vecs)))
        vals = Matrix(vecs[idxs, :])
        cone.K = (R <: Complex ? vcat(real(vals), imag(vals)) : vals)
        cone.K_idxs = CartesianIndices((cone.side, cone.side))[idxs]
        cone.K_vec = zeros(T, size(cone.K, 1))
    else
        U = cone.densefact.U
        mat = cone.mat
        @inbounds for (i, A_i) in enumerate(cone.denseAs)
            rdiv!(ldiv!(U', copyto!(mat, A_i)), U)
            cone.grad[i] = -real(tr(mat))
            @views smat_to_svec!(cone.K[:, i], mat, sqrt(T(2)))
        end
    end

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::LinMatrixIneq)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    outer_prod!(cone.K, cone.hess.data, true, false)
    cone.hess_updated = true
    return cone.hess
end

# the R factor of K is a Cholesky factor of K' K up to row signs, without the squared
# condition number of K' K
function update_hess_fact(cone::LinMatrixIneq{T}) where {T}
    cone.hess_fact_updated && return issuccess(cone.hess_fact)
    @assert cone.grad_updated
    (m, dim) = (size(cone.K, 1), cone.dim)
    # linearly dependent sparse matrices can have fewer than dim entries
    if !isdefined(cone, :K_copy) || size(cone.K_copy, 1) != max(m, dim)
        cone.K_copy = zeros(T, max(m, dim), dim)
    end
    fill!(cone.K_copy, 0)
    @views copyto!(cone.K_copy[1:m, :], cone.K)
    fact_R = qr!(cone.K_copy).R
    is_success = all(j -> isfinite(fact_R[j, j]) && !iszero(fact_R[j, j]), 1:dim)
    cone.hess_fact = Cholesky(fact_R, 'U', is_success ? 0 : 1)
    cone.hess_fact_updated = true
    return is_success
end

function hess_prod_slow!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::LinMatrixIneq)
    cone.use_hess_prod_slow_updated || update_use_hess_prod_slow(cone)
    @assert cone.hess_updated
    cone.use_hess_prod_slow || return hess_prod!(prod, arr, cone)

    @views for j in 1:size(arr, 2)
        mul!(cone.K_vec, cone.K, arr[:, j])
        mul!(prod[:, j], cone.K', cone.K_vec)
    end

    return prod
end

# K' applied to the square of the scaled matrix of the direction
function dder3(cone::LinMatrixIneq{T, R}, dir::AbstractVector) where {T, R}
    @assert cone.grad_updated
    v = mul!(cone.K_vec, cone.K, dir)

    if cone.is_sparse
        idxs = cone.K_idxs
        n = length(idxs)
        vals = (R <: Complex ? complex.(v[1:n], v[(n + 1):end]) : v)
        mat = sparse(first.(Tuple.(idxs)), last.(Tuple.(idxs)), vals, cone.side, cone.side)
        sqr_vals = Vector((mat * mat')[LinearIndices(mat)[idxs]])
        copyto!(v, R <: Complex ? vcat(real(sqr_vals), imag(sqr_vals)) : sqr_vals)
    else
        svec_to_smat!(cone.mat, v, sqrt(T(2)))
        copytri!(cone.mat, 'U', true)
        # overwrites the factorization, which only the gradient needs
        smat_to_svec!(v, mul!(cone.mat2, cone.mat, cone.mat'), sqrt(T(2)))
    end

    return mul!(cone.dder3, cone.K', v)
end

function pretty_name(cone::LinMatrixIneq)
    realorcomplex = cone.is_complex ? "complex " : "real "
    dualorprimal = use_dual_barrier(cone) ? "dual " : ""
    return realorcomplex * dualorprimal * "linear matrix inequality"
end
