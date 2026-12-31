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
    hess_aux_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    is_independent::Bool
    hess_fact::Factorization{T}
    use_hess_prod_slow::Bool
    use_hess_prod_slow_updated::Bool

    # factorization of S = Σᵢ xᵢ Aᵢ = L Lᴴ; densefact is stored in mat2, until dder3
    densefact::Cholesky{R, Matrix{R}}
    sparsefact::SparseCholFactor{R}
    # L⁻ᴴ for dense Aᵢ, because products with it are faster than solves with L
    inv_U::UpperTriangular{R, Matrix{R}}
    # column i has the entries of the scaled matrix L⁻¹ Aᵢ L⁻ᴴ, so that the Hessian is K' K
    K::Matrix{T}
    # for sparse data, the linear indices of the entries in K
    K_idxs::Vector{Int}
    K_qr::Matrix{T}
    scaled_dir::Vector{T}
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
                            cone.hess_aux_updated = cone.use_hess_prod_slow_updated = false
    )
end

get_nu(cone::LinMatrixIneq) = cone.side

function setup_extra_data!(cone::LinMatrixIneq{T, R}) where {T, R}
    # pack the matrices into the columns of K to check their independence
    if cone.is_sparse
        pack_sparse!(cone, cone.sparseAs)
    else
        cone.mat = zeros(R, cone.side, cone.side)
        cone.mat2 = zeros(R, cone.side, cone.side)
        cone.inv_U = UpperTriangular(zeros(R, cone.side, cone.side))
        cone.K = zeros(T, svec_length(R, cone.side), cone.dim)
        cone.scaled_dir = zeros(T, size(cone.K, 1))
        for (K_i, A_i) in zip(eachcol(cone.K), cone.denseAs)
            smat_to_svec!(K_i, A_i, sqrt(T(2)))
        end
    end
    cone.is_independent = !isnothing(independent_cols_qr!(cone.K))
    return
end

function set_initial_point!(arr::AbstractVector, cone::LinMatrixIneq)
    arr .= 0
    arr[1] = 1
    return arr
end

function update_feas(cone::LinMatrixIneq)
    @assert !cone.feas_updated

    if cone.is_sparse
        S = sum(xᵢ * Aᵢ for (xᵢ, Aᵢ) in zip(cone.point, cone.sparseAs))
        cone.sparsefact = cholesky(Hermitian(S); shift = false, check = false)
        cone.is_feas = isposdef(cone.sparsefact)
    else
        S = weighted_sum!(cone.mat2, cone.point, cone)
        cone.densefact = cholesky!(Hermitian(S); check = false)
        cone.is_feas = isposdef(cone.densefact)
    end

    cone.feas_updated = true
    return cone.is_feas
end

# mat = Σᵢ wᵢ Aᵢ for dense Aᵢ
function weighted_sum!(mat::Matrix, w::AbstractVector, cone::LinMatrixIneq)
    fill!(mat, 0)
    for (wᵢ, Aᵢ) in zip(w, cone.denseAs)
        axpy!(wᵢ, Aᵢ, mat)
    end
    return mat
end

# mat = L⁻¹ mat L⁻ᴴ for dense Aᵢ
scale_mat!(mat::Matrix, cone::LinMatrixIneq) = rmul!(lmul!(cone.inv_U', mat), cone.inv_U)

function update_grad(cone::LinMatrixIneq)
    @assert cone.is_feas

    if cone.is_sparse
        # S⁻¹ is dense, so use the traces of the sparse scaled matrices, which K needs too
        L = cone.sparsefact.PtL
        mats = [sparse(Hermitian(L \ (L \ A_i)', :U)) for A_i in cone.sparseAs]
        @. cone.grad = -real(tr(mats))
        pack_sparse!(cone, mats)
        cone.hess_aux_updated = true
    else
        ldiv!(cone.densefact.U, copyto!(cone.inv_U.data, I))
        Si = mul!(cone.mat, cone.inv_U, cone.inv_U')
        map!(A_i -> -real(dot(Si, A_i)), cone.grad, cone.denseAs)
    end

    cone.grad_updated = true
    return cone.grad
end

# for dense data, set K, apart from the gradient because trial points far from the central path
# need only the gradient and u'Hu
function update_hess_aux(cone::LinMatrixIneq{T}) where {T}
    @assert cone.grad_updated
    for (K_i, A_i) in zip(eachcol(cone.K), cone.denseAs)
        smat_to_svec!(K_i, scale_mat!(copyto!(cone.mat, A_i), cone), sqrt(T(2)))
    end
    cone.hess_aux_updated = true
    return
end

# set K to the entries stored in some of the sparse matrices, from both triangles
function pack_sparse!(
    cone::LinMatrixIneq{T, R},
    mats::Vector{SparseMatrixCSC{R, Int}},
) where {T, R}
    entries = findnz.(mats)
    idxs = [@. i + (j - 1) * cone.side for (i, j, _) in entries]
    K_idxs = cone.K_idxs = sort!(reduce(union!, idxs; init = Int[]))
    m = length(K_idxs)
    cone.K = zeros(T, (R <: Complex ? 2 : 1) * m, cone.dim)
    cone.scaled_dir = zeros(T, size(cone.K, 1))
    @inbounds for (col, (_, _, vals)) in enumerate(entries),
        (idx, val) in zip(idxs[col], vals)

        k = searchsortedfirst(K_idxs, idx)
        cone.K[k, col] = real(val)
        if R <: Complex
            cone.K[m + k, col] = imag(val)
        end
    end
    return
end

# replace the entries of a Hermitian matrix, in the format of the columns of K, by those of
# its square
function square_packed!(vec::Vector{T}, cone::LinMatrixIneq{T, R}) where {T, R}
    if cone.is_sparse
        (idxs, side) = (cone.K_idxs, cone.side)
        vals = (R <: Complex ? complex.(eachcol(reshape(vec, :, 2))...) : vec)
        mat = sparse(mod1.(idxs, side), fld1.(idxs, side), vals, side, side)
        sqr_vals = Vector((mat * mat')[idxs])
        copyto!(vec, R <: Complex ? vcat(real(sqr_vals), imag(sqr_vals)) : sqr_vals)
    else
        svec_to_smat!(cone.mat, vec, sqrt(T(2)))
        copytri!(cone.mat, 'U', true)
        smat_to_svec!(vec, mul!(cone.mat2, cone.mat, cone.mat'), sqrt(T(2)))
    end
    return vec
end

function update_hess(cone::LinMatrixIneq)
    isdefined(cone, :hess) || alloc_hess!(cone)
    if cone.hess_fact_updated
        # K' K = R' R, and R has fewer rows than K
        outer_prod!(cone.hess_fact.factors, cone.hess.data, true, false)
    else
        cone.hess_aux_updated || update_hess_aux(cone)
        outer_prod!(cone.K, cone.hess.data, true, false)
    end
    cone.hess_updated = true
    return cone.hess
end

# if the matrices are linearly independent, the R factor of K is a Cholesky factor of K' K up
# to row signs, without the squared condition number of K' K; otherwise K' K is singular, so
# use the generic factorization, which does not need it to be positive definite
function update_hess_fact(cone::LinMatrixIneq)
    cone.hess_fact_updated && return issuccess(cone.hess_fact)
    # entries of a sparse K can underflow, so it can still have too few rows
    if cone.is_independent && size(cone.K, 1) >= cone.dim
        cone.hess_aux_updated || update_hess_aux(cone)
        if !isdefined(cone, :K_qr) || size(cone.K_qr) != size(cone.K)
            cone.K_qr = zero(cone.K)
        end
        fact_R = qr!(copyto!(cone.K_qr, cone.K)).R
        if all(i -> isfinite(fact_R[i, i]) && !iszero(fact_R[i, i]), 1:(cone.dim))
            cone.hess_fact = Cholesky(fact_R, 'U', 0)
            cone.hess_fact_updated = true
            return true
        end
    end
    return invoke(update_hess_fact, Tuple{Cone}, cone)
end

function hess_prod_slow!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::LinMatrixIneq)
    cone.use_hess_prod_slow_updated || update_use_hess_prod_slow(cone)
    @assert cone.hess_updated
    cone.use_hess_prod_slow || return hess_prod!(prod, arr, cone)

    @views for j in 1:size(arr, 2)
        mul!(cone.scaled_dir, cone.K, arr[:, j])
        mul!(prod[:, j], cone.K', cone.scaled_dir)
    end

    return prod
end

function hess_quad(cone::LinMatrixIneq, dir::AbstractVector)
    @assert cone.grad_updated
    # the gradient for sparse data sets K
    cone.is_sparse && return sum(abs2, mul!(cone.scaled_dir, cone.K, dir))
    return sum(abs2, scale_mat!(weighted_sum!(cone.mat, dir, cone), cone))
end

function dder3(cone::LinMatrixIneq, dir::AbstractVector)
    cone.hess_aux_updated || update_hess_aux(cone)
    mul!(cone.scaled_dir, cone.K, dir)
    square_packed!(cone.scaled_dir, cone)
    return mul!(cone.dder3, cone.K', cone.scaled_dir)
end

function pretty_name(cone::LinMatrixIneq)
    realorcomplex = cone.is_complex ? "complex " : "real "
    dualorprimal = use_dual_barrier(cone) ? "dual " : ""
    return realorcomplex * dualorprimal * "linear matrix inequality"
end
