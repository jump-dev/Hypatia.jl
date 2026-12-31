#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
helpers for dense factorizations and linear solves
=#

import LinearAlgebra.BlasReal
import LinearAlgebra.BlasFloat
import LinearAlgebra.BLAS
import LinearAlgebra.LAPACK

# helpers for in-place matrix inverses (updates upper triangle only in some cases)

# Cholesky, BlasFloat
function inv_fact!(mat::Matrix{R}, fact::Cholesky{R, Matrix{R}}) where {R <: BlasFloat}
    copyto!(mat, fact.factors)
    LAPACK.potri!(fact.uplo, mat)
    return mat
end

# Cholesky, generic
function inv_fact!(
    mat::Matrix{R},
    fact::Cholesky{R, Matrix{R}},
) where {R <: RealOrComplex{<:Real}}
    # this is how Julia computes the inverse, but it could be implemented better
    copyto!(mat, I)
    ldiv!(fact, mat)
    return mat
end

# BunchKaufman, BlasReal
function inv_fact!(mat::Matrix{T}, fact::BunchKaufman{T, Matrix{T}}) where {T <: BlasReal}
    @assert fact.rook
    copyto!(mat, fact.LD)
    LAPACK.sytri_rook!(fact.uplo, mat, fact.ipiv)
    return mat
end

# LU, generic
function inv_fact!(mat::Matrix{T}, fact::LU{T, Matrix{T}}) where {T <: Real}
    # this is how Julia computes the inverse, but it could be implemented better
    copyto!(mat, I)
    ldiv!(fact, mat)
    return mat
end

# helpers for in-place solves B = U \ B or B = U' \ B with an upper triangular U
# (ldiv! calls LAPACK trtrs, which with OpenBLAS threads is much slower than BLAS trsm
# for small matrices; trsm does not check that U is nonsingular)

function ldiv_tri!(U::UpperTriangular{R, Matrix{R}}, B::Matrix{R}) where {R <: BlasFloat}
    return BLAS.trsm!('L', 'U', 'N', 'N', one(R), U.data, B)
end

function ldiv_tri!(
    Ut::LowerTriangular{R, Adjoint{R, Matrix{R}}},
    B::Matrix{R},
) where {R <: BlasFloat}
    return BLAS.trsm!('L', 'U', 'C', 'N', one(R), parent(Ut.data), B)
end

ldiv_tri!(U::LinearAlgebra.AbstractTriangular, B::AbstractVecOrMat) = ldiv!(U, B)

# helpers for updating symmetric/Hermitian eigendecomposition

# divide and conquer (syevd) is much faster than the QR iteration (syev) for large matrices, but
# the LAPACK of Julia 1.10 computes a too small workspace for Float32 matrices of side >= 2895
const lapack_eigen! = (VERSION < v"1.11" ? LAPACK.syev! : LAPACK.syevd!)

update_eigen!(X::Matrix{<:BlasFloat}) = lapack_eigen!('V', 'U', X)[1]

function update_eigen!(X::Matrix{<:RealOrComplex{<:Real}})
    F = eigen(Hermitian(X, :U))
    copyto!(X, F.vectors)
    return F.values
end

# helpers for symmetric outer product (upper triangle only)
# B = alpha * A' * A + beta * B

function outer_prod!(
    A::Matrix{T},
    B::Matrix{T},
    alpha::Real,
    beta::Real,
) where {T <: LinearAlgebra.BlasReal}
    return BLAS.syrk!('U', 'T', alpha, A, beta, B)
end

function outer_prod!(
    A::AbstractMatrix{Complex{T}},
    B::AbstractMatrix{Complex{T}},
    alpha::Real,
    beta::Real,
) where {T <: LinearAlgebra.BlasReal}
    return BLAS.herk!('U', 'C', alpha, A, beta, B)
end

function outer_prod!(
    A::AbstractMatrix{R},
    B::AbstractMatrix{R},
    alpha::Real,
    beta::Real,
) where {R <: RealOrComplex}
    return mul!(B, A', A, alpha, beta)
end

# ensure diagonal terms in square matrix are not too small in magnitude
function increase_diag!(A::Matrix{T}) where {T <: Real}
    diag_pert = 1 + T(1e-5)
    diag_min = 1000 * eps(T)
    @inbounds for j in 1:size(A, 1)
        A[j, j] = copysign(diag_pert * max(abs(A[j, j]), diag_min), A[j, j])
    end
    return A
end

# helpers for spectral outer products

function spectral_outer!(
    mat::AbstractMatrix{R},
    vecs::Union{Matrix{R}, Adjoint{R, Matrix{R}}},
    diag::AbstractVector{T},
    temp::Matrix{R},
) where {T <: Real, R <: RealOrComplex{T}}
    mul!(temp, vecs, Diagonal(diag))
    mul!(mat, temp, vecs')
    return mat
end

function spectral_outer!(
    mat::AbstractMatrix{R},
    vecs::Matrix{R},
    symm::Hermitian{R},
    temp::Matrix{R},
) where {R <: RealOrComplex}
    mul!(temp, vecs, symm)
    mul!(mat, temp, vecs')
    return mat
end

function spectral_outer!(
    mat::AbstractMatrix{R},
    vecs::Adjoint{R, Matrix{R}},
    symm::Hermitian{R},
    temp::Matrix{R},
) where {R <: RealOrComplex}
    mul!(temp, symm, vecs')
    mul!(mat, vecs, temp)
    return mat
end

#=
nonsymmetric square: LU
=#

function nonsymm_fact_copy!(mat2::Matrix{T}, mat::Matrix{T}) where {T <: Real}
    copyto!(mat2, mat)
    fact = lu!(mat2, check = false)

    if !issuccess(fact)
        copyto!(mat2, mat)
        increase_diag!(mat2)
        fact = lu!(mat2, check = false)
    end

    return fact
end

#=
symmetric indefinite: BunchKaufman (rook pivoting) and LU for generic fallback
NOTE if better fallback becomes available (eg dense LDL), use that
=#

function symm_fact!(A::Symmetric{T, Matrix{T}}) where {T <: BlasReal}
    return bunchkaufman!(A, true, check = false)
end

symm_fact!(A::Symmetric{T, Matrix{T}}) where {T <: Real} = lu!(A, check = false)

function symm_fact_copy!(
    mat2::Symmetric{T, Matrix{T}},
    mat::Symmetric{T, Matrix{T}},
) where {T <: Real}
    copyto!(mat2, mat)
    fact = symm_fact!(mat2)

    if !issuccess(fact)
        copyto!(mat2, mat)
        increase_diag!(mat2.data)
        fact = symm_fact!(mat2)
    end

    return fact
end

#=
symmetric positive definite: unpivoted Cholesky
NOTE pivoted seems slower than BunchKaufman
=#

posdef_fact!(A::Symmetric{T, Matrix{T}}) where {T <: Real} = cholesky!(A, check = false)

function posdef_fact_copy!(
    mat2::Symmetric{T, Matrix{T}},
    mat::Symmetric{T, Matrix{T}},
    try_shift::Bool = true,
    retry::Bool = false,
) where {T <: Real}
    copyto!(mat2, mat)
    fact = posdef_fact!(mat2)

    if retry && !issuccess(fact)
        # if mat is positive definite, then the rounding errors of the factorization are about those
        # of a relative change of the diagonal by at most this shift, so try to compensate for them
        shift = size(mat, 1) * eps(T)
        copyto!(mat2, mat)
        @views mat2.data[diagind(mat2)] .*= 1 + shift
        fact = posdef_fact!(mat2)
    end

    if !issuccess(fact)
        # try using symmetric factorization instead
        copyto!(mat2, mat)
        fact = symm_fact!(mat2)

        if try_shift && !issuccess(fact)
            copyto!(mat2, mat)
            increase_diag!(mat2.data)
            fact = symm_fact!(mat2)
        end
    end

    return fact
end

# pivoted QR factorization of a matrix after normalizing its columns, or nothing if the
# columns are numerically linearly dependent; overwrites the matrix
function independent_cols_qr!(K::Matrix{<:RealOrComplex{T}}) where {T <: Real}
    num_rows = count(!iszero, eachrow(K))
    (num_rows < size(K, 2) || any(iszero, eachcol(K))) && return nothing
    foreach(normalize!, eachcol(K))
    F = qr!(K, ColumnNorm())
    # the rounding errors in the last entry for dependent columns were found to grow like
    # the square root of the number of rows
    tol = 2 * sqrt(T(num_rows)) * eps(T)
    return all(r -> abs(r) > tol, diag(F.R)) ? F : nothing
end
