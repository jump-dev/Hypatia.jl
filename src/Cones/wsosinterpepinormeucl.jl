#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Interpolant-basis weighted sum-of-squares polynomial (of dimension `U`) epigraph
of `ℓ₂` norm (of dimension `R`, including the epigraph variable) cone,
parametrized by vector of matrices `Ps` derived from interpolant basis and
polynomial domain constraints.

The columns of each matrix in `Ps` must be linearly independent, and a solve can
fail if they are ill-conditioned, so for matrices that are not from
`PolyUtils.interpolate`, use `PolyUtils.orthonormal_basis`.

    $(FUNCTIONNAME){T}(R::Int, U::Int, Ps::Vector{Matrix{T}}; use_dual::Bool = false)
"""
mutable struct WSOSInterpEpiNormEucl{T <: Real} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int
    R::Int
    U::Int
    Ps::Vector{Matrix{T}}
    nu::Int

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

    mat::Vector{Matrix{T}}
    matfact::Vector{Cholesky{T, Matrix{T}}}
    ΛLi_Λ::Vector{Vector{Matrix{T}}}
    Λ11::Vector{Matrix{T}}
    tempLU::Vector{Matrix{T}}
    tempLU2::Vector{Matrix{T}}
    tempLU3::Vector{Matrix{T}}
    tempLL_vec::Vector{Vector{Matrix{T}}}
    tempLL_vec2::Vector{Vector{Matrix{T}}}
    tempUU::Matrix{T}
    ΛLiPs_edge::Vector{Vector{Matrix{T}}}
    PΛiP_head::Matrix{T}
    PΛiP_edge::Vector{Matrix{T}}
    Λ11LiP::Vector{Matrix{T}} # also equal to the block on the diagonal of ΛLiP
    matLiP::Vector{Matrix{T}} # also equal to block (1, 1) of ΛLiP
    PΛ11iP::Matrix{T}
    Λfact::Vector{Cholesky{T, Matrix{T}}}
    point_views::Vector{SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}}
    Ps_order::Vector{Int}

    function WSOSInterpEpiNormEucl{T}(
        R::Int,
        U::Int,
        Ps::Vector{Matrix{T}};
        use_dual::Bool = false,
    ) where {T <: Real}
        for Pj in Ps
            @assert size(Pj, 1) == U
        end
        cone = new{T}()
        cone.use_dual_barrier = !use_dual # using dual barrier
        cone.dim = U * R
        cone.R = R
        cone.U = U
        cone.Ps = Ps
        cone.nu = 2 * sum(size(Pk, 2) for Pk in Ps)
        return cone
    end
end

function setup_extra_data!(cone::WSOSInterpEpiNormEucl{T}) where {T <: Real}
    U = cone.U
    R = cone.R
    Ps = cone.Ps
    K = length(Ps)
    Ls = [size(Pk, 2) for Pk in cone.Ps]
    cone.mat = [zeros(T, L, L) for L in Ls]
    cone.matfact = Vector{Cholesky{T, Matrix{T}}}(undef, K)
    cone.ΛLi_Λ = [[zeros(T, L, L) for _ in 1:(R - 1)] for L in Ls]
    cone.Λ11 = [zeros(T, L, L) for L in Ls]
    cone.tempLU = [zeros(T, L, U) for L in Ls]
    cone.tempLU2 = [zeros(T, L, U) for L in Ls]
    cone.tempLU3 = [zeros(T, L, U) for L in Ls]
    cone.tempLL_vec = [[zeros(T, L, L) for _ in 1:(R - 1)] for L in Ls]
    cone.tempLL_vec2 = [[zeros(T, L, L) for _ in 1:5] for L in Ls]
    cone.tempUU = zeros(T, U, U)
    cone.ΛLiPs_edge = [[zeros(T, L, U) for _ in 1:(R - 1)] for L in Ls]
    cone.matLiP = [zeros(T, L, U) for L in Ls]
    cone.PΛiP_head = zeros(T, U, U)
    cone.PΛiP_edge = [zeros(T, U, U) for _ in 1:(R - 1)]
    cone.Λ11LiP = [zeros(T, L, U) for L in Ls]
    cone.PΛ11iP = zeros(T, U, U)
    cone.Λfact = Vector{Cholesky{T, Matrix{T}}}(undef, K)
    cone.point_views = [view(cone.point, block_idxs(U, i)) for i in 1:R]
    # check feasibility for the smallest Ps first
    cone.Ps_order = sortperm(Ls)
    return cone
end

function set_initial_point!(arr::AbstractVector, cone::WSOSInterpEpiNormEucl)
    @views arr[1:(cone.U)] .= 1
    @views arr[(cone.U + 1):end] .= 0
    return arr
end

function update_feas(cone::WSOSInterpEpiNormEucl)
    @assert !cone.feas_updated
    Λfact = cone.Λfact
    matfact = cone.matfact
    point_views = cone.point_views

    cone.is_feas = true
    @inbounds for k in cone.Ps_order
        Pk = cone.Ps[k]
        Λ11k = cone.Λ11[k]
        LUk = cone.tempLU[k]
        ΛLi_Λ = cone.ΛLi_Λ[k]
        mat = cone.mat[k]

        # first lambda
        @. LUk = Pk' * point_views[1]'
        mul!(Λ11k, LUk, Pk)
        copyto!(mat, Λ11k)
        Λfact[k] = cholesky!(Symmetric(Λ11k, :U), check = false)
        if !isposdef(Λfact[k])
            cone.is_feas = false
            break
        end

        # subtract others
        for r in 1:(cone.R - 1)
            @. LUk = Pk' * point_views[r + 1]'
            mul!(ΛLi_Λ[r], LUk, Pk)
            ldiv!(Λfact[k].L, ΛLi_Λ[r])
            mul!(mat, ΛLi_Λ[r]', ΛLi_Λ[r], -1, true)
        end

        matfact[k] = cholesky!(Symmetric(mat, :U), check = false)
        if !isposdef(matfact[k])
            cone.is_feas = false
            break
        end
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::WSOSInterpEpiNormEucl{T}) where {T}
    # condition is necessary but not sufficient for dual feasibility
    @views p1 = cone.dual_point[1:(cone.U)]
    return all(>(eps(T)), p1)
end

function update_grad(cone::WSOSInterpEpiNormEucl)
    @assert cone.is_feas
    U = cone.U
    R = cone.R
    Λfact = cone.Λfact
    matfact = cone.matfact
    grad = cone.grad

    grad .= 0
    @inbounds for k in eachindex(cone.Ps)
        Pk = cone.Ps[k]
        Λ11LiP = cone.Λ11LiP[k]
        ΛLiP_edge = cone.ΛLiPs_edge[k]
        matLiP = cone.matLiP[k]
        ΛLi_Λ = cone.ΛLi_Λ[k]

        ldiv!(Λ11LiP, cone.Λfact[k].L, Pk') # TODO may be more efficient to do
        # ldiv(fact.U', B) than ldiv(fact.L, B) here and elsewhere since the factorizations are of symmetric :U matrices

        # prep PΛiP halves
        ldiv!(matLiP, matfact[k].L, Pk')
        # top edge of ΛLiP
        for r in 1:(R - 1)
            mul!(ΛLiP_edge[r], ΛLi_Λ[r]', Λ11LiP, -1, false)
            ldiv!(matfact[k].L, ΛLiP_edge[r])
        end

        @views for u in 1:U
            grad[u] -= sum(abs2, Λ11LiP[:, u]) + sum(abs2, matLiP[:, u])
            idx = U + u
            for r in 2:R
                grad[idx] -= 2 * dot(ΛLiP_edge[r - 1][:, u], matLiP[:, u])
                grad[u] -= sum(abs2, ΛLiP_edge[r - 1][:, u])
                idx += U
            end
        end
    end

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::WSOSInterpEpiNormEucl)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    H = cone.hess.data
    U = cone.U
    R = cone.R
    R2 = R - 2
    G = cone.PΛ11iP
    A = cone.PΛiP_head
    B = cone.PΛiP_edge
    C = cone.tempUU

    H .= 0
    @inbounds @views for k in eachindex(cone.Ps)
        X = cone.matLiP[k]
        Y = cone.ΛLiPs_edge[k]
        Z = cone.Λ11LiP[k]
        H00 = H[1:U, 1:U]

        # P * inv(Λ) * P' has head block A = X' * X, edge-head blocks
        # B[r - 1] = Y[r - 1]' * X and edge-edge blocks Y[r - 1]' * Y[s - 1],
        # plus G = Z' * Z = P * inv(Λ_11) * P' on the edge diagonal
        mul!(G, Z', Z)
        mul!(A, X', X)
        copytri!(A, 'L')
        for j in 1:U, i in 1:j
            H00[i, j] -= abs2(G[i, j]) * R2
        end
        @. H00 += abs2(A)

        # form each edge-edge block C once and add its terms to every Hessian
        # block that uses it; each block receives its terms in index order
        for r in 2:R
            Br = B[r - 1]
            H0r = H[1:U, block_idxs(U, r)]
            mul!(Br, Y[r - 1]', X)
            for j in 1:U, i in 1:U
                H00[i, j] += abs2(Br[i, j])
                H00[i, j] += abs2(Br[j, i])
                H0r[i, j] += A[i, j] * Br[j, i]
            end

            for s in 2:(r - 1)
                Bs = B[s - 1]
                H0s = H[1:U, block_idxs(U, s)]
                Hsr = H[block_idxs(U, s), block_idxs(U, r)]
                mul!(C, Y[r - 1]', Y[s - 1])
                for j in 1:U, i in 1:U
                    H00[i, j] += abs2(C[i, j])
                    H00[i, j] += abs2(C[j, i])
                    H0r[i, j] += Bs[i, j] * C[j, i]
                    H0s[i, j] += Br[i, j] * C[i, j]
                    Hsr[i, j] += Bs[i, j] * Br[j, i]
                    Hsr[i, j] += A[i, j] * C[j, i]
                end
            end

            Hrr = H[block_idxs(U, r), block_idxs(U, r)]
            mul!(C, Y[r - 1]', Y[r - 1])
            C .+= G
            copytri!(C, 'L')
            for j in 1:U, i in 1:U
                H00[i, j] += abs2(C[i, j])
                H0r[i, j] += Br[i, j] * C[i, j]
                Hrr[i, j] += Br[i, j] * Br[j, i]
                Hrr[i, j] += A[i, j] * C[i, j]
            end
        end
    end
    @. @views H[:, (U + 1):(cone.dim)] *= 2

    cone.hess_updated = true
    return cone.hess
end

function hess_prod_slow!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormEucl,
)
    cone.use_hess_prod_slow_updated || update_use_hess_prod_slow(cone)
    cone.use_hess_prod_slow || return hess_prod!(prod, arr, cone)
    return partial_prod!(prod, arr, false, cone)
end

function dder3(cone::WSOSInterpEpiNormEucl, dir::AbstractVector)
    return partial_prod!(cone.dder3, dir, true, cone)
end

# diagonals of the blocks of ΛLiP' * S * ΛLiP, or of ΛLiP' * S² * ΛLiP if use_symm_prod, where
# S = ΛLiP * D * ΛLiP', ΛLiP is half an arrow and D is the arrow of a column of arr
function partial_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    use_symm_prod::Bool,
    cone::WSOSInterpEpiNormEucl,
)
    @assert cone.grad_updated
    prod .= 0
    U = cone.U
    R = cone.R

    @inbounds @views for k in eachindex(cone.Ps), j in 1:size(arr, 2)
        LUk = cone.tempLU[k]
        LUk2 = cone.tempLU2[k]
        LUk3 = cone.tempLU3[k]
        Λ11LiP = cone.Λ11LiP[k]
        matLiP = cone.matLiP[k]
        ΛLiP_edge = cone.ΛLiPs_edge[k]
        (S_head, S_diag, S2_head, S2_diag, S2_edge) = cone.tempLL_vec2[k]
        S_edge = cone.tempLL_vec[k]
        arr_1 = arr[1:U, j]
        prod_1 = prod[1:U, j]

        # S is an arrow with equal blocks S_diag on the diagonal after the head
        mul!(LUk, Λ11LiP, Diagonal(arr_1))
        mul!(S_diag, LUk, Λ11LiP')
        mul!(LUk, matLiP, Diagonal(arr_1))
        S_head .= 0
        for r in 1:(R - 1)
            arr_r = arr[block_idxs(U, r + 1), j]
            mul!(LUk, ΛLiP_edge[r], Diagonal(arr_r), true, true)
            mul!(LUk2, matLiP, Diagonal(arr_r))
            mul!(LUk2, ΛLiP_edge[r], Diagonal(arr_1), true, true)
            mul!(S_head, LUk2, ΛLiP_edge[r]', true, true)
            mul!(S_edge[r], LUk2, Λ11LiP')
        end
        mul!(S_head, LUk, matLiP', true, true)

        if use_symm_prod
            # S² is not an arrow, but only its head, its edge and the sum S2_diag of its other
            # diagonal blocks are needed, where S_diag² counts once as explained below
            mul!(S2_head, S_head, S_head')
            mul!(S2_diag, S_diag, S_diag')
            for S_r in S_edge
                mul!(S2_head, S_r, S_r', true, true)
                mul!(S2_diag, S_r', S_r, true, true)
                mul!(S2_edge, S_head, S_r)
                mul!(S2_edge, S_r, S_diag, true, true)
                copyto!(S_r, S2_edge)
            end
            (S_head, S_diag) = (S2_head, S2_diag)
        end

        # the barrier has only one of the R - 1 terms logdet(Λ11) of the arrow, so S_diag
        # counts once
        mul!(LUk, Hermitian(S_diag), Λ11LiP)
        for u in 1:U
            prod_1[u] += dot(Λ11LiP[:, u], LUk[:, u])
        end
        mul!(LUk, Hermitian(S_head), matLiP)
        for u in 1:U
            prod_1[u] += dot(matLiP[:, u], LUk[:, u])
        end
        for r in 1:(R - 1)
            prod_r = prod[block_idxs(U, r + 1), j]
            edge_r = ΛLiP_edge[r]
            mul!(LUk2, Hermitian(S_head), edge_r)
            mul!(LUk3, S_edge[r], Λ11LiP)
            for u in 1:U
                prod_1[u] +=
                    dot(edge_r[:, u], LUk2[:, u]) + 2 * dot(edge_r[:, u], LUk3[:, u])
                prod_r[u] +=
                    2 * (dot(edge_r[:, u], LUk[:, u]) + dot(matLiP[:, u], LUk3[:, u]))
            end
        end
    end

    return prod
end

function pretty_name(cone::WSOSInterpEpiNormEucl)
    primalordual = !use_dual_barrier(cone) ? "dual " : ""
    conename = "interpolant-basis weighted sum-of-squares polynomial Euclidean norm"
    return primalordual * conename
end
