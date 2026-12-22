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

    $(FUNCTIONNAME)(R::Int, Ps::Vector{Matrix{T}}; use_dual::Bool = false)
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

    mat::Vector{Matrix{T}}
    matfact::Vector{Cholesky{T, Matrix{T}}}
    ΛLi_Λ::Vector{Vector{Matrix{T}}}
    Λ11::Vector{Matrix{T}}
    tempLL::Vector{Matrix{T}}
    tempLU::Vector{Matrix{T}}
    tempLU2::Vector{Matrix{T}}
    tempLU_vec::Vector{Vector{Matrix{T}}}
    tempLU_vec2::Vector{Vector{Matrix{T}}}
    tempLU_vec3::Vector{Matrix{T}}
    tempLL_vec::Vector{Vector{Matrix{T}}}
    tempLL_vec2::Vector{Matrix{T}}
    tempLRUR::Vector{Matrix{T}}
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

function WSOSInterpEpiNormEucl(
    R::Int,
    Ps::Vector{Matrix{T}};
    use_dual::Bool = false,
) where {T <: Real}
    return WSOSInterpEpiNormEucl{T}(R, size(first(Ps), 1), Ps, use_dual = use_dual)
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
    cone.tempLL = [zeros(T, L, L) for L in Ls]
    cone.tempLU = [zeros(T, L, U) for L in Ls]
    cone.tempLU2 = [zeros(T, L, U) for L in Ls]
    cone.tempLU_vec = [[zeros(T, L, U) for _ in 1:(R - 1)] for L in Ls]
    cone.tempLU_vec2 = [[zeros(T, L, U) for _ in 1:(R - 1)] for L in Ls]
    cone.tempLU_vec3 = [zeros(T, L, U * R) for L in Ls]
    cone.tempLL_vec = [[zeros(T, L, L) for _ in 1:(R - 1)] for L in Ls]
    cone.tempLL_vec2 = [zeros(R * L, L) for L in Ls]
    cone.tempLRUR = [zeros(T, L * R, U * R) for L in Ls]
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

function dder3(cone::WSOSInterpEpiNormEucl, dir::AbstractVector)
    @assert cone.grad_updated
    dder3 = cone.dder3
    dder3 .= 0
    R = cone.R
    U = cone.U

    @inbounds for k in eachindex(cone.Ps)
        Pk = cone.Ps[k]
        LUk = cone.tempLU[k]
        LLk = cone.tempLL[k]
        ΛFLPk = cone.Λ11LiP[k]

        @views mul!(LUk, ΛFLPk, Diagonal(dir[1:U]))
        mul!(LLk, LUk, ΛFLPk')
        mul!(LUk, Hermitian(LLk), ΛFLPk)
        @views for u in 1:U
            dder3[u] += sum(abs2, LUk[:, u])
        end
    end
    @. @views dder3[1:U] *= 2 - R

    @inbounds for k in eachindex(cone.Ps)
        L = size(cone.Ps[k], 2)
        ΛLiP_edge = cone.ΛLiPs_edge[k]
        matLiP = cone.matLiP[k]
        Λ11LiP = cone.Λ11LiP[k]
        scaled_row = cone.tempLU_vec[k]
        scaled_col = cone.tempLU_vec2[k]
        ΛLiP_edge_ctgs = cone.tempLU_vec3[k]
        ΛLiP_D_ΛLiPt_row = cone.tempLL_vec[k]
        ΛLiP_D_ΛLiPt_col = cone.tempLL_vec2[k]
        ΛLiP_D_ΛLiPt_diag = cone.tempLL[k]
        dder3_half = cone.tempLRUR[k]
        dder3_half .= 0

        # get ΛLiP * D * PΛiP where D is diagonalized dir scattered in an arrow
        # and ΛLiP is half an arrow
        # ΛLiP * D is an arrow matrix but row edge doesn't equal column edge
        @views scaled_diag = mul!(cone.tempLU[k], Λ11LiP, Diagonal(dir[1:U]))
        @views scaled_pt = mul!(cone.tempLU2[k], matLiP, Diagonal(dir[1:U]))
        @views for r in 2:R
            mul!(scaled_pt, ΛLiP_edge[r - 1], Diagonal(dir[block_idxs(U, r)]), true, true)
            mul!(scaled_row[r - 1], matLiP, Diagonal(dir[block_idxs(U, r)]))
            mul!(scaled_row[r - 1], ΛLiP_edge[r - 1], Diagonal(dir[1:U]), true, true)
            mul!(scaled_col[r - 1], Λ11LiP, Diagonal(dir[block_idxs(U, r)]))
        end

        # ΛLiP is half an arrow, multiplying arrow by its transpose gives arrow
        @views mul!(ΛLiP_D_ΛLiPt_col[1:L, :], scaled_pt, matLiP')
        @views for r in 2:R
            mul!(ΛLiP_D_ΛLiPt_col[1:L, :], scaled_row[r - 1], ΛLiP_edge[r - 1]', true, true)
            mul!(ΛLiP_D_ΛLiPt_row[r - 1], scaled_row[r - 1], Λ11LiP')
            mul!(ΛLiP_D_ΛLiPt_col[block_idxs(L, r), :], scaled_col[r - 1], matLiP')
            mul!(
                ΛLiP_D_ΛLiPt_col[block_idxs(L, r), :],
                scaled_diag,
                ΛLiP_edge[r - 1]',
                true,
                true,
            )
        end
        mul!(ΛLiP_D_ΛLiPt_diag, scaled_diag, Λ11LiP')

        # TODO check that this is worthwhile
        @. @views ΛLiP_edge_ctgs[:, 1:U] = matLiP
        for r in 2:R
            @. @views ΛLiP_edge_ctgs[:, block_idxs(U, r)] = ΛLiP_edge[r - 1]
        end

        # multiply by ΛLiP
        mul!(dder3_half, ΛLiP_D_ΛLiPt_col, ΛLiP_edge_ctgs)
        @views for r in 2:R
            mul!(
                dder3_half[1:L, block_idxs(U, r)],
                ΛLiP_D_ΛLiPt_row[r - 1],
                Λ11LiP,
                true,
                true,
            )
            mul!(
                dder3_half[block_idxs(L, r), block_idxs(U, r)],
                ΛLiP_D_ΛLiPt_diag,
                Λ11LiP,
                true,
                true,
            )
        end

        @views for u in 1:U
            dder3[u] += sum(abs2, dder3_half[:, u])
            idx = U + u
            for r in 2:R
                dder3[idx] += 2 * dot(dder3_half[:, idx], dder3_half[:, u])
                dder3[u] += sum(abs2, dder3_half[:, idx])
                idx += U
            end
        end
    end

    return dder3
end

function pretty_name(cone::WSOSInterpEpiNormEucl)
    primalordual = !use_dual_barrier(cone) ? "dual " : ""
    conename = "interpolant-basis weighted sum-of-squares polynomial Euclidean norm"
    return primalordual * conename
end
