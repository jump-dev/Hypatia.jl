#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Interpolant-basis weighted sum-of-squares polynomial (of dimension `U`) epigraph
of `ℓ₁` norm (of dimension `R`, including the epigraph variable) cone,
parametrized by vector of matrices `Ps` derived from interpolant basis and
polynomial domain constraints.

The columns of each matrix in `Ps` must be linearly independent, and a solve can
fail if they are ill-conditioned, so for matrices that are not from
`PolyUtils.interpolate`, use `PolyUtils.orthonormal_basis`.

    $(FUNCTIONNAME){T}(R::Int, U::Int, Ps::Vector{Matrix{T}}; use_dual::Bool = false)
"""
mutable struct WSOSInterpEpiNormOne{T <: Real} <: Cone{T}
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
    hess_prod_updated::Bool
    inv_hess_prod_updated::Bool
    use_hess_prod_slow::Bool
    use_hess_prod_slow_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}

    # for Λ(y) = P' * Diagonal(y) * P, the barrier is the sum over Ps of
    # (R - 2) logdet(Λ(x₁)) - ∑ᵣ (logdet(Λ(x₁ + xᵣ)) + logdet(Λ(x₁ - xᵣ))), r = 2, ..., R;
    # the terms are indexed as x₁, x₁ + x₂, x₁ - x₂, x₁ + x₃, ..., see signed_sums
    Λ1::Vector{Matrix{T}}
    mats::Vector{Vector{Matrix{T}}}
    matfact::Vector{Vector{Cholesky{T, Matrix{T}}}}
    # L \ P' for each term, where L is the Cholesky factor of Λ
    ΛLiP::Vector{Vector{Matrix{T}}}
    tempLL::Vector{Matrix{T}}
    tempLU::Vector{Matrix{T}}
    tempU::Vector{T}
    tempUU::Matrix{T}
    tempUU2::Matrix{T}
    # Hessian of each term with respect to its own argument (without the factor 2 - R)
    hess_blocks::Vector{Matrix{T}}
    hess_diags::Vector{Matrix{T}}
    hess_diag_facts::Vector{Factorization{T}}
    # (Hp + Hm)⁻¹ (Hp - Hm) for each r, see update_inv_hess_prod
    hess_Diz::Matrix{T}
    hess_schur::Matrix{T}
    hess_schur_fact::Factorization{T}
    point_views::Vector{SubArray{T, 1, Vector{T}, Tuple{UnitRange{Int}}, true}}
    Ps_order::Vector{Int}

    function WSOSInterpEpiNormOne{T}(
        R::Int,
        U::Int,
        Ps::Vector{Matrix{T}};
        use_dual::Bool = false,
    ) where {T <: Real}
        @assert R >= 2
        for Pk in Ps
            @assert size(Pk, 1) == U
        end
        cone = new{T}()
        cone.use_dual_barrier = !use_dual # using dual barrier
        cone.dim = U * R
        cone.R = R
        cone.U = U
        cone.Ps = Ps
        cone.nu = R * sum(size(Pk, 2) for Pk in Ps)
        return cone
    end
end

function setup_extra_data!(cone::WSOSInterpEpiNormOne{T}) where {T <: Real}
    U = cone.U
    R = cone.R
    Ps = cone.Ps
    J = 2 * R - 1
    Ls = [size(Pk, 2) for Pk in Ps]
    cone.Λ1 = [zeros(T, L, L) for L in Ls]
    cone.mats = [[zeros(T, L, L) for _ in 1:J] for L in Ls]
    cone.matfact = [Vector{Cholesky{T, Matrix{T}}}(undef, J) for _ in Ls]
    cone.ΛLiP = [[zeros(T, L, U) for _ in 1:J] for L in Ls]
    cone.tempLL = [zeros(T, L, L) for L in Ls]
    cone.tempLU = [zeros(T, L, U) for L in Ls]
    cone.tempU = zeros(T, U)
    cone.tempUU = zeros(T, U, U)
    cone.tempUU2 = zeros(T, U, U)
    cone.hess_blocks = [zeros(T, U, U) for _ in 1:J]
    cone.hess_diags = [zeros(T, U, U) for _ in 1:(R - 1)]
    cone.hess_diag_facts = Vector{Factorization{T}}(undef, R - 1)
    cone.hess_Diz = zeros(T, U * (R - 1), U)
    cone.hess_schur = zeros(T, U, U)
    cone.point_views = [view(cone.point, block_idxs(U, i)) for i in 1:R]
    # check feasibility for the smallest Ps first
    cone.Ps_order = sortperm(Ls)
    return cone
end

function reset_data(cone::WSOSInterpEpiNormOne)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated =
                        cone.hess_prod_updated =
                            cone.inv_hess_prod_updated =
                                cone.use_hess_prod_slow_updated = false
    )
end

function set_initial_point!(arr::AbstractVector, cone::WSOSInterpEpiNormOne)
    @views arr[1:(cone.U)] .= 1
    @views arr[(cone.U + 1):end] .= 0
    return arr
end

# indices and signs of the terms at x₁ + xᵣ and x₁ - xᵣ
signed_sums(r::Int) = ((2 * r - 2, 1), (2 * r - 1, -1))

function update_feas(cone::WSOSInterpEpiNormOne)
    @assert !cone.feas_updated
    cone.feas_updated = true
    cone.is_feas = false

    @inbounds for k in cone.Ps_order
        Pk = cone.Ps[k]
        Λ1 = cone.Λ1[k]
        Λr = cone.tempLL[k]
        LUk = cone.tempLU[k]
        matsk = cone.mats[k]
        factk = cone.matfact[k]

        @. LUk = Pk' * cone.point_views[1]'
        mul!(Λ1, LUk, Pk)
        copyto!(matsk[1], Λ1)
        factk[1] = cholesky!(Symmetric(matsk[1], :L), check = false)
        isposdef(factk[1]) || return false

        for r in 2:(cone.R)
            @. LUk = Pk' * cone.point_views[r]'
            mul!(Λr, LUk, Pk)
            for (j, s) in signed_sums(r)
                @. matsk[j] = Λ1 + s * Λr
                factk[j] = cholesky!(Symmetric(matsk[j], :L), check = false)
                isposdef(factk[j]) || return false
            end
        end
    end

    return cone.is_feas = true
end

function is_dual_feas(cone::WSOSInterpEpiNormOne{T}) where {T}
    # condition is necessary but not sufficient for dual feasibility
    @views p1 = cone.dual_point[1:(cone.U)]
    return all(>(eps(T)), p1)
end

function update_grad(cone::WSOSInterpEpiNormOne)
    @assert cone.is_feas
    U = cone.U
    R = cone.R
    grad = cone.grad
    grad .= 0

    @inbounds for k in eachindex(cone.Ps)
        Pk = cone.Ps[k]
        ΛLiP = cone.ΛLiP[k]
        factk = cone.matfact[k]

        ldiv!(ΛLiP[1], factk[1].L, Pk')
        @views for u in 1:U
            grad[u] += (R - 2) * sum(abs2, ΛLiP[1][:, u])
        end

        for r in 2:R, (j, s) in signed_sums(r)
            ldiv!(ΛLiP[j], factk[j].L, Pk')
            @views for u in 1:U
                g = sum(abs2, ΛLiP[j][:, u])
                grad[u] -= g
                grad[(r - 1) * U + u] -= s * g
            end
        end
    end

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::WSOSInterpEpiNormOne)
    cone.hess_prod_updated || update_hess_prod(cone)
    isdefined(cone, :hess) || alloc_hess!(cone)
    H = cone.hess.data
    U = cone.U
    R = cone.R
    blocks = cone.hess_blocks
    H .= 0

    @views H11 = H[1:U, 1:U]
    @. H11 = (2 - R) * blocks[1]
    @inbounds for r in 2:R
        (Hp, Hm) = (blocks[2 * r - 2], blocks[2 * r - 1])
        idxs = block_idxs(U, r)
        @. H11 += Hp + Hm
        @. @views H[1:U, idxs] = Hp - Hm
        @. @views H[idxs, idxs] = Hp + Hm
    end

    cone.hess_updated = true
    return cone.hess
end

function update_hess_prod(cone::WSOSInterpEpiNormOne)
    @assert cone.grad_updated
    U = cone.U
    UU = cone.tempUU

    @inbounds for (j, Hj) in enumerate(cone.hess_blocks)
        Hj .= 0
        for k in eachindex(cone.Ps)
            outer_prod!(cone.ΛLiP[k][j], UU, true, false)
            for i2 in 1:U, i1 in 1:i2
                Hj[i1, i2] += abs2(UU[i1, i2])
            end
        end
        copytri!(Hj, 'U')
    end

    cone.hess_prod_updated = true
    return
end

function hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormOne,
)
    cone.hess_prod_updated || update_hess_prod(cone)
    U = cone.U
    R = cone.R
    blocks = cone.hess_blocks

    # at most U columns at a time, to use the U x U buffers
    @inbounds @views for cols in Iterators.partition(axes(arr, 2), U)
        arr_s = cone.tempUU[:, 1:length(cols)]
        prod_m = cone.tempUU2[:, 1:length(cols)]
        arr_1 = arr[1:U, cols]
        prod_1 = prod[1:U, cols]
        mul!(prod_1, blocks[1], arr_1, 2 - R, false)
        for r in 2:R
            arr_r = arr[block_idxs(U, r), cols]
            prod_r = prod[block_idxs(U, r), cols]
            @. arr_s = arr_1 + arr_r
            mul!(prod_r, blocks[2 * r - 2], arr_s)
            @. arr_s = arr_1 - arr_r
            mul!(prod_m, blocks[2 * r - 1], arr_s)
            @. prod_1 += prod_r + prod_m
            prod_r .-= prod_m
        end
    end

    return prod
end

# for the Hessian blocks Hp at x₁ + xᵣ and Hm at x₁ - xᵣ, eliminating xᵣ leaves
# Hp + Hm - (Hp - Hm) (Hp + Hm)⁻¹ (Hp - Hm) = 4 Hp (Hp + Hm)⁻¹ Hm in the Schur complement;
# the left side cancels near the boundary, where one block can be much larger than the other.
# Each of these R - 1 terms is at least the block at x₁ (in the semidefinite order), so
# subtracting R - 2 times that block leaves at least 1 / (R - 1) of their sum
function update_inv_hess_prod(cone::WSOSInterpEpiNormOne)
    cone.hess_prod_updated || update_hess_prod(cone)
    U = cone.U
    R = cone.R
    blocks = cone.hess_blocks
    UU = cone.tempUU
    schur = cone.tempUU2

    @. schur = (2 - R) * blocks[1]
    @inbounds for r in 2:R
        (Hp, Hm) = (blocks[2 * r - 2], blocks[2 * r - 1])
        @. UU = Hp + Hm
        fact =
            cone.hess_diag_facts[r - 1] = posdef_fact_copy!(
                Symmetric(cone.hess_diags[r - 1], :U),
                Symmetric(UU, :U),
                false,
            )
        @views Diz = cone.hess_Diz[block_idxs(U, r - 1), :]
        issuccess(fact) ? ldiv!(Diz, fact, Hm) : fill!(Diz, NaN)
        mul!(schur, Hp, Diz, 4, true)
        # (Hp + Hm)⁻¹ (Hp - Hm) = I - 2 (Hp + Hm)⁻¹ Hm
        Diz .*= -2
        @views Diz[diagind(Diz)] .+= 1
    end

    cone.hess_schur_fact =
        posdef_fact_copy!(Symmetric(cone.hess_schur, :U), Symmetric(schur, :U), false)

    cone.inv_hess_prod_updated = true
    return
end

function update_inv_hess(cone::WSOSInterpEpiNormOne)
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    Hi = cone.inv_hess.data
    copyto!(Hi, I)
    inv_hess_prod!(Hi, Hi, cone) # works in place
    cone.inv_hess_updated = true
    return cone.inv_hess
end

function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormOne,
)
    cone.inv_hess_prod_updated || update_inv_hess_prod(cone)
    if !(issuccess(cone.hess_schur_fact) && all(issuccess, cone.hess_diag_facts))
        return fill!(prod, NaN)
    end
    U = cone.U
    Diz = cone.hess_Diz
    copyto!(prod, arr)

    @inbounds @views begin
        prod_1 = prod[1:U, :]
        prod_2 = prod[(U + 1):end, :]
        mul!(prod_1, Diz', prod_2, -1, true)
        ldiv!(cone.hess_schur_fact, prod_1)
        for r in 2:(cone.R)
            ldiv!(cone.hess_diag_facts[r - 1], prod[block_idxs(U, r), :])
        end
        mul!(prod_2, Diz, prod_1, -1, true)
    end

    return prod
end

# the roots use the factorizations of the inverse Hessian product, so that they agree with it
# near the boundary, where the Hessian is too ill-conditioned for two factorizations to agree
function use_sqrt_hess_oracles(::Int, cone::WSOSInterpEpiNormOne)
    cone.inv_hess_prod_updated || update_inv_hess_prod(cone)
    return cone.hess_schur_fact isa Cholesky &&
           all(fact -> fact isa Cholesky, cone.hess_diag_facts)
end

function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormOne,
)
    @assert cone.inv_hess_prod_updated
    U = cone.U
    copyto!(prod, arr)

    @inbounds @views begin
        mul!(prod[(U + 1):end, :], cone.hess_Diz, prod[1:U, :], true, true)
        lmul!(cone.hess_schur_fact.U, prod[1:U, :])
        for r in 2:(cone.R)
            lmul!(cone.hess_diag_facts[r - 1].U, prod[block_idxs(U, r), :])
        end
    end

    return prod
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormOne,
)
    @assert cone.inv_hess_prod_updated
    U = cone.U
    copyto!(prod, arr)

    @inbounds @views begin
        mul!(prod[1:U, :], cone.hess_Diz', prod[(U + 1):end, :], -1, true)
        ldiv!(cone.hess_schur_fact.U', prod[1:U, :])
        for r in 2:(cone.R)
            ldiv!(cone.hess_diag_facts[r - 1].U', prod[block_idxs(U, r), :])
        end
    end

    return prod
end

function hess_prod_slow!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::WSOSInterpEpiNormOne,
)
    cone.use_hess_prod_slow_updated || update_use_hess_prod_slow(cone)
    cone.use_hess_prod_slow || return hess_prod!(prod, arr, cone)
    return partial_prod!(prod, arr, false, cone)
end

function dder3(cone::WSOSInterpEpiNormOne, dir::AbstractVector)
    return partial_prod!(cone.dder3, dir, true, cone)
end

function partial_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    use_symm_prod::Bool,
    cone::WSOSInterpEpiNormOne,
)
    @assert cone.grad_updated
    prod .= 0
    U = cone.U
    R = cone.R
    arr_s = cone.tempU

    @inbounds @views for k in eachindex(cone.Ps), col in 1:size(arr, 2)
        LUk = cone.tempLU[k]
        LLk = cone.tempLL[k]
        ΛLiP = cone.ΛLiP[k]
        arr_1 = arr[1:U, col]

        partial_lambda!(LUk, arr_1, LLk, ΛLiP[1])
        left_prod = (use_symm_prod ? LUk : ΛLiP[1])
        for u in 1:U
            prod[u, col] -= (R - 2) * dot(left_prod[:, u], LUk[:, u])
        end

        for r in 2:R, (j, s) in signed_sums(r)
            @. arr_s = arr_1 + s * arr[block_idxs(U, r), col]
            partial_lambda!(LUk, arr_s, LLk, ΛLiP[j])
            left_prod = (use_symm_prod ? LUk : ΛLiP[j])
            for u in 1:U
                d = dot(left_prod[:, u], LUk[:, u])
                prod[u, col] += d
                prod[(r - 1) * U + u, col] += s * d
            end
        end
    end

    return prod
end

function pretty_name(cone::WSOSInterpEpiNormOne)
    primalordual = !use_dual_barrier(cone) ? "dual " : ""
    conename = "interpolant-basis weighted sum-of-squares polynomial one norm"
    return primalordual * conename
end
