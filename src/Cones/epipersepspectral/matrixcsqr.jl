#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Real symmetric or complex Hermitian positive semidefinite cone of squares.
"""
struct MatrixCSqr{T <: Real, R <: RealOrComplex{T}} <: ConeOfSquares{T} end

"""
$(TYPEDSIGNATURES)

The dimension of the vectorized matrix cone of squares of rank (side dimension) `d`.
"""
vector_dim(::Type{<:MatrixCSqr{<:Real, R}}, d::Int) where {R} = svec_length(R, d)

mutable struct MatrixCSqrCache{T <: Real, R <: RealOrComplex{T}} <: CSqrCache{T}
    is_complex::Bool
    rt2::T
    viw_X::Matrix{R}
    viw_λ::Vector{T}
    w_λ::Vector{T}
    w_λi::Vector{T}
    ϕ::T
    ζ::T
    ζi::T
    ζivi::T
    σ::T
    ∇h::Vector{T}
    ∇2h::Vector{T}
    ∇3h::Vector{T}
    viw_λ_Δ::Vector{T}
    Δh::Matrix{T}
    Δ2h::Matrix{T}
    θ::Matrix{T}

    α::Vector{T}
    γ::Vector{T}
    k1::T
    k2::T
    k3::T
    rtk3::T
    ∇h_svec::Vector{T}

    wd::Vector{T}
    wT::Matrix{T}
    w1::Matrix{R}
    w2::Matrix{R}
    w3::Matrix{R}
    w4::Matrix{R}

    MatrixCSqrCache{T, R}() where {T <: Real, R <: RealOrComplex{T}} = new{T, R}()
end

# the cone's cache field has an abstract type
function get_cache(cone::EpiPerSepSpectral{MatrixCSqr{T, R}}) where {T, R}
    return cone.cache::MatrixCSqrCache{T, R}
end

function setup_csqr_cache(cone::EpiPerSepSpectral{MatrixCSqr{T, R}}) where {T, R}
    cone.cache = cache = MatrixCSqrCache{T, R}()
    cache.is_complex = (R <: Complex{T})
    cache.rt2 = sqrt(T(2))
    d = cone.d
    cache.viw_X = zeros(R, d, d)
    cache.w_λ = zeros(T, d)
    cache.w_λi = zeros(T, d)
    cache.∇h = zeros(T, d)
    cache.∇2h = zeros(T, d)
    cache.∇3h = zeros(T, d)
    cache.viw_λ_Δ = zeros(T, svec_length(d))
    cache.Δh = zeros(T, d, d)
    cache.Δ2h = zeros(T, d, svec_length(d))
    cache.θ = zeros(T, d, d)
    cache.wd = zeros(T, d)
    cache.wT = zeros(T, d, d)
    cache.w1 = zeros(R, d, d)
    cache.w2 = zeros(R, d, d)
    cache.w3 = zeros(R, d, d)
    cache.w4 = zeros(R, d, d)
    cache.α = zeros(T, d)
    cache.γ = zeros(T, d)
    cache.∇h_svec = zeros(T, svec_length(R, d))
    return
end

function set_initial_point!(arr::AbstractVector, cone::EpiPerSepSpectral{<:MatrixCSqr})
    (arr[1], arr[2], w0) = get_initial_point(cone.d, cone.h)
    @views fill!(arr[3:end], 0)
    incr = (get_cache(cone).is_complex ? 2 : 1)
    idx = 3
    @inbounds for i in 1:(cone.d)
        arr[idx] = 1
        idx += incr * i + 1
    end
    return arr
end

function update_feas(cone::EpiPerSepSpectral{<:MatrixCSqr})
    @assert !cone.feas_updated
    cache = get_cache(cone)
    v = cone.point[2]

    cone.is_feas = false
    if v > 0
        w = viw_X = cache.viw_X
        # try cholesky before eigdecomp
        svec_to_smat!(w, cone.w_view, cache.rt2)
        w_chol = cholesky!(Hermitian(w, :U), check = false)
        if isposdef(w_chol)
            svec_to_smat!(w, cone.w_view, cache.rt2)
            w ./= v
            # the division can overflow, but the eigendecomposition needs finite entries
            if @views all(j -> all(isfinite, w[1:j, j]), axes(w, 2))
                viw_λ = cache.viw_λ = update_eigen!(viw_X)
                if all(>(0), viw_λ)
                    cache.ϕ = h_val(viw_λ, cone.h)
                    cache.ζ = cone.point[1] - v * cache.ϕ
                    cone.is_feas = (cache.ζ > 0)
                end
            end
        end
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::EpiPerSepSpectral{<:MatrixCSqr})
    u = cone.dual_point[1]
    (u > 0) || return false
    @views w = cone.dual_point[3:end]

    cache = get_cache(cone)
    uiw = cache.w1
    if h_conj_dom_pos(cone.h)
        # use cholesky to check conjugate domain feasibility
        svec_to_smat!(uiw, w, cache.rt2)
        w_chol = cholesky!(Hermitian(uiw, :U), check = false)
        isposdef(w_chol) || return false
    end

    svec_to_smat!(uiw, w, cache.rt2)
    uiw ./= u
    uiw_λ = eigvals!(Hermitian(uiw, :U))
    # these can be nonpositive by rounding although the factorization succeeded
    h_conj_dom_pos(cone.h) && !all(>(0), uiw_λ) && return false
    return (cone.dual_point[2] - u * h_conj(uiw_λ, cone.h) > 0)
end

function update_grad(cone::EpiPerSepSpectral{<:MatrixCSqr{T}}) where {T}
    @assert !cone.grad_updated && cone.is_feas
    v = cone.point[2]
    grad = cone.grad
    cache = get_cache(cone)
    ζi = cache.ζi = inv(cache.ζ)
    viw_λ = cache.viw_λ
    viw_X = cache.viw_X
    ∇h = cache.∇h
    h_der1(∇h, viw_λ, cone.h)
    cache.σ = cache.ϕ - dot(viw_λ, ∇h)
    @. cache.w_λ = v * viw_λ
    @. cache.w_λi = inv(cache.w_λ)

    grad[1] = -ζi
    grad[2] = -inv(v) + ζi * cache.σ
    @. cache.wd = ζi * ∇h - cache.w_λi
    mul!(cache.w1, viw_X, Diagonal(cache.wd))
    gw = mul!(cache.w2, cache.w1, viw_X')
    @views smat_to_svec!(cone.grad[3:end], gw, cache.rt2)

    cone.grad_updated = true
    return grad
end

function update_hess_aux(cone::EpiPerSepSpectral{<:MatrixCSqr{T}}) where {T}
    @assert !cone.hess_aux_updated
    @assert cone.grad_updated
    cache = get_cache(cone)
    viw_λ = cache.viw_λ
    w_λi = cache.w_λi
    ∇h = cache.∇h
    ∇2h = cache.∇2h
    viw_λ_Δ = cache.viw_λ_Δ
    Δh = cache.Δh

    cache.ζivi = inv(cache.ζ * cone.point[2])
    h_der2(∇2h, viw_λ, cone.h)

    # setup viw_λ_Δ
    thresh = cbrt(eps(T))
    idx = 1
    @inbounds for j in 1:(cone.d)
        λ_j = viw_λ[j]
        for i in 1:(j - 1)
            t = viw_λ[i] - λ_j
            if abs(t) < thresh * max(viw_λ[i], λ_j)
                viw_λ_Δ[idx] = 0
            else
                viw_λ_Δ[idx] = t
            end
            idx += 1
        end
        viw_λ_Δ[idx] = 0
        idx += 1
    end

    # setup Δh
    idx = 1
    @inbounds for j in 1:(cone.d)
        ∇h_j = ∇h[j]
        Δh[j, j] = ∇2h_j = ∇2h[j]
        for i in 1:(j - 1)
            denom = viw_λ_Δ[idx]
            if iszero(denom)
                Δh[i, j] = (∇2h[i] + ∇2h_j) / 2
            else
                Δh[i, j] = (∇h[i] - ∇h_j) / denom
            end
            idx += 1
        end
        idx += 1
    end

    ζivi = cache.ζi / cone.point[2]
    @. cache.θ = ζivi * Δh + w_λi * w_λi'
    copytri!(cache.θ, 'U')

    return cone.hess_aux_updated = true
end

function update_hess(cone::EpiPerSepSpectral{<:MatrixCSqr{T}}) where {T}
    cone.hess_aux_updated || update_hess_aux(cone)
    isdefined(cone, :hess) || alloc_hess!(cone)
    d = cone.d
    v = cone.point[2]
    H = cone.hess.data
    cache = get_cache(cone)
    rt2 = cache.rt2
    ζi = cache.ζi
    ζivi = cache.ζivi
    σ = cache.σ
    viw_X = cache.viw_X
    viw_λ = cache.viw_λ
    ∇h = cache.∇h
    ∇2h = cache.∇2h
    wd = cache.wd
    w1 = cache.w1
    w2 = cache.w2
    ζi2 = abs2(ζi)

    # Huu
    H[1, 1] = ζi2

    # Huv
    H[1, 2] = -ζi2 * σ

    # Hvv
    @inbounds sum1 = sum(abs2(viw_λ[j]) * ∇2h[j] for j in 1:d)
    H[2, 2] = v^-2 + abs2(ζi * σ) + ζivi * sum1

    # Huw
    @. wd = -ζi * ∇h
    mul!(w1, Diagonal(wd), viw_X')
    mul!(w2, viw_X, w1)
    @views Hwu = H[3:end, 1] # use later for Hww
    @views smat_to_svec!(Hwu, w2, rt2)
    @. H[1, 3:end] = ζi * Hwu

    # Hvw
    wd .*= -ζi * σ
    @. wd -= ζivi * ∇2h * viw_λ
    mul!(w1, Diagonal(wd), viw_X')
    mul!(w2, viw_X, w1)
    @views smat_to_svec!(H[2, 3:end], w2, rt2)

    # Hww
    @views Hww = H[3:end, 3:end]
    eig_dot_kron!(Hww, cache.θ, viw_X, w1, w2, cache.w3, rt2)
    mul!(Hww, Hwu, Hwu', true, true)

    cone.hess_updated = true
    return cone.hess
end

function hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiPerSepSpectral{<:MatrixCSqr{T}},
) where {T}
    cone.hess_aux_updated || update_hess_aux(cone)
    d = cone.d
    v = cone.point[2]
    cache = get_cache(cone)
    ζi = cache.ζi
    ζivi = cache.ζivi
    σ = cache.σ
    viw_X = cache.viw_X
    viw_λ = cache.viw_λ
    w_λi = cache.w_λi
    ∇h = cache.∇h
    Δh = cache.Δh
    r_X = cache.w1
    w2 = cache.w2
    w3 = cache.w3
    D_λi = Diagonal(w_λi)
    D_viw_λ = Diagonal(viw_λ)
    D_∇h = Diagonal(∇h)

    @inbounds for j in 1:size(arr, 2)
        p = arr[1, j]
        q = arr[2, j]
        @views svec_to_smat!(r_X, arr[3:end, j], cache.rt2)
        mul!(w2, Hermitian(r_X, :U), viw_X)
        mul!(r_X, viw_X', w2)

        sum1 = sum(∇h[i] * real(r_X[i, i]) for i in 1:d)
        c1 = -ζi * (p - σ * q - sum1) * ζi
        @. w2 = ζivi * Δh * (r_X - q * D_viw_λ)
        c2 = sum(viw_λ[i] * real(w2[i, i]) for i in 1:d)

        rmul!(r_X, D_λi)
        @. w2 += w_λi * r_X + c1 * D_∇h
        mul!(w3, viw_X, Hermitian(w2, :U))
        mul!(w2, w3, viw_X')

        prod[1, j] = -c1
        prod[2, j] = c1 * σ - c2 + q / v / v
        @views smat_to_svec!(prod[3:end, j], w2, cache.rt2)
    end

    return prod
end

function update_inv_hess_aux(cone::EpiPerSepSpectral{<:MatrixCSqr{T}}) where {T}
    @assert !cone.inv_hess_aux_updated
    cone.hess_aux_updated || update_hess_aux(cone)
    v = cone.point[2]
    cache = get_cache(cone)
    ∇h = cache.∇h
    α = cache.α
    γ = cache.γ

    @views diag_θ = cache.θ[1:(1 + cone.d):end]
    @. α = ∇h / diag_θ

    # as for vectors, with ρ = λ² h''(λ) v / ζ for the eigenvalues λ of W / v
    s = zero(T)
    @inbounds for i in 1:(cone.d)
        λ = cache.viw_λ[i]
        ρ = λ * (λ * cache.∇2h[i]) * (v * cache.ζi)
        γ[i] = λ * ρ / (1 + ρ)
        s += ρ / (1 + ρ)
    end

    cache.k1 = abs2(cache.ζ) + dot(∇h, α)
    cache.k2 = cache.σ + dot(∇h, γ)
    cache.k3 = (1 + s) / v / v
    cache.rtk3 = sqrt(1 + s) / v

    # ∇h(W / v) in the basis of W, so p ∇h(W / v) can cancel against an input before rotating
    mul!(cache.w1, cache.viw_X, Diagonal(∇h))
    mul!(cache.w2, cache.w1, cache.viw_X')
    smat_to_svec!(cache.∇h_svec, cache.w2, cache.rt2)

    return cone.inv_hess_aux_updated = true
end

function update_inv_hess(cone::EpiPerSepSpectral{<:MatrixCSqr{T}}) where {T}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    Hi = cone.inv_hess.data
    cache = get_cache(cone)
    rt2 = cache.rt2
    viw_X = cache.viw_X
    k2 = cache.k2
    k3 = cache.k3
    wT = cache.wT
    w1 = cache.w1
    w2 = cache.w2

    k23i = k2 / k3
    Hi[1, 1] = cache.k1 + k23i * k2
    Hi[1, 2] = k23i
    Hi[2, 2] = inv(k3)

    # Hiuw, Hivw
    @views HiuW = Hi[1, 3:end]
    @views γ_vec = Hi[3:end, 2]
    mul!(w2, Diagonal(cache.γ), viw_X')
    mul!(w1, viw_X, w2)
    smat_to_svec!(γ_vec, w1, rt2)
    @. Hi[2, 3:end] = γ_vec / k3
    mul!(w2, Diagonal(cache.α), viw_X')
    mul!(w1, viw_X, w2)
    smat_to_svec!(HiuW, w1, rt2)
    @. HiuW += k23i * γ_vec

    # Hiww
    @views Hiww = Hi[3:end, 3:end]
    @. wT = inv(cache.θ)
    eig_dot_kron!(Hiww, wT, viw_X, w1, w2, cache.w3, rt2)
    mul!(Hiww, γ_vec, γ_vec', inv(k3), true)

    cone.inv_hess_updated = true
    return cone.inv_hess
end

# T = V' (R + p ∇h(W / v)) V for the eigenvectors V of W, with p ∇h(W / v) added in W's basis so that
# its cancellation against R along the slack normal is rounded once; tmp is svec-length scratch
function eig_t!(r_X, tmp, r, p, cache::MatrixCSqrCache)
    @. tmp = fma(p, cache.∇h_svec, r)
    svec_to_smat!(r_X, tmp, cache.rt2)
    mul!(cache.w2, Hermitian(r_X, :U), cache.viw_X)
    mul!(r_X, cache.viw_X', cache.w2)
    return r_X
end

function inv_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiPerSepSpectral{<:MatrixCSqr{T}},
) where {T}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    d = cone.d
    cache = get_cache(cone)
    viw_X = cache.viw_X
    γ = cache.γ
    k3 = cache.k3
    σ = cache.σ
    ∇h = cache.∇h
    ζ2 = abs2(cache.ζ)
    r_X = cache.w1
    w2 = cache.w2

    # as for vectors, in the eigenbasis of W, where ∇h is diagonal
    @inbounds for j in 1:size(arr, 2)
        p = arr[1, j]
        @views eig_t!(r_X, prod[3:end, j], arr[3:end, j], p, cache)

        cv = (fma(σ, p, arr[2, j]) + sum(γ[i] * real(r_X[i, i]) for i in 1:d)) / k3

        r_X ./= cache.θ
        for i in 1:d
            r_X[i, i] += cv * γ[i]
        end
        prod[1, j] = ζ2 * p + (σ * cv + sum(∇h[i] * real(r_X[i, i]) for i in 1:d))
        prod[2, j] = cv
        mul!(w2, viw_X, Hermitian(r_X, :U))
        mul!(r_X, w2, viw_X')
        @views smat_to_svec!(prod[3:end, j], r_X, cache.rt2)
    end

    return prod
end

# as for vectors; both roots leave the trailing block in the eigenbasis of W, which keeps
# S' S = H and L L' = H⁻¹ since svec and the rotation are isometries
function sqrt_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiPerSepSpectral{<:MatrixCSqr{T}},
) where {T}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    d = cone.d
    cache = get_cache(cone)
    viw_X = cache.viw_X
    γ = cache.γ
    σ = cache.σ
    ∇h = cache.∇h
    ζi = cache.ζi
    rtk3 = cache.rtk3
    rtθ = cache.wT
    @. rtθ = sqrt(cache.θ)
    r_X = cache.w1
    w2 = cache.w2

    @inbounds for j in 1:size(arr, 2)
        p = arr[1, j]
        q = arr[2, j]
        @views svec_to_smat!(r_X, arr[3:end, j], cache.rt2)
        mul!(w2, Hermitian(r_X, :U), viw_X)
        mul!(r_X, viw_X', w2)

        prod[1, j] = (p - σ * q - sum(∇h[i] * real(r_X[i, i]) for i in 1:d)) * ζi
        prod[2, j] = rtk3 * q
        for i in 1:d
            r_X[i, i] -= q * γ[i]
        end
        r_X .*= rtθ
        @views smat_to_svec!(prod[3:end, j], r_X, cache.rt2)
    end

    return prod
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiPerSepSpectral{<:MatrixCSqr{T}},
) where {T}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    d = cone.d
    cache = get_cache(cone)
    γ = cache.γ
    σ = cache.σ
    ζ = cache.ζ
    rtk3 = cache.rtk3
    rtθ = cache.wT
    @. rtθ = sqrt(cache.θ)
    r_X = cache.w1

    @inbounds for j in 1:size(arr, 2)
        p = arr[1, j]
        @views eig_t!(r_X, prod[3:end, j], arr[3:end, j], p, cache)

        prod[1, j] = ζ * p
        prod[2, j] =
            (fma(σ, p, arr[2, j]) + sum(γ[i] * real(r_X[i, i]) for i in 1:d)) / rtk3
        r_X ./= rtθ
        @views smat_to_svec!(prod[3:end, j], r_X, cache.rt2)
    end

    return prod
end

function update_dder3_aux(cone::EpiPerSepSpectral{<:MatrixCSqr{T}}) where {T}
    @assert !cone.dder3_aux_updated
    cone.hess_aux_updated || update_hess_aux(cone)
    d = cone.d
    cache = get_cache(cone)
    viw_λ = cache.viw_λ
    ∇3h = cache.∇3h
    viw_λ_Δ = cache.viw_λ_Δ
    Δh = cache.Δh
    Δ2h = cache.Δ2h

    h_der3(∇3h, viw_λ, cone.h)

    # setup Δ2h
    thresh = eps(T)^(2/9)
    i6 = inv(T(6))
    @inbounds Threads.@threads for k in 1:d
        idx_jk = sum(1:(k - 1))
        ∇3h_k = ∇3h[k]
        idx_ij = 1
        kd = d * (k - 1)
        for j in 1:k
            ∇3h_jk = ∇3h[j] + ∇3h_k
            Δh_jk = Δh[j, k]
            ijk = d * (idx_jk - 1 + j)
            jik = d * idx_jk + j
            kij = d * (idx_ij - 1) + k
            jd = d * (j - 1)

            @inbounds for i in 1:j
                denom_ij = viw_λ_Δ[idx_ij]
                denom_ik = viw_λ_Δ[idx_jk + i]
                λ_i = viw_λ[i]
                near_ij = (abs(denom_ij) < thresh * max(λ_i, viw_λ[j]))
                near_ik = (abs(denom_ik) < thresh * max(λ_i, viw_λ[k]))
                Δ2h[ijk + i] =
                    Δ2h[jik] = Δ2h[kij] = begin
                        if near_ij
                            if near_ik
                                (∇3h[i] + ∇3h_jk) * i6
                            else
                                (Δh[jd + i] - Δh_jk) / denom_ik
                            end
                        else
                            (Δh[kd + i] - Δh_jk) / denom_ij
                        end
                    end

                idx_ij += 1
                jik += d
                kij += d
            end
        end
    end

    cone.dder3_aux_updated = true
    return
end

function dder3(cone::EpiPerSepSpectral{<:MatrixCSqr{T}}, dir::AbstractVector{T}) where {T}
    cone.dder3_aux_updated || update_dder3_aux(cone)
    d = cone.d
    v = cone.point[2]
    dder3 = cone.dder3
    cache = get_cache(cone)
    ζi = cache.ζi
    viw_X = cache.viw_X
    viw_λ = cache.viw_λ
    w_λi = cache.w_λi
    σ = cache.σ
    ∇h = cache.∇h
    Δ2h = cache.Δ2h
    r_X = cache.w1
    ξ_X = cache.w2
    ξb = cache.w3
    w4 = cache.w4
    wd = cache.wd

    p = dir[1]
    q = dir[2]
    @views svec_to_smat!(r_X, dir[3:end], cache.rt2)
    mul!(ξ_X, Hermitian(r_X, :U), viw_X)
    mul!(r_X, viw_X', ξ_X)
    LinearAlgebra.copytri!(r_X, 'U', true)

    viq = q / v
    D = Diagonal(viw_λ)
    @. ξ_X = (r_X - q * D) / v
    @. ξb = ζi * cache.Δh * ξ_X
    @inbounds sum1 = sum(∇h[i] * real(r_X[i, i]) for i in 1:d)
    ζiχ = ζi * (p - σ * q - sum1)
    ξbξ = dot(Hermitian(ξb, :U), Hermitian(ξ_X, :U)) / 2
    c1 = -ζi * (ζiχ^2 + v * ξbξ)

    w_aux = ξb
    lmul!(ζiχ + viq, w_aux)
    col = 1
    @inbounds for j in 1:d
        @views @. w4[:, 1:j] = ξ_X[:, 1:j] * Δ2h[:, col:(col + j - 1)]
        @views mul!(w_aux[1:j, j], w4[:, 1:j]', ξ_X[:, j], -ζi, true)
        col += j
    end
    @inbounds c2 = sum(viw_λ[i] * real(w_aux[i, i]) for i in 1:d)

    @. wd = sqrt(w_λi)
    lmul!(Diagonal(w_λi), r_X)
    rmul!(r_X, Diagonal(wd))
    mul!(w_aux, r_X, r_X', true, true)
    D_∇h = Diagonal(∇h)
    @. w_aux += c1 * D_∇h
    mul!(ξ_X, viw_X, Hermitian(w_aux, :U))
    mul!(w_aux, ξ_X, viw_X')

    dder3[1] = -c1
    @inbounds dder3[2] = c1 * σ - c2 + ξbξ + viq^2 / v
    @views smat_to_svec!(dder3[3:end], w_aux, cache.rt2)

    return dder3
end
