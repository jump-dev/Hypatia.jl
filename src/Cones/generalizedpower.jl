#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Generalized power cone parametrized by positive powers `α` (divided by their
sum) and dimension `d` of the normed variables.

    $(FUNCTIONNAME){T}(α::Vector{T}, d::Int; use_dual::Bool = false)
"""
mutable struct GeneralizedPower{T <: Real} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int
    α::Vector{T}
    n::Int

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
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}

    u_idxs::UnitRange{Int}
    w_idxs::UnitRange{Int}
    z::T
    w2::T
    zw::T
    zwzwi::T
    tempu1::Vector{T}
    tempu2::Vector{T}

    function GeneralizedPower{T}(
        α::Vector{T},
        n::Int;
        use_dual::Bool = false,
    ) where {T <: Real}
        @assert n >= 1
        dim = length(α) + n
        @assert dim >= 3
        @assert all(α_i > 0 for α_i in α)
        @assert 0 < sum(α) < Inf
        cone = new{T}()
        cone.n = n
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        cone.α = α ./ sum(α)
        return cone
    end
end

function setup_extra_data!(cone::GeneralizedPower{T}) where {T <: Real}
    m = length(cone.α)
    cone.u_idxs = 1:m
    cone.w_idxs = (m + 1):(cone.dim)
    cone.tempu1 = zeros(T, m)
    cone.tempu2 = zeros(T, m)
    return cone
end

get_nu(cone::GeneralizedPower) = length(cone.α) + 1

function set_initial_point!(arr::AbstractVector, cone::GeneralizedPower)
    @. arr[cone.u_idxs] = sqrt(1 + cone.α)
    arr[cone.w_idxs] .= 0
    return arr
end

function update_feas(cone::GeneralizedPower{T}) where {T <: Real}
    @assert !cone.feas_updated
    @views u = cone.point[cone.u_idxs]

    if all(>(0), u)
        # relative to an entry, since exp multiplies the error of a large sum
        u1 = u[1]
        sumlog = _add2_sum(((α_i, u_i),) -> α_i * log(u_i / u1), zero(T), zip(cone.α, u))
        cone.z = abs2(u1 * exp(sumlog))
        @views cone.w2 = _add2_sum(abs2, zero(T), cone.point[cone.w_idxs])
        cone.zw = cone.z - cone.w2
        cone.is_feas = (cone.zw > 0)
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::GeneralizedPower)
    @views u = cone.dual_point[cone.u_idxs]

    if all(>(0), u)
        # not squared, since the dual point can be near zero
        p = exp(sum(α_i * log(u_i / α_i) for (α_i, u_i) in zip(cone.α, u)))
        @views return (p > norm(cone.dual_point[cone.w_idxs]))
    end

    return false
end

function update_grad(cone::GeneralizedPower)
    @assert cone.is_feas
    u_idxs = cone.u_idxs
    w_idxs = cone.w_idxs
    @views u = cone.point[u_idxs]
    @views w = cone.point[w_idxs]
    g = cone.grad
    cone.zwzwi = (cone.z + cone.w2) / cone.zw

    @. g[u_idxs] = -(cone.zwzwi * cone.α + 1) / u
    @. g[w_idxs] = 2 * w / cone.zw

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::GeneralizedPower)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    u_idxs = cone.u_idxs
    w_idxs = cone.w_idxs
    @views u = cone.point[u_idxs]
    H = cone.hess.data
    g = cone.grad
    zw = cone.zw
    aui = cone.tempu1
    auizzwi = cone.tempu2
    @. aui = 2 * cone.α / u
    @. auizzwi = -cone.z * aui / zw
    zzwim1 = -cone.w2 / zw
    zwi = 2 / zw

    @inbounds for j in u_idxs
        auizzwim1 = auizzwi[j] * zzwim1
        for i in 1:j
            H[i, j] = aui[i] * auizzwim1
        end
        H[j, j] -= g[j] / u[j]
    end

    @inbounds for j in w_idxs
        gj = g[j]
        for i in u_idxs
            H[i, j] = auizzwi[i] * gj
        end
        for i in first(w_idxs):j
            H[i, j] = g[i] * gj
        end
        H[j, j] += zwi
    end

    cone.hess_updated = true
    return cone.hess
end

function update_inv_hess(cone::GeneralizedPower{T}) where {T <: Real}
    @assert cone.grad_updated
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    u_idxs = cone.u_idxs
    w_idxs = cone.w_idxs
    H = cone.inv_hess.data
    α = cone.α
    @views begin
        w = cone.point[w_idxs]
        u = cone.point[u_idxs]
        gw = cone.grad[w_idxs]
        gu = cone.grad[u_idxs]
    end
    z = cone.z
    zw = cone.zw
    w2 = cone.w2
    gww = dot(gw, w)
    guiα = cone.tempu1
    uiα = cone.tempu2
    @. guiα = α / gu
    @. uiα = α / u
    k2 = -dot(uiα, guiα)
    # equals (1 + w2 / z) / 2 - k2 * gww, without its cancellation near the boundary
    sα = sum(α_i / (1 + α_i * cone.zwzwi) for α_i in α)
    k1 = ((zw / z) / 2 + gww * sα) / cone.zwzwi
    k3 = zw * (-k2 * (gww + 2) / k1 + 1) / (z + w2)
    k4 = -gww / k1
    zw2 = zw / 2

    @inbounds for j in u_idxs
        guiαj = -guiα[j] * k4
        for i in 1:j
            H[i, j] = guiα[i] * guiαj
        end
        H[j, j] -= u[j] / gu[j]
    end

    @inbounds for j in w_idxs
        wj = cone.point[j]
        for i in u_idxs
            H[i, j] = -guiα[i] * wj / k1
        end
        for i in first(w_idxs):j
            H[i, j] = -cone.point[i] * wj * k3
        end
        H[j, j] += zw2
    end

    cone.inv_hess_updated = true
    return cone.inv_hess
end

has_hess_terms(::GeneralizedPower) = true

function hess_terms!(
    E::AbstractVector,
    x1::AbstractVector,
    x2::AbstractVector,
    cone::GeneralizedPower,
)
    @assert cone.grad_updated
    (; u_idxs, w_idxs, α, zw, zwzwi) = cone
    @views (u, w) = (cone.point[u_idxs], cone.point[w_idxs])

    @views @. E[u_idxs] = -cone.grad[u_idxs] / u
    E[w_idxs] .= 2 / zw
    s1 = sum(α_i -> α_i / (1 + zwzwi * α_i), α)
    s2 = sum(α_i -> abs2(α_i) / (1 + zwzwi * α_i), α)
    @views @. x1[u_idxs] = α / u / sqrt(s2)
    x1[w_idxs] .= 0
    x2[u_idxs] .= 0
    A = norm_hess_terms!(view(x2, w_idxs), w, cone.z, cone.w2, zw, (zwzwi + 1) * s2)
    return (A..., (1 + s1 * (zwzwi - 1) * (zwzwi + 1)) / zwzwi)
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::GeneralizedPower)
    @assert cone.grad_updated
    u_idxs = cone.u_idxs
    w_idxs = cone.w_idxs
    @views u = cone.point[u_idxs]
    @views w = cone.point[w_idxs]
    α = cone.α
    z = cone.z
    zw = cone.zw
    tempu1 = cone.tempu1
    @. tempu1 = 1 + cone.zwzwi * α

    @inbounds for j in 1:size(arr, 2)
        @views begin
            arr_u = arr[u_idxs, j]
            arr_w = arr[w_idxs, j]
            prod_u = prod[u_idxs, j]
            prod_w = prod[w_idxs, j]
        end
        @. prod_u = arr_u / u
        @. prod_w = 2 * arr_w / zw

        dot1 = -4 * dot(α, prod_u) * z / zw
        dot2 = (dot1 + 2 * dot(w, prod_w)) / zw
        dot3 = dot1 - dot2 * z
        prod_u .*= tempu1
        @. prod_u += dot3 * α
        prod_u ./= u
        @. prod_w += dot2 * w
    end

    return prod
end

function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::GeneralizedPower,
)
    @assert cone.grad_updated
    u_idxs = cone.u_idxs
    w_idxs = cone.w_idxs
    α = cone.α
    @views begin
        w = cone.point[w_idxs]
        u = cone.point[u_idxs]
        gw = cone.grad[w_idxs]
        gu = cone.grad[u_idxs]
    end
    z = cone.z
    zw = cone.zw
    w2 = cone.w2
    gww = dot(gw, w)
    guiα = cone.tempu1
    uiα = cone.tempu2
    @. guiα = α / gu
    @. uiα = α / u
    k2 = -dot(uiα, guiα)
    # equals (1 + w2 / z) / 2 - k2 * gww, without its cancellation near the boundary
    sα = sum(α_i / (1 + α_i * cone.zwzwi) for α_i in α)
    k1 = ((zw / z) / 2 + gww * sα) / cone.zwzwi
    k3 = zw * (-k2 * (gww + 2) + k1) / (z + w2)
    # where w2 > zw (gww > 2), cancel against the gradient (q = t = 1 for arr = g) before
    # dividing by k1; elsewhere the direct form is accurate, and t can overflow as w → 0
    near_boundary = (w2 > zw)

    @inbounds for j in 1:size(arr, 2)
        @views begin
            p = arr[u_idxs, j]
            r = arr[w_idxs, j]
            prod_u = prod[u_idxs, j]
            prod_w = prod[w_idxs, j]
        end
        dot_wr = dot(r, w)
        if near_boundary
            t = dot_wr / gww
            @. prod_u = p / gu
            d = sum(α_i * (q_i - t) for (α_i, q_i) in zip(α, prod_u)) / k1
            @. prod_w = zw * r / 2 - w * (2 * t + d)
            @. prod_u = guiα * (gww * d) - u * prod_u
        else
            dot_pu = dot(guiα, p)
            @. prod_w = zw * r / 2 - w * (k3 * dot_wr + dot_pu) / k1
            @. prod_u = p * u / -gu - guiα * (-gww * dot_pu + dot_wr) / k1
        end
    end

    return prod
end

use_sqrt_hess_oracles(::Int, cone::GeneralizedPower) = true

# with A = p ./ u, μ = α'A, r = w / m (m² = z), s = r'r, δ = 1 - s, k = (1 + s) / δ:
# (p, q)'H(p, q) = A'(Diag(d) + β (Diag(α) - αα'))A + |B^(1/2) (q / m - τ μ r)|², where
# d = 1 .+ α / k, β = k - 1/k, τ = 2 / (1 + s), B = (2 / δ) (I + 2 r r' / δ)
function _genpow_root_data(cone::GeneralizedPower{T}) where {T <: Real}
    α = cone.α
    k = cone.zwzwi
    s = cone.w2 / cone.z
    δ = cone.zw / cone.z
    d = cone.tempu1
    D = cone.tempu2
    @. d = 1 + α / k
    @. D = 1 + k * α
    (σ2, e) = variance_root_data(α, d, D)
    return (s, δ, k, d, D, σ2, e)
end

function sqrt_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::GeneralizedPower{T},
) where {T <: Real}
    @assert cone.grad_updated
    u_idxs = cone.u_idxs
    w_idxs = cone.w_idxs
    @views u = cone.point[u_idxs]
    @views w = cone.point[w_idxs]
    α = cone.α
    (s, δ, k, d, D, σ2, e) = _genpow_root_data(cone)
    σ = sqrt(σ2)
    m = sqrt(cone.z)
    cδ = δ / (1 + s)
    rtδ = sqrt(2 / δ)
    cw = 2 / (δ * (1 + sqrt(k)))

    @inbounds for j in 1:size(arr, 2)
        @views begin
            p = arr[u_idxs, j]
            q = arr[w_idxs, j]
            prod_u = prod[u_idxs, j]
            prod_w = prod[w_idxs, j]
        end
        (μ, μ_lo, r) = _quotient_dot2!(prod_u, α, p, u)
        μ_lo -= μ * e
        variance_root_prod!(prod_u, prod_u, (μ, μ_lo), d, D, σ)
        # q - τ μ w with 1 - τ = -δ / (1 + s), without rounding τ or μ near 1
        @. prod_w = ((fma(-μ, w, q) - (μ_lo + r) * w) - cδ * μ * w) / m
        wt = cw * (dot(w, prod_w) / m)
        @. prod_w = rtδ * (prod_w + wt * (w / m))
    end

    return prod
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::GeneralizedPower{T},
) where {T <: Real}
    @assert cone.grad_updated
    u_idxs = cone.u_idxs
    w_idxs = cone.w_idxs
    @views u = cone.point[u_idxs]
    @views w = cone.point[w_idxs]
    α = cone.α
    (s, δ, k, d, D, σ2, _) = _genpow_root_data(cone)
    σ = sqrt(σ2)
    τ = 2 / (1 + s)
    rk = sqrt(k)
    mδ = sqrt(cone.z) * sqrt(δ / 2)
    K = 2 * rk / ((1 + s) * (1 + rk))
    rw = sqrt(cone.w2)

    @inbounds for j in 1:size(arr, 2)
        @views begin
            b = arr[u_idxs, j]
            c = arr[w_idxs, j]
            prod_u = prod[u_idxs, j]
            prod_w = prod[w_idxs, j]
        end
        # sums of arr, read before prod overwrites it: Σ (u .* b + τ α w'c) =
        # x'(b, c) + δ / (1 + s) w'c, with x'(b, c) compensated
        wc = dot(w, c)
        @views sumb = first(_dot2(cone.point, arr[:, j])) + δ / (1 + s) * wc
        @. prod_u = u * b + τ * α * wc
        variance_root_inv_adj!(prod_u, prod_u, sumb, α, d, D, σ)
        # m B^(-1/2) c, with the part of c across w as a residual, exactly zero if n = 1
        if iszero(rw)
            @. prod_w = mδ / rk * c
        else
            ŵc = _bsum((w_i, c_i) -> w_i / rw * c_i, w, c)
            @. prod_w = mδ * (c / rk + K * s * (c - w / rw * ŵc))
        end
    end

    return prod
end

# with ρ = w / √z, δ = 1 - ‖ρ‖² = zw / z and μ = α'(p ./ u), the barrier is -log(δ) plus
# logarithms of u, and ρ has the derivative ρ' = (r - μ w) / √z along (p, r); the terms below
# are products of ratios to √δ, which are bounded for directions of unit local norm, so that
# large terms do not cancel near the boundary
function dder3(cone::GeneralizedPower, dir::AbstractVector)
    @assert cone.grad_updated
    (u_idxs, w_idxs) = (cone.u_idxs, cone.w_idxs)
    @views (u, w) = (cone.point[u_idxs], cone.point[w_idxs])
    dder3 = cone.dder3
    @views (u_dder3, w_dder3) = (dder3[u_idxs], dder3[w_idxs])
    α = cone.α
    rtz = sqrt(cone.z)
    δ = cone.zw / cone.z
    zwzwi = cone.zwzwi

    udu = cone.tempu1
    @views @. udu = dir[u_idxs] / u
    μ = dot(α, udu)
    # ρ' is stored in w_dder3
    @views @. w_dder3 = (dir[w_idxs] - μ * w) / rtz
    ρdρ = dot(w, w_dder3) / rtz / δ
    dρ2 = sum(abs2, w_dder3) / δ
    var = sum(α_i * abs2(udu_i - μ) for (α_i, udu_i) in zip(α, udu)) / δ
    c1 = dρ2 + abs2(2 * ρdρ - μ)
    c2 = 2 * (c1 + var) / δ

    c3 = 2 * c1 - abs2(μ) + cone.w2 / cone.z * c2
    c4 = 2 * μ * zwzwi - 4 * ρdρ / δ
    @. u_dder3 = (α * (c3 + (zwzwi * (udu - μ) + c4) * (udu - μ)) + abs2(udu)) / u
    c5 = 4 * (μ - ρdρ) / δ
    @. w_dder3 = (c5 * w_dder3 - c2 * (w / rtz)) / rtz

    return dder3
end

function pretty_name(cone::GeneralizedPower)
    return (use_dual_barrier(cone) ? "dual " : "") * "generalized power"
end
