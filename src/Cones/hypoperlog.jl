#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Hypograph of perspective function of sum-log cone of dimension `dim`.

    $(FUNCTIONNAME){T}(dim::Int; use_dual::Bool = false)
"""
mutable struct HypoPerLog{T <: Real} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int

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

    ϕ::T
    ζ::T
    tempw::Vector{T}

    function HypoPerLog{T}(dim::Int; use_dual::Bool = false) where {T <: Real}
        @assert dim >= 3
        cone = new{T}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        return cone
    end
end

function setup_extra_data!(cone::HypoPerLog{T}) where {T <: Real}
    d = cone.dim - 2
    cone.tempw = zeros(T, d)
    return cone
end

get_nu(cone::HypoPerLog) = cone.dim

function set_initial_point!(arr::AbstractVector, cone::HypoPerLog{T}) where {T <: Real}
    (arr[1], arr[2], w) = get_central_ray_hypoperlog(T(cone.dim - 2))
    @views arr[3:end] .= w
    return arr
end

function update_feas(cone::HypoPerLog{T}) where {T <: Real}
    @assert !cone.feas_updated
    v = cone.point[2]
    @views w = cone.point[3:end]

    if v > 0 && all(>(0), w)
        u = cone.point[1]
        cone.ϕ = _add2_sum(w_i -> log(w_i / v), zero(T), w)
        cone.ζ = v * cone.ϕ - u
        cone.is_feas = (cone.ζ > 0)
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::HypoPerLog)
    u = cone.dual_point[1]
    @views w = cone.dual_point[3:end]

    if all(>(0), w) && u < 0
        v = cone.dual_point[2]
        sumlog = sum(log(w_i / -u) for w_i in w)
        return (v - u * (sumlog + length(w)) > 0)
    end

    return false
end

function update_grad(cone::HypoPerLog)
    @assert cone.is_feas
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    ζ = cone.ζ
    g = cone.grad

    g[1] = inv(ζ)
    g[2] = -(cone.ϕ - d) / ζ - inv(v)
    vζi1 = -1 - v / ζ
    @. g[3:end] = vζi1 / w

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::HypoPerLog)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    v = cone.point[2]
    @views w = cone.point[3:end]
    H = cone.hess.data
    ζ = cone.ζ
    d = length(w)
    σζi = (cone.ϕ - d) / ζ
    vζi = v / ζ

    # u, v
    H[1, 1] = ζ^-2
    H[1, 2] = -σζi / ζ
    H[2, 2] = v^-2 + abs2(σζi) + d / (ζ * v)

    # u, v, w
    vζi2 = -vζi / ζ
    c1 = ((cone.ϕ - d) * vζi - 1) / ζ
    @. H[1, 3:end] = vζi2 / w
    @. H[2, 3:end] = c1 / w

    # w, w
    @inbounds for j in eachindex(w)
        j2 = 2 + j
        wj = w[j]
        c2 = vζi / wj
        for i in 1:(j - 1)
            H[2 + i, j2] = vζi / w[i] * c2
        end
        H[j2, j2] = (c2 + c2 * vζi + inv(wj)) / wj
    end

    cone.hess_updated = true
    return cone.hess
end

has_hess_terms(::HypoPerLog) = true

# E[1] = ζ⁻² / e and E[2] = f * v⁻² have to satisfy f = e + ζ⁻¹ v (2 ϕ - d) for two terms, which
# are the multiples of (ζ⁻¹, e / v, 0) and (0, h / v, w⁻¹). With this e, both e and f are at least 1
# and grow like ζ⁻¹ near the boundary, where the smaller pivot of the two added rows then decreases
# like ζ. With the smallest e >= 1 that has f >= 1, it would decrease like ζ² for H or its inverse
function hess_terms!(
    E::AbstractVector{T},
    x1::AbstractVector{T},
    x2::AbstractVector{T},
    cone::HypoPerLog{T},
) where {T <: Real}
    @assert cone.grad_updated
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    (ζ, ϕ) = (cone.ζ, cone.ϕ)
    vζi = v / ζ
    e = 1 + 2 * vζi * (d + abs(ϕ))
    f = 1 + vζi * (d + 4 * max(ϕ, zero(T)))
    h = d + ϕ + 2 * abs(ϕ)

    E[1] = inv(e) / ζ / ζ
    E[2] = f / v / v
    @views @. E[3:end] = -cone.grad[3:end] / w

    # subtract the multiple p of the first vector from the second, and divide by the norms r1, r2
    p = h / (e + f)
    r1 = sqrt(e * (1 + e / f))
    r2 = sqrt(h * p + d / (1 + vζi))
    x1 .= 0
    x1[1] = inv(ζ) / r1
    x1[2] = e / v / r1
    x2[1] = -p / ζ / r2
    x2[2] = p * f / v / r2
    @views @. x2[3:end] = inv(w) / r2

    q = 1 - vζi * p
    a = (1 + e / f) * (e * abs2(q) - 1)
    return (a, -vζi * r1 * r2 * q, abs2(vζi * r2), e / f * (1 + d * vζi / (1 + vζi)))
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::HypoPerLog)
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    ζ = cone.ζ
    σ = cone.ϕ - d
    vζi1 = (v + ζ) / ζ
    rwi = cone.tempw

    @inbounds for j in 1:size(arr, 2)
        p = arr[1, j]
        q = arr[2, j]
        @. @views rwi = arr[3:end, j] / w

        qζi = q / ζ
        c1 = sum(rwi) / ζ
        # ∇ϕ[r] = v * c1
        c2 = (v * c1 - p / ζ + σ * qζi) / ζ
        c3 = c2 * v - qζi

        prod[1, j] = -c2
        prod[2, j] = c2 * σ - c1 + (qζi * d + q / v) / v
        @. prod[3:end, j] = (c3 + vζi1 * rwi) / w
    end

    return prod
end

function update_inv_hess(cone::HypoPerLog)
    @assert cone.grad_updated
    @assert !cone.inv_hess_updated
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    Hi = cone.inv_hess.data
    ζ = cone.ζ
    ϕ = cone.ϕ
    ζv = ζ + v
    ζζvi = ζ / ζv
    c1 = v / (ζv + d * v) * v
    c2 = c1 / ζv

    # u, v
    Hi12 = Hi[1, 2] = c1 * (ζv * ϕ - d * ζ)
    Hi[1, 1] = ζζvi * d * v^2 + ζ^2 + (ϕ - ζζvi * d) * Hi12
    Hi[2, 2] = c1 * ζv

    # u, v, w
    c3 = (v * ζ + Hi12) / ζv
    @. Hi[1, 3:end] = c3 * w
    @. Hi[2, 3:end] = c1 * w

    # w, w
    @inbounds for j in eachindex(w)
        j2 = 2 + j
        wj = w[j]
        c4 = c2 * wj
        for i in 1:j
            Hi[2 + i, j2] = c4 * w[i]
        end
        Hi[j2, j2] += wj * ζζvi * wj
    end

    cone.inv_hess_updated = true
    return cone.inv_hess
end

# the u entry ζ² p + (ϕ - d) c2 + v t of the inverse Hessian product, where t is the trace
# of the computed (v, W) block; fused so that neither product ζ (ζ p) nor (ϕ - d) c2 is
# rounded before it is added
hypoperlog_u_entry(ζ, p, ϕd, c2, vt) = fma(ζ, ζ * p, fma(ϕd, c2, vt))

function inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::HypoPerLog)
    @assert cone.grad_updated
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    ζ = cone.ζ
    ϕ = cone.ϕ
    ζv = ζ + v
    ζζvi = ζ / ζv
    c1 = ζv / v + d
    rw = cone.tempw

    @inbounds for j in 1:size(arr, 2)
        p = arr[1, j]
        q = arr[2, j]
        @. @views rw = arr[3:end, j] * w

        c2 = v * (ζv * (ϕ * p + q) - d * ζ * p + sum(rw)) / c1
        c3 = (c2 + ζ * v * p) / ζv
        @. prod[3:end, j] = (c3 + ζζvi * rw) * w
        prod[2, j] = c2
        # c2 and the first entry share the products rᵢ wᵢ, and the first entry sums the
        # block entries c3 + ζ / (ζ + v) rᵢ wᵢ, so the terms of size v / ζ cancel within
        # each entry before the sum
        trY = sum(i -> c3 + ζζvi * rw[i], eachindex(rw))
        prod[1, j] = hypoperlog_u_entry(ζ, p, ϕ - d, c2, v * trY)
    end

    return prod
end

# the scalars sqrt(ζ / (ζ + v)) and sqrt(k) of the sum-log and log-determinant roots, where
# k = (1 + d v / (ζ + v)) / v² is formed so that neither square root overflows
function hypoperlog_root_scalars(ζ::T, v::T, d::Int) where {T <: Real}
    ζv = ζ + v
    return (sqrt(ζ / ζv), sqrt(1 + d * (v / ζv)) / v)
end

# H = S'S and H⁻¹ = L L' for S = L⁻¹ and, with t = r .+ p v ./ w and a = ζ / (ζ + v),
# L' (p, q, r) = (-ζ p, (q + (ϕ - d) p + w't / (ζ + v)) / sqrt(k), sqrt(a) w .* t)
# S (p, q, r) = ((v Σ r ./ w + (ϕ - d) q - p) / ζ, sqrt(k) q, (r ./ w .- q / (ζ + v)) / sqrt(a));
# t is formed with one rounding, so it keeps what is left where r cancels p v ./ w
use_sqrt_hess_oracles(::Int, cone::HypoPerLog) = true

function sqrt_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::HypoPerLog)
    @assert cone.grad_updated
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    ζ = cone.ζ
    σ = cone.ϕ - d
    ζvi = inv(ζ + v)
    (rta, rtk) = hypoperlog_root_scalars(ζ, v, d)
    rwi = cone.tempw

    @inbounds for j in 1:size(arr, 2)
        q = arr[2, j]
        @. @views rwi = arr[3:end, j] / w
        prod[1, j] = (v * sum(rwi) + σ * q - arr[1, j]) / ζ
        prod[2, j] = rtk * q
        @. prod[3:end, j] = fma(-q, ζvi, rwi) / rta
    end

    return prod
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::HypoPerLog,
)
    @assert cone.grad_updated
    v = cone.point[2]
    @views w = cone.point[3:end]
    d = length(w)
    ζ = cone.ζ
    σ = cone.ϕ - d
    ζv = ζ + v
    (rta, rtk) = hypoperlog_root_scalars(ζ, v, d)
    t = cone.tempw

    @inbounds for j in 1:size(arr, 2)
        p = arr[1, j]
        @. @views t = fma(p, v / w, arr[3:end, j])
        prod[1, j] = -ζ * p
        prod[2, j] = (fma(σ, p, arr[2, j]) + sum(i -> w[i] / ζv * t[i], eachindex(t))) / rtk
        @. prod[3:end, j] = (rta * w) * t
    end

    return prod
end

function dder3(cone::HypoPerLog{T}, dir::AbstractVector{T}) where {T <: Real}
    @assert cone.grad_updated
    v = cone.point[2]
    @views w = cone.point[3:end]
    dder3 = cone.dder3
    p = dir[1]
    q = dir[2]
    ζ = cone.ζ
    d = length(w)
    σ = cone.ϕ - d
    viq = q / v
    vζi1 = (v + ζ) / ζ
    rwi = cone.tempw

    @. @views rwi = dir[3:end] / w
    tr1 = sum(rwi)
    tr2 = sum(abs2, rwi)

    χ = (-p + σ * q + tr1 * v) / ζ
    c1 = (viq * (2 * tr1 - viq * d) - tr2) / (2 * ζ)
    c2 = (abs2(χ) - v * c1) / ζ
    c3 = -q * χ / ζ
    c4 = (χ * v - q) / ζ
    c5 = c3 + c2 * v

    dder3[1] = -c2
    dder3[2] = c2 * σ + (abs2(viq) - d * c3 - c4 * tr1) / v - tr2 / ζ - c1
    @. dder3[3:end] = (c5 + rwi * (c4 + vζi1 * rwi)) / w

    return dder3
end

# r = -d * u / v is the unique root in (1, 6) of the increasing, concave residual f below;
# in exact arithmetic each Newton step from r = 1 at least squares the relative error, so
# ceil(log2(precision)) + 2 steps suffice, and every r >= 1 maps to an interior point
function get_central_ray_hypoperlog(d::T) where {T <: AbstractFloat}
    h = inv(d)
    r = one(T)
    tol = sqrt(eps(T))
    for _ in 1:(ceil(Int, log2(precision(T))) + 2)
        a = 1 + h * r
        p = a^2 + r
        f = h^2 * r - inv(r) + log(p / 2) - 1
        df = h^2 + inv(r)^2 + (1 + 2 * h * a) / p
        step = f / df
        r -= step
        if abs(step) <= tol * r
            break
        end
    end
    v = sqrt(2 / (1 + r + (h * r)^2))
    u = -h * r * v
    return (u, v, sqrt(1 - u * v))
end

pretty_name(cone::HypoPerLog) = (use_dual_barrier(cone) ? "dual " : "") * "sum-log"
