#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Epigraph of real or complex matrix spectral norm (i.e. maximum singular value)
for a matrix (stacked column-wise) of `nrows` rows and `ncols` columns with
`nrows ≤ ncols`.

    $(FUNCTIONNAME){T, R}(nrows::Int, ncols::Int, use_dual::Bool = false)
"""
mutable struct EpiNormSpectral{T <: Real, R <: RealOrComplex{T}} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int
    d1::Int
    d2::Int
    is_complex::Bool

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
    hess_aux_updated::Bool
    inv_hess_aux_updated::Bool
    hess_fact_updated::Bool
    sqrt_hess_aux_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    hess_fact::Factorization{T}

    W_svd::SVD{R, T, Matrix{R}, Vector{T}}
    s::Vector{T}
    U::Matrix{R}
    Vt::Matrix{R}
    mu::Vector{T}
    zeta::Vector{T}
    Urzi::Matrix{R}
    mrziVt::Matrix{R}
    cu::T
    Uz::Matrix{R}
    sVt::Matrix{R}
    umzdd::Matrix{T}
    simdot::Matrix{T}
    Ah::Vector{T}
    Bh::Vector{T}
    inv_c::Vector{T}
    inv_a::Vector{T}
    inv_rad::Vector{T}
    schur::T
    rt_y::Vector{T}
    rt_x::Vector{T}
    rt_inv::Vector{T}
    rt_tan::Vector{T}
    rt_pair::Matrix{T}
    rt_u::T

    w1::Matrix{R}
    w2::Matrix{R}
    s1::Vector{T}
    s2::Vector{T}
    U1::Matrix{R}
    U2::Matrix{R}
    U3::Matrix{R}
    VVt::Matrix{R}

    function EpiNormSpectral{T, R}(
        d1::Int,
        d2::Int;
        use_dual::Bool = false,
    ) where {T <: Real, R <: RealOrComplex{T}}
        @assert 1 <= d1 <= d2
        cone = new{T, R}()
        cone.use_dual_barrier = use_dual
        cone.is_complex = (R <: Complex)
        cone.dim = 1 + vec_length(R, d1 * d2)
        cone.d1 = d1
        cone.d2 = d2
        return cone
    end
end

function reset_data(cone::EpiNormSpectral)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated =
                        cone.hess_aux_updated =
                            cone.inv_hess_aux_updated =
                                cone.sqrt_hess_aux_updated = cone.hess_fact_updated = false
    )
end

use_sqrt_hess_oracles(::Int, cone::EpiNormSpectral) = true

function setup_extra_data!(
    cone::EpiNormSpectral{T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    (d1, d2) = (cone.d1, cone.d2)
    cone.mu = zeros(T, d1)
    cone.zeta = zeros(T, d1)
    cone.Urzi = zeros(R, d1, d1)
    cone.mrziVt = zeros(R, d1, d2)
    cone.w1 = zeros(R, d1, d2)
    cone.w2 = zeros(R, d1, d2)
    cone.s1 = zeros(T, d1)
    cone.s2 = zeros(T, d1)
    cone.U1 = zeros(R, d1, d1)
    cone.U2 = zeros(R, d1, d1)
    cone.U3 = zeros(R, d1, d1)
    cone.Ah = zeros(T, d1)
    cone.Bh = zeros(T, d1)
    cone.inv_c = zeros(T, d1)
    cone.inv_a = zeros(T, d1)
    cone.inv_rad = zeros(T, d1)
    cone.rt_y = zeros(T, d1)
    cone.rt_x = zeros(T, d1)
    cone.rt_inv = zeros(T, d1)
    cone.rt_tan = zeros(T, d1)
    cone.rt_pair = zeros(T, d1, d1)
    return cone
end

get_nu(cone::EpiNormSpectral) = 1 + cone.d1

function set_initial_point!(
    arr::AbstractVector{T},
    cone::EpiNormSpectral{T},
) where {T <: Real}
    arr .= 0
    arr[1] = sqrt(T(get_nu(cone)))
    return arr
end

function update_feas(cone::EpiNormSpectral{T}) where {T <: Real}
    @assert !cone.feas_updated
    u = cone.point[1]
    cone.feas_updated = true
    cone.is_feas = false
    (u > eps(T)) || return false
    @views W = vec_copyto!(cone.w1, cone.point[2:end])

    # fast bounds:
    # spec <= frob <= spec * rtd1
    # opinf / rtd2 <= spec
    # op1 / rtd1 <= spec
    # spec <= sqrt(op1 * opinf)
    frob = norm(W, 2)
    op1 = opnorm(W, 1)
    opinf = opnorm(W, Inf)
    rtd1 = sqrt(T(cone.d1))
    rtd2 = sqrt(T(cone.d2))

    # lower bounds
    lb = max(max(frob, op1) / rtd1, opinf / rtd2)
    (u - lb > eps(T)) || return false

    # upper bounds
    ub = min(frob, sqrt(op1 * opinf))
    if u - ub < eps(T)
        # use fast Cholesky-based feasibility check, rescale W*W' by inv(u)
        Z = mul!(cone.U1, W, W', -inv(u), false)
        @inbounds for i in 1:(cone.d1)
            Z[i, i] += u
        end
        isposdef(cholesky!(Hermitian(Z, :U), check = false)) || return false
    end

    # compute SVD and final feasibility check
    cone.W_svd = svd(W, full = false) # TODO in place
    cone.is_feas = (u - maximum(cone.W_svd.S) > eps(T))

    return cone.is_feas
end

function is_dual_feas(cone::EpiNormSpectral{T}) where {T <: Real}
    u = cone.dual_point[1]
    (u > eps(T)) || return false
    @views W = vec_copyto!(cone.w1, cone.dual_point[2:end])

    # fast bounds: frob <= nuc <= frob * rtd1
    frob = norm(W, 2)
    (u - sqrt(T(cone.d1)) * frob > eps(T)) && return true
    (u - frob > eps(T)) || return false

    # final feasibility check: nuc = tr(sqrt(W*W')), rescale W*W' by inv(u)
    mul!(cone.U1, W, W', inv(u), false)
    λ = eigvals!(Hermitian(cone.U1, :U))
    return (sqrt(u) - sum(sqrt(abs(λ_i)) for λ_i in λ) > eps(T))
end

function update_grad(cone::EpiNormSpectral{T}) where {T}
    @assert cone.is_feas
    u = cone.point[1]
    U = cone.U = cone.W_svd.U
    Vt = cone.Vt = cone.W_svd.Vt
    s = cone.s = cone.W_svd.S
    mu = cone.mu
    zeta = cone.zeta
    s1 = cone.s1
    w1 = cone.w1
    U1 = cone.U1
    g = cone.grad

    @. mu = s / u
    # ζ = (u² - σ²) / (2 u) from the halves Ah, Bh of A = u - σ and B = u + σ
    @. cone.Ah = u / 2 - s / 2
    @. cone.Bh = u / 2 + s / 2
    @. zeta = 2 * cone.Ah * (cone.Bh / u)
    cone.cu = (cone.d1 - 1) / u

    # compensated, since near many tied singular values the terms are large and nearly equal
    g[1] = _add2_sum(z_i -> -inv(z_i), cone.cu, zeta)
    @. s1 = mu / zeta
    mul!(U1, U, Diagonal(s1))
    mul!(w1, U1, Vt)
    @views vec_copyto!(g[2:end], w1)

    cone.grad_updated = true
    return cone.grad
end

function update_hess_aux(cone::EpiNormSpectral)
    @assert !cone.hess_aux_updated
    @assert cone.grad_updated
    s1 = cone.s1
    s2 = cone.s2

    @. s1 = sqrt(cone.zeta)
    @. s2 = cone.mu / s1
    mul!(cone.mrziVt, Diagonal(s2), cone.Vt)
    @. s2 = inv(s1)
    mul!(cone.Urzi, cone.U, Diagonal(s2))

    return cone.hess_aux_updated = true
end

function update_hess(cone::EpiNormSpectral{T, R}) where {T, R}
    cone.hess_aux_updated || update_hess_aux(cone)
    isdefined(cone, :hess) || alloc_hess!(cone)
    d1 = cone.d1
    d2 = cone.d2
    isdefined(cone, :VVt) || (cone.VVt = zeros(R, d2, d2))
    u = cone.point[1]
    zeta = cone.zeta
    Urzi = cone.Urzi
    mrziVt = cone.mrziVt
    s1 = cone.s1
    w1 = cone.w1
    U1 = cone.U1
    H = cone.hess.data

    # u, u
    ui = inv(u)
    H[1, 1] = sum((inv(z_i) - ui) / z_i for z_i in zeta) - cone.cu / u

    # u, w
    @. s1 = -inv(zeta)
    mul!(U1, Urzi, Diagonal(s1))
    mul!(w1, U1, mrziVt)
    @views vec_copyto!(H[1, 2:end], w1)

    # w, w
    Zi = mul!(U1, Urzi, Urzi')
    ZiW = mul!(w1, Urzi, mrziVt)
    WZiWI = mul!(cone.VVt, mrziVt', mrziVt, T(0.5), false)
    @inbounds for i in 1:d2
        WZiWI[i, i] += ui
    end

    idx_incr = (cone.is_complex ? 2 : 1)
    for i in 1:d2, j in 1:d1
        c_idx = r_idx = 2 + idx_incr * ((i - 1) * d1 + j - 1)
        @inbounds for k in i:d2
            ZiWjk = T(0.5) * ZiW[j, k]
            WZiWIik = WZiWI[i, k]
            lstart = (i == k ? j : 1)
            @inbounds for l in lstart:d1
                term1 = Zi[l, j] * WZiWIik
                term2 = ZiW[l, i] * ZiWjk
                spectral_kron_element!(H, r_idx, c_idx, term1, term2)
                c_idx += idx_incr
            end
        end
    end

    cone.hess_updated = true
    return cone.hess
end

# this form, not the rotated block form that inv_hess_prod! inverts: that is as accurate at
# random points, but stops more tight-tolerance primal-barrier solves short of Optimal
function hess_prod!(
    prod::AbstractVecOrMat{T},
    arr::AbstractVecOrMat{T},
    cone::EpiNormSpectral{T},
) where {T}
    cone.hess_aux_updated || update_hess_aux(cone)
    d1 = cone.d1
    u = cone.point[1]
    zeta = cone.zeta
    Urzi = cone.Urzi
    mrziVt = cone.mrziVt
    r = w1 = cone.w1
    simU = w2 = cone.w2
    sim = cone.U1
    S1 = cone.U2
    @views S1diag = S1[diagind(S1)]

    @inbounds for j in 1:size(prod, 2)
        p = arr[1, j]
        @views vec_copyto!(r, arr[2:end, j])

        pui = p / u
        mul!(simU, Urzi', r)
        mul!(sim, simU, mrziVt')
        @. S1 = T(0.5) * (sim + sim')
        @. S1diag -= p / zeta

        prod[1, j] = -sum((pui + real(S1[i, i])) / zeta[i] for i in 1:d1) - cone.cu * pui

        mul!(w2, Hermitian(S1, :U), mrziVt, true, inv(u))
        mul!(w1, Urzi, w2)
        @views vec_copyto!(prod[2:end, j], w1)
    end

    return prod
end

function update_inv_hess_aux(cone::EpiNormSpectral{T}) where {T}
    @assert !cone.inv_hess_aux_updated
    @assert cone.grad_updated
    u = cone.point[1]
    s = cone.s

    schur = one(T)
    @inbounds for i in 1:(cone.d1)
        (cone.inv_c[i], cone.inv_a[i], cone.inv_rad[i], h) =
            _norm_inv_entry(cone.Ah[i], cone.Bh[i], s[i], u)
        schur += h
    end
    cone.schur = schur

    return cone.inv_hess_aux_updated = true
end

function update_inv_hess(cone::EpiNormSpectral{T, R}) where {T, R}
    @assert cone.grad_updated
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    if !isdefined(cone, :Uz)
        (d1, d2) = (cone.d1, cone.d2)
        cone.Uz = zeros(R, d1, d1)
        cone.sVt = zeros(R, d1, d2)
        cone.umzdd = zeros(T, d1, d1)
        cone.simdot = zeros(T, d1, d1)
    end
    u = cone.point[1]
    s = cone.s
    zeta = cone.zeta
    umzdd = cone.umzdd
    simdot = cone.simdot

    mul!(cone.sVt, Diagonal(s), cone.Vt)
    mul!(cone.Uz, cone.U, Diagonal(zeta))

    Zu = -cone.cu + sum(inv, u - z_i for z_i in zeta)

    # umzdd = 0.5 * (u .+ mu * s')
    # simdot = zeta ./ (u .- mu * s')
    @inbounds for j in 1:(cone.d1)
        mu_j = cone.mu[j]
        z_j = zeta[j]
        for i in 1:(j - 1)
            mus_ij = mu_j * s[i]
            umzdd[i, j] = umzdd[j, i] = T(0.5) * (u + mus_ij)
            umus_ij = u - mus_ij
            simdot[i, j] = zeta[i] / umus_ij
            simdot[j, i] = z_j / umus_ij
        end
        umzdd[j, j] = u - z_j
        simdot[j, j] = T(0.5)
    end

    d1 = cone.d1
    d2 = cone.d2
    U = cone.U
    Uz = cone.Uz
    sVt = cone.sVt
    s1 = cone.s1
    w1 = cone.w1
    w2 = cone.w2
    U1 = cone.U1
    U2 = cone.U2
    Hi = cone.inv_hess.data

    # u, u
    hiuu = Hi[1, 1] = u / Zu

    # w, w
    Ut = copyto!(cone.U3, U')
    c_idx = 2
    @inbounds for j in 1:d2, i in 1:d1
        @views U_i = Ut[:, i]
        @views @. U1 = U_i * sVt[:, j]' / umzdd * cone.simdot

        @. U2 = U1 + U1'
        mul!(w2, U2, sVt, -1, false)
        @. @views w2[:, j] += u * U_i
        mul!(w1, Uz, w2)
        @views vec_copyto!(Hi[2:end, c_idx], w1)
        c_idx += 1

        if cone.is_complex
            U1 .*= im
            @. U2 = U1 + U1'
            mul!(w2, U2, sVt, -1, false)
            @. @views w2[:, j] += u * im * U_i
            mul!(w1, Uz, w2)
            @views vec_copyto!(Hi[2:end, c_idx], w1)
            c_idx += 1
        end
    end

    # u, w and w, w
    rthiuu = sqrt(hiuu)
    @inbounds for i in 1:d1
        s1[i] = rthiuu / umzdd[i, i]
    end
    mul!(U1, U, Diagonal(s1))
    mul!(w1, U1, sVt)
    @views Hiuwvec = Hi[1, 2:end]
    vec_copyto!(Hiuwvec, w1)
    @views mul!(Hi[2:end, 2:end], Hiuwvec, Hiuwvec', true, true)
    Hiuwvec .*= rthiuu

    cone.inv_hess_updated = true
    return cone.inv_hess
end

# with the thin SVD W = U Diagonal(σ) V', Y = Uᴴ Ẇ and X = Y V, the Hessian's quadratic form
# is the norm cone kernel's on the first entry and the real diagonal of X (see _norm_diag!),
# weights the imaginary diagonal and the rows of Y - X V' by 2 / (Aᵢ Bᵢ), and per pair
# i < j, with a = Xᵢⱼ and b = conj(Xⱼᵢ), is P |a + b|² + M |a - b|² for
# P = (1 / (Aᵢ Aⱼ) + 1 / (Bᵢ Bⱼ)) / 2 and M = (1 / (Aᵢ Bⱼ) + 1 / (Bᵢ Aⱼ)) / 2; this inverts
# each block, then rotates back
function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormSpectral,
)
    cone.sqrt_hess_aux_updated || update_sqrt_hess_aux(cone)
    return _rect_apply!(prod, arr, cone, 1)
end

# the roots' scales, and the pair weights √P above and √M below the diagonal
function update_sqrt_hess_aux(cone::EpiNormSpectral{T}) where {T}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    @assert !cone.sqrt_hess_aux_updated
    Ah = cone.Ah
    Bh = cone.Bh
    rt2i = inv(sqrt(T(2)))
    @inbounds for j in 1:(cone.d1)
        (cone.rt_y[j], cone.rt_x[j], cone.rt_inv[j], cone.rt_tan[j]) =
            _norm_root_entry(Ah[j], Bh[j])
        for i in 1:(j - 1)
            cone.rt_pair[i, j] = rt2i * _norm_pair(Ah[i], Bh[i], Ah[j], Bh[j])
            cone.rt_pair[j, i] = rt2i * _norm_pair(Bh[i], Ah[i], Ah[j], Bh[j])
        end
    end
    cone.rt_u = sqrt(cone.schur)
    return cone.sqrt_hess_aux_updated = true
end

# H = S' S, where S maps Ẇ to the first entry and K(X) V' + D (Y - X V') with
# D = Diagonal(1 ./ rt_tan): K maps the diagonal as in _norm_diag! (imaginary parts by D)
# and each pair (a, b) to √P (a + b) at (i, j) and √M (a - b) at (j, i)
function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormSpectral,
)
    cone.sqrt_hess_aux_updated || update_sqrt_hess_aux(cone)
    return _rect_apply!(prod, arr, cone, 2)
end

# S⁻ᵀ, with the same output basis as S
function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormSpectral,
)
    cone.sqrt_hess_aux_updated || update_sqrt_hess_aux(cone)
    return _rect_apply!(prod, arr, cone, 3)
end

# mode 1: H⁻¹, 2: S, 3: S⁻ᵀ; H⁻¹ rotates back by U
function _rect_apply!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormSpectral{T},
    mode::Int,
) where {T}
    @assert size(prod, 1) == size(arr, 1) == cone.dim && size(prod, 2) == size(arr, 2)
    U = cone.W_svd.U
    Vt = cone.W_svd.Vt
    rt_pair = cone.rt_pair
    r = cone.w1
    Y = cone.w2
    X = cone.U1

    @inbounds for j in axes(arr, 2)
        @views vec_copyto!(r, arr[2:end, j])
        mul!(Y, U', r)
        mul!(X, Y, Vt')
        mul!(Y, X, Vt, -1, true)
        for l in axes(Y, 2), k in axes(Y, 1)
            Y[k, l] *= _rect_weight(cone, k, mode)
        end
        prod[1, j] = _norm_diag!(X, arr[1, j], cone, mode)
        for l in 1:(cone.d1)
            X[l, l] = _with_imag(X[l, l], _rect_weight(cone, l, mode))
            for k in 1:(l - 1)
                (a, b) = (X[k, l], conj(X[l, k]))
                (p, m) = (rt_pair[k, l], rt_pair[l, k])
                if mode == 1
                    (x, y) = ((a + b) / p / p / 4, (a - b) / m / m / 4)
                    (X[k, l], X[l, k]) = (x + y, conj(x - y))
                elseif mode == 2
                    (X[k, l], X[l, k]) = (p * (a + b), m * (a - b))
                else
                    (X[k, l], X[l, k]) = ((a + b) / (2 * p), (a - b) / (2 * m))
                end
            end
        end
        mul!(Y, X, Vt, true, true)
        @views vec_copyto!(prod[2:end, j], (mode == 1 ? mul!(r, U, Y) : Y))
    end

    return prod
end

# the weight of row k off the pairs: A B / 2 for H⁻¹, and the square roots √(2 / (A B))
# for S and √(A B / 2) for S⁻ᵀ
function _rect_weight(cone::EpiNormSpectral, k::Int, mode::Int)
    t = cone.rt_tan[k]
    return (
        if mode == 1
            2 * cone.Ah[k] * cone.Bh[k]
        elseif mode == 2
            inv(t)
        else
            t
        end
    )
end

function dder3(cone::EpiNormSpectral{T}, dir::AbstractVector{T}) where {T}
    cone.hess_aux_updated || update_hess_aux(cone)
    u = cone.point[1]
    zeta = cone.zeta
    Urzi = cone.Urzi
    mrziVt = cone.mrziVt
    r = w1 = cone.w1
    simU = w2 = cone.w2
    sim = cone.U1
    S1 = cone.U2
    S2 = cone.U3
    @views S1diag = S1[diagind(S1)]
    @views S2diag = S2[diagind(S2)]
    dder3 = cone.dder3

    p = dir[1]
    @views vec_copyto!(r, dir[2:end])

    pui = p / u
    mul!(simU, Urzi', r)
    mul!(sim, simU, mrziVt')
    @. S1 = T(-0.5) * (sim + sim')
    @. S1diag += p / zeta

    mul!(S2, simU, simU', T(-0.5) / u, false)
    @. S2diag += T(0.5) * p / zeta * pui
    mul!(S2, Hermitian(S1, :U), S1, -1, true)

    @inbounds dder3[1] =
        -sum((real(S1[i, i]) * pui + real(S2[i, i])) / zeta[i] for i in 1:(cone.d1)) -
        cone.cu * abs2(pui)

    mul!(w1, Hermitian(S2, :U), mrziVt)
    mul!(w1, Hermitian(S1, :U), simU, inv(u), true)
    mul!(w2, Urzi, w1)
    @views vec_copyto!(dder3[2:end], w2)

    return dder3
end

function pretty_name(cone::EpiNormSpectral)
    realorcomplex = cone.is_complex ? "complex " : "real "
    primalordual = use_dual_barrier(cone) ? "trace norm" : "spectral norm"
    return realorcomplex * primalordual
end
