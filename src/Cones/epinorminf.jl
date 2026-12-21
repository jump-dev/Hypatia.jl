#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Epigraph of real or complex infinity norm cone of dimension `dim`.

    $(FUNCTIONNAME){T, R}(dim::Int, use_dual::Bool = false)
"""
mutable struct EpiNormInf{T <: Real, R <: RealOrComplex{T}} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int
    d::Int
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
    inv_hess_aux_updated::Bool
    sqrt_hess_aux_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, SparseMatrixCSC{T, Int}}
    inv_hess::Symmetric{T, Matrix{T}}

    w::Vector{R}
    phase::Vector{R}
    phase_lo::Vector{R}
    absw::Vector{T}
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
    rt_u::T

    function EpiNormInf{T, R}(
        dim::Int;
        use_dual::Bool = false,
    ) where {T <: Real, R <: RealOrComplex{T}}
        @assert dim >= 2
        cone = new{T, R}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        cone.is_complex = (R <: Complex)
        @assert !cone.is_complex || iseven(dim - 1)
        cone.d = (cone.is_complex ? div(dim - 1, 2) : dim - 1)
        return cone
    end
end

function reset_data(cone::EpiNormInf)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.inv_hess_updated =
                        cone.inv_hess_aux_updated = cone.sqrt_hess_aux_updated = false
    )
end

use_sqrt_hess_oracles(::Int, cone::EpiNormInf) = true

function setup_extra_data!(cone::EpiNormInf{T, R}) where {T <: Real, R <: RealOrComplex{T}}
    d = cone.d
    cone.w = zeros(R, d)
    cone.phase = ones(R, d)
    cone.absw = zeros(T, d)
    cone.Ah = zeros(T, d)
    cone.Bh = zeros(T, d)
    cone.inv_c = zeros(T, d)
    cone.inv_a = zeros(T, d)
    cone.inv_rad = zeros(T, d)
    cone.rt_y = zeros(T, d)
    cone.rt_x = zeros(T, d)
    cone.rt_inv = zeros(T, d)
    if cone.is_complex
        cone.phase_lo = zeros(R, d)
        cone.rt_tan = zeros(T, d)
    end
    return cone
end

get_nu(cone::EpiNormInf) = 1 + cone.d

function set_initial_point!(arr::AbstractVector{T}, cone::EpiNormInf{T}) where {T <: Real}
    arr .= 0
    arr[1] = sqrt(T(get_nu(cone)))
    return arr
end

# the barrier is -Σ log(A B) + (d - 1) log u with A = u - |wᵢ| and B = u + |wᵢ|, formed as
# halves Ah and Bh so that B cannot overflow
function update_feas(cone::EpiNormInf{T}) where {T}
    @assert !cone.feas_updated
    u = cone.point[1]

    if isfinite(u) && u > eps(T)
        @views vec_copyto!(cone.w, cone.point[2:end])
        _set_halves!(cone, u)
        cone.is_feas = (2 * minimum(cone.Ah) > eps(T))
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function _set_halves!(cone::EpiNormInf{T, T}, u::T) where {T <: Real}
    @inbounds for i in 1:(cone.d)
        a = cone.absw[i] = abs(cone.w[i])
        cone.phase[i] = (iszero(a) ? one(T) : sign(cone.w[i]))
        cone.Ah[i] = u / 2 - a / 2
        cone.Bh[i] = u / 2 + a / 2
    end
    return
end

# |w| ≈ a + lo for the rounded modulus a, with the rounded phase e = w / a and a correction
# δ such that w ≈ (a + lo) (e + δ) and |e + δ| ≈ 1; see _set_halves!
function _modulus2(w::Complex{T}) where {T <: Real}
    a = abs(w)
    (floatmin(T) <= a < Inf) || return (a, zero(T), one(Complex{T}), zero(Complex{T}))
    e = w / a
    (er, ei) = reim(e)
    δ = Complex(fma(-er, a, real(w)), fma(-ei, a, imag(w))) / a
    (p, q) = (er * er, ei * ei)
    (s, err) = _two_sum(p, q)
    n = (s - 1) + (err + (fma(er, er, -p) + fma(ei, ei, -q)))
    m = n / 2 + (er * real(δ) + ei * imag(δ))
    return (a, a * m, e, δ - e * m)
end

# for complex w, the modulus a = |w| and phase e = w / a are rounded; their low parts follow
# from the phase's remainder δ = (w - a e) / a, exact up to one rounding by fma, as
# |w| = a |e + δ| with |e|² - 1 formed exactly (the pair sum of the squares is near 1); an
# entry below floatmin, whose rounded modulus may be far from |w|, takes the unit phase of a
# zero entry, as its Hessian block is isotropic up to a relative O(|w| / u)
function _set_halves!(cone::EpiNormInf{T, Complex{T}}, u::T) where {T <: Real}
    @inbounds for i in 1:(cone.d)
        (a, lo, e, δ) = _modulus2(cone.w[i])
        cone.absw[i] = a
        cone.phase[i] = e
        cone.phase_lo[i] = δ
        cone.Ah[i] = (u / 2 - a / 2) - lo / 2
        cone.Bh[i] = u / 2 + a / 2
    end
    return
end

function is_dual_feas(cone::EpiNormInf{T}) where {T}
    dp = cone.dual_point
    u = dp[1]
    if u > eps(T)
        # compensated, since near many binding entries the terms are large and nearly equal
        if cone.is_complex
            # with each modulus's low part, which rounding the moduli would lose
            (margin, c) = (u, zero(T))
            @inbounds for i in 1:(cone.d)
                (a, lo) = _modulus2(Complex(dp[2i], dp[2i + 1]))
                (margin, c) = _add2(margin, c, -a, -lo)
            end
            margin += c
        else
            margin = _add2_sum(i -> -abs(dp[1 + i]), u, 1:(cone.d))
        end
        return (margin > eps(T))
    end
    return false
end

# One real coordinate or a consecutive real-imaginary pair per tail entry.
Base.@propagate_inbounds function _inf_read(::Type{R}, arr, i, j) where {R}
    if R <: Complex
        return R(arr[2i, j], arr[2i + 1, j])
    end
    return arr[i + 1, j]
end

Base.@propagate_inbounds function _inf_write!(::Type{R}, arr, i, j, v) where {R}
    if R <: Complex
        arr[2i, j], arr[2i + 1, j] = reim(v)
    else
        arr[i + 1, j] = v
    end
    return
end

# every oracle works per tail entry in the frame of its phase eᵢ, with ρ and τ the parts of a
# direction rᵢ along and across eᵢ
function update_grad(cone::EpiNormInf{T, R}) where {T, R}
    @assert cone.is_feas
    u = cone.point[1]
    g = cone.grad
    # compensated, since near many binding entries the terms are large and nearly equal
    (g1, c) = ((cone.d - 1) / u, zero(T))
    @inbounds for i in 1:(cone.d)
        wi = cone.w[i]
        Bh = cone.Bh[i]
        q = inv(2 * cone.Ah[i])
        (g1, c) = _add2(g1, c, -(u / Bh) * q)
        _inf_write!(R, g, i, 1, (wi / Bh) * q)
    end
    g[1] = g1 + c
    cone.grad_updated = true
    return g
end

# with t = 2 / (A B): the first entry is Σ (t + |wᵢ|² t²) - (d - 1) / u², the first row has
# -|wᵢ| u t² eᵢ, and each tail block is (t + |wᵢ|² t²) eᵢ eᵢ' + t (I - eᵢ eᵢ')
function update_hess(cone::EpiNormInf{T, R}) where {T, R}
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    u = cone.point[1]
    Hnz = cone.hess.data.nzval # modify nonzeros of upper triangle
    # compensated, as in update_grad
    (huu, e) = (-(cone.d - 1) / u / u, zero(T))
    k = 2
    @inbounds for i in 1:(cone.d)
        t = inv(2 * cone.Ah[i]) / cone.Bh[i]
        at = cone.absw[i] * t
        (huu, e) = _add2(huu, e, t + abs2(at))
        hur = -at * (u * t)
        if R <: Complex
            (er, ei) = reim(cone.phase[i])
            Hnz[k] = hur * er
            Hnz[k + 1] = t + abs2(at * er)
            Hnz[k + 2] = hur * ei
            Hnz[k + 3] = abs2(at) * er * ei
            Hnz[k + 4] = t + abs2(at * ei)
            k += 5
        else
            Hnz[k] = hur * cone.phase[i]
            Hnz[k + 1] = t + abs2(at)
            k += 2
        end
    end
    Hnz[1] = huu + e
    cone.hess_updated = true
    return cone.hess
end

# per tail entry, (p + ρ) / B² - (p - ρ) / A² along eᵢ and 2 τ / (A B) across it; the first
# entry is Σ ((p - ρ) / A² + (p + ρ) / B²) - (d - 1) p / u²
function hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, R},
) where {T, R}
    @assert cone.grad_updated
    @assert size(prod, 1) == size(arr, 1) == cone.dim && size(prod, 2) == size(arr, 2)
    u = cone.point[1]
    @inbounds for j in axes(arr, 2)
        p = arr[1, j]
        (c, e) = (-(cone.d - 1) * (p / u) / u, zero(T))
        for i in 1:(cone.d)
            Ah = cone.Ah[i]
            Bh = cone.Bh[i]
            ri = _inf_read(R, arr, i, j)
            (ρ, ρ_lo, τ) = _frame(cone, i, ri)
            x = ((p / 2 - ρ / 2) - ρ_lo / 2) / Ah / (2 * Ah)
            y = (p / 2 + ρ / 2) / Bh / (2 * Bh)
            (c, e) = _add2(c, e, x)
            (c, e) = _add2(c, e, y)
            v = y - x
            if R <: Complex
                v = R(v, τ / (2 * Ah) / Bh)
            end
            _inf_write!(R, prod, i, j, cone.phase[i] * v)
        end
        prod[1, j] = c + e
    end
    return prod
end

# with α = (p - ρ) / A and β = (p + ρ) / B, per tail entry β² / B - α² / A - 2 |wᵢ| τ² / (A B)²
# along eᵢ and 2 (α + β) τ / (A B) across it; the first entry is
# Σ (α² / A + β² / B + 2 u τ² / (A B)²) - (d - 1) p² / u³
function dder3(cone::EpiNormInf{T, R}, dir::AbstractVector{T}) where {T, R}
    @assert cone.grad_updated
    @assert length(dir) == cone.dim
    u = cone.point[1]
    dder3 = cone.dder3
    p = dir[1]
    (c, e) = (-(cone.d - 1) * abs2(p / u) / u, zero(T))
    @inbounds for i in 1:(cone.d)
        Ah = cone.Ah[i]
        Bh = cone.Bh[i]
        ri = _inf_read(R, dir, i, 1)
        (ρ, ρ_lo, τ) = _frame(cone, i, ri)
        α = ((p / 2 - ρ / 2) - ρ_lo / 2) / Ah
        β = (p / 2 + ρ / 2) / Bh
        x = abs2(α) / (2 * Ah)
        y = abs2(β) / (2 * Bh)
        (c, e) = _add2(c, e, x)
        (c, e) = _add2(c, e, y)
        v = y - x
        if R <: Complex
            t = inv(2 * Ah) / Bh
            τt = abs2(τ) * t / 2 # τ² / (A B)
            (c, e) = _add2(c, e, u * t * τt)
            v = R(v - cone.absw[i] * t * τt, (α + β) * τ * t)
        end
        _inf_write!(R, dder3, i, 1, cone.phase[i] * v)
    end
    dder3[1] = c + e
    return dder3
end

# with r = A / B ≤ 1, s = 1 / (1 + r²) and Q² = A² + B²: c = (B² - A²) / Q², 1 - c =
# 2 A² / Q² = 2 r² s, the inverse's radial scale (A B / Q)² = 4 Ah² s, and the scaled Schur
# complement 1 + Σ 2 A B / Q² = 1 + Σ 2 r s ≤ 1 + d of u
function update_inv_hess_aux(cone::EpiNormInf{T}) where {T}
    @assert cone.grad_updated
    @assert !cone.inv_hess_aux_updated
    u = cone.point[1]
    # compensated, since it sums over many entries
    (schur, e) = (one(T), zero(T))
    @inbounds for i in 1:(cone.d)
        Ah = cone.Ah[i]
        Bh = cone.Bh[i]
        r = Ah / Bh
        s = inv(1 + abs2(r))
        cone.inv_c[i] = (cone.absw[i] / Bh) * (u / Bh) * s
        cone.inv_a[i] = 2 * abs2(r) * s
        cone.inv_rad[i] = 4 * Ah * (Ah * s)
        (schur, e) = _add2(schur, e, 2 * r * s)
    end
    cone.schur = schur + e
    return cone.inv_hess_aux_updated = true
end

# conj(eᵢ) r = ρ + τ i in the frame of entry i, with ρ as a pair (hi, lo) for the differences
# p ∓ ρ that cancel near the boundary: exact for real phases, and for complex ones compensated
# with the phase's low part, so that the rounding of eᵢ does not enter
Base.@propagate_inbounds function _frame(
    cone::EpiNormInf{T, T},
    i::Int,
    r::T,
) where {T <: Real}
    return (cone.phase[i] * r, zero(T), zero(T))
end

Base.@propagate_inbounds function _frame(
    cone::EpiNormInf{T, Complex{T}},
    i::Int,
    r::Complex{T},
) where {T <: Real}
    (er, ei) = reim(cone.phase[i])
    (rr, ri) = reim(r)
    (lr, li) = reim(conj(cone.phase_lo[i]) * r)
    p = er * rr
    q = ei * ri
    (ρ, c) = _two_sum(p, q)
    c += (fma(er, rr, -p) + fma(ei, ri, -q)) + lr
    p = er * ri
    q = -ei * rr
    (τ, d) = _two_sum(p, q)
    d += (fma(er, ri, -p) + fma(-ei, rr, -q)) + li
    return (ρ, c, τ + d)
end

# p + Σ c ρ, which cancels along the directions in which H is large: each c ρ with c ≥ 1 / 2 is
# split as ρ - (1 - c) ρ, and those ρ are added to p with their rounding errors kept apart
# (Ogita, Rump and Oishi's Sum2)
Base.@propagate_inbounds function _inf_first(
    cone::EpiNormInf{T, R},
    arr::AbstractVecOrMat,
    j::Int,
) where {T, R}
    s = arr[1, j]
    c = k = ck = zero(T)
    for i in 1:(cone.d)
        ri = _inf_read(R, arr, i, j)
        (ρ, ρ_lo, _) = _frame(cone, i, ri)
        if cone.inv_c[i] >= T(0.5)
            (s, c) = _add2(s, c, ρ, ρ_lo)
            (k, ck) = _add2(k, ck, -cone.inv_a[i] * ρ)
        else
            (k, ck) = _add2(k, ck, cone.inv_c[i] * ρ)
        end
    end
    return first(_add2(s, c, k, ck))
end

# eliminating u last, H⁻¹ = (0, D⁻¹) + u² v v' / (1 + Σ 2 A B / Q²) with v = (1, cᵢ eᵢ) and D⁻¹
# scaling each tail entry by (A B / Q)² along eᵢ and A B / 2 across it
function update_inv_hess(cone::EpiNormInf{T, R}) where {T, R}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    u = cone.point[1]
    Hi = cone.inv_hess.data
    hiuu = Hi[1, 1] = u / cone.schur * u

    @views Hiuw = Hi[1, 2:end]
    @views Hiuw2 = Hi[2:end, 1]
    @inbounds for i in 1:(cone.d)
        _inf_write!(R, Hi, i, 1, cone.inv_c[i] * cone.phase[i])
    end
    @. Hiuw = Hiuw2 * hiuu
    @views mul!(Hi[2:end, 2:end], Hiuw2, Hiuw')

    @inbounds for i in 1:(cone.d)
        if R <: Complex
            Ah = cone.Ah[i]
            Bh = cone.Bh[i]
            a = cone.absw[i]
            (er, ei) = reim(cone.phase[i])
            tan = 2 * Ah * Bh
            r = Ah / Bh
            dq = 2 * Ah * (a / Bh) * a / (1 + abs2(r)) # A B / 2 - (A B / Q)²
            k = 2 * i
            Hi[k, k] += cone.inv_rad[i] * abs2(er) + tan * abs2(ei)
            Hi[k, k + 1] -= dq * er * ei
            Hi[k + 1, k + 1] += cone.inv_rad[i] * abs2(ei) + tan * abs2(er)
        else
            Hi[1 + i, 1 + i] += cone.inv_rad[i]
        end
    end

    cone.inv_hess_updated = true
    return cone.inv_hess
end

# the first entry is u² (p + Σ c ρ) / (1 + Σ 2 A B / Q²) and per tail entry, given it as y,
# (A B / Q)² ρ + c y along eᵢ and (A B / 2) τ across it
function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, R},
) where {T, R}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    @assert size(prod, 1) == size(arr, 1) == cone.dim && size(prod, 2) == size(arr, 2)
    u = cone.point[1]
    @inbounds for j in axes(arr, 2)
        y = u / cone.schur * u * _inf_first(cone, arr, j)
        for i in 1:(cone.d)
            (ρ, _, τ) = _frame(cone, i, _inf_read(R, arr, i, j))
            v = cone.inv_rad[i] * ρ + cone.inv_c[i] * y
            if R <: Complex
                v = R(v, 2 * cone.Ah[i] * cone.Bh[i] * τ)
            end
            _inf_write!(R, prod, i, j, cone.phase[i] * v)
        end
        prod[1, j] = y
    end
    return prod
end

# the factor's scales, with A / Q = r √s and B / Q = √s: 2 A / (B Q), 2 B / (A Q), A B / Q,
# √(A B / 2) per tail entry and √(1 + Σ 2 A B / Q²)
function update_sqrt_hess_aux(cone::EpiNormInf{T, R}) where {T, R}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    @assert !cone.sqrt_hess_aux_updated
    @inbounds for i in 1:(cone.d)
        Ah = cone.Ah[i]
        Bh = cone.Bh[i]
        r = Ah / Bh
        BQ = inv(sqrt(1 + abs2(r)))
        AQ = r * BQ
        cone.rt_y[i] = AQ / Bh
        cone.rt_x[i] = BQ / Ah
        cone.rt_inv[i] = 2 * (AQ * Bh)
        if R <: Complex
            cone.rt_tan[i] = sqrt(2 * Ah) * sqrt(Bh)
        end
    end
    cone.rt_u = sqrt(cone.schur)
    return cone.sqrt_hess_aux_updated = true
end

# H = S' S with u eliminated last: per tail entry, (A² (p + ρ) - B² (p - ρ)) / (A B Q) along
# eᵢ and τ / √(A B / 2) across it, and first entry √(1 + Σ 2 A B / Q²) p / u
function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, R},
) where {T, R}
    @assert size(prod, 1) == size(arr, 1) == cone.dim && size(prod, 2) == size(arr, 2)
    cone.sqrt_hess_aux_updated || update_sqrt_hess_aux(cone)
    u = cone.point[1]
    @inbounds for j in axes(arr, 2)
        p = arr[1, j]
        for i in 1:(cone.d)
            ri = _inf_read(R, arr, i, j)
            (ρ, ρ_lo, τ) = _frame(cone, i, ri)
            v = cone.rt_y[i] * (p / 2 + ρ / 2) - cone.rt_x[i] * ((p / 2 - ρ / 2) - ρ_lo / 2)
            if R <: Complex
                v = R(v, τ / cone.rt_tan[i])
            end
            _inf_write!(R, prod, i, j, v)
        end
        prod[1, j] = cone.rt_u * (p / u)
    end
    return prod
end

# S⁻ᵀ: per tail entry, A B ρ / Q along eᵢ and √(A B / 2) τ across it, and first entry
# u (p + Σ c ρ) / √(1 + Σ 2 A B / Q²)
function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, R},
) where {T, R}
    @assert size(prod, 1) == size(arr, 1) == cone.dim && size(prod, 2) == size(arr, 2)
    cone.sqrt_hess_aux_updated || update_sqrt_hess_aux(cone)
    u = cone.point[1]
    @inbounds for j in axes(arr, 2)
        y = (u / cone.rt_u) * _inf_first(cone, arr, j)
        for i in 1:(cone.d)
            (ρ, _, τ) = _frame(cone, i, _inf_read(R, arr, i, j))
            v = cone.rt_inv[i] * ρ
            if R <: Complex
                v = R(v, τ * cone.rt_tan[i])
            end
            _inf_write!(R, prod, i, j, v)
        end
        prod[1, j] = y
    end
    return prod
end

function alloc_hess!(cone::EpiNormInf{T, T}) where {T <: Real}
    # initialize sparse idxs for upper triangle of Hessian
    dim = cone.dim
    nnz_tri = 2 * dim - 1
    I = Vector{Int}(undef, nnz_tri)
    J = Vector{Int}(undef, nnz_tri)
    idxs1 = 1:dim
    @views I[idxs1] .= 1
    @views J[idxs1] .= idxs1
    idxs2 = (dim + 1):(2 * dim - 1)
    @views I[idxs2] .= 2:dim
    @views J[idxs2] .= 2:dim
    V = ones(T, nnz_tri)
    cone.hess = Symmetric(sparse(I, J, V, dim, dim), :U)
    return
end

function alloc_hess!(cone::EpiNormInf{T, Complex{T}}) where {T <: Real}
    # initialize sparse idxs for upper triangle of Hessian
    dim = cone.dim
    nnz_tri = 2 * dim - 1 + cone.d
    I = Vector{Int}(undef, nnz_tri)
    J = Vector{Int}(undef, nnz_tri)
    idxs1 = 1:dim
    @views I[idxs1] .= 1
    @views J[idxs1] .= idxs1
    idxs2 = (dim + 1):(2 * dim - 1)
    @views I[idxs2] .= 2:dim
    @views J[idxs2] .= 2:dim
    idxs3 = (2 * dim):nnz_tri
    @views I[idxs3] .= 2:2:dim
    @views J[idxs3] .= 3:2:dim
    V = ones(T, nnz_tri)
    cone.hess = Symmetric(sparse(I, J, V, dim, dim), :U)
    return
end

# TODO remove this in favor of new hess_nz_count etc functions
# that directly use uu, uw, ww etc
hess_nz_count(cone::EpiNormInf{<:Real, <:Real}) = 3 * cone.dim - 2

hess_nz_count(cone::EpiNormInf{<:Real, <:Complex}) = 3 * cone.dim - 2 + 2 * cone.d

hess_nz_count_tril(cone::EpiNormInf{<:Real, <:Real}) = 2 * cone.dim - 1

hess_nz_count_tril(cone::EpiNormInf{<:Real, <:Complex}) = 2 * cone.dim - 1 + cone.d

function hess_nz_idxs_col(cone::EpiNormInf{<:Real, <:Real}, j::Int)
    return (j == 1 ? (1:(cone.dim)) : [1, j])
end

function hess_nz_idxs_col(cone::EpiNormInf{<:Real, <:Complex}, j::Int)
    return (j == 1 ? (1:(cone.dim)) : (iseven(j) ? [1, j, j + 1] : [1, j - 1, j]))
end

function hess_nz_idxs_col_tril(cone::EpiNormInf{<:Real, <:Real}, j::Int)
    return (j == 1 ? (1:(cone.dim)) : [j])
end

function hess_nz_idxs_col_tril(cone::EpiNormInf{<:Real, <:Complex}, j::Int)
    return (j == 1 ? (1:(cone.dim)) : (iseven(j) ? [j, j + 1] : [j]))
end

function pretty_name(cone::EpiNormInf)
    realorcomplex = cone.is_complex ? "complex " : "real "
    primalordual = use_dual_barrier(cone) ? "one norm" : "infinity norm"
    return realorcomplex * primalordual
end
