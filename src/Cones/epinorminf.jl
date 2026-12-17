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
    mu::Vector{R}
    zeta::Vector{T}
    cu::T
    Zu::T
    wumzi::Vector{R}
    zti::Vector{T}
    phase::Vector{R}
    rt_y::Vector{T}
    rt_x::Vector{T}
    rt_inv::Vector{T}
    rt_comp::Vector{T}
    rt_tan::Vector{T}
    rt_u::T

    s1::Vector{T}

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
    cone.mu = zeros(R, d)
    cone.zeta = zeros(T, d)
    cone.wumzi = zeros(R, d)
    cone.s1 = zeros(T, d)
    if cone.is_complex
        cone.rt_tan = zeros(T, d)
    else
        cone.zti = zeros(T, d)
    end
    cone.phase = ones(R, d)
    cone.rt_y = zeros(T, d)
    cone.rt_x = zeros(T, d)
    cone.rt_inv = zeros(T, d)
    cone.rt_comp = zeros(T, d)
    return cone
end

get_nu(cone::EpiNormInf) = 1 + cone.d

function set_initial_point!(arr::AbstractVector{T}, cone::EpiNormInf{T}) where {T <: Real}
    arr .= 0
    arr[1] = sqrt(T(get_nu(cone)))
    return arr
end

function update_feas(cone::EpiNormInf{T}) where {T}
    @assert !cone.feas_updated
    u = cone.point[1]

    if u > eps(T)
        @views vec_copyto!(cone.w, cone.point[2:end])
        cone.is_feas = (u - maximum(abs, cone.w) > eps(T))
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function is_dual_feas(cone::EpiNormInf{T}) where {T}
    dp = cone.dual_point
    u = dp[1]
    if u > eps(T)
        if cone.is_complex
            @inbounds norm1 = sum(hypot(dp[2i], dp[2i + 1]) for i in 1:(cone.d))
        else
            @views norm1 = sum(abs, dp[2:end])
        end
        return (u - norm1 > eps(T))
    end
    return false
end

remul(a::Real, b::Real) = a * b

function remul(a::Complex{T}, b::Complex{T}) where {T <: Real}
    return (real(a) * real(b) + imag(a) * imag(b))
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

function update_grad(cone::EpiNormInf{T, R}) where {T, R}
    @assert cone.is_feas
    u = cone.point[1]
    g = cone.grad
    @inbounds for i in 1:(cone.d)
        w = cone.w[i]
        m = cone.mu[i] = w / u
        z = cone.zeta[i] = T(0.5) * (u - remul(m, w))
        _inf_write!(R, g, i, 1, m / z)
    end
    cone.cu = (cone.d - 1) / u
    g[1] = cone.cu - sum(inv, cone.zeta)
    cone.grad_updated = true
    return g
end

function update_hess(cone::EpiNormInf)
    isdefined(cone, :hess) || alloc_hess!(cone)
    d = cone.d
    u = cone.point[1]
    zeta = cone.zeta
    tzi2 = cone.s1
    g = cone.grad
    Hnz = cone.hess.data.nzval # modify nonzeros of upper triangle

    ui = inv(u)
    @. tzi2 = (inv(zeta) - ui) / zeta
    Hnz[1] = sum(tzi2) - cone.cu / u

    k = 2
    if cone.is_complex
        @inbounds for i in 1:d
            z_i = zeta[i]
            (mur, mui) = reim(cone.mu[i])
            mzir = g[2i]
            mzii = g[2i + 1]
            Hnz[k] = -mzir / z_i
            Hnz[k + 1] = (mur * mzir + ui) / z_i
            Hnz[k + 2] = -mzii / z_i
            Hnz[k + 3] = mzir * mzii
            Hnz[k + 4] = (mui * mzii + ui) / z_i
            k += 5
        end
    else
        @inbounds for i in 1:d
            Hnz[k] = -g[1 + i] / zeta[i]
            Hnz[k + 1] = tzi2[i]
            k += 2
        end
    end

    cone.hess_updated = true
    return cone.hess
end

function hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, R},
) where {T, R}
    @assert cone.grad_updated
    @assert size(prod, 1) == size(arr, 1) == cone.dim && size(prod, 2) == size(arr, 2)
    u = cone.point[1]
    mu = cone.mu
    zeta = cone.zeta

    @inbounds for j in 1:size(prod, 2)
        p = arr[1, j]
        pui = p / u
        c1 = zero(T)
        for i in 1:(cone.d)
            r = _inf_read(R, arr, i, j)
            s1 = T((p - remul(mu[i], r)) / zeta[i])
            c1 += (s1 - pui) / zeta[i]
            _inf_write!(R, prod, i, j, (r / u - s1 * mu[i]) / zeta[i])
        end
        prod[1, j] = c1 - cone.cu * pui
    end

    return prod
end

function dder3(cone::EpiNormInf{T, R}, dir::AbstractVector{T}) where {T, R}
    @assert cone.grad_updated
    @assert length(dir) == cone.dim
    u = cone.point[1]
    mu = cone.mu
    zeta = cone.zeta
    dder3 = cone.dder3

    p = dir[1]
    pui = p / u
    c1 = zero(T)
    @inbounds for i in 1:(cone.d)
        r = _inf_read(R, dir, i, 1)
        rui = r / u
        s1 = T((p - remul(mu[i], r)) / zeta[i])
        s2 = T(0.5 * (p * pui - remul(rui, r)) / zeta[i] - abs2(s1))
        c1 += (s1 * pui + s2) / zeta[i]
        _inf_write!(R, dder3, i, 1, (s1 * rui + s2 * mu[i]) / zeta[i])
    end
    dder3[1] = -c1 - cone.cu * abs2(pui)

    return dder3
end

function update_inv_hess_aux(cone::EpiNormInf)
    @assert !cone.inv_hess_aux_updated
    @assert cone.grad_updated
    u = cone.point[1]
    w = cone.w
    wumzi = cone.wumzi
    umz = cone.s1

    @. umz = u - cone.zeta
    cone.Zu = -cone.cu + sum(inv, umz)

    @. wumzi = w / umz

    if !cone.is_complex
        @. cone.zti = u - wumzi * w
    end

    return cone.inv_hess_aux_updated = true
end

function update_inv_hess(cone::EpiNormInf)
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    d = cone.d
    u = cone.point[1]
    w = cone.w
    zeta = cone.zeta
    wumzi = cone.wumzi
    Hi = cone.inv_hess.data

    hiuu = Hi[1, 1] = u / cone.Zu

    @views Hiuw = Hi[1, 2:end]
    @views Hiuw2 = Hi[2:end, 1]
    vec_copyto!(Hiuw2, wumzi)
    @. Hiuw = Hiuw2 * hiuu
    @views mul!(Hi[2:end, 2:end], Hiuw2, Hiuw')

    if cone.is_complex
        @inbounds for i in 1:d
            z_i = zeta[i]
            (wr, wi) = reim(w[i])
            (wumzir, wumzii) = reim(wumzi[i])
            k = 2 * i
            k1 = k + 1
            Hi[k, k] += z_i * (u - wumzir * wr)
            Hi[k1, k1] += z_i * (u - wumzii * wi)
            Hi[k, k1] -= z_i * wumzir * wi
        end
    else
        @inbounds for i in 1:d
            k = 1 + i
            Hi[k, k] += zeta[i] * cone.zti[i]
        end
    end

    cone.inv_hess_updated = true
    return cone.inv_hess
end

function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, T},
) where {T}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    @assert size(prod, 1) == size(arr, 1) == cone.dim && size(prod, 2) == size(arr, 2)
    u = cone.point[1]
    wumzi = cone.wumzi

    @inbounds for j in 1:size(prod, 2)
        p = arr[1, j]
        @views r = arr[2:end, j]

        c1 = u * (p + dot(wumzi, r)) / cone.Zu
        prod[1, j] = c1

        @. prod[2:end, j] = c1 * wumzi + cone.zeta * r * cone.zti
    end

    return prod
end

function inv_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, Complex{T}},
) where {T}
    cone.inv_hess_aux_updated || update_inv_hess_aux(cone)
    @assert size(prod, 1) == size(arr, 1) == cone.dim && size(prod, 2) == size(arr, 2)
    u = cone.point[1]
    wumzi = cone.wumzi
    s1 = cone.s1
    @inbounds for j in 1:size(prod, 2)
        for i in 1:(cone.d)
            s1[i] = remul(wumzi[i], _inf_read(Complex{T}, arr, i, j))
        end
        c1 = u * (arr[1, j] + sum(s1)) / cone.Zu
        prod[1, j] = c1
        for i in 1:(cone.d)
            r = _inf_read(Complex{T}, arr, i, j)
            v = c1 * wumzi[i] + cone.zeta[i] * (u * r - s1[i] * cone.w[i])
            _inf_write!(Complex{T}, prod, i, j, v)
        end
    end
    return prod
end

# per tail entry, with A = u - |wᵢ| and B = u + |wᵢ|, the phase of wᵢ and, from halves of
# A, B and Q = hypot(A, B) so that none overflows, 2 A / (B Q), 2 B / (A Q), A B / Q,
# 2 A² / Q² and √(A B / 2); A B / Q² ≤ 1 / 2, so rt_u = √(1 + Σ 2 A B / Q²) ≤ √(1 + d)
function update_sqrt_hess_aux(cone::EpiNormInf{T, R}) where {T, R}
    @assert cone.is_feas
    @assert !cone.sqrt_hess_aux_updated
    u = cone.point[1]
    rt_sum = zero(T)
    @inbounds for i in 1:(cone.d)
        wi = cone.w[i]
        a = abs(wi)
        cone.phase[i] = (iszero(a) ? one(wi) : wi / a)
        A = u / 2 - a / 2
        B = u / 2 + a / 2
        Q = hypot(A, B)
        AQ = A / Q
        BQ = B / Q
        cone.rt_y[i] = AQ / B
        cone.rt_x[i] = BQ / A
        cone.rt_inv[i] = 2 * (AQ * B)
        cone.rt_comp[i] = 2 * abs2(AQ)
        if R <: Complex
            cone.rt_tan[i] = sqrt(2 * A) * sqrt(B)
        end
        rt_sum += AQ * BQ
    end
    cone.rt_u = sqrt(1 + 2 * rt_sum)
    return cone.sqrt_hess_aux_updated = true
end

# H = S' S with u eliminated last: per tail entry, the radial part ρ = Re(conj(eᵢ) rᵢ) along
# the phase eᵢ of wᵢ maps to (A² (p + ρ) - B² (p - ρ)) / (A B Q), the tangential part
# (complex only) is divided by √(A B / 2), and the first entry is √(1 + Σ 2 A B / Q²) p / u
function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, R},
) where {T, R}
    cone.sqrt_hess_aux_updated || update_sqrt_hess_aux(cone)
    u = cone.point[1]
    @inbounds for j in axes(arr, 2)
        p = arr[1, j]
        for i in 1:(cone.d)
            rr = conj(cone.phase[i]) * _inf_read(R, arr, i, j)
            ρ = real(rr)
            v = cone.rt_y[i] * (p / 2 + ρ / 2) - cone.rt_x[i] * (p / 2 - ρ / 2)
            if R <: Complex
                v = R(v, imag(rr) / cone.rt_tan[i])
            end
            _inf_write!(R, prod, i, j, v)
        end
        prod[1, j] = cone.rt_u * (p / u)
    end
    return prod
end

# S⁻ᵀ: the tail entries scale the radial and tangential parts by A B / Q and √(A B / 2), and
# the first entry is u (p + Σ (1 - 2 A² / Q²) ρ) / √(1 + Σ 2 A B / Q²); p + Σ ρ can cancel
# across entries, so it is summed with compensation and the small terms 2 A² ρ / Q² are
# subtracted after
function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiNormInf{T, R},
) where {T, R}
    cone.sqrt_hess_aux_updated || update_sqrt_hess_aux(cone)
    u = cone.point[1]
    @inbounds for j in axes(arr, 2)
        s = arr[1, j]
        e = c = zero(T)
        for i in 1:(cone.d)
            rr = conj(cone.phase[i]) * _inf_read(R, arr, i, j)
            ρ = real(rr)
            (s, e) = _add2(s, e, ρ)
            c += cone.rt_comp[i] * ρ
            v = cone.rt_inv[i] * ρ
            if R <: Complex
                v = R(v, imag(rr) * cone.rt_tan[i])
            end
            _inf_write!(R, prod, i, j, v)
        end
        prod[1, j] = (u / cone.rt_u) * (s + (e - c))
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
