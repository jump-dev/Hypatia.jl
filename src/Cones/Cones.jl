#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
Proper cone definitions, oracles, and utilities.
"""
module Cones

using DocStringExtensions
using LinearAlgebra
import LinearAlgebra.copytri!
import LinearAlgebra.HermOrSym
import LinearAlgebra.BlasReal
using SparseArrays
import Hypatia.RealOrComplex
import Hypatia.USE_GPL_LIBS
import Hypatia.outer_prod!
import Hypatia.update_eigen!
import Hypatia.spectral_outer!
import Hypatia.posdef_fact_copy!
import Hypatia.inv_fact!
import Hypatia.ldiv_tri!
import Hypatia.independent_cols_qr!

include("arrayutilities.jl")

"""
$(TYPEDEF)

A proper cone.
"""
abstract type Cone{T <: Real} end

"""
$(SIGNATURES)

The real vector dimension of the cone.
"""
dimension(cone::Cone)::Int = cone.dim

"""
$(SIGNATURES)

The barrier parameter ``\\nu`` of the cone.
"""
get_nu(cone::Cone)::Real = cone.nu

"""
$(SIGNATURES)

Set the array equal to the initial interior point for the cone.
"""
function set_initial_point!(arr::AbstractVector, cone::Cone) end

"""
$(SIGNATURES)

Returns true if and only if the currently-loaded primal point is strictly
feasible for the cone, up to rounding: a point can pass if relative changes of its entries
by a few `eps(T)` make it strictly feasible. The changes can be larger for matrices with
thousands of columns, and for powers, logarithms or matrix functions of entries that differ
by many orders of magnitude.
"""
is_feas(cone::Cone)::Bool = (cone.feas_updated ? cone.is_feas : update_feas(cone))

"""
    update_feas(cone::Cone)

Test whether the currently-loaded primal point is strictly feasible for the cone,
store the result in `cone.is_feas`, set `cone.feas_updated` to true, and return the
result. Each cone type defines this function, which [`is_feas`](@ref) calls. It needs no
tolerance, only a sum that is accurate relative to the size of the point.
"""
function update_feas end

"""
$(SIGNATURES)

Returns false only if the currently-loaded dual point is outside the interior of
the cone's dual cone, up to rounding. This test is only a quick one: a point that passes
must also be close to the central path, and no point outside the dual cone is.
"""
is_dual_feas(cone::Cone)::Bool = true

"""
$(SIGNATURES)

The gradient of the cone's barrier function at the currently-loaded primal point.
"""
grad(cone::Cone) = (cone.grad_updated ? cone.grad : update_grad(cone))

"""
    update_grad(cone::Cone)

Compute the gradient of the cone's barrier function at the currently-loaded primal
point, store it in `cone.grad`, set `cone.grad_updated` to true, and return the
gradient. Each cone type defines this function, which [`grad`](@ref) calls.
"""
function update_grad end

"""
$(SIGNATURES)

The Hessian (symmetric positive definite) of the cone's barrier function at the
currently-loaded primal point.
"""
function hess(cone::Cone)
    cone.hess_updated && return cone.hess
    return update_hess(cone)
end

"""
    update_hess(cone::Cone)

Compute the Hessian of the cone's barrier function at the currently-loaded primal
point, store it in `cone.hess`, set `cone.hess_updated` to true, and return the
Hessian. Each cone type defines this function, which [`hess`](@ref) calls.
"""
function update_hess end

"""
$(SIGNATURES)

The inverse Hessian (symmetric positive definite) of the cone's barrier function
at the currently-loaded primal point. Its entries are NaN if the Hessian cannot be
factorized.
"""
function inv_hess(cone::Cone)
    cone.inv_hess_updated && return cone.inv_hess
    return update_inv_hess(cone)
end

"""
$(SIGNATURES)

Compute the product of the Hessian of the cone's barrier function at the
currently-loaded primal point with a vector or array, in-place.
"""
function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cone)
    cone.hess_updated || update_hess(cone)
    mul!(prod, cone.hess, arr)
    return prod
end

"""
$(SIGNATURES)

Compute the product of the inverse Hessian of the cone's barrier function at the
currently-loaded primal point with a vector or array, in-place. The product is NaN if the
Hessian cannot be factorized.
"""
function inv_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cone)
    update_hess_fact(cone) || return fill!(prod, NaN)
    # TODO try equilibration, iterative refinement etc like posvx/sysvx
    ldiv!(prod, cone.hess_fact, arr)
    return prod
end

"""
$(SIGNATURES)

Returns true if and only if the third-order directional derivative oracle
[`dder3`](@ref) can be computed. Defaults to true, so a cone type without that oracle
must define a method that returns false.
"""
use_dder3(::Cone)::Bool = true

"""
$(SIGNATURES)

Compute and return ``-\\frac{1}{2} \\nabla^3 F(s)[d, d]``, where ``d`` is the direction `dir`,
``F`` is the cone's barrier function, and ``s`` is the currently-loaded primal point.
"""
function dder3(cone::Cone, dir::AbstractVector) end

# other oracles and helpers

#fallback for printing cone name
pretty_name(cone::Cones.Cone) = string(typeof(cone))

use_dual_barrier(cone::Cone)::Bool = cone.use_dual_barrier

function setup_data!(cone::Cone{T}) where {T <: Real}
    reset_data(cone)
    dim = dimension(cone)
    cone.point = zeros(T, dim)
    cone.dual_point = zeros(T, dim)
    cone.grad = zeros(T, dim)
    if hasproperty(cone, :dder3)
        cone.dder3 = zeros(T, dim)
    end
    cone.vec1 = zeros(T, dim)
    cone.vec2 = zeros(T, dim)
    setup_extra_data!(cone)
    return cone
end

setup_extra_data!(cone::Cone) = nothing

function load_point(cone::Cone{T}, point::AbstractVector{T}, scal::T) where {T <: Real}
    return (@. cone.point = scal * point)
end

load_point(cone::Cone, point::AbstractVector) = copyto!(cone.point, point)

load_dual_point(cone::Cone, point::AbstractVector) = copyto!(cone.dual_point, point)

function alloc_hess!(cone::Cone{T}) where {T <: Real}
    dim = dimension(cone)
    cone.hess = Symmetric(zeros(T, dim, dim), :U)
    return
end

function alloc_inv_hess!(cone::Cone{T}) where {T <: Real}
    dim = dimension(cone)
    cone.inv_hess = Symmetric(zeros(T, dim, dim), :U)
    return
end

function reset_data(cone::Cone)
    cone.feas_updated = cone.grad_updated = false
    cone.hess_updated = cone.inv_hess_updated = false
    if hasproperty(cone, :hess_fact_updated)
        cone.hess_fact_updated = false
    end
    if hasproperty(cone, :use_hess_prod_slow_updated)
        cone.use_hess_prod_slow_updated = false
    end
    return
end

# decide whether to use sqrt oracles
function use_sqrt_hess_oracles(arr_dim::Int, cone::Cone)
    if !cone.hess_fact_updated
        (arr_dim < dimension(cone)) && return false # array is small
        update_hess_fact(cone) || return false
    end
    return (cone.hess_fact isa Cholesky)
end

# only use if use_sqrt_hess_oracles is true
function sqrt_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cone)
    @assert cone.hess_fact_updated
    mul!(prod, cone.hess_fact.U, arr)
    return prod
end

# only use if use_sqrt_hess_oracles is true
function inv_sqrt_hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cone)
    @assert cone.hess_fact_updated
    # TODO try equilibration, iterative refinement etc like posvx/sysvx
    ldiv!(prod, cone.hess_fact.U', arr)
    return prod
end

# weighted-variance root: for positive weights α, d > 0 and β ≥ 0, with D = d + β α and
# q = α ./ sqrt.(D), R = (I - β q q' / (1 + σ)) Diagonal(sqrt.(D)) satisfies
# R'R = Diagonal(d) + β (Diagonal(α) - α α') for σ² = 1 - β q'q = Σ α d / D > 0 when
# Σ α = 1; d may be a scalar. The stored weights sum to 1 + e only up to rounding, and the
# roots approximate those of the unit-sum weights α / (1 + e) to working precision: D, d, σ²
# and the inverse update keep the stored weights, which change them by a relative e, and the
# forward means are corrected to first order in e; returns (σ², e)
function variance_root_data(α, d, D)
    return (_bsum((α_i, d_i, D_i) -> α_i * d_i / D_i, α, d, D), _sum_minus_one(α))
end

# (t, err) with s + a = t + err exactly (Knuth's TwoSum)
function _two_sum(s::T, a::T) where {T <: Real}
    t = s + a
    z = t - s
    return (t, (s - (t - z)) + (a - z))
end

# the pair (s, c) plus a + r, renormalized so c stays within half an ulp of s: each step
# rounds only c + err + r, so n steps leave an error of about n eps² max |s|
function _add2(s::T, c::T, a::T, r::T = zero(T)) where {T <: Real}
    (s, err) = _two_sum(s, a)
    return _two_sum(s, c + (err + r))
end

# init + Σ f(x) over xs, compensated, for sums of many large, nearly equal terms: after the
# first, blocks of 32 terms start from zero, so their rounding errors do not grow with s; n
# terms leave an error below (n / 40 + 1) eps² max |s| before the last rounding, beside a
# relative change of init and each f(x) by at most 150 eps², far less than rounding f(x)
function _add2_sum(f::F, init::T, xs) where {F, T <: Real}
    s = c = c_b = zero(T)
    s_b = init
    @inbounds for (i, x) in enumerate(xs)
        (s_b, err) = _two_sum(s_b, f(x))
        c_b += err
        if i % 32 == 0
            (s, c) = _add2(s, c, s_b, c_b)
            s_b = c_b = zero(T)
        end
    end
    (s, c) = _add2(s, c, s_b, c_b)
    return s + c
end

# log(det(A / p)) for A with this Cholesky factorization and p > 0, compensated
function _logdet_ratio(fact::Cholesky, p::T) where {T <: Real}
    U = fact.factors
    return _add2_sum(j -> log(abs2(U[j, j]) / p), zero(T), axes(U, 1))
end

# Σ α - 1 from the pair sum (s, c), where s - 1 is exact for s near 1
function _sum_minus_one(α::AbstractVector{T}) where {T <: Real}
    s = c = zero(T)
    @inbounds for a in α
        (s, c) = _add2(s, c, a)
    end
    return (s - 1) + c
end

# y = R a, as sqrt.(D) (a - ā) + (d + σ D) / (1 + σ) ā ./ sqrt.(D), given the mean for the
# unit-sum weights to first order in e, ā = α'a (1 - e), as a pair (hi, lo); y may alias a
function variance_root_prod!(y::AbstractVector, a::AbstractVector, ā, d, D, σ)
    (ā_hi, ā_lo) = ā
    @. y = sqrt(D) * ((a - ā_hi) - ā_lo) + (d + σ * D) / (1 + σ) / sqrt(D) * ā_hi
    return y
end

# y = R⁻ᵀ b, where sumb = Σ b is computed by the caller before forming the rounded b, so
# β α'(b ./ D) = sumb - d'(b ./ D) needs no cancelling sum; y may alias b
function variance_root_inv_adj!(y::AbstractVector, b::AbstractVector, sumb, α, d, D, σ)
    t = (sumb - _bsum((d_i, b_i, D_i) -> d_i * b_i / D_i, d, b, D)) / (σ * (1 + σ))
    @. y = (b + α * t) / sqrt(D)
    return y
end

# Σ f.(args...), summed in pairs, so the error grows less with the length than in a dot product
_bsum(f, args...) = sum(Broadcast.instantiate(Broadcast.broadcasted(f, args...)))

# x0 y0 + x'y with compensated accuracy (Ogita, Rump and Oishi's Dot2), as the pair
# (hi, lo), each product added with its remainder by _add2
function _dot2(
    x::AbstractVector{T},
    y::AbstractVector{T},
    x0::T = zero(T),
    y0::T = zero(T),
) where {T <: Real}
    s = x0 * y0
    c = fma(x0, y0, -s)
    @inbounds for i in eachindex(x, y)
        p = x[i] * y[i]
        (s, c) = _add2(s, c, p, fma(x[i], y[i], -p))
    end
    return (s, c)
end

# v = p ./ u, and α'v as a pair (hi, lo) with the remainder α'(p ./ u - v) of the rounded
# quotients; v may alias p
function _quotient_dot2!(v::AbstractVector{T}, α, p, u) where {T <: Real}
    r = _bsum((α_i, p_i, u_i) -> α_i * fma(-(p_i / u_i), u_i, p_i) / u_i, α, p, u)
    @. v = p / u
    return (_dot2(α, v)..., r)
end

# The norm cones' barrier terms -log(A B), with A = u - s and B = u + s for s an entry's
# modulus, a singular value or an eigenvalue's modulus, are formed from the halves
# Ah = u / 2 - s / 2 and Bh = u / 2 + s / 2 so that B cannot overflow. With r = A / B,
# Q² = A² + B² and q = 1 / (1 + r²), per term the Hessian on (p, ρ) is
# (p - ρ)² / A² + (p + ρ)² / B². The inverse's data: c = (B² - A²) / Q²,
# 1 - c = 2 A² / Q² = 2 r² q, the radial scale (A B / Q)² = 4 Ah² q, and the term
# 2 A B / Q² = 2 r q of the scaled Schur complement 1 + Σ 2 A B / Q² ≤ 1 + d of u
function _norm_inv_entry(Ah::T, Bh::T, s::T, u::T) where {T <: Real}
    r = Ah / Bh
    q = inv(1 + abs2(r))
    return ((s / Bh) * (u / Bh) * q, 2 * abs2(r) * q, 4 * Ah * (Ah * q), 2 * r * q)
end

# the factor's scales, with A / Q = r √q and B / Q = √q: 2 A / (B Q), 2 B / (A Q), A B / Q and
# √(A B / 2)
function _norm_root_entry(Ah::T, Bh::T) where {T <: Real}
    r = Ah / Bh
    BQ = inv(sqrt(1 + abs2(r)))
    AQ = r * BQ
    return (AQ / Bh, BQ / Ah, 2 * (AQ * Bh), sqrt(2 * Ah) * sqrt(Bh))
end

# the root's radial row (A² (p + ρ) - B² (p - ρ)) / (A B Q) from y = 2 A / (B Q), x = 2 B / (A Q)
function _norm_root_row(y::T, x::T, p::T, ρ::T, ρ_lo::T) where {T <: Real}
    return y * (p / 2 + ρ / 2) - x * ((p / 2 - ρ / 2) - ρ_lo / 2)
end

# fill the per-entry inverse data from _norm_inv_entry for entries of modulus |s[i]|, and
# return the Schur denominator 1 + Σ hᵢ, compensated since it sums over many entries
function _norm_inv_data!(cone::Cone{T}, s::AbstractVector, u::T) where {T <: Real}
    (schur, e) = (one(T), zero(T))
    @inbounds for i in eachindex(s)
        (cone.inv_c[i], cone.inv_a[i], cone.inv_rad[i], h) =
            _norm_inv_entry(cone.Ah[i], cone.Bh[i], abs(s[i]), u)
        (schur, e) = _add2(schur, e, h)
    end
    return schur + e
end

# p + Σ c ρ for the norm cones' inverse, with (ρ, ρ_lo) = frame(i) the radial part of entry i
# as a pair; this cancels along the directions in which H is large: each c ρ with c ≥ 1 / 2 is
# split as ρ - (1 - c) ρ, and those ρ are added to p with their rounding errors kept apart
# (Ogita, Rump and Oishi's Sum2)
function _norm_first(
    frame::Function,
    p::T,
    inv_c::AbstractVector{T},
    inv_a::AbstractVector{T},
) where {T <: Real}
    s = p
    c = k = ck = zero(T)
    @inbounds for i in eachindex(inv_c)
        (ρ, ρ_lo) = frame(i)
        if inv_c[i] >= T(0.5)
            (s, c) = _add2(s, c, ρ, ρ_lo)
            (k, ck) = _add2(k, ck, -inv_a[i] * ρ)
        else
            (k, ck) = _add2(k, ck, inv_c[i] * ρ)
        end
    end
    return first(_add2(s, c, k, ck))
end

# √(1 / (Aᵢ Aⱼ) + 1 / (Bᵢ Bⱼ)), the spectral norm cones' pair weight, from halves
function _norm_pair(Ah_i::T, Bh_i::T, Ah_j::T, Bh_j::T) where {T <: Real}
    return hypot(inv(sqrt(Ah_i) * sqrt(Ah_j)), inv(sqrt(Bh_i) * sqrt(Bh_j))) / 2
end

_with_real(::Real, v::Real) = v
_with_real(z::Complex, v::Real) = complex(v, imag(z))
_with_imag(z::Real, ::Real) = z
_with_imag(z::Complex, t::Real) = complex(real(z), t * imag(z))

# The spectral norm cones' diagonal block: in place on the real parts of the diagonal of the
# rotated direction Z, the inverse Hessian (mode 1), root S (2) or S⁻ᵀ (3) of the
# norm cone kernel above with the (d - 1) log u term, for the values cone.s; returns the first
# entry. A negative eigenvalue λ enters as |λ| with the sign of its diagonal entry flipped, so
# that A = u - |λ| ≤ B as for the other entries
function _norm_diag!(Z::AbstractMatrix, p::T, cone::Cone{T}, mode::Int) where {T}
    u = cone.point[1]
    Ah = cone.Ah
    λ = cone.s
    rad(i) = @inbounds flipsign(real(Z[i, i]), λ[i])
    if mode == 2
        @inbounds for i in eachindex(Ah)
            v = _norm_root_row(cone.rt_y[i], cone.rt_x[i], p, rad(i), zero(T))
            Z[i, i] = _with_real(Z[i, i], v)
        end
        return cone.rt_u * (p / u)
    end
    f = _norm_first(i -> (rad(i), zero(T)), p, cone.inv_c, cone.inv_a)
    y = (mode == 1 ? u / cone.schur * u * f : (u / cone.rt_u) * f)
    @inbounds for i in eachindex(Ah)
        ρ = rad(i)
        v = (mode == 1 ? cone.inv_rad[i] * ρ + cone.inv_c[i] * y : cone.rt_inv[i] * ρ)
        Z[i, i] = _with_real(Z[i, i], mode == 1 ? flipsign(v, λ[i]) : v)
    end
    return y
end

# the multiple a of x that the uniform-power cones' forward roots remove from h for the slack
# row, so radial directions do not cancel there (HypoGeoMean removes it from all of h): the
# value nearest zero between the ratios hᵢ / xᵢ over u (if nonzero) and the diagonal of W,
# indexed by idxs, so h - a x grows none of those entries
function radial_multiple(x::AbstractVector{T}, h::AbstractVector{T}, idxs) where {T <: Real}
    (lo, hi) = extrema(i -> h[i] / x[i], Iterators.filter(i -> !iszero(x[i]), idxs))
    return clamp(zero(T), lo, hi)
end

# (ϕ (m + m_lo) - p) / (ϕ - u), scaled by powers of two so ζ = ϕ - u is finite, in [0.5, 1)
function _slack_quotient(ϕ::T, m::T, p::T, u::T, m_lo::T = zero(T)) where {T <: Real}
    k = -exponent(max(ϕ, abs(u))) - 1
    ζ = ldexp(ϕ, k) - ldexp(u, k)
    k2 = -exponent(ζ) - 1
    ϕ = ldexp(ϕ, k + k2)
    return (fma(ϕ, m, -ldexp(p, k + k2)) + ϕ * m_lo) / ldexp(ζ, k2)
end

# (ϕ b₁ + Σᵢ₌₂ xᵢ bᵢ) / d, the mean part of the uniform-power cones' inverse root, whose
# terms can cancel
function uniform_dual_mean(cone::Cone, b::AbstractVector, d::Int)
    @views first(_dot2(cone.point[2:end], b[2:end], cone.ϕ, b[1])) / d
end

# the midpoint of the range of real(v); subtracted before a mean, the mean sums small
# residuals rather than nearly equal large values
function midrange(v::AbstractVector)
    (lo, hi) = extrema(real, v)
    return lo / 2 + hi / 2
end

# overwrites cone.vec1
function update_use_hess_prod_slow(cone::Cone{T}) where {T <: Real}
    # near the boundary dot(x, H, x) is rounded more coarsely than H * x, so it equals nu by
    # chance more often
    Hx = hess_prod!(cone.vec1, cone.point, cone)
    rel_viol = abs(1 - dot(cone.point, Hx) / get_nu(cone))
    # TODO tune
    # written so that a NaN violation selects the accurate product
    cone.use_hess_prod_slow = !(rel_viol <= dimension(cone) * sqrt(eps(T)))
    # cone.use_hess_prod_slow && println("switching to slow hess prod")
    cone.use_hess_prod_slow_updated = true
    return
end

function hess_prod_slow!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::Cone)
    return hess_prod!(prod, arr, cone)
end

function update_hess_fact(cone::Cone{T}) where {T <: Real}
    cone.hess_fact_updated && return issuccess(cone.hess_fact)
    cone.hess_updated || update_hess(cone)
    if !isdefined(cone, :hess_fact_mat)
        cone.hess_fact_mat = zero(cone.hess)
    end

    # do not modify the hessian during recovery
    cone.hess_fact = posdef_fact_copy!(cone.hess_fact_mat, cone.hess, false)

    cone.hess_fact_updated = true
    return issuccess(cone.hess_fact)
end

function update_inv_hess(cone::Cone)
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    Hi = cone.inv_hess.data
    update_hess_fact(cone) ? inv_fact!(Hi, cone.hess_fact) : fill!(Hi, NaN)
    cone.inv_hess_updated = true
    return cone.inv_hess
end

# fill the inverse Hessian from its products with the unit vectors
function update_inv_hess_from_prod(cone::Cone{T}) where {T <: Real}
    isdefined(cone, :inv_hess) || alloc_inv_hess!(cone)
    Hi = cone.inv_hess.data
    e = zeros(T, dimension(cone))
    for j in eachindex(e)
        e[j] = 1
        @views inv_hess_prod!(Hi[:, j], e, cone)
        e[j] = 0
    end
    cone.inv_hess_updated = true
    return cone.inv_hess
end

# row indices of nonzero elements in column j of the Hessian and inverse
hess_nz_idxs_col(cone::Cone, j::Int) = 1:dimension(cone)
hess_nz_idxs_col_tril(cone::Cone, j::Int) = j:dimension(cone)
inv_hess_nz_idxs_col(cone::Cone, j::Int) = 1:dimension(cone)
inv_hess_nz_idxs_col_tril(cone::Cone, j::Int) = j:dimension(cone)

# whether the cone has a method of hess_terms!. HypoPerLog could also have one, but with it the
# sparse factorizations fail for some large models with many active constraints
has_hess_terms(::Cone) = false

# for a cone whose Hessian is H = Diagonal(E) + X * A * X' with E > 0, two orthonormal columns
# X = [x1 x2] in the inner product of inv(Diagonal(E)), and a symmetric 2x2 matrix A that is zero or
# has one positive and one negative eigenvalue: set E, x1 and x2, and return
# (A[1, 1], A[1, 2], A[2, 2], det(H) / prod(E)). A column that A multiplies by zero can be zero
function hess_terms! end

# set E, u and v so that Diagonal(E) + u * u' - v * v' is H or inv(H), and
# Diagonal(E) - v * v' is positive definite. With D = Diagonal(E), D^(-1/2) * H * D^(-1/2) has the
# eigenvalues l1 >= 1 >= l2 > 0 besides 1, and the terms are the parts for l1 and l2. Near the
# boundary of the cone l2 is tiny, so it is found from the determinant l1 * l2 of this matrix
function split_hess!(
    E::AbstractVector{T},
    u::AbstractVector{T},
    v::AbstractVector{T},
    cone::Cone{T},
    use_inv::Bool,
) where {T <: Real}
    (x1, x2) = (u, v)
    (a, b, c, det_ratio) = hess_terms!(E, x1, x2, cone)

    # the eigenvalues of I + [a b; b c], and the rotation of x1 and x2 to the eigenvectors
    l1 = 1 + (a + c) / 2 + hypot((a - c) / 2, b)
    l2 = det_ratio / l1
    (sn, cs) = sincos(atan(2 * b, a - c) / 2)

    # rounding can put an eigenvalue that is 1 on the wrong side of it
    root(x) = sqrt(max(x, zero(T)))
    (scal1, scal2) =
        (use_inv ? (root(1 - inv(l1)), root(inv(l2) - 1)) : (root(l1 - 1), root(1 - l2)))
    @inbounds for i in eachindex(E)
        y1 = scal1 * (cs * x1[i] + sn * x2[i])
        y2 = scal2 * (cs * x2[i] - sn * x1[i])
        if use_inv
            (E[i], u[i], v[i]) = (inv(E[i]), y2 / E[i], y1 / E[i])
        else
            (u[i], v[i]) = (y1, y2)
        end
    end
    return
end

# x2 and A for the barrier -log(z - w2) - ..., where x1 is a multiple of the gradient of z, w2 is the
# squared norm of the other variables w, and zw = z - w2. In the inner product of
# inv(Diagonal(E)), the gradient of log(z) has the squared norm 2 * scal * zw / z
function norm_hess_terms!(
    x2::AbstractVector{T},
    w::AbstractVector{T},
    z::T,
    w2::T,
    zw::T,
    scal::T,
) where {T <: Real}
    x2 .= (iszero(w2) ? zero(T) : sqrt(2 / zw) / sqrt(w2)) .* w
    c = 2 * (w2 / zw)
    return (scal * c, -sqrt(2 * scal * (z / zw) * c), c)
end

# check numerics of some oracles used in proximity check TODO tune
function check_numerics(
    cone::Cone{T},
    gtol::T = sqrt(sqrt(eps(T))),
    Htol::T = 10sqrt(gtol),
) where {T <: Real}
    g = grad(cone)
    dim = length(g)
    nu = get_nu(cone)

    # grad check, written so that a NaN error fails
    (abs(1 + dot(g, cone.point) / nu) <= gtol * dim) || return false

    # inv hess check
    Hig = inv_hess_prod!(cone.vec1, g, cone)
    return abs(1 - dot(Hig, g) / nu) <= Htol * dim
end

# compute squared proximity value for a cone
# NOTE if cone is not primitive (eg nonnegative), sum and max proximities differ
function get_proxsqr(
    cone::Cone{T},
    irtmu::T,
    ::Bool,
    negtol::T = sqrt(eps(T)),
) where {T <: Real}
    g = grad(cone)
    vec1 = cone.vec1
    vec2 = cone.vec2

    @. vec1 = irtmu * cone.dual_point + g
    inv_hess_prod!(vec2, vec1, cone)
    prox_sqr = _bsum(*, vec2, vec1) # near the boundary, large terms cancel
    (prox_sqr < -negtol * length(g)) && return T(Inf) # should be positive

    return abs(prox_sqr)
end

# u'Hu for the current Hessian H and u = dir, without forming H
hess_quad(cone::Cone, dir::AbstractVector) = dot(cone.point, dder3(cone, dir))

# lower bound on the squared proximity r'H⁻¹r that does not form or factorize the current
# Hessian H: with r = irtmu * dual_point + grad, r'H⁻¹r ≥ (u'r)² / u'Hu for any u, and
# u = H₀⁻¹r for the cone's previous Hessian factorization H₀ is exact when H₀ = H; reltol is
# an empirical margin for rounding in u'Hu
function proxsqr_lower_bound(
    cone::Cone{T},
    irtmu::T,
    reltol::T = sqrt(sqrt(eps(T))),
) where {T <: Real}
    (use_dder3(cone) && isdefined(cone, :hess_fact) && issuccess(cone.hess_fact)) ||
        return zero(T)
    g = grad(cone)
    r = cone.vec1
    u = cone.vec2

    @. r = irtmu * cone.dual_point + g
    ldiv!(cone.hess_fact, copyto!(u, r))
    ru = dot(r, u)
    ru > 0 || return zero(T)
    # scaling u to u'H₀u = 1 keeps u'Hu near 1 when H₀ is near H
    u ./= sqrt(ru)
    uHu = hess_quad(cone, u)
    uHu > 0 || return zero(T)

    return (1 - reltol) * ru / uHu
end

include("nonnegative.jl")
include("possemideftri.jl")
include("doublynonnegativetri.jl")
include("possemideftrisparse/possemideftrisparse.jl")
include("linmatrixineq.jl")
include("epinorminf.jl")
include("epinormeucl.jl")
include("epipersquare.jl")
include("epinormspectraltri.jl")
include("epinormspectral.jl")
include("matrixepipersquare.jl")
include("generalizedpower.jl")
include("hypopowermean.jl")
include("hypogeomean.jl")
include("hyporootdettri.jl")
include("hypoperlog.jl")
include("hypoperlogdettri.jl")
include("epipersepspectral/epipersepspectral.jl")
include("epirelentropy.jl")
include("epitrrelentropytri.jl")
include("wsosinterpnonnegative.jl")
include("wsosinterppossemideftri.jl")
include("wsosinterpepinormone.jl")
include("wsosinterpepinormeucl.jl")

end
