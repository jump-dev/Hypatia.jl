#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
tests for primitive cone barrier oracles
=#

using Test
import Random
import Random.randn
using LinearAlgebra
using SparseArrays
import ForwardDiff
import Hypatia
import Hypatia.PolyUtils
import Hypatia.Cones
import Hypatia.RealOrComplex

Random.randn(::Type{BigFloat}, dims::Integer...) = BigFloat.(randn(dims...))

function Random.randn(::Type{Complex{BigFloat}}, dims::Integer...)
    return Complex{BigFloat}.(randn(ComplexF64, dims...))
end

# sanity check oracles
function test_oracles(
    cone::Cones.Cone{T};
    noise::T = T(1e-1),
    scale::T = T(1e-1),
    tol::Real = 1e3 * eps(T),
    init_only::Bool = false,
    init_tol::Real = tol,
) where {T <: Real}
    @test Cones.pretty_name(cone) != @invoke Cones.pretty_name(cone::Cones.Cone)

    Random.seed!(1)
    dim = Cones.dimension(cone)
    Cones.setup_data!(cone)
    Cones.reset_data(cone)

    point = zeros(T, dim)
    Cones.set_initial_point!(point, cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    @test cone.point == point

    dual_point = -Cones.grad(cone)
    Cones.load_dual_point(cone, dual_point)
    @test Cones.is_dual_feas(cone)
    @test cone.dual_point == dual_point
    @test Cones.get_proxsqr(cone, one(T), true) <= 1 # max proximity
    @test Cones.get_proxsqr(cone, one(T), false) <= dim # sum proximity

    # test centrality of initial point
    if isfinite(init_tol)
        @test point ≈ dual_point atol = init_tol rtol = init_tol
    end
    init_only && return

    # test at initial point
    prod_vec = zero(point)
    hess = Cones.hess(cone)
    @test hess * point ≈ dual_point atol = tol rtol = tol
    @test Cones.hess_prod!(prod_vec, point, cone) ≈ dual_point atol = tol rtol = tol
    inv_hess = Cones.inv_hess(cone)
    @test inv_hess * dual_point ≈ point atol = tol rtol = tol
    @test Cones.inv_hess_prod!(prod_vec, dual_point, cone) ≈ point atol = tol rtol = tol
    @test hess * inv_hess ≈ I atol = tol rtol = tol

    # perturb and scale the initial point
    perturb_scale!(point, noise, scale)
    perturb_scale!(dual_point, noise, inv(scale))

    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    Cones.load_dual_point(cone, dual_point)
    @test Cones.is_dual_feas(cone)

    # test gradient and Hessian oracles
    nu = Cones.get_nu(cone)
    grad = Cones.grad(cone)
    @test dot(point, grad) ≈ -nu atol = tol rtol = tol

    # bound from the initial point's Hessian factorization, before this point's Hessian
    proxsqr_lb = Cones.proxsqr_lower_bound(cone, one(T))

    hess = Matrix(Cones.hess(cone))
    inv_hess = Matrix(Cones.inv_hess(cone))
    @test hess * inv_hess ≈ I atol = tol rtol = tol

    @test hess * point ≈ -grad atol = tol rtol = tol
    @test Cones.hess_prod!(prod_vec, point, cone) ≈ -grad atol = tol rtol = tol
    @test Cones.inv_hess_prod!(prod_vec, grad, cone) ≈ -point atol = tol rtol = tol

    prod_mat = zeros(T, dim, dim)
    @test Cones.hess_prod!(prod_mat, inv_hess, cone) ≈ I atol = tol rtol = tol
    @test Cones.inv_hess_prod!(prod_mat, hess, cone) ≈ I atol = tol rtol = tol

    psi = dual_point + grad
    proxsqr = dot(psi, Cones.inv_hess_prod!(prod_vec, psi, cone))
    @test Cones.get_proxsqr(cone, one(T), false) ≈ proxsqr atol = tol rtol = tol

    if isdefined(cone, :hess_fact)
        @test 0 < proxsqr_lb <= proxsqr
        # the Hessian factorization is now from this point, so the bound is tight, and the
        # default margin keeps it below the proximity
        @test Cones.proxsqr_lower_bound(cone, one(T)) <= proxsqr
        proxsqr_lb = Cones.proxsqr_lower_bound(cone, one(T), zero(T))
        @test proxsqr_lb ≈ proxsqr atol = tol rtol = tol
    else
        @test iszero(proxsqr_lb)
    end

    if hasproperty(cone, :use_hess_prod_slow)
        Cones.update_use_hess_prod_slow(cone)
        @test cone.use_hess_prod_slow_updated
        @test !cone.use_hess_prod_slow
        cone.use_hess_prod_slow = true
        @test Cones.hess_prod_slow!(prod_mat, inv_hess, cone) ≈ I atol = tol rtol = tol
    end

    if Cones.use_sqrt_hess_oracles(dim + 1, cone)
        prod_mat2 = Matrix(Cones.sqrt_hess_prod!(prod_mat, inv_hess, cone)')
        @test Cones.sqrt_hess_prod!(prod_mat, prod_mat2, cone) ≈ I atol = tol rtol = tol
        Cones.inv_sqrt_hess_prod!(prod_mat2, Matrix(one(T) * I, dim, dim), cone)
        @test prod_mat2' * prod_mat2 ≈ inv_hess atol = tol rtol = tol
    end

    # test third order deriv oracle
    if Cones.use_dder3(cone)
        @test -Cones.dder3(cone, point) ≈ grad atol = tol rtol = tol

        dir = perturb_scale!(zeros(T, dim), noise, one(T))
        dder3 = Cones.dder3(cone, dir)
        @test dot(dder3, point) ≈ dot(dir, hess * dir) atol = tol rtol = tol
    end

    return
end

# check some oracles agree with ForwardDiff
function test_barrier(
    cone::Cones.Cone{T},
    barrier::Function;
    noise::T = T(1e-1),
    scale::T = T(1e-1),
    tol::Real = 1e4 * eps(T),
    TFD::Type{<:Real} = T,
) where {T <: Real}
    Random.seed!(1)
    dim = Cones.dimension(cone)
    Cones.setup_data!(cone)

    point = zeros(T, dim)
    Cones.set_initial_point!(point, cone)
    perturb_scale!(point, noise, scale)

    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)

    TFD_point = TFD.(point)

    fd_grad = ForwardDiff.gradient(barrier, TFD_point)
    @test Cones.grad(cone) ≈ fd_grad atol = tol rtol = tol

    dir = 10 * randn(T, dim)
    TFD_dir = TFD.(dir)

    barrier_dir(s, t) = barrier(s + t * TFD_dir)

    fd_hess_dir = ForwardDiff.gradient(
        s -> ForwardDiff.derivative(t -> barrier_dir(s, t), 0),
        TFD_point,
    )

    @test Cones.hess(cone) * dir ≈ fd_hess_dir atol = tol rtol = tol
    @test Cones.inv_hess(cone) * fd_hess_dir ≈ dir atol = tol rtol = tol
    prod_vec = zero(dir)
    @test Cones.hess_prod!(prod_vec, dir, cone) ≈ fd_hess_dir atol = tol rtol = tol
    @test Cones.inv_hess_prod!(prod_vec, fd_hess_dir, cone) ≈ dir atol = tol rtol = tol

    if Cones.use_dder3(cone)
        fd_third_dir = ForwardDiff.gradient(
            s2 -> ForwardDiff.derivative(
                s -> ForwardDiff.derivative(t -> barrier_dir(s2, t), s),
                0,
            ),
            TFD_point,
        )

        @test -2 * Cones.dder3(cone, dir) ≈ fd_third_dir atol = tol rtol = tol
    end

    return
end

# show time and memory allocation for oracles
function show_time_alloc(
    cone::Cones.Cone{T};
    noise::T = T(1e-4),
    scale::T = T(1e-1),
) where {T <: Real}
    Random.seed!(1)
    dim = Cones.dimension(cone)
    println("dimension: ", dim)

    println("setup_data")
    @time Cones.setup_data!(cone)
    Cones.reset_data(cone)

    point = zeros(T, dim)
    Cones.set_initial_point!(point, cone)
    perturb_scale!(point, noise, scale)
    Cones.load_point(cone, point)
    @assert Cones.is_feas(cone)

    dual_point = -Cones.grad(cone)
    perturb_scale!(dual_point, noise, inv(scale))
    Cones.load_dual_point(cone, dual_point)
    @assert Cones.is_dual_feas(cone)

    Cones.reset_data(cone)

    Cones.load_point(cone, point)
    println("is_feas")
    @time Cones.is_feas(cone)

    Cones.load_dual_point(cone, dual_point)
    println("is_dual_feas")
    @time Cones.is_dual_feas(cone)

    println("grad")
    @time Cones.grad(cone)
    println("hess (with allocate)")
    @time Cones.hess(cone)
    println("inv_hess (with allocate)")
    @time Cones.inv_hess(cone)

    point1 = randn(T, dim)
    point2 = zero(point1)
    println("hess_prod")
    @time Cones.hess_prod!(point2, point1, cone)
    println("inv_hess_prod")
    @time Cones.inv_hess_prod!(point2, point1, cone)

    if hasproperty(cone, :use_hess_prod_slow)
        cone.use_hess_prod_slow_updated = true
        cone.use_hess_prod_slow = true
        println("hess_prod_slow")
        @time Cones.hess_prod_slow!(point2, point1, cone)
    end

    if Cones.use_sqrt_hess_oracles(dim + 1, cone)
        println("sqrt_hess_prod")
        @time Cones.sqrt_hess_prod!(point2, point1, cone)
        println("inv_sqrt_hess_prod")
        @time Cones.inv_sqrt_hess_prod!(point2, point1, cone)
    end

    if Cones.use_dder3(cone)
        println("dder3")
        @time Cones.dder3(cone, point1)
    end

    println("get_proxsqr")
    @time Cones.get_proxsqr(cone, one(T), true)

    return
end

# With slack ζ, the Hessian is ∇ζ ∇ζ' / ζ² plus a matrix with a zero row for u, so for
# b = c ∇ζ / ζ the inverse Hessian satisfies b' H⁻¹ b = c², which the product must keep
# although it sums terms of size 1 / ζ; for random b, H⁻¹ b must match a BigFloat solve in
# the local norm √(e' H e), which covers the (v, w) block that the first check cannot see
function test_slack_normal(
    cone::Cones.Cone{T},
    cone_big::Cones.Cone{BigFloat},
    point::Vector{T},
    normal::Vector{T},
) where {T <: Real}
    Cones.setup_data!(cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    ζ = inv(abs(Cones.grad(cone)[1]))
    @test ζ < 2 * sqrt(eps(T))

    c = T(9) / 8
    b = (c / ζ) * normal
    @test dot(b, Cones.inv_hess_prod!(zero(b), b, cone)) ≈ c^2 rtol = eps(T)^(3 / 4)

    bs = [randn(T, length(point)) for _ in 1:2]
    prods = [Cones.inv_hess_prod!(zero(b), b, cone) for b in bs]
    tol = 10 * sqrt(eps(T))
    setprecision(BigFloat, 2 * precision(BigFloat)) do
        H = big_hess(cone_big, point)
        for (b, prod) in zip(bs, prods)
            ref = H \ BigFloat.(b)
            e = prod - ref
            @test sqrt(dot(e, H * e) / dot(b, ref)) < tol
        end
    end
    return
end

function big_hess(cone_big::Cones.Cone{BigFloat}, point::Vector{<:Real})
    Cones.setup_data!(cone_big)
    Cones.reset_data(cone_big)
    Cones.load_point(cone_big, BigFloat.(point))
    @test Cones.is_feas(cone_big)
    Cones.grad(cone_big)
    return Matrix(Symmetric(Cones.hess(cone_big), :U))
end

# at extreme but representable scales, the products must match the same oracles in
# BigFloat, whose exponent range is far wider
function test_oracle_range(
    cone::Cones.Cone{T},
    cone_big::Cones.Cone{BigFloat},
    point::Vector{T},
    dir::Vector{T},
    oracles::Tuple,
) where {T <: Real}
    for (c, x) in ((cone, point), (cone_big, BigFloat.(point)))
        Cones.setup_data!(c)
        Cones.reset_data(c)
        Cones.load_point(c, x)
        @test Cones.is_feas(c)
        Cones.grad(c)
    end
    for f in oracles
        ref = T.(f(zeros(BigFloat, length(dir)), BigFloat.(dir), cone_big))
        @test all(isapprox.(f(zero(dir), dir, cone), ref, rtol = sqrt(eps(T))))
    end
    return
end

function perturb_scale!(point::Vector{T}, noise::T, scale::T) where {T <: Real}
    if !iszero(noise)
        @. point += 2 * noise * rand(T) - noise
    end
    if !isone(scale)
        point .*= scale
    end
    return point
end

# cone utilities

logdet_pd(W::Hermitian) = logdet(cholesky!(copy(W)))

new_vec(w::Vector, dw::Int, T::Type{<:Real}) = copy(w)

function new_vec(w::Vector, dw::Int, R::Type{Complex{T}}) where {T <: Real}
    wR = zeros(Complex{eltype(w)}, dw)
    Cones.vec_copyto!(wR, w)
    return wR
end

function new_herm(w::Vector, dW::Int, T::Type{<:Real})
    W = zeros(eltype(w), dW, dW)
    Cones.svec_to_smat!(W, w, sqrt(T(2)))
    return Hermitian(W, :U)
end

function new_herm(w::Vector, dW::Int, R::Type{Complex{T}}) where {T <: Real}
    W = zeros(Complex{eltype(w)}, dW, dW)
    Cones.svec_to_smat!(W, w, sqrt(T(2)))
    return Hermitian(W, :U)
end

function rand_sppsd_pattern(dW::Int)
    sparsity = inv(sqrt(dW))
    (row_idxs, col_idxs, _) = findnz(tril!(sprand(Bool, dW, dW, sparsity)) + I)
    return (row_idxs, col_idxs)
end

# svec of a random Hermitian matrix with smallest eigenvalue 1e-8
function rand_herm_near_boundary(dW::Int, R::Type{<:RealOrComplex})
    T = real(R)
    W = new_herm(randn(T, Cones.svec_length(R, dW)), dW, R)
    W += (T(1e-8) - eigmin(W)) * I
    return Cones.smat_to_svec!(zeros(T, Cones.svec_length(R, dW)), W, sqrt(T(2)))
end

function rand_herms(ds::Int, n::Int, R)
    Ps = Vector{Matrix{R}}(undef, n)
    A_1_half = randn(R, ds, ds)
    Ps[1] = A_1_half * A_1_half' + I
    for i in 2:n
        temp = randn(R, ds, ds)
        Ps[i] = temp + temp'
    end
    return Ps
end

function rand_powers(T, d)
    Random.seed!(1)
    α = rand(T, d) .+ 1
    α ./= sum(α)
    return α
end

# relative errors of the inverse Hessian oracles at point, against the BigFloat Hessian
function inv_hess_errors(cone::Cones.Cone{T}, barrier::Function, point::Vector{T}) where {T}
    Cones.setup_data!(cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    r = randn(T, length(point))
    x = big.(point)
    chunk = ForwardDiff.Chunk{1}()
    H = ForwardDiff.hessian(barrier, x, ForwardDiff.HessianConfig(barrier, x, chunk))
    Hir = H \ big.(r)
    relerr(x) = Float64(norm(x - Hir) / norm(Hir))
    return (
        relerr(Cones.inv_hess(cone) * r),
        relerr(Cones.inv_hess_prod!(zero(r), r, cone)),
    )
end

# relative errors in the local norms of hess_prod_slow!, inv_hess_prod! and dder3 at point,
# along Hessian-scaled directions, against the BigFloat derivatives of the barrier
function local_norm_errors(
    cone::Cones.Cone{T},
    barrier::Function,
    point::Vector{T},
) where {T}
    Cones.setup_data!(cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    if hasproperty(cone, :use_hess_prod_slow)
        Cones.update_use_hess_prod_slow(cone)
        cone.use_hess_prod_slow = true
    end
    x = big.(point)
    # chunk size 1 compiles much faster than the default in BigFloat
    chunk = ForwardDiff.Chunk{1}()
    H = ForwardDiff.hessian(barrier, x, ForwardDiff.HessianConfig(barrier, x, chunk))
    H_fact = cholesky(Symmetric(H))
    z = T.(H_fact \ big.(randn(T, length(point))))
    Hz = H * big.(z)
    r = T.(H * big.(randn(T, length(point))))
    Hir = H_fact \ big.(r)
    grad(y) =
        ForwardDiff.gradient(barrier, y, ForwardDiff.GradientConfig(barrier, y, chunk))
    dir3(t) = ForwardDiff.derivative(s -> grad(x + s * z), t)
    d3 = -ForwardDiff.derivative(dir3, zero(BigFloat)) / 2
    dual_norm(v) = sqrt(dot(v, H_fact \ v))
    local_norm(v) = sqrt(dot(v, H * v))
    hess_err = dual_norm(Cones.hess_prod_slow!(zero(z), z, cone) - Hz) / dual_norm(Hz)
    Hi_r = Cones.inv_hess_prod!(zero(r), r, cone)
    inv_hess_err = local_norm(Hi_r - Hir) / local_norm(Hir)
    dder3_err = dual_norm(Cones.dder3(cone, z) - d3) / dot(z, Hz)
    return (
        hess = Float64(hess_err),
        inv_hess = Float64(inv_hess_err),
        dder3 = Float64(dder3_err),
    )
end

# real Ps for WSOS cones, use unit box domain
function rand_interp(num_vars::Int, halfdeg::Int, T::Type{<:Real})
    Random.seed!(1)
    domain = PolyUtils.BoxDomain{T}(-ones(T, num_vars), ones(T, num_vars))
    (d, _, Ps, _) = PolyUtils.interpolate(domain, halfdeg, sample = false)
    return (d, Ps)
end

# complex Ps for WSOS cones, use unit ball domain
function rand_interp(num_vars::Int, halfdeg::Int, R::Type{<:Complex{<:Real}})
    Random.seed!(1)
    gs = [z -> 1 - sum(abs2, z)]
    g_halfdegs = [1]
    (points, Ps) = PolyUtils.interpolate(R, halfdeg, num_vars, gs, g_halfdegs)
    d = length(points)
    return (d, Ps)
end

# cones

# Nonnegative
function test_oracles(C::Type{<:Cones.Nonnegative})
    for d in [1, 2, 6]
        test_oracles(C(d))
    end
end

function test_barrier(C::Type{<:Cones.Nonnegative})
    barrier = (s -> -sum(log, s))
    return test_barrier(C(3), barrier)
end

show_time_alloc(C::Type{<:Cones.Nonnegative}) = show_time_alloc(C(9))

# PosSemidefTri
function test_oracles(C::Type{Cones.PosSemidefTri{T, R}}) where {T, R}
    for dW in [1, 2, 3, 5]
        test_oracles(C(Cones.svec_length(R, dW)))
    end
end

function test_barrier(C::Type{Cones.PosSemidefTri{T, R}}) where {T, R}
    dW = 3
    barrier(s) = -logdet_pd(Hermitian(new_herm(s, dW, R), :U))
    test_barrier(C(Cones.svec_length(R, dW)), barrier)
    # near the boundary
    Random.seed!(1)
    point = rand_herm_near_boundary(dW, R)
    @test maximum(local_norm_errors(C(length(point)), barrier, point)) < 1e-6
    return
end

function show_time_alloc(C::Type{Cones.PosSemidefTri{T, R}}) where {T, R}
    return show_time_alloc(C(Cones.svec_length(R, 4)))
end

# DoublyNonnegativeTri
function test_oracles(C::Type{Cones.DoublyNonnegativeTri{T}}) where {T}
    for dW in [1, 2, 5]
        test_oracles(C(Cones.svec_length(dW)), init_tol = sqrt(eps(T)))
    end
    for dW in [10, 20]
        test_oracles(C(Cones.svec_length(dW)), init_tol = sqrt(eps(T)), init_only = true)
    end
end

function test_barrier(C::Type{Cones.DoublyNonnegativeTri{T}}) where {T}
    dW = 3
    function barrier(s)
        W = new_herm(s, dW, T)
        offdiags = vcat([Cones.svec_length(i - 1) .+ (1:(i - 1)) for i in 2:dW]...)
        return -logdet_pd(Hermitian(W, :U)) - sum(log, s[offdiags])
    end
    return test_barrier(C(Cones.svec_length(dW)), barrier)
end

show_time_alloc(C::Type{<:Cones.DoublyNonnegativeTri}) = show_time_alloc(C(10))

# PosSemidefTriSparse
function test_oracles(C::Type{<:Cones.PosSemidefTriSparse})
    for dW in [1, 2, 10, 25, 40]
        test_oracles(C(dW, rand_sppsd_pattern(dW)...))
    end
end

function test_barrier(
    C::Type{<:Cones.PosSemidefTriSparse{<:Cones.PSDSparseImpl, T, T}},
) where {T}
    dW = 20
    (row_idxs, col_idxs) = rand_sppsd_pattern(dW)
    invrt2 = inv(sqrt(T(2)))
    function barrier(s)
        scal_s = copy(s)
        scal_s[row_idxs .!= col_idxs] .*= invrt2
        W = Matrix(sparse(row_idxs, col_idxs, scal_s, dW, dW))
        return -logdet_pd(Hermitian(W, :L))
    end
    return test_barrier(C(dW, row_idxs, col_idxs), barrier)
end

function test_barrier(
    C::Type{<:Cones.PosSemidefTriSparse{<:Cones.PSDSparseImpl, T, Complex{T}}},
) where {T}
    invrt2 = inv(sqrt(T(2)))
    function smat(s, dW, row_idxs, col_idxs)
        scal_s = zeros(Complex{eltype(s)}, length(row_idxs))
        idx = 1
        for i in eachindex(scal_s)
            if row_idxs[i] == col_idxs[i]
                scal_s[i] = s[idx]
                idx += 1
            else
                scal_s[i] = invrt2 * Complex(s[idx], s[idx + 1])
                idx += 2
            end
        end
        return Hermitian(Matrix(sparse(row_idxs, col_idxs, scal_s, dW, dW)), :L)
    end
    dW = 20
    (row_idxs, col_idxs) = rand_sppsd_pattern(dW)
    barrier(s) = -logdet_pd(smat(s, dW, row_idxs, col_idxs))
    test_barrier(C(dW, row_idxs, col_idxs), barrier)
    # near the boundary (smallest eigenvalue 1e-8), on a smaller pattern
    Random.seed!(1)
    (rows_b, cols_b) = rand_sppsd_pattern(10)
    barrier_b(s) = -logdet_pd(smat(s, 10, rows_b, cols_b))
    cone = C(10, rows_b, cols_b)
    id = Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone)
    point = randn(T, Cones.dimension(cone))
    point .+= (T(1e-8) - eigmin(smat(point, 10, rows_b, cols_b))) * id
    errs = local_norm_errors(cone, barrier_b, point)
    # inv_hess_prod! is not checked: it factorizes the explicit Hessian, which is less
    # accurate here
    @test errs.hess < 1e-6
    # with c the condition number of the point's matrix, dder3 should err by about eps √c
    @test errs.dder3 < 1e6 * eps(T)
    return
end

function show_time_alloc(C::Type{<:Cones.PosSemidefTriSparse})
    return show_time_alloc(C(15, rand_sppsd_pattern(15)...))
end

# LinMatrixIneq
function test_oracles(C::Type{Cones.LinMatrixIneq{T, R}}) where {T, R}
    Random.seed!(1)
    for ds in (2, 3, 4), n in (2, 2, 3)
        test_oracles(C(rand_herms(ds, n, R)), noise = T(1e-2), init_tol = Inf)
    end
    if Hypatia.USE_GPL_LIBS && T <: LinearAlgebra.BlasFloat
        # sparse Aᵢ, where CHOLMOD's fill-reducing ordering can permute the sum
        for ds in (5, 8), n in (2, 3)
            Ps = [sparse(one(R) * I, ds, ds)]
            for _ in 2:n
                temp = sprandn(R, ds, ds, 0.3)
                push!(Ps, temp + temp')
            end
            test_oracles(C(Ps), noise = T(1e-2), init_tol = Inf)
        end
    end
end

function test_barrier(C::Type{Cones.LinMatrixIneq{T, R}}) where {T, R}
    Random.seed!(1)
    Ps = rand_herms(2, 2, R)
    barrier(s) = -logdet_pd(Hermitian(sum(s[i] * Ps[i] for i in eachindex(s)), :U))
    return test_barrier(C(Ps), barrier)
end

function show_time_alloc(C::Type{Cones.LinMatrixIneq{T, R}}) where {T, R}
    return show_time_alloc(C(rand_herms(3, 4, R)))
end

# EpiNormInf
function test_oracles(C::Type{Cones.EpiNormInf{T, R}}) where {T, R}
    for dw in [1, 2, 5]
        test_oracles(C(1 + Cones.vec_length(R, dw)))
    end
end

function test_barrier(C::Type{Cones.EpiNormInf{T, R}}) where {T, R}
    dw = 3
    function barrier(s)
        u = s[1]
        w = new_vec(s[2:end], dw, R)
        return -sum(log(abs2(u) - abs2(wi)) for wi in w) + (dw - 1) * log(u)
    end
    return test_barrier(C(1 + Cones.vec_length(R, dw)), barrier)
end

show_time_alloc(C::Type{<:Cones.EpiNormInf}) = show_time_alloc(C(9))

# EpiNormEucl
function test_oracles(C::Type{<:Cones.EpiNormEucl})
    for dw in [1, 2, 5]
        test_oracles(C(1 + dw))
    end
end

function test_barrier(C::Type{<:Cones.EpiNormEucl})
    function barrier(s)
        (u, w) = (s[1], s[2:end])
        return -log(abs2(u) - sum(abs2, w))
    end
    return test_barrier(C(3), barrier)
end

show_time_alloc(C::Type{<:Cones.EpiNormEucl}) = show_time_alloc(C(9))

# EpiPerSquare
function test_oracles(C::Type{<:Cones.EpiPerSquare})
    for dw in [1, 2, 5]
        test_oracles(C(2 + dw))
    end
end

function test_barrier(C::Type{<:Cones.EpiPerSquare})
    function barrier(s)
        (u, v, w) = (s[1], s[2], s[3:end])
        return -log(2 * u * v - sum(abs2, w))
    end
    return test_barrier(C(4), barrier)
end

show_time_alloc(C::Type{<:Cones.EpiPerSquare}) = show_time_alloc(C(9))

# EpiNormSpectralTri
function test_oracles(C::Type{Cones.EpiNormSpectralTri{T, R}}) where {T, R}
    for d in [1, 2, 3, 5]
        test_oracles(C(1 + Cones.svec_length(R, d)))
    end
end

function test_barrier(C::Type{Cones.EpiNormSpectralTri{T, R}}) where {T, R}
    d = 3
    function barrier(s)
        u = s[1]
        W = Hermitian(new_herm(s[2:end], d, R), :U)
        return -logdet_pd(Hermitian(abs2(u) * I - W * W')) + (d - 1) * log(u)
    end
    return test_barrier(C(1 + Cones.svec_length(R, d)), barrier)
end

function show_time_alloc(C::Type{Cones.EpiNormSpectralTri{T, R}}) where {T, R}
    return show_time_alloc(C(1 + Cones.svec_length(R, 4)))
end

# EpiNormSpectral
function test_oracles(C::Type{<:Cones.EpiNormSpectral})
    for (dr, ds) in [(1, 1), (1, 2), (2, 2), (2, 4), (3, 4)]
        test_oracles(C(dr, ds))
    end
end

function test_barrier(C::Type{Cones.EpiNormSpectral{T, R}}) where {T, R}
    (dr, ds) = (2, 3)
    function barrier(s)
        u = s[1]
        W = reshape(new_vec(s[2:end], dr * ds, R), dr, ds)
        return -logdet_pd(Hermitian(abs2(u) * I - W * W')) + (dr - 1) * log(u)
    end
    return test_barrier(C(dr, ds), barrier)
end

show_time_alloc(C::Type{<:Cones.EpiNormSpectral}) = show_time_alloc(C(2, 3))

# MatrixEpiPerSquare
function test_oracles(C::Type{<:Cones.MatrixEpiPerSquare})
    for (dr, ds) in [(1, 1), (1, 2), (2, 2), (2, 4), (3, 4)]
        test_oracles(C(dr, ds))
    end
end

function test_barrier(C::Type{Cones.MatrixEpiPerSquare{T, R}}) where {T, R}
    function barrier(s, dr, ds)
        du = Cones.svec_length(R, dr)
        U = new_herm(s[1:du], dr, R)
        v = s[du + 1]
        W = reshape(new_vec(s[(du + 2):end], dr * ds, R), dr, ds)
        return -logdet_pd(Hermitian(2 * v * U - W * W', :U)) + (dr - 1) * log(v)
    end
    test_barrier(C(2, 2), s -> barrier(s, 2, 2))
    # near the boundary, where 2vU - WWᴴ has eigenvalues 1e-12, 1 and 2
    (dr, ds) = (3, 4)
    du = Cones.svec_length(R, dr)
    W = randn(R, dr, ds)
    Q = Matrix(qr(randn(R, dr, dr)).Q)
    U = (W * W' + Q * Diagonal(T[1e-12, 1, 2]) * Q') / 2
    cone = C(dr, ds)
    point = zeros(T, Cones.dimension(cone))
    @views Cones.smat_to_svec!(point[1:du], U, sqrt(T(2)))
    point[du + 1] = 1
    @views Cones.vec_copyto!(point[(du + 2):end], W)
    barrier_b(s) = barrier(s, dr, ds)
    @test maximum(inv_hess_errors(cone, barrier_b, point)) < 1e-6
    @test maximum(local_norm_errors(cone, barrier_b, point)) < 1e-2
    return
end

show_time_alloc(C::Type{<:Cones.MatrixEpiPerSquare}) = show_time_alloc(C(2, 2))

# GeneralizedPower
function test_oracles(C::Type{Cones.GeneralizedPower{T}}) where {T}
    for (du, dw) in [(2, 1), (3, 2), (4, 1), (2, 4)]
        test_oracles(C(rand_powers(T, du), dw))
    end
end

function test_barrier(C::Type{Cones.GeneralizedPower{T}}) where {T}
    (du, dw) = (4, 2)
    α = rand_powers(T, du)
    function barrier(s, β = α)
        (u, w) = (s[1:du], s[(du + 1):end])
        return -log(exp(2 * sum(β[i] * log(u[i]) for i in eachindex(u))) - sum(abs2, w)) -
               sum((1 - β[i]) * log(u[i]) for i in eachindex(u))
    end
    test_barrier(C(α, dw), barrier)
    # near the boundary, against the barrier with the normalized powers in BigFloat
    β = big.(α) ./ sum(big.(α))
    u0 = T[1, 2, 3, 4]
    z = exp(2 * sum(β .* log.(big.(u0))))
    point = vcat(u0, T.(fill(sqrt(z * (1 - big(1e-12)) / dw), dw)))
    cone = C(α, dw)
    @test maximum(inv_hess_errors(cone, s -> barrier(s, β), point)) < 1e-6
    @test Cones.check_numerics(cone)
    return
end

function show_time_alloc(C::Type{Cones.GeneralizedPower{T}}) where {T}
    return show_time_alloc(C(rand_powers(T, 4), 5))
end

# HypoPowerMean
function test_oracles(C::Type{Cones.HypoPowerMean{T}}) where {T}
    for dw in [1, 2, 5]
        test_oracles(C(rand_powers(T, dw)), init_tol = 1e-2)
    end
    for dw in [15, 40, 100]
        test_oracles(C(rand_powers(T, dw)), init_tol = 1e-1, init_only = true)
    end
end

function test_barrier(C::Type{Cones.HypoPowerMean{T}}) where {T}
    α = rand_powers(T, 4)
    function barrier(s, β = α)
        (u, w) = (s[1], s[2:end])
        return -log(exp(sum(β[i] * log(w[i]) for i in eachindex(w))) - u) - sum(log, w)
    end
    test_barrier(C(α), barrier)
    # near the boundary, against the barrier with the normalized powers in BigFloat
    β = big.(α) ./ sum(big.(α))
    w0 = T[1, 2, 3, 4]
    u0 = T(exp(sum(β .* log.(big.(w0)))) * (1 - big(1e-12)))
    cone = C(α)
    @test maximum(inv_hess_errors(cone, s -> barrier(s, β), vcat(u0, w0))) < 1e-6
    @test Cones.check_numerics(cone)
    return
end

function show_time_alloc(C::Type{Cones.HypoPowerMean{T}}) where {T}
    return show_time_alloc(C(rand_powers(T, 8)))
end

# HypoGeoMean
function test_oracles(C::Type{<:Cones.HypoGeoMean})
    for dw in [1, 2, 5]
        test_oracles(C(1 + dw))
    end
end

function test_barrier(C::Type{Cones.HypoGeoMean{T}}) where {T}
    function barrier(s)
        (u, w) = (s[1], s[2:end])
        sumlogw = sum(log, w)
        return -log(exp(sumlogw / length(w)) - u) - sumlogw
    end
    test_barrier(C(3), barrier)

    function load_feas(x)
        cone = C(length(x))
        Cones.setup_data!(cone)
        Cones.reset_data(cone)
        Cones.load_point(cone, x)
        @test Cones.is_feas(cone)
        Cones.grad(cone)
        return cone
    end
    # near the boundary, at w = 1: H (d ζ², 0, ..., 0) = (d, -1, ..., -1)
    cone = load_feas(vcat(1 - 10 * eps(T)^T(0.75), ones(T, 5)))
    prod = Cones.inv_hess_prod!(zeros(T, 6), vcat(T(5), fill(-one(T), 5)), cone)
    @test prod ≈ vcat(5 * abs2(cone.ζ), zeros(T, 5))
    # far inside, where 1 + η rounds to 1, compared in the local norm
    x = T[-exp2(T(precision(T) + 10)), exp2(24), exp2(-20), exp2(-20), exp2(-20)]
    cone = load_feas(x)
    r = T[0, 0, 1, 0, 0]
    prod = Cones.inv_hess_prod!(zeros(T, 5), r, cone)
    err = prod - Cones.inv_hess(cone) * r
    @test dot(err, Cones.hess(cone) * err) <= eps(T) * dot(r, prod)
    return
end

show_time_alloc(C::Type{<:Cones.HypoGeoMean}) = show_time_alloc(C(9))

# HypoRootdetTri
function test_oracles(C::Type{Cones.HypoRootdetTri{T, R}}) where {T, R}
    for dW in [1, 2, 4]
        test_oracles(C(1 + Cones.svec_length(R, dW)))
    end
end

function test_barrier(C::Type{Cones.HypoRootdetTri{T, R}}) where {T, R}
    dW = 3
    function barrier(s)
        (u, w) = (s[1], s[2:end])
        logdet_W = logdet_pd(new_herm(w, dW, R))
        return -log(exp(logdet_W / dW) - u) - logdet_W
    end
    test_barrier(C(1 + Cones.svec_length(R, dW)), barrier)
    # near the boundary of W
    Random.seed!(1)
    w = rand_herm_near_boundary(dW, R)
    point = vcat(exp(logdet_pd(new_herm(w, dW, R)) / dW) / 2, w)
    @test maximum(local_norm_errors(C(length(point)), barrier, point)) < 1e-6
    # near the boundary of the hypograph
    w = Cones.smat_to_svec!(zeros(T, length(point) - 1), Matrix{R}(I, dW, dW), sqrt(T(2)))
    point = vcat(1 - T(1e-8), w)
    @test maximum(local_norm_errors(C(length(point)), barrier, point)) < 1e-6
    return
end

function show_time_alloc(C::Type{Cones.HypoRootdetTri{T, R}}) where {T, R}
    return show_time_alloc(C(1 + Cones.svec_length(R, 3)))
end

# HypoPerLog
function test_oracles(C::Type{Cones.HypoPerLog{T}}) where {T}
    for dw in [1, 2, 5]
        test_oracles(C(2 + dw), init_tol = 1e-5)
    end
    for dw in [15, 40, 100]
        test_oracles(C(2 + dw), init_tol = 1e-1, init_only = true)
    end

    v = T(3) / 2
    w = T[7, 13, 21] / 10
    ϕ = sum(log(wi / v) for wi in w)
    u = v * ϕ - sqrt(eps(T))
    test_slack_normal(
        C(2 + length(w)),
        Cones.HypoPerLog{BigFloat}(2 + length(w)),
        vcat(u, v, w),
        vcat(-1, ϕ - length(w), v ./ w),
    )

    T <: Union{Float32, Float64} || return
    M = floatmax(T)
    for (point, dir) in (
        (T[-5, 1, exp(T(-4))], T[0, 5 * (M / 16), 0]),
        (T[-4, 1, 1], T[9 * (M / 128), 0, -5 * (M / 8)]),
    )
        test_oracle_range(
            C(3),
            Cones.HypoPerLog{BigFloat}(3),
            point,
            dir,
            (Cones.inv_hess_prod!,),
        )
    end
    return
end

function test_barrier(C::Type{<:Cones.HypoPerLog})
    function barrier(s)
        (u, v, w) = (s[1], s[2], s[3:end])
        return -log(v * sum(log(wi / v) for wi in w) - u) - log(v) - sum(log, w)
    end
    return test_barrier(C(4), barrier)
end

show_time_alloc(C::Type{<:Cones.HypoPerLog}) = show_time_alloc(C(10))

# HypoPerLogdetTri
function test_oracles(C::Type{Cones.HypoPerLogdetTri{T, R}}) where {T, R}
    for dW in [1, 2, 4]
        test_oracles(C(2 + Cones.svec_length(R, dW)), init_tol = 1e-4)
    end
    for dW in [8, 12]
        test_oracles(C(2 + Cones.svec_length(R, dW)), init_tol = 1e-1, init_only = true)
    end

    dW = 3
    v = T(3) / 2
    W = Matrix{R}(T[2 1//2 1//10; 1//2 3//2 3//10; 1//10 3//10 6//5])
    if R <: Complex
        W += im * T[0 1//5 1//10; -1//5 0 -1//20; -1//10 1//20 0]
    end
    ϕ = logdet_pd(Hermitian(W)) - dW * log(v)
    u = v * ϕ - sqrt(eps(T))
    rt2 = sqrt(T(2))
    w = Cones.smat_to_svec!(zeros(T, Cones.svec_length(R, dW)), W, rt2)
    Wi = Matrix(inv(Hermitian(W)))
    normal = vcat(-1, ϕ - dW, Cones.smat_to_svec!(zero(w), v * Wi, rt2))
    Rbig = (R <: Complex ? Complex{BigFloat} : BigFloat)
    dim = 2 + length(w)
    test_slack_normal(
        C(dim),
        Cones.HypoPerLogdetTri{BigFloat, Rbig}(dim),
        vcat(u, v, w),
        normal,
    )
    if T <: Union{Float32, Float64}
        M = floatmax(T)
        for (point, dir) in (
            (T[-5, 1, exp(T(-4))], T[0, 5 * (M / 16), 0]),
            (T[-4, 1, 1], T[9 * (M / 128), 0, -5 * (M / 8)]),
        )
            cone_big = Cones.HypoPerLogdetTri{BigFloat, Rbig}(3)
            test_oracle_range(C(3), cone_big, point, dir, (Cones.inv_hess_prod!,))
        end
    end

    # W within a few ulps of singular in Float64 (these points round to infeasible ones in
    # Float32, and are far from singular at BigFloat precision): the first entry must not
    # divide the rounding of the (v, W) block by W
    T == Float64 || return
    for (x, b2) in (
        ([-36.10615338911715, 1, 1, 1.9375, 1.8769531250000002], 37.04365338911715),
        ([-33.77106466687737, 1, 1, 4.5, 10.125000000000004], 35.27106466687737),
    )
        W = Matrix{R}([x[3] x[4]/rt2; x[4]/rt2 x[5]])
        w = Cones.smat_to_svec!(zeros(T, Cones.svec_length(R, 2)), W, rt2)
        point = vcat(x[1:2], w)
        cone = C(length(point))
        Cones.setup_data!(cone)
        Cones.load_point(cone, point)
        @test Cones.is_feas(cone)
        Cones.grad(cone)
        b = vcat(1, b2, zero(w))
        ref =
            big_hess(Cones.HypoPerLogdetTri{BigFloat, Rbig}(length(point)), point) \ big.(b)
        @test dot(b, Cones.inv_hess_prod!(zero(b), b, cone)) ≈ dot(b, ref) rtol = 1e-6
    end
    return
end

function test_barrier(C::Type{Cones.HypoPerLogdetTri{T, R}}) where {T, R}
    dW = 3
    function barrier(s)
        (u, v, w) = (s[1], s[2], s[3:end])
        W = new_herm(w, dW, R)
        return -log(v * logdet_pd(W / v) - u) - log(v) - logdet_pd(W)
    end
    test_barrier(C(2 + Cones.svec_length(R, dW)), barrier)
    # near the boundary of W
    Random.seed!(1)
    w = rand_herm_near_boundary(dW, R)
    point = vcat(logdet_pd(new_herm(w, dW, R)) - 1, 1, w)
    @test maximum(local_norm_errors(C(length(point)), barrier, point)) < 1e-6
    return
end

function show_time_alloc(C::Type{Cones.HypoPerLogdetTri{T, R}}) where {T, R}
    return show_time_alloc(C(2 + Cones.svec_length(R, 3)))
end

# EpiPerSepSpectral
function test_oracles(C::Type{<:Cones.EpiPerSepSpectral})
    for h_fun in sep_spectral_funs
        @test Cones.pretty_name(h_fun) !=
              @invoke Cones.pretty_name(h_fun::Cones.SepSpectralFun)
        for d in [1, 2, 3, 6]
            test_oracles(C(h_fun, d), init_tol = Inf)
        end
    end
end

function test_barrier(C::Type{<:Cones.EpiPerSepSpectral{<:Cones.VectorCSqr}})
    for h_fun in sep_spectral_funs
        function barrier(s)
            (u, v, w) = (s[1], s[2], s[3:end])
            return -log(u - v * Cones.h_val(w ./ v, h_fun)) - log(v) - sum(log, w)
        end
        test_barrier(C(h_fun, 3), barrier)
    end
end

function test_barrier(
    C::Type{<:Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, R}}},
) where {T, R}
    dW = 3
    for h_fun in sep_spectral_funs
        function barrier(s)
            (u, v, w) = (s[1], s[2], s[3:end])
            Wλ = eigen(new_herm(w, dW, R)).values
            return -log(u - v * Cones.h_val(Wλ ./ v, h_fun)) - log(v) - sum(log, Wλ)
        end
        test_barrier(C(h_fun, dW), barrier)
        # the cutoffs do not depend on h_fun, and BigFloat derivatives are slow to compile
        h_fun == first(sep_spectral_funs) || continue
        # clustered eigenvalues
        test_barrier(C(h_fun, dW), barrier, noise = T(1e-6), TFD = BigFloat)
        # partly clustered eigenvalues, where the near-equal formulas limit the accuracy
        test_barrier(C(h_fun, dW), barrier, noise = T(1e-5), tol = 2e-10, TFD = BigFloat)
    end
end

function show_time_alloc(C::Type{<:Cones.EpiPerSepSpectral{<:Cones.VectorCSqr}})
    return show_time_alloc(C(first(sep_spectral_funs), 9))
end

function show_time_alloc(C::Type{<:Cones.EpiPerSepSpectral{<:Cones.MatrixCSqr}})
    return show_time_alloc(C(first(sep_spectral_funs), 4))
end

# EpiRelEntropy
function test_oracles(C::Type{Cones.EpiRelEntropy{T}}) where {T}
    for dw in [1, 2, 4]
        test_oracles(C(1 + 2 * dw), init_tol = 1e-5)
    end
    for dw in [15, 40, 100]
        test_oracles(C(1 + 2 * dw), init_tol = 1e-1, init_only = true)
    end

    v = T[3 // 2, 3 // 4, 5 // 2]
    w = T[7, 13, 21] / 10
    lwv = log.(w ./ v)
    u = dot(w, lwv) + sqrt(eps(T))
    normal = vcat(1, w ./ v, -(lwv .+ 1))
    dim = 1 + 2 * length(w)
    test_slack_normal(C(dim), Cones.EpiRelEntropy{BigFloat}(dim), vcat(u, v, w), normal)

    T <: Union{Float32, Float64} || return
    # one column across many pairs at slack 4 ε, whose terms in the first entry cancel the
    # u term (first point) or each other (second point, along directions with ∇z' d = 0,
    # where H d = b)
    function load_relent(point)
        cone = C(length(point))
        Cones.setup_data!(cone)
        Cones.load_point(cone, point)
        @test Cones.is_feas(cone)
        Cones.grad(cone)
        return cone
    end
    z = 4 * eps(T)
    dw = 2^14
    s = 1 + 2^11 * eps(T)
    cone = load_relent(vcat(z, ones(T, 2 * dw)))
    b = vcat(s, fill(-s / dw, dw), zeros(T, dw))
    bHb = s^2 * (1 + 1 / z) / dw
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(b), b, cone)) ≈ bHb rtol = sqrt(eps(T))
    dw = 12288
    vs = repeat(T[1 / 2, 2], dw ÷ 2)
    cone = load_relent(vcat(z, vs, ones(T, dw)))
    K = T(2)^(precision(T) ÷ 2)
    for q in (
        T[isodd(i) ? (i <= dw ÷ 3 ? 1 : -1 / 2) : 0 for i in 1:dw],
        repeat(T[1, 0, -1 / 2, 0, -1 / 2, 0, 0, 0], dw ÷ 8),
        repeat(T[1, 0, K, 0, -K, 0, -1, 0], dw ÷ 8),
    )
        d = vcat(0, vs .* q, q)
        b = vcat(0, q ./ vs, q)
        @test sum(abs2, Cones.sqrt_hess_prod!(zero(d), d, cone)) ≈ dot(b, d) rtol =
            sqrt(eps(T))
        err = Cones.inv_hess_prod!(zero(b), b, cone) - d
        @test sqrt(dot(err, Cones.hess_prod!(zero(err), err, cone)) / dot(b, d)) <
              10 * sqrt(eps(T))
    end

    M = floatmax(T)
    e = exponent(M) ÷ 2 - 4
    m = 3 * (M / 5)
    n = 4 * (M / 5)
    ihp = (Cones.inv_hess_prod!,)
    roots = (Cones.sqrt_hess_prod!, Cones.inv_sqrt_hess_prod!)
    all_three = (ihp..., roots...)
    for (point, dir, oracles) in (
        (T[2.0 ^ -20, 2.0 ^ e, 2.0 ^ e], T[0, 1, 0], all_three),
        (T[1, m, m], T[0, 1, -1], all_three),
        (T[1, 1, 1], T[0, m, m], all_three),
        (T[2 ^ 20, 1, 1], T[0, m, -m], roots),
        (T[2 ^ 20, 0.6, 0.6], T[0, 9 * (M / 10), -9 * (M / 10)], ihp),
        (T[n, n, n], T[0, 1 / n, 1 / n], ihp),
        (T[n, n, n], T[0, 1 / n, -1 / n], ihp),
        (ones(T, 9), M * T[1 / 4; fill(7 / 10, 4); fill(-7 / 10, 4)], ihp),
    )
        cone_big = Cones.EpiRelEntropy{BigFloat}(length(point))
        test_oracle_range(C(length(point)), cone_big, point, dir, oracles)
    end
    return
end

function test_barrier(C::Type{Cones.EpiRelEntropy{T}}) where {T}
    # near the boundary, inv_hess_prod! keeps the O(δ) response to a pure pair difference
    δ = T(2)^(-div(3 * precision(T), 4)) / 3
    cone = C(3)
    Cones.setup_data!(cone)
    Cones.load_point(cone, T[δ, 1, 1])
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    dir = T[0, 1, -1]
    ref = T[-2, 1, -1] .* (δ / (δ + 2))
    @test Cones.inv_hess_prod!(zero(dir), dir, cone) ≈ ref
    dirs = hcat(dir, -dir)
    @test Cones.inv_hess_prod!(zero(dirs), dirs, cone) ≈ hcat(ref, -ref)

    # the same at v = w = 3, with a pure difference that is not a power of two
    Cones.reset_data(cone)
    Cones.load_point(cone, T[δ, 3, 3])
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    dir ./= 3
    ref = T[-2, 1, -1] .* (9 * dir[2] * δ / (δ + 6))
    @test Cones.inv_hess_prod!(zero(dir), dir, cone) ≈ ref

    # and with a small w, where the w entry is O(δ²) and must not cancel against the v entry
    Cones.reset_data(cone)
    Cones.load_point(cone, T[1 + δ * log(δ), 1, δ])
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    out = Cones.inv_hess_prod!(zero(dir), T[0, 1, 1], cone)
    @test out[3] ≈ abs2(δ) * (2 + δ) / (1 + 2δ)

    dw = 2
    function barrier(s)
        (u, v, w) = (s[1], s[2:(1 + dw)], s[(2 + dw):end])
        return -log(u - sum(wi * log(wi / vi) for (vi, wi) in zip(v, w))) - sum(log, v) -
               sum(log, w)
    end
    return test_barrier(C(5), barrier)
end

show_time_alloc(C::Type{<:Cones.EpiRelEntropy}) = show_time_alloc(C(9))

# EpiTrRelEntropyTri
function test_oracles(C::Type{<:Cones.EpiTrRelEntropyTri{T, R}}) where {T, R}
    for dW in [1, 2, 4]
        test_oracles(C(1 + 2 * Cones.svec_length(R, dW)), init_tol = 1e-4)
    end
    for dW in [6, 10]
        test_oracles(C(1 + 2 * Cones.svec_length(R, dW)), init_tol = 1e-1, init_only = true)
    end
end

function test_barrier(C::Type{Cones.EpiTrRelEntropyTri{T, R}}) where {T, R}
    dW = 3
    dw = Cones.svec_length(R, dW)
    function barrier(s)
        (u, v, w) = (s[1], s[1 .+ (1:dw)], s[(2 + dw):end])
        V = new_herm(v, dW, R)
        W = new_herm(w, dW, R)
        return real(-log(u - dot(W, log(W) - log(V)))) - logdet_pd(V) - logdet_pd(W)
    end
    test_barrier(C(1 + 2 * dw), barrier, TFD = BigFloat)
    # small eigenvalues
    test_barrier(C(1 + 2 * dw), barrier, scale = T(1e-6), TFD = BigFloat)
    # partly clustered eigenvalues, where the near-equal formulas limit the accuracy
    test_barrier(C(1 + 2 * dw), barrier, noise = T(5e-6), tol = 2e-11, TFD = BigFloat)
    test_barrier(C(1 + 2 * dw), barrier, noise = T(3e-4), tol = 1e-8, TFD = BigFloat)
    # divided differences of log at close and distant eigenvalues of various scales,
    # including a pair whose ratio overflows
    s = 4 * sqrt(floatmax(T))
    λ = sort(T[1e8, 1e-12, 1 + 1e-9, 1.00001e-12, s, 1, inv(s)])
    dd(a, b) = (a == b ? inv(big(a)) : (log(big(a)) - log(big(b))) / (big(a) - big(b)))
    Δ2 = Cones.Δ2!(zeros(T, 7, 7), λ)
    @test all(isapprox.(Δ2, dd.(λ, λ'), rtol = 10 * eps(T)))
    # Δ3 and Δ4 at partly clustered eigenvalues, with gaps on both sides of the cutoffs
    dd3(a, b, c) = (dd(a, b) - dd(b, c)) / (big(a) - big(c))
    dd4(a, b, c, d) = (dd3(a, b, c) - dd3(b, c, d)) / (big(a) - big(d))
    λ = T[1, 1 + 3e-3, 1 + 3.1e-3, 1 + 3.1001e-3, 1 + 3.1002e-3]
    Δ3 = Cones.Δ3!(zeros(T, 5, 5, 5), Cones.Δ2!(zeros(T, 5, 5), λ), λ)
    @test Δ3[2, 3, 4] ≈ dd3(λ[2:4]...) rtol = 2e-11
    @test Δ3[3, 4, 5] ≈ dd3(λ[3:5]...) rtol = 1e-12
    @test Cones.Δ4_ij!(zeros(T, 5, 5), 2, 1, Δ3, λ)[3, 4] ≈ dd4(λ[1:4]...) rtol = 1e-8
    @test Cones.Δ4_ij!(zeros(T, 5, 5), 2, 3, Δ3, λ)[1, 4] ≈ dd4(λ[1:4]...) rtol = 1e-8
    return
end

function show_time_alloc(C::Type{Cones.EpiTrRelEntropyTri{T, R}}) where {T, R}
    return show_time_alloc(C(Cones.svec_length(R, 4) * 2 + 1))
end

# WSOSInterpNonnegative
function test_oracles(C::Type{Cones.WSOSInterpNonnegative{T, R}}) where {T, R}
    for (num_vars, halfdeg) in [(1, 1), (1, 3), (2, 1), (2, 2), (3, 1)]
        (d, Ps) = rand_interp(num_vars, halfdeg, R)
        test_oracles(C(d, Ps), init_tol = Inf)
    end
end

function test_barrier(C::Type{Cones.WSOSInterpNonnegative{T, R}}) where {T, R}
    (d, Ps) = rand_interp(2, 1, R)
    barrier(s) = -sum(logdet_pd(Hermitian(P' * Diagonal(s) * P)) for P in Ps)
    return test_barrier(C(d, Ps), barrier)
end

function show_time_alloc(C::Type{Cones.WSOSInterpNonnegative{T, R}}) where {T, R}
    return show_time_alloc(C(rand_interp(3, 1, R)...))
end

# WSOSInterpPosSemidefTri
function test_oracles(C::Type{Cones.WSOSInterpPosSemidefTri{T}}) where {T}
    for (num_vars, halfdeg, ds) in [(1, 1, 1), (1, 1, 4), (2, 2, 1), (3, 1, 2)]
        (d, Ps) = rand_interp(num_vars, halfdeg, T)
        test_oracles(C(ds, d, Ps), init_tol = Inf)
    end
end

function test_barrier(C::Type{Cones.WSOSInterpPosSemidefTri{T}}) where {T}
    (d, Ps) = rand_interp(1, 1, T)
    ds = 3
    invrt2 = inv(sqrt(T(2)))
    function barrier(s)
        function ldΛP(P)
            dt = size(P, 2)
            Λ = similar(s, ds * dt, ds * dt)
            for i in 1:ds, j in 1:i
                sij = s[Cones.block_idxs(d, Cones.svec_idx(i, j))]
                Λij = P' * Diagonal(sij) * P
                if i != j
                    Λij .*= invrt2
                end
                Λ[Cones.block_idxs(dt, i), Cones.block_idxs(dt, j)] = Λij
            end
            return -logdet_pd(Hermitian(Λ, :L))
        end
        return sum(ldΛP, Ps)
    end
    return test_barrier(C(ds, d, Ps), barrier)
end

function show_time_alloc(C::Type{Cones.WSOSInterpPosSemidefTri{T}}) where {T}
    return show_time_alloc(C(2, rand_interp(2, 1, T)...))
end

# WSOSInterpEpiNormEucl
function test_oracles(C::Type{Cones.WSOSInterpEpiNormEucl{T}}) where {T}
    for (num_vars, halfdeg, ds) in [(1, 1, 1), (1, 2, 3), (2, 2, 2), (3, 1, 1)]
        (d, Ps) = rand_interp(num_vars, halfdeg, T)
        test_oracles(C(1 + ds, d, Ps), init_tol = Inf)
    end
end

function test_barrier(C::Type{Cones.WSOSInterpEpiNormEucl{T}}) where {T}
    (d, Ps) = rand_interp(1, 1, T)
    ds = 2
    invrt2 = inv(sqrt(T(2)))
    function barrier(s)
        function ldΛP(P)
            Λ = P' * Diagonal(s[1:d]) * P
            Λ1fact = cholesky(Hermitian(Λ, :L))
            PL1 = Λ1fact.L \ P'
            for i in 1:ds
                ΛLi = PL1 * Diagonal(s[Cones.block_idxs(d, 1 + i)]) * P
                Λ -= ΛLi' * ΛLi
            end
            return -logdet(Λ1fact) - logdet_pd(Hermitian(Λ))
        end
        return sum(ldΛP, Ps)
    end
    return test_barrier(C(1 + ds, d, Ps), barrier)
end

function show_time_alloc(C::Type{Cones.WSOSInterpEpiNormEucl{T}}) where {T}
    return show_time_alloc(C(3, rand_interp(2, 1, T)...))
end

# WSOSInterpEpiNormOne
function test_oracles(C::Type{Cones.WSOSInterpEpiNormOne{T}}) where {T}
    for (num_vars, halfdeg, ds) in [(1, 1, 1), (1, 2, 3), (2, 2, 2), (3, 1, 1)]
        (d, Ps) = rand_interp(num_vars, halfdeg, T)
        test_oracles(C(1 + ds, d, Ps), init_tol = Inf)
    end

    # Cholesky of a diagonal Hessian block can fail numerically near the boundary;
    # negate one so the inverse Hessian product takes the fallback factorization
    cone = C(3, rand_interp(1, 1, T)...)
    Cones.setup_data!(cone)
    point = Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone)
    perturb_scale!(point, T(1e-1), one(T))
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    prod_vec = zero(point)
    Cones.hess_prod!(prod_vec, point, cone)
    cone.hess_diag_blocks[2] .*= -1
    Cones.inv_hess_prod!(prod_vec, point, cone)
    @test !isa(cone.hess_diag_facts[1], Cholesky)
    @test Cones.hess_prod!(zero(point), prod_vec, cone) ≈ point
end

function test_barrier(C::Type{Cones.WSOSInterpEpiNormOne{T}}) where {T}
    (d, Ps) = rand_interp(1, 1, T)
    ds = 2
    invrt2 = inv(sqrt(T(2)))
    function barrier(s)
        function ldΛP(P)
            Λ = P' * Diagonal(s[1:d]) * P
            Λ1fact = cholesky(Hermitian(Λ, :L))
            PL1 = Λ1fact.L \ P'
            ΛLs = [PL1 * Diagonal(s[Cones.block_idxs(d, 1 + i)]) * P for i in 1:ds]
            Λs = [Hermitian(Λ - ΛLi' * ΛLi) for ΛLi in ΛLs]
            return -logdet(Λ1fact) - sum(logdet_pd, Λs)
        end
        return sum(ldΛP, Ps)
    end
    return test_barrier(C(1 + ds, d, Ps), barrier)
end

function show_time_alloc(C::Type{Cones.WSOSInterpEpiNormOne{T}}) where {T}
    return show_time_alloc(C(3, rand_interp(2, 1, T)...))
end
