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
import CliqueTrees
import Hypatia
import Hypatia.PolyUtils
import Hypatia.Cones
import Hypatia.RealOrComplex

Random.randn(::Type{BigFloat}, dims::Integer...) = BigFloat.(randn(dims...))

function Random.randn(::Type{Complex{BigFloat}}, dims::Integer...)
    return Complex{BigFloat}.(randn(ComplexF64, dims...))
end

# a cone with fixed gradient and inverse Hessian action, to test check_numerics directly
struct HomogeneityProbe <: Cones.Cone{Float64}
    point::Vector{Float64}
    vec1::Vector{Float64}
    nu::Int
    grad::Vector{Float64}
    inv_hess_grad::Vector{Float64}
end

function HomogeneityProbe(g::Float64, Hg::Float64, x::Float64 = 1.0)
    return HomogeneityProbe([x], [0.0], 1, [g], [Hg])
end

Cones.grad(cone::HomogeneityProbe) = cone.grad

function Cones.inv_hess_prod!(
    prod::AbstractVecOrMat,
    ::AbstractVecOrMat,
    cone::HomogeneityProbe,
)
    return copyto!(prod, cone.inv_hess_grad)
end

# a NaN homogeneity error must fail the check, not pass it
function test_check_numerics()
    @test Cones.check_numerics(HomogeneityProbe(-1.0, -1.0), 0.0, 0.0)
    @test Cones.check_numerics(HomogeneityProbe(-2.0, -1.0), 1.0, 1.0)
    @test !Cones.check_numerics(HomogeneityProbe(-2.0, -1.0), 0.5, 1.0)
    @test !Cones.check_numerics(HomogeneityProbe(-1.0, -2.0), 1.0, 0.5)
    @test !Cones.check_numerics(HomogeneityProbe(NaN, -1.0), 1.0, 1.0)
    @test !Cones.check_numerics(HomogeneityProbe(-1.0, NaN), 1.0, 1.0)
    @test !Cones.check_numerics(HomogeneityProbe(-1.0, -1.0, NaN), 1.0, 1.0)
    return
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
    Cones.has_hess_terms(cone) && test_split_hess(cone, tol)

    # perturb and scale the initial point
    perturb_scale!(point, noise, scale)
    perturb_scale!(dual_point, noise, inv(scale))

    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    # near an infeasibility certificate, the dual point is interior but close to zero
    Cones.load_dual_point(cone, eps(T)^T(0.75) * dual_point)
    @test Cones.is_dual_feas(cone)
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

    Cones.has_hess_terms(cone) && test_split_hess(cone, tol)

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
        @test Cones.hess_quad(cone, dir) ≈ dot(dir, hess * dir) atol = tol rtol = tol
    end

    return
end

# the Hessian and its inverse as a diagonal and two terms, and the condition for a quasidefinite
# matrix with these terms as added rows
function test_split_hess(cone::Cones.Cone{T}, tol::Real) where {T <: Real}
    (E, u, v) = [zeros(T, Cones.dimension(cone)) for _ in 1:3]
    for use_inv in (false, true)
        Cones.split_hess!(E, u, v, cone, use_inv)
        mat = (use_inv ? Cones.inv_hess : Cones.hess)(cone)
        @test Diagonal(E) + u * u' - v * v' ≈ mat atol = tol rtol = tol
        @test all(>(0), E)
        @test sum(abs2.(v) ./ E) < 1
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
    # a cone may only define its product for a direction of element type T
    @test Cones.inv_hess_prod!(prod_vec, T.(fd_hess_dir), cone) ≈ dir atol = tol rtol = tol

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

# whether the line search accepts the points s and z at μ = 1
function accepts(cone::Cones.Cone{T}, s::Vector{T}, z::Vector{T}) where {T <: Real}
    (q, cones) = (length(s), Cones.Cone{T}[cone])
    model = Hypatia.Models.Model{T}(
        T[0],
        zeros(T, 0, 1),
        T[],
        zeros(T, q, 1),
        zeros(T, q),
        cones,
    )
    cand = Hypatia.Solvers.Point(model)
    cand.primal_views[1] .= s
    cand.dual_views[1] .= z
    searcher = Hypatia.Solvers.StepSearcher{T}(model)
    return Hypatia.Solvers.check_cone_prox(cone, 1, cand, searcher, one(T), zero(T))[1]
end

function load_feas(cone::Cones.Cone, point::Vector)
    Cones.load_point(cone, point)
    Cones.reset_data(cone)
    return Cones.is_feas(cone)
end

function load_dual_feas(cone::Cones.Cone, point::Vector)
    Cones.load_dual_point(cone, point)
    return Cones.is_dual_feas(cone)
end

# the cones, in the number type R, with data that is rounded to T
function boundary_cones(T::Type{<:Real}, R::Type{<:Real})
    (U, Ps) = rand_interp(1, 2, Float64)
    Ps = [R.(T.(P)) for P in Ps]
    α = R[1, 1, 2] / 4
    seps = (
        Cones.NegLogSSF(),
        Cones.NegEntropySSF(),
        Cones.NegSqrtSSF(),
        Cones.NegPower01SSF(1 // 3),
        Cones.Power12SSF(4 // 3),
    )
    arrow = ([1, 2, 2, 3, 3], [1, 1, 2, 2, 3])
    return Cones.Cone{R}[
        Cones.Nonnegative{R}(3),
        Cones.PosSemidefTri{R, R}(10),
        Cones.PosSemidefTri{R, Complex{R}}(9),
        Cones.DoublyNonnegativeTri{R}(6),
        Cones.PosSemidefTriSparse{Cones.PSDSparseDense, R, R}(3, arrow...),
        Cones.PosSemidefTriSparse{Cones.PSDSparseChordal, R, R}(3, arrow...),
        Cones.EpiNormInf{R, R}(4),
        Cones.EpiNormInf{R, Complex{R}}(5),
        Cones.EpiNormEucl{R}(4),
        Cones.EpiPerSquare{R}(5),
        Cones.EpiNormSpectral{R, R}(2, 3),
        Cones.EpiNormSpectralTri{R, R}(7),
        Cones.MatrixEpiPerSquare{R, R}(2, 3),
        Cones.GeneralizedPower{R}(α, 2),
        Cones.HypoPowerMean{R}(α),
        Cones.HypoGeoMean{R}(4),
        Cones.HypoRootdetTri{R, R}(7),
        Cones.HypoPerLog{R}(5),
        Cones.HypoPerLogdetTri{R, R}(8),
        (Cones.EpiPerSepSpectral{Cones.VectorCSqr{R}, R}(h, 3) for h in seps)...,
        (Cones.EpiPerSepSpectral{Cones.MatrixCSqr{R, R}, R}(h, 2) for h in seps)...,
        Cones.EpiRelEntropy{R}(7),
        Cones.EpiTrRelEntropyTri{R, R}(7),
        Cones.WSOSInterpNonnegative{R, R}(U, Ps),
        Cones.WSOSInterpPosSemidefTri{R}(2, U, Ps),
        Cones.WSOSInterpEpiNormEucl{R}(3, U, Ps),
        Cones.WSOSInterpEpiNormOne{R}(3, U, Ps),
    ]
end

# near the boundary, the tests of the points agree with exact ones up to a few units of
# rounding of the entries, for points of any size, and the line search accepts no dual point
# that is outside by more
function test_near_boundary(T::Type{<:Real})
    # the last point from x along dir, which leaves the cone
    function last_inside(f, x, dir)
        (lo, hi) = (big(0.0), big(1.0))
        while f(x + hi * dir)
            hi *= 2
        end
        for _ in 1:80
            mid = (lo + hi) / 2
            f(x + mid * dir) ? (lo = mid) : (hi = mid)
        end
        return x + lo * dir
    end
    # each entry of x changed by n eps, inwards if n > 0
    move(x, normal, n) = T.(x .* (1 .+ n * big(eps(T)) * sign.(x .* normal)))
    max_scale = (T == Float32 ? 30 : 300)

    for (cone, cone_big) in zip(boundary_cones(T, T), boundary_cones(T, BigFloat)), _ in 1:3
        foreach(Cones.setup_data!, (cone, cone_big))
        center = big.(Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone))
        dir = big.(randn(length(center)))
        load_feas(cone_big, center + 2^20 * dir) && (dir *= -1)
        s = last_inside(x -> load_feas(cone_big, x), center, dir)
        @assert load_feas(cone_big, s)
        normal = -Cones.grad(cone_big)
        # the logarithms in this cone are not relative, so their errors grow with the scale
        n = (cone isa Cones.EpiTrRelEntropyTri ? 1000 : 8)
        for k in (-max_scale, -20, 0, 20, max_scale), move_n in (-n, n)
            x = move(s, normal, move_n)
            @test load_feas(cone, T(2)^k * x) == load_feas(cone_big, big.(x))
        end

        # points near s and their images -∇F, which are near the boundary of the dual cone
        for k in round.(Int, precision(T) .* (0.3, 0.6, 0.9))
            sk = s + (center - s) / big(2)^k
            @assert load_feas(cone_big, sk)
            zk = -Cones.grad(cone_big)
            scale = T(2)^rand(-20:20)
            accepted = accepts(cone, scale * T.(sk), T.(zk) / scale)
            # TODO near the boundary, a factorization of the explicit Hessian loses the small
            # eigenvalues, so the proximity is inaccurate in cones without another inverse
            has_fact = hasproperty(cone, :hess_fact_updated) && cone.hess_fact_updated
            has_fact |= (cone isa Cones.WSOSInterpEpiNormOne) # factorizes blocks
            k > 0.5 * precision(T) || @test accepted
            has_fact && continue

            outwards = -zk .* sign.(sk .* zk)
            load_dual_feas(cone_big, zk + outwards) && continue # has no test
            z = last_inside(x -> load_dual_feas(cone_big, x), zk, outwards)
            x = move(z, sk, -8)
            @test !accepts(cone, scale * T.(sk), x / scale)
            # the sums of this test are not compensated
            for l in (-max_scale, 0, max_scale), n in (-1000, 1000)
                x = move(z, sk, n)
                @test load_dual_feas(cone, T(2)^l * x) == load_dual_feas(cone_big, big.(x))
            end
        end
    end
    return
end

# the terms in the type of the point against the exact Hessian and inverse, in the local norm
function test_split_terms(get_cone::Function, point::Vector{T}, tol::Real) where {T <: Real}
    (cone, cone_big) = (get_cone(T), get_cone(BigFloat))
    for (c, x) in ((cone, point), (cone_big, big.(point)))
        Cones.setup_data!(c)
        @test load_feas(c, x)
        Cones.grad(c)
    end
    (E, u_term, v_term) = [zeros(T, length(point)) for _ in 1:3]
    for (use_inv, oracle) in ((false, Cones.hess), (true, Cones.inv_hess))
        # not used, since this Hessian has few entries itself
        (cone isa Cones.EpiNormInf && !use_inv) && continue
        Cones.split_hess!(E, u_term, v_term, cone, use_inv)
        mat = Symmetric(Matrix(oracle(cone_big)))
        terms = Diagonal(big.(E)) + big.(u_term) * u_term' - big.(v_term) * v_term'
        L = cholesky(mat).L
        @test norm(L \ (terms - mat) / L') < tol
        @test sum(big.(v_term) .^ 2 ./ big.(E)) < 1
    end
    return
end

# at a relative distance t to the boundary, the terms of the Hessian have relative errors of a few
# eps / t in the local norm. The entries of the Hessian have eps / t^2, which is about 1 or more. For
# EpiNormInf, the factor grows like the square root of the number of largest entries
function test_split_near_boundary(T::Type{<:Real}, t::Real)
    n = 8
    α = T.(1:n) / 36
    u = T[3, 1, 2, 5, 4, 1, 2, 3] / 4
    w = T[2, -1, 3, 1, -2, 1, 4, -3] / 4
    logmean = dot(α, log.(u))
    for (get_cone, point) in (
        (R -> Cones.EpiNormEucl{R}(n + 1), [(1 + t) * norm(w); w]),
        (R -> Cones.EpiPerSquare{R}(n + 2), [3; (1 + t) * sum(abs2, w) / 6; w]),
        (
            R -> Cones.GeneralizedPower{R}(R.(α), n),
            [u; (1 - t) * exp(logmean) / norm(w) * w],
        ),
        (R -> Cones.HypoPowerMean{R}(R.(α)), [(1 - t) * exp(logmean); u]),
        (R -> Cones.HypoGeoMean{R}(n + 1), [(1 - t) * exp(sum(log, u) / n); u]),
        (R -> Cones.HypoPerLog{R}(n + 2), [sum(log, u) - n * t; 1; u]),
        # with one or several largest entries
        (R -> Cones.EpiNormInf{R, R}(n + 1), [1 + t; w]),
        (R -> Cones.EpiNormInf{R, R}(n + 1), [1 + t; 1; -1; w[3:7]; -1]),
    )
        test_split_terms(get_cone, T.(point), 20 * eps(T) / t)
    end

    # far from the boundary the terms can be as small as their rounding errors
    w1 = exp(sqrt(T(2)))
    for (get_cone, point) in (
        (R -> Cones.EpiNormInf{R, R}(6), T[1, T(2) ^ -60, 0, 0, 0, 0]),
        (R -> Cones.HypoPerLog{R}(6), T[log(w1) - 1, 1, w1, 1, 1, 1]),
    )
        test_split_terms(get_cone, point, 20 * eps(T))
    end

    # far from the boundary the terms are close to zero, and rounding can put their eigenvalues on
    # the wrong side of 1
    cone = Cones.HypoPowerMean{T}(T.(1:6) / 21)
    Cones.setup_data!(cone)
    @test load_feas(cone, [-inv(eps(T)); ones(T, 6)])
    Cones.grad(cone)
    test_split_hess(cone, 1000 * eps(T))
    return
end

# the same for long vectors with one large entry, where the errors of an ordinary sum add up. The
# point x and the gradient g of the barrier have x' * H * x = g' * inv(H) * g = 2
function test_split_long_sums(T::Type{<:Real})
    t = sqrt(sqrt(eps(T)))^3 # about 1e-12 for Float64
    w = vcat(T(1.2), fill(T(1.2) * sqrt(eps(T)), 10_000))
    w2 = sum(abs2, big.(w))
    for (C, point) in (
        (Cones.EpiNormEucl, [(1 + t) * sqrt(w2); w]),
        (Cones.EpiPerSquare, [1.2; (1 + t) * w2 / 2.4; w]),
    )
        (cone, cone_big) = (C{T}(length(point)), C{BigFloat}(length(point)))
        point = T.(point)
        for (c, x) in ((cone, point), (cone_big, big.(point)))
            Cones.setup_data!(c)
            @test load_feas(c, x)
            Cones.grad(c)
        end
        terms = [zeros(T, length(point)) for _ in 1:3]
        for (use_inv, x) in ((false, big.(point)), (true, Cones.grad(cone_big)))
            Cones.split_hess!(terms..., cone, use_inv)
            (E, u, v) = (big.(term) for term in terms)
            @test sum(v .^ 2 ./ E) < 1
            @test sum(E .* x .^ 2) + dot(u, x)^2 - dot(v, x)^2 ≈ 2 rtol = 20 * eps(T) / t
        end
    end
    return
end

# the dual test does not throw for singular matrices, where the factorization can succeed
# although a computed eigenvalue is not positive
function test_singular_dual(T::Type{<:Real})
    cone = Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, T}, T}(Cones.NegLogSSF(), 2)
    Cones.setup_data!(cone)
    for _ in 1:100
        (a, b) = rand(T, 2)
        z = T[1, 10 ^ 4, a ^ 2, sqrt(T(2)) * a * b, b ^ 2]
        @test load_dual_feas(cone, z) isa Bool
    end
    return
end

# a point whose matrix W / v overflows is rejected, also if it is feasible in exact arithmetic
function test_perspective_overflow(T::Type{<:Real})
    for R in (T, Complex{T})
        cone = Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, R}, T}(Cones.NegLogSSF(), 2)
        Cones.setup_data!(cone)
        point = Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone)
        point[2] = floatmin(T)
        point[3:end] *= floatmax(T) / 4
        @test !load_feas(cone, point)
    end
    return
end

# points that are outside by a few eps, less than the rounding error of a long sum or a power
function test_long_sums(T::Type{<:Real})
    ϵ = eps(T)
    # the norm of w is 1 + 128ϵ to first order
    w = vcat(one(T), fill(sqrt(ϵ) / 2, 1024))
    u = 1 + 124 * ϵ
    # the powers divided by their sum 1 + 400ϵ
    α = vcat(one(T), fill(25 * ϵ / 16, 256))
    third = fill(T(1) / 3, 3000)
    for (cone, s) in (
        (Cones.EpiNormEucl{T}(3), T[5, 3, 4]),
        (Cones.EpiNormEucl{T}(1026), vcat(u, w)),
        (Cones.EpiPerSquare{T}(1027), vcat(u, u / 2, w)),
        (Cones.GeneralizedPower{T}(T[0.5, 0.5], 1025), vcat(u, u, w)),
        (Cones.HypoPowerMean{T}(α), vcat(1 + 1114 * ϵ, one(T), fill(T(16), 256))),
        (Cones.GeneralizedPower{T}(α, 1), vcat(one(T), fill(T(16), 256), 1 + 1114 * ϵ)),
        (
            Cones.HypoGeoMean{T}(1026),
            vcat(T(big(w[2])^(1024 // 1025) * (1 + 4 * big(ϵ))), w),
        ),
        (
            Cones.HypoPerLog{T}(3002),
            vcat(T(-3000 * log(big(3)) * (1 - 4 * big(ϵ))), one(T), third),
        ),
    )
        Cones.setup_data!(cone)
        @test !load_feas(cone, s)
    end

    # nearest to the boundary from each side, with sums of equal terms
    for x in T[1 / 3, 1.7], n in (1000, 10^5)
        w = fill(x, n)
        seps = (Cones.NegLogSSF(), Cones.NegEntropySSF(), Cones.NegSqrtSSF())
        for (C, s) in (
            (R -> Cones.HypoPerLog{R}(2 + n), vcat(T(-9n), T(1.3), w)),
            (R -> Cones.EpiRelEntropy{R}(1 + 2n), vcat(T(9n), fill(T(1.3), n), w)),
            (
                (R -> Cones.EpiPerSepSpectral{Cones.VectorCSqr{R}, R}(h, n)) =>
                    vcat(T(9n), T(1.3), w) for h in seps
            )...,
        )
            (cone, cone_big) = (C(T), C(BigFloat))
            foreach(Cones.setup_data!, (cone, cone_big))
            @test load_feas(cone_big, big.(s))
            # the slack is the inverse of the first entry of the gradient
            u = s[1] + inv(Cones.grad(cone_big)[1])
            inwards = -sign(Cones.grad(cone_big)[1])
            for m in (-4, 4)
                s[1] = T(u + m * inwards * n * big(ϵ))
                @test load_feas(cone, s) == (m > 0)
            end
        end
    end

    # products whose first entries are sums of equal terms: at the vector of ones the slack is
    # 1, and for d = (0, 0, a) these entries are -n a and n a / 3
    n = 10^6
    cone = Cones.EpiRelEntropy{T}(1 + 2n)
    Cones.setup_data!(cone)
    Cones.load_point(cone, ones(T, 1 + 2n))
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    d = vcat(zeros(T, 1 + n), fill(T(1) / 3, n))
    @test Cones.sqrt_hess_prod!(similar(d), d, cone)[1] ≈ -n * d[end] rtol = 4ϵ
    @test Cones.inv_hess_prod!(similar(d), d, cone)[1] ≈ n * d[end] / 3 rtol = 4ϵ

    # the dual point (u, w) is outside, and s is the center for a point kϵ from it
    for n in (1024, 10^5)
        w = vcat(one(T), fill(sqrt(ϵ) / 2, n))
        r = sqrt(sum(abs2, big.(w)))
        z = vcat(T(r, RoundDown), w)
        for k in 2 .^ (0:16)
            t = r * (1 + k * big(ϵ))
            s = T.(2 / (t^2 - r^2) * vcat(t, -w))
            cone = Cones.EpiNormEucl{T}(n + 2)
            Cones.setup_data!(cone)
            @test !accepts(cone, s, z)
            k < 64 || @test accepts(cone, s, T.(vcat(t, w)))
            # the same points of the rotated cone
            cone = Cones.EpiPerSquare{T}(n + 3)
            Cones.setup_data!(cone)
            @test !accepts(cone, vcat(s[1] / 2, s), vcat(z[1], z[1] / 2, w))
        end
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

# eliminate vertices whose neighbors are all adjacent, which succeeds only if chordal
function is_chordal(side::Int, row_idxs::Vector{Int}, col_idxs::Vector{Int})
    adj = falses(side, side)
    for (i, j) in zip(row_idxs, col_idxs)
        adj[i, j] = adj[j, i] = (i != j)
    end
    remaining = collect(1:side)
    while !isempty(remaining)
        idx = findfirst(remaining) do v
            nbrs = filter(k -> adj[k, v], remaining)
            return all(adj[i, j] for i in nbrs for j in nbrs if i != j)
        end
        isnothing(idx) && return false
        deleteat!(remaining, idx)
    end
    return true
end

function test_chordal_extension()
    # a cycle of k vertices, next to an isolated vertex, gains k - 3 elements
    for k in 3:8
        row_idxs = vcat(1:(k + 1), 2:k, k)
        col_idxs = vcat(1:(k + 1), 1:(k - 1), 1)
        (rows, cols) = Cones.chordal_extension(k + 1, row_idxs, col_idxs)
        @test length(rows) == length(row_idxs) + k - 3
        @test is_chordal(k + 1, rows, cols)
    end

    # eliminating the middle vertex of a path first joins its ends
    (row_idxs, col_idxs) = ([1, 2, 3, 2, 3], [1, 2, 3, 1, 2])
    (rows, cols) = Cones.chordal_extension(3, row_idxs, col_idxs; alg = [2, 1, 3])
    @test (rows, cols) == (vcat(row_idxs, 3), vcat(col_idxs, 1))

    # an element in the upper triangle, a repeated element, and a missing diagonal element
    for (row_idxs, col_idxs) in
        (([1, 2, 1], [1, 2, 2]), ([1, 2, 2, 2], [1, 2, 1, 1]), ([1, 2], [1, 1]))
        @test_throws AssertionError Cones.chordal_extension(2, row_idxs, col_idxs)
    end
    @test_throws AssertionError Cones.chordal_extension(0, Int[], Int[])

    for side in [1, 2, 5, 10, 25], density in [0.1, 0.3, 0.6], _ in 1:5
        pattern = tril!(sprand(Bool, side, side, density) + I)
        (row_idxs, col_idxs, _) = findnz(pattern)
        order = Random.randperm(length(row_idxs))
        (row_idxs, col_idxs) = (row_idxs[order], col_idxs[order])
        (rows_in, cols_in) = (copy(row_idxs), copy(col_idxs))
        (rows, cols) = Cones.chordal_extension(side, row_idxs, col_idxs)
        num_nz = length(row_idxs)
        @test (row_idxs, col_idxs) == (rows_in, cols_in)
        @test (rows[1:num_nz], cols[1:num_nz]) == (row_idxs, col_idxs)
        @test all(rows .>= cols) && allunique(zip(rows, cols))
        @test is_chordal(side, rows, cols)
        @test (length(rows) == num_nz) == is_chordal(side, row_idxs, col_idxs)
        # the extended pattern gains no more elements
        @test Cones.chordal_extension(side, rows, cols) == (rows, cols)
    end
    return
end

function rand_sppsd_pattern(dW::Int)
    sparsity = inv(sqrt(dW))
    (row_idxs, col_idxs, _) = findnz(tril!(sprand(Bool, dW, dW, sparsity)) + I)
    return (row_idxs, col_idxs)
end

# each new vertex is joined to a random part of an earlier clique, so the pattern is chordal
function rand_chordal_pattern(dW::Int)
    perm = Random.randperm(dW)
    (row_idxs, col_idxs) = ([perm[1]], [perm[1]])
    cliques = [[1]]
    for i in 2:dW
        clique = push!(filter(_ -> rand() < 0.8, rand(cliques)), i)
        push!(cliques, clique)
        append!(row_idxs, max.(perm[i], perm[clique]))
        append!(col_idxs, min.(perm[i], perm[clique]))
    end
    return (row_idxs, col_idxs)
end

rand_pattern(::Type{<:Cones.PosSemidefTriSparse}, dW::Int) = rand_sppsd_pattern(dW)

function rand_pattern(::Type{<:Cones.PosSemidefTriSparse{Cones.PSDSparseChordal}}, dW::Int)
    return rand_chordal_pattern(dW)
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

# relative errors in the local norms of grad, hess_prod_slow!, inv_hess_prod! and dder3 at point,
# along Hessian-scaled directions, against the BigFloat derivatives of the barrier
function local_norm_errors(
    cone::Cones.Cone{T},
    barrier::Function,
    point::Vector{T};
    setup::Bool = true,
) where {T}
    setup && Cones.setup_data!(cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    g = copy(Cones.grad(cone))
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
        grad = Float64(dual_norm(g - grad(x)) / sqrt(Cones.get_nu(cone))),
        hess = Float64(hess_err),
        inv_hess = Float64(inv_hess_err),
        dder3 = Float64(dder3_err),
    )
end

# hess_prod_slow! and dder3 at points of relative distance 1e-8 to the boundary, on random
# rays from the initial point
function test_hess_prod_slow(cone::Cones.Cone{T}, barrier::Function) where {T}
    Cones.setup_data!(cone)
    init = Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone)
    function is_feas_step(step, dir)
        Cones.reset_data(cone)
        Cones.load_point(cone, init + step * dir)
        return Cones.is_feas(cone)
    end
    for _ in 1:5
        dir = normalize(randn(T, length(init)))
        # the cone contains no line, so one of the two opposite rays leaves it
        (lo, hi) = (zero(T), one(T))
        while is_feas_step(hi, dir)
            dir = -dir
            is_feas_step(hi, dir) && (hi *= 2)
        end
        # bisect for the feasible steps
        while hi - lo > eps(T) * hi
            mid = (lo + hi) / 2
            is_feas_step(mid, dir) ? (lo = mid) : (hi = mid)
        end
        # an accurate Hessian at the initial point must not decide for the next point
        is_feas_step(zero(T), dir)
        Cones.grad(cone)
        Cones.hess_prod_slow!(zero(dir), dir, cone)
        errors =
            local_norm_errors(cone, barrier, init + (1 - T(1e-8)) * lo * dir; setup = false)
        @test errors.hess < 1e-4
        @test errors.dder3 < 1e-4
    end
    return
end

# load x into cone, checking that it is feasible and that the root oracles are used, even
# for a single column; returns the gradient
function load_root_point(cone::Cones.Cone, x)
    Cones.setup_data!(cone)
    Cones.load_point(cone, x)
    @test Cones.is_feas(cone)
    g = Cones.grad(cone)
    @test Cones.use_sqrt_hess_oracles(1, cone)
    return g
end

# near the boundary, the square root oracles keep logarithmic homogeneity:
# |S x|² = x'Hx = ν and |S⁻ᵀ g|² = g'H⁻¹g = ν
function test_sqrt_hess_homogeneity(cone::Cones.Cone{T}, point::Vector{T}) where {T}
    g = load_root_point(cone, point)
    nu = Cones.get_nu(cone)
    tol = sqrt(eps(T))
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(point), point, cone)) ≈ nu rtol = tol
    @test sum(abs2, Cones.inv_sqrt_hess_prod!(zero(point), g, cone)) ≈ nu rtol = tol
    return
end

# |S x/3|² = ν/9 where h ./ x does not divide exactly: at relative gap eps^(3/4) the forward
# root keeps it to √eps only if its weighted mean carries the quotients' remainders
function test_sqrt_hess_third(
    cone::Cones.Cone{T},
    point::Vector{T};
    rtol = sqrt(eps(T)),
) where {T}
    load_root_point(cone, point)
    h = point / 3
    nu = Cones.get_nu(cone)
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(h), h, cone)) ≈ nu / T(9) rtol = rtol
    return
end

# |S⁻ᵀ g|² along the computed gradient at gap eps^(3/4), against g'H⁻¹g for the cone's
# powers normalized to sum to 1
function test_inv_sqrt_grad(cone::Cones.Cone{T}, cone_big, point::Vector{T}) where {T}
    g = load_root_point(cone, point)
    ref = big_quad_form(cone, cone_big, unit_powers(cone), point, g; inv = true)
    @test sum(abs2, Cones.inv_sqrt_hess_prod!(zero(g), g, cone)) ≈ ref rtol = sqrt(eps(T))
    return
end

# 16000 equal Float32 powers, whose running sum's rounding errors are correlated over long
# runs: the excess e of their sum over 1, alone and in α'(3, ..., 3) - 3 = 3 e
function test_unit_mass_sums()
    α = fill(inv(16000.0f0), 16000)
    e = sum(big, α) - 1
    @test Cones._sum_minus_one(α) ≈ e rtol = 1e-3
    @test sum(big, Cones._dot2(α, fill(3.0f0, 16000))) - 3 ≈ 3e rtol = 1e-3
    return
end

# a point with w = (s, 10⁵ s) for s = sqrt(floatmax), and h along w₁ where ϕ m is about
# 10 floatmax although (ϕ m - p) / ζ = m is not
function slack_overflow_witness(T::Type{<:Real})
    s = sqrt(floatmax(T))
    return (T[0, s, 100000 * s], T[0, floatmax(T) / 16, 0])
end

# at x = (-floatmax, c, c), where ζ = ϕ - u overflows although the roots do not, the energy
# along h = (0, c, c) is 2 + (ϕ / ζ)² with ϕ / ζ < eps; embed maps (u, w) to the cone's point
function test_slack_gap_overflow(cone::Cones.Cone{T}, embed = identity) where {T}
    c = floatmax(T) * eps(T)
    x = embed(T[-floatmax(T), c, c])
    h = embed(T[0, c, c])
    load_root_point(cone, x)
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(h), h, cone)) ≈ 2
    return
end

# the slack row along h = (9/16 floatmax, 0) at x = (-1/4, w) with ϕ = 3/8 and ζ = 5/8 is
# -9/10 floatmax, although doubling p would overflow
function test_slack_row_range(cone::Cones.Cone{T}, x) where {T}
    load_root_point(cone, x)
    h = zero(x)
    h[1] = floatmax(T) / 16 * 9
    @test Cones.sqrt_hess_prod!(zero(h), h, cone)[1] ≈ -floatmax(T) / 10 * 9
    return
end

# |S h|² against a high-precision twin
function test_sqrt_energy(
    cone::Cones.Cone{T},
    cone_big,
    x,
    h;
    setpow! = identity,
    rtol = cbrt(eps(T)),
) where {T}
    load_root_point(cone, x)
    ref = big_quad_form(cone, cone_big, setpow!, x, h)
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(h), h, cone)) ≈ ref rtol = rtol
    return
end

# r'H r2, or r'H⁻¹r2 by a solve with H, at x for a BigFloat twin given the cone's powers
# by setpow!, at a precision that covers the cancellation near the boundary
function big_quad_form(
    cone::Cones.Cone{T},
    cone_big,
    setpow!,
    x,
    r,
    r2 = r;
    inv = false,
) where {T}
    return setprecision(BigFloat, max(256, 4 * precision(T))) do
        Cones.setup_data!(cone_big)
        setpow!(cone_big)
        Cones.load_point(cone_big, big.(x))
        @test Cones.is_feas(cone_big)
        Cones.grad(cone_big)
        H = Matrix(Cones.hess(cone_big))
        return dot(big.(r), inv ? H \ big.(r2) : H * big.(r2))
    end
end

# the cone's rounded powers, which sum to 1 + e, normalized to sum to 1 in BigFloat
unit_powers(cone) = (c -> (c.α .= big.(cone.α) ./ sum(big.(cone.α))))

# the Gram entry (S a)'(S b) that QRChol forms, against a'Hb for the cone's unit-sum powers
function test_sqrt_gram(cone::Cones.Cone{T}, cone_big, setpow!, x, a, b) where {T}
    load_root_point(cone, x)
    H(r, r2) = big_quad_form(cone, cone_big, setpow!, x, r, r2)
    Sa = big.(Cones.sqrt_hess_prod!(zero(a), a, cone))
    Sb = big.(Cones.sqrt_hess_prod!(zero(b), b, cone))
    @test abs(dot(Sa, Sb) - H(a, b)) <= sqrt(eps(T) * H(a, a) * H(b, b))
    return
end

# for HypoGeoMean and HypoRootdetTri near the boundary: |S h|² along h = x / 3 and |S⁻ᵀ r|²
# along the gradient and a nearby b, against high-precision references for the exponent 1/d.
# Each cancels in floating point without the forward root's radial removal and the inverse
# root's compensated mean and centering
function test_uniform_root_energies(cone::Cones.Cone{T}, cone_big, x) where {T}
    g = load_root_point(cone, x)
    h = x / 3
    ref = big_quad_form(cone, cone_big, identity, x, h)
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(h), h, cone)) ≈ ref rtol = 16 * eps(T)
    # b: the gradient plus a small change orthogonal to x, so the mean part is unchanged
    @views xw = x[2:end]
    e = T.(sin.(1:length(xw)))
    e -= dot(xw, e) / sum(abs2, xw) * xw
    b = copy(g)
    @views b[2:end] += sqrt(eps(T)) * norm(g[2:end]) / norm(e) * e
    for r in (g, b)
        ref = big_quad_form(cone, cone_big, identity, x, r; inv = true)
        Sr = Cones.inv_sqrt_hess_prod!(zero(r), r, cone)
        @test sum(abs2, Sr) ≈ ref rtol = 16 * eps(T)
    end
    return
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
function test_oracles(C::Type{Cones.Nonnegative{T}}) where {T}
    for d in [1, 2, 6]
        test_oracles(C(d))
    end
    # max and sum proximity
    cone = C(3)
    Cones.setup_data!(cone)
    Cones.load_point(cone, ones(T, 3))
    Cones.load_dual_point(cone, T[1.75, 0.75, 0.5])
    @test Cones.is_feas(cone)
    @test Cones.get_proxsqr(cone, one(T), true) ≈ 0.75^2
    @test Cones.get_proxsqr(cone, one(T), false) ≈ 0.75^2 + 0.25^2 + 0.5^2
    return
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
    # inv_hess does not need grad to be called first
    invs = map((false, true)) do call_grad
        cone = C(length(point))
        Cones.setup_data!(cone)
        Cones.load_point(cone, point)
        @test Cones.is_feas(cone)
        call_grad && Cones.grad(cone)
        return Matrix(Cones.inv_hess(cone))
    end
    @test invs[1] ≈ invs[2]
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
    # the initial point of a larger single precision cone is also a center
    cone = Cones.DoublyNonnegativeTri{Float32}(Cones.svec_length(97))
    Cones.setup_data!(cone)
    point = Cones.set_initial_point!(zeros(Float32, cone.dim), cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    @test norm(point + Cones.grad(cone), Inf) <= 64 * eps(Float32)
    return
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
    # invalid sparsity patterns: column index out of range, repeated element
    @test_throws AssertionError C(2, [1, 2, 2], [1, 0, 2])
    @test_throws AssertionError C(2, [1, 2, 2, 2], [1, 1, 1, 2])
    # the cone does not share its index vectors with the caller
    (row_idxs, col_idxs) = ([1, 2], [1, 2])
    cone = C(2, row_idxs, col_idxs)
    push!(row_idxs, 2)
    push!(col_idxs, 1)
    @test cone.row_idxs == cone.col_idxs == [1, 2]
    for dW in [1, 2, 10, 25, 40]
        test_oracles(C(dW, rand_pattern(C, dW)...))
    end
end

function test_oracles(
    C::Type{Cones.PosSemidefTriSparse{Cones.PSDSparseChordal, T, R}},
) where {T <: Real, R <: RealOrComplex{T}}
    @invoke test_oracles(C::Type{<:Cones.PosSemidefTriSparse})
    # diagonal, banded, arrow and dense patterns
    side = 6
    for is_nz in ((i, j) -> i == j, (i, j) -> i - j <= 2, (i, j) -> j <= 2, >=)
        idxs = [(i, j) for j in 1:side for i in j:side if i == j || is_nz(i, j)]
        cone = C(side, first.(idxs), last.(idxs))
        test_oracles(cone)
        # products with sparse directions skip parts of the clique tree
        dim = Cones.dimension(cone)
        E = Matrix{T}(I, dim, dim)
        (tol, hess) = (1e3 * eps(T), Cones.hess(cone))
        @test Cones.hess_prod!(similar(E), E, cone) ≈ hess atol = tol rtol = tol
        root = Cones.sqrt_hess_prod!(similar(E), E, cone)
        @test root' * root ≈ hess atol = tol rtol = tol
        inv_root = Cones.inv_sqrt_hess_prod!(similar(E), E, cone)
        @test inv_root' * root ≈ I atol = tol rtol = tol
        # in place, with zero and sparse columns after dense ones
        dirs = hcat(
            randn(T, dim),
            zeros(T, dim),
            E[:, 1],
            randn(T, dim),
            E[:, dim],
            zeros(T, dim),
        )
        for (prod!, mat) in (
            (Cones.hess_prod!, hess),
            (Cones.inv_hess_prod!, Cones.inv_hess(cone)),
            (Cones.sqrt_hess_prod!, root),
            (Cones.inv_sqrt_hess_prod!, inv_root),
        )
            prods = copy(dirs)
            prod!(prods, prods, cone)
            @test prods ≈ mat * dirs atol = tol rtol = tol
            @test iszero(prods[:, [2, 6]])
        end
        @test iszero(Cones.dder3(cone, zeros(T, dim)))
    end
    (T <: LinearAlgebra.BlasReal) && test_near_boundary(C)

    # a product at a new point does not use the previous point's factorization
    cone = C(1, [1], [1])
    Cones.setup_data!(cone)
    for x in (1, 4)
        Cones.reset_data(cone)
        Cones.load_point(cone, T[x])
        @test Cones.hess_prod!(zeros(T, 1), T[1], cone) ≈ [inv(T(x))^2]
    end

    # a cycle of four vertices is not chordal
    cone = C(4, [1, 2, 3, 4, 2, 3, 4, 4], [1, 2, 3, 4, 1, 2, 3, 1])
    @test_throws ArgumentError Cones.setup_data!(cone)

    # for a path of three vertices, a dual point needs only its two 2 x 2 submatrices to be
    # positive definite
    cone = C(3, [1, 2, 2, 3, 3], [1, 1, 2, 2, 3])
    Cones.setup_data!(cone)
    offdiag(c) = sqrt(T(2)) * (R <: Complex ? [0, T(c)] : [T(c)])
    for (c1, c2) in ((0.9, 0.9), (0.9, 1.1), (1.1, 0.9))
        point = vcat(1, offdiag(c1), 1, offdiag(c2), 1)
        Cones.load_dual_point(cone, point)
        @test Cones.is_dual_feas(cone) == (max(c1, c2) < 1)
        Cones.reset_data(cone)
        Cones.load_point(cone, point)
        @test !Cones.is_feas(cone)
    end
    # a feasible point after an infeasible one
    point = Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.hess_prod!(zero(point), point, cone) ≈ point
    @test Cones.use_sqrt_hess_oracles(1, cone)
    return
end

# errors in the local norms at points with smallest eigenvalue √eps, for several patterns,
# against the dense implementation in high precision. With c = 1 / √eps, about the condition
# number, the rounding of the point alone gives products errors of about eps c, and dder3 errs
# by about eps √c in these tests, for directions H⁻¹ r with r random; the limits are 100 times
# these
function test_near_boundary(
    C::Type{Cones.PosSemidefTriSparse{I, T, R}},
) where {I, T <: Real, R <: RealOrComplex{T}}
    Random.seed!(1)
    side = 10
    R_ref = (R <: Real ? BigFloat : Complex{BigFloat})
    for _ in 1:10
        (row_idxs, col_idxs) = rand_pattern(C, side)
        dense =
            Cones.PosSemidefTriSparse{Cones.PSDSparseDense, T, R}(side, row_idxs, col_idxs)
        ref = Cones.PosSemidefTriSparse{Cones.PSDSparseDense, BigFloat, R_ref}(
            side,
            row_idxs,
            col_idxs,
        )
        cone = C(side, row_idxs, col_idxs)
        dim = Cones.dimension(cone)

        point = randn(T, dim)
        mat = Cones.svec_to_smat_sparse!(zeros(R, side, side), point, dense)
        shift = sqrt(eps(T)) - eigmin(Hermitian(mat, :L))
        point .+= shift * Cones.set_initial_point!(zeros(T, dim), cone)
        for c in (cone, ref)
            Cones.setup_data!(c)
            Cones.reset_data(c)
            Cones.load_point(c, point)
            @test Cones.is_feas(c)
            Cones.grad(c)
        end

        prod(f!, v) = f!(zeros(BigFloat, dim), big.(v), ref)
        dual_norm(v) = sqrt(dot(v, prod(Cones.inv_hess_prod!, v)))
        local_norm(v) = sqrt(dot(v, prod(Cones.hess_prod!, v)))
        z = T.(prod(Cones.inv_hess_prod!, randn(T, dim)))
        Hz = prod(Cones.hess_prod!, z)
        @test dual_norm(Cones.hess_prod!(zeros(T, dim), z, cone) - Hz) <
              100 * sqrt(eps(T)) * dual_norm(Hz)
        r = T.(prod(Cones.hess_prod!, randn(T, dim)))
        Hir = prod(Cones.inv_hess_prod!, r)
        @test local_norm(Cones.inv_hess_prod!(zeros(T, dim), r, cone) - Hir) <
              100 * sqrt(eps(T)) * local_norm(Hir)
        d3 = Cones.dder3(ref, big.(z))
        @test dual_norm(Cones.dder3(cone, z) - d3) < 100 * eps(T)^(3 // 4) * dot(z, Hz)
    end
    return
end

function test_barrier(
    C::Type{<:Cones.PosSemidefTriSparse{<:Cones.PSDSparseImpl, T, T}},
) where {T}
    dW = 20
    (row_idxs, col_idxs) = rand_pattern(C, dW)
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
    (row_idxs, col_idxs) = rand_pattern(C, dW)
    barrier(s) = -logdet_pd(smat(s, dW, row_idxs, col_idxs))
    test_barrier(C(dW, row_idxs, col_idxs), barrier)
    # near the boundary (smallest eigenvalue 1e-8), on a smaller pattern
    Random.seed!(1)
    (rows_b, cols_b) = rand_pattern(C, 10)
    barrier_b(s) = -logdet_pd(smat(s, 10, rows_b, cols_b))
    cone = C(10, rows_b, cols_b)
    id = Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone)
    point = randn(T, Cones.dimension(cone))
    point .+= (T(1e-8) - eigmin(smat(point, 10, rows_b, cols_b))) * id
    errs = local_norm_errors(cone, barrier_b, point)
    # inv_hess_prod! is not checked: the implementations for any pattern factorize the explicit
    # Hessian, which is less accurate here
    @test errs.hess < 1e-6
    # with c the condition number of the point's matrix, dder3 should err by about eps √c
    @test errs.dder3 < 1e6 * eps(T)
    return
end

function show_time_alloc(C::Type{<:Cones.PosSemidefTriSparse})
    return show_time_alloc(C(15, rand_pattern(C, 15)...))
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

    # for dense Aᵢ, the oracles of a trial point do not scale each of the Aᵢ
    (ds, n) = (20, 10)
    As = rand_herms(ds, n, R)
    cone = C(As)
    Cones.setup_data!(cone)
    init = Cones.set_initial_point!(zeros(T, n), cone)
    dir = randn(T, n)
    tol = 1e3 * eps(T)
    # each oracle that needs all of the scaled Aᵢ, first at a new point
    for oracle in (Cones.hess, Cones.update_hess_fact, c -> Cones.dder3(c, dir))
        point = init + randn(T, n) / 100
        Cones.load_point(cone, point)
        Cones.reset_data(cone)
        @test Cones.is_feas(cone)
        mats = [cholesky(Hermitian(sum(point .* As))) \ A_i for A_i in As]
        hess = [real(tr(A_i * A_j)) for A_i in mats, A_j in mats]
        @test Cones.grad(cone) ≈ -real(tr.(mats)) rtol = tol
        @test Cones.hess_quad(cone, dir) ≈ dot(dir, hess, dir) rtol = tol
        @test !cone.hess_aux_updated
        oracle(cone)
        @test dot(Cones.dder3(cone, dir), point) ≈ dot(dir, hess, dir) rtol = tol
        @test Cones.hess(cone) ≈ hess rtol = tol
    end

    # weighted sums of the n dense Aᵢ allocate one matrix, not one per term
    if R <: LinearAlgebra.BlasFloat
        max_bytes = 4 * sizeof(R) * ds^2
        Cones.reset_data(cone)
        @test @allocated(Cones.update_feas(cone)) < max_bytes
        @test @allocated(Cones.update_grad(cone)) < max_bytes
        @test @allocated(Cones.hess_quad(cone, dir)) < max_bytes
        Cones.update_hess(cone)
        cone.use_hess_prod_slow_updated = cone.use_hess_prod_slow = true
        (arr, prod) = (randn(T, n, 1), zeros(T, n, 1))
        Cones.hess_prod_slow!(prod, arr, cone)
        @test @allocated(Cones.hess_prod_slow!(prod, arr, cone)) < max_bytes
        Cones.dder3(cone, dir)
        @test @allocated(Cones.dder3(cone, dir)) < max_bytes
    end
    return
end

function test_barrier(C::Type{Cones.LinMatrixIneq{T, R}}) where {T, R}
    Random.seed!(1)
    Ps = rand_herms(2, 2, R)
    barrier(s, As) = -logdet_pd(Hermitian(sum(s[i] * As[i] for i in eachindex(s)), :U))
    test_barrier(C(Ps), s -> barrier(s, Ps))
    test_hess_prod_slow(C(Ps), s -> barrier(s, Ps))
    # near the boundary, where the matrix I + As[2] has eigenvalues 1e-10, 2e-10, 1 and 2
    dim = Cones.svec_length(R, 4) - 1
    As = rand_herms(4, dim, R)
    As[1] = Matrix{R}(I, 4, 4)
    Q = Matrix(qr(randn(R, 4, 4)).Q)
    As[2] = hermitianpart!(Q * Diagonal(T[1e-10 - 1, 2e-10 - 1, 0, 1]) * Q')
    point = vcat(ones(T, 2), zeros(T, dim - 2))
    @test maximum(inv_hess_errors(C(As), s -> barrier(s, As), point)) < 1e-4
    if T == Float64 && Hypatia.USE_GPL_LIBS
        cone = C(sparse.(As))
        @test maximum(inv_hess_errors(cone, s -> barrier(s, As), point)) < 1e-4
        # with diagonal matrices, only the diagonal is stored
        As = [sparse(Diagonal(R.(a))) for a in ([1, 1, 1], [1, 2, 0], [0, 1, 3])]
        cone = C(As)
        test_barrier(cone, s -> barrier(s, Matrix.(As)))
        @test size(cone.K, 1) ==
              length(cone.K_idxs) * (R <: Complex ? 2 : 1) ==
              3 * Cones.vec_length(R, 1)
    end
    # near the boundary, with matrices of rank one, which are small in some directions after
    # scaling
    B = R[1, 5 / 4] * R[1, 5 / 4]'
    As = [B + Diagonal(R[0, 1]), B]
    point = T[5e4 * eps(T), 1]
    @test maximum(local_norm_errors(C(As), s -> barrier(s, As), point)) < 1e-3
    # large sparse matrices are not made dense
    A = spdiagm(0 => ones(R, 1000))
    cone = C([A, spdiagm(0 => R.(1:1000))])
    Cones.setup_data!(cone)
    @test cone.is_independent
    @test size(cone.K, 1) == Cones.vec_length(R, 1000)
    # nearly dependent matrices are independent if they differ by more than rounding errors
    A = Matrix{R}(I, 40, 40)
    B = A + 50 * eps(T) * (ones(R, 40, 40) - I)
    cone = C([A, B])
    Cones.setup_data!(cone)
    @test cone.is_independent
    # with linearly dependent matrices, the Hessian is singular but its range is not affected
    A = R[4 1; 1 0]
    for As in ([R[1 0; 0 1], A, 2 * I + 4 * A], [R[1 0; 0 1], 2 * I + 4 * A, A])
        cone = C(As)
        Cones.setup_data!(cone)
        @test !cone.is_independent
        Cones.load_point(cone, T[1, 0, 0])
        @test Cones.is_feas(cone)
        Cones.grad(cone)
        prod = Cones.hess_prod!(zeros(T, 3), T[1, 2, 3], cone)
        dir = Cones.inv_hess_prod!(zeros(T, 3), prod, cone)
        @test Cones.hess_prod!(zeros(T, 3), dir, cone) ≈ prod
    end
    return
end

function show_time_alloc(C::Type{Cones.LinMatrixIneq{T, R}}) where {T, R}
    return show_time_alloc(C(rand_herms(3, 4, R)))
end

# EpiNormInf
function test_oracles(C::Type{Cones.EpiNormInf{T, R}}) where {T, R}
    for dw in [1, 2, 5]
        test_oracles(C(1 + Cones.vec_length(R, dw)))
    end

    # many tied binding entries near the boundary: the first entries of the gradient, Hessian,
    # its product and the third derivative sum large, nearly equal terms; the dual point is
    # the rounded -g, checked to be dual feasible, so its proximity is about 0
    dw = 600
    w = Cones.vec_copyto!(zeros(T, Cones.vec_length(R, dw)), ones(R, dw))
    point = vcat(1 + (T == Float64 ? T(1e-12) : T(2e-3)), w)
    RB = (R <: Complex ? Complex{BigFloat} : BigFloat)
    (g_big, Hx_big, T3x_big, dual_feas) =
        setprecision(BigFloat, max(256, 4 * precision(T))) do
            cone_big = Cones.EpiNormInf{BigFloat, RB}(length(point))
            Cones.setup_data!(cone_big)
            Cones.load_point(cone_big, big.(point))
            @test Cones.is_feas(cone_big)
            g_big = copy(Cones.grad(cone_big))
            Cones.load_dual_point(cone_big, big.(-T.(g_big)))
            Hx_big = Cones.hess_prod!(zero(g_big), big.(point), cone_big)
            T3x_big = copy(Cones.dder3(cone_big, big.(point)))
            return (g_big, Hx_big, T3x_big, Cones.is_dual_feas(cone_big))
        end
    @test dual_feas
    cone = C(length(point))
    Cones.setup_data!(cone)
    Cones.load_point(cone, point)
    Cones.load_dual_point(cone, -T.(g_big))
    @test Cones.is_feas(cone)
    @test Cones.grad(cone)[1] ≈ g_big[1] rtol = 64 * eps(T)
    @test Cones.hess_prod!(zero(point), point, cone)[1] ≈ Hx_big[1] rtol = 8 * eps(T)
    @test Cones.dder3(cone, point)[1] ≈ T3x_big[1] rtol = 8 * eps(T)
    @test Cones.get_proxsqr(cone, one(T), true) < T(0.01)
    # the stored Hessian's quadratic form x'Hx = ν, evaluated exactly to isolate the rounding
    # of its entries, at a gap where that rounding leaves a few percent
    point[1] = 1 + 27 * sqrt(eps(T)) / 4
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    xHx = setprecision(BigFloat, 4 * precision(T)) do
        return dot(big.(point), big.(Cones.hess(cone)) * big.(point))
    end
    @test xHx ≈ Cones.get_nu(cone) rtol = T(0.05)
    # at gap eps^(3/4) the rounded -g can be dual infeasible by a margin that a plain sum of
    # its entries rounds away
    point[1] = 1 + eps(T)^(T(3) / 4)
    (g_big, dual_feas) = setprecision(BigFloat, max(256, 4 * precision(T))) do
        cone_big = Cones.EpiNormInf{BigFloat, RB}(length(point))
        Cones.setup_data!(cone_big)
        Cones.load_point(cone_big, big.(point))
        @test Cones.is_feas(cone_big)
        g_big = copy(Cones.grad(cone_big))
        Cones.load_dual_point(cone_big, big.(-T.(g_big)))
        return (g_big, Cones.is_dual_feas(cone_big))
    end
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    Cones.load_dual_point(cone, -T.(g_big))
    @test Cones.is_dual_feas(cone) == dual_feas

    # the inverse Hessian's Schur denominator 1 + Σ hᵢ over many entries
    dw = 10_000
    point =
        vcat(one(T), Cones.vec_copyto!(zeros(T, Cones.vec_length(R, dw)), fill(R(0.6), dw)))
    schur_big = setprecision(BigFloat, max(256, 4 * precision(T))) do
        cone_big = Cones.EpiNormInf{BigFloat, RB}(length(point))
        Cones.setup_data!(cone_big)
        Cones.load_point(cone_big, big.(point))
        @test Cones.is_feas(cone_big)
        Cones.grad(cone_big)
        Cones.update_inv_hess_aux(cone_big)
        return cone_big.schur
    end
    cone = C(length(point))
    Cones.setup_data!(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    Cones.update_inv_hess_aux(cone)
    @test cone.schur ≈ schur_big rtol = 8 * eps(T)

    # nonreal tied entries 3 + 4i: rounding their moduli can flip the sign of the dual margin
    # at -g, so it takes each modulus's low part
    if R <: Complex
        dw = 57
        point =
            vcat(5 * (1 + 45 * eps(T)), Cones.vec_copyto!(zeros(T, 2dw), fill(R(3, 4), dw)))
        cone = C(length(point))
        Cones.setup_data!(cone)
        Cones.load_point(cone, point)
        @test Cones.is_feas(cone)
        dual = -copy(Cones.grad(cone))
        dual_feas = setprecision(BigFloat, max(256, 4 * precision(T))) do
            cone_big = Cones.EpiNormInf{BigFloat, RB}(length(point))
            Cones.setup_data!(cone_big)
            Cones.load_point(cone_big, big.(point))
            Cones.load_dual_point(cone_big, big.(dual))
            return Cones.is_dual_feas(cone_big)
        end
        Cones.load_dual_point(cone, dual)
        @test Cones.is_dual_feas(cone) == dual_feas
    end

    # a direction whose first entry cancels the sum of many tail entries near the boundary:
    # the inverse root's first entry sums their corrections
    if R <: Real
        dw = 65_536
        point = vcat(1 + T(1e-5), ones(T, dw))
        v = T(1.001)
        r = vcat(-dw * v, fill(v, dw))
        cone = C(length(point))
        Cones.setup_data!(cone)
        Cones.load_point(cone, point)
        @test Cones.is_feas(cone)
        Cones.grad(cone)
        rHir = setprecision(BigFloat, max(256, 4 * precision(T))) do
            cone_big = Cones.EpiNormInf{BigFloat, BigFloat}(length(point))
            Cones.setup_data!(cone_big)
            Cones.load_point(cone_big, big.(point))
            @test Cones.is_feas(cone_big)
            Cones.grad(cone_big)
            return dot(big.(r), Cones.inv_hess_prod!(zero(big.(r)), big.(r), cone_big))
        end
        @test sum(abs2, Cones.inv_sqrt_hess_prod!(zero(r), r, cone)) ≈ rHir rtol = 1e-3
    end

    # a direction whose parts along the phases cancel exactly, which leaves corrections of size
    # eps² in the first entries of the inverse product and the inverse root
    t = eps(T) / 2
    point =
        vcat(one(T), Cones.vec_copyto!(zeros(T, Cones.vec_length(R, 3)), fill(R(1 - t), 3)))
    r = vcat(one(T), Cones.vec_copyto!(zeros(T, Cones.vec_length(R, 3)), R[t, -1, -t]))
    cone = C(length(point))
    load_root_point(cone, point)
    refs = setprecision(BigFloat, max(256, 4 * precision(T))) do
        cone_big = Cones.EpiNormInf{BigFloat, RB}(length(point))
        load_root_point(cone_big, big.(point))
        v = big.(r)
        return (
            Cones.inv_hess_prod!(zero(v), v, cone_big)[1],
            Cones.inv_sqrt_hess_prod!(zero(v), v, cone_big)[1],
        )
    end
    @test Cones.inv_hess_prod!(zero(r), r, cone)[1] ≈ refs[1] rtol = 8 * eps(T)
    @test Cones.inv_sqrt_hess_prod!(zero(r), r, cone)[1] ≈ refs[2] rtol = 8 * eps(T)
    # entries near the largest number, whose sum overflows unless they cancel first
    p = 3 * (floatmax(T) / 4)
    point = vcat(one(T), Cones.vec_copyto!(zeros(T, Cones.vec_length(R, 2)), R[0.25, 0.75]))
    r = vcat(p, Cones.vec_copyto!(zeros(T, Cones.vec_length(R, 2)), R[p, -p]))
    cone = C(length(point))
    load_root_point(cone, point)
    @test all(isfinite, Cones.inv_hess_prod!(zero(r), r, cone))
    @test all(isfinite, Cones.inv_sqrt_hess_prod!(zero(r), r, cone))

    # at relative gap eps^(3/4) with two binding entries of opposite phase and a zero entry:
    # logarithmic homogeneity, and Hessian and inverse products and roots against BigFloat
    dw = 4
    gap = eps(T)^(T(3) / 4)
    w = R[1, -1, 0, 1 // 3]
    point = vcat(1 + gap, Cones.vec_copyto!(zeros(T, Cones.vec_length(R, dw)), w))
    cone = C(length(point))
    cone_big = Cones.EpiNormInf{BigFloat, R <: Complex ? Complex{BigFloat} : BigFloat}(
        length(point),
    )
    test_sqrt_hess_homogeneity(cone, point)
    steep = zero(point)
    steep[1] = 1
    steep[2] = -1
    # large opposite steep parts on both binding entries, whose sum with the first entry
    # rounds unless compensated
    pair = zero(point)
    pair[1] = T(1) / 10
    pair[2] = pair[2 + Cones.vec_length(R, 1)] = inv(eps(T))^(T(2) / 3)
    # products against the BigFloat Hessian on the same directions, the gradient included
    dirs = (copy(Cones.grad(cone)), steep, pair, randn(T, length(point)))
    refs = setprecision(BigFloat, max(256, 4 * precision(T))) do
        Cones.setup_data!(cone_big)
        Cones.load_point(cone_big, big.(point))
        @test Cones.is_feas(cone_big)
        Cones.grad(cone_big)
        H = Matrix(Cones.hess(cone_big))
        return [(H * big.(r), H \ big.(r)) for r in dirs]
    end
    for (r, (Hr, Hir)) in zip(dirs, refs)
        @test Cones.hess_prod!(zero(r), r, cone) ≈ Hr rtol = 64 * eps(T)
        @test Cones.inv_hess_prod!(zero(r), r, cone) ≈ Hir rtol = 64 * eps(T)
        ref = big_quad_form(cone, cone_big, identity, point, r)
        @test sum(abs2, Cones.sqrt_hess_prod!(zero(r), r, cone)) ≈ ref rtol = sqrt(eps(T))
        ref = big_quad_form(cone, cone_big, identity, point, r; inv = true)
        @test sum(abs2, Cones.inv_sqrt_hess_prod!(zero(r), r, cone)) ≈ ref rtol =
            sqrt(eps(T))
    end
    if R <: Complex
        # binding entries of nonreal phase, whose phases round, at relative gap √eps, where the
        # pair projections leave (eps / gap)² = eps: the gradient, and products, root quadratic
        # forms and the third-order oracle against BigFloat, on the point, along and against a
        # binding entry's ray, and where the binding entries' radial parts cancel
        w = R[3 + 4im, 5 * cis(T(2)), 0, 5 // 3]
        point = vcat(
            5 + 5 * sqrt(eps(T)),
            Cones.vec_copyto!(zeros(T, Cones.vec_length(R, dw)), w),
        )
        g = copy(load_root_point(cone, point))
        ray = zero(point)
        ray[1] = 5
        ray[2:3] .= reim(w[1])
        steep = copy(ray)
        steep[1] = -5
        pair = zero(point)
        pair[1] = T(1) / 10
        pair[2:3] .= inv(eps(T))^(T(2) / 3) .* reim(w[1])
        pair[4:5] .= -inv(eps(T))^(T(2) / 3) .* reim(w[2])
        dirs = (copy(g), copy(point), ray, steep, pair, randn(T, length(point)))
        (g_big, refs) = setprecision(BigFloat, max(256, 4 * precision(T))) do
            g_big = copy(load_root_point(cone_big, big.(point)))
            H = Matrix(Cones.hess(cone_big))
            refs = map(big.(r) for r in dirs) do r
                (Hr, Hir) = (H * r, H \ r)
                return (Hr, Hir, dot(r, Hr), dot(r, Hir), copy(Cones.dder3(cone_big, r)))
            end
            return (g_big, refs)
        end
        @test g ≈ g_big rtol = 64 * eps(T)
        for (r, (Hr, Hir, rHr, rHir, T3r)) in zip(dirs, refs)
            @test Cones.hess_prod!(zero(r), r, cone) ≈ Hr rtol = 64 * eps(T)
            @test Cones.inv_hess_prod!(zero(r), r, cone) ≈ Hir rtol = 64 * eps(T)
            @test sum(abs2, Cones.sqrt_hess_prod!(zero(r), r, cone)) ≈ rHr rtol =
                64 * eps(T)
            @test sum(abs2, Cones.inv_sqrt_hess_prod!(zero(r), r, cone)) ≈ rHir rtol =
                64 * eps(T)
            @test Cones.dder3(cone, r) ≈ T3r rtol = 64 * eps(T)
        end
        # an entry whose modulus is subnormal or whose reciprocal overflows
        t = nextfloat(zero(T))
        point = T[1, 1 // 2, 0, t, t]
        r = randn(T, length(point))
        (Hr, Hir) = setprecision(BigFloat, max(256, 4 * precision(T))) do
            cone_big = Cones.EpiNormInf{BigFloat, Complex{BigFloat}}(length(point))
            load_root_point(cone_big, big.(point))
            H = Matrix(Cones.hess(cone_big))
            return (H * big.(r), H \ big.(r))
        end
        cone = C(length(point))
        @test all(isfinite, load_root_point(cone, point))
        @test Cones.hess_prod!(zero(r), r, cone) ≈ Hr rtol = 64 * eps(T)
        @test Cones.inv_hess_prod!(zero(r), r, cone) ≈ Hir rtol = 64 * eps(T)
    end
    return
end

function test_barrier(C::Type{Cones.EpiNormInf{T, R}}) where {T, R}
    barrier(dw) = function (s)
        u = s[1]
        w = new_vec(s[2:end], dw, R)
        return -sum(log(abs2(u) - abs2(wi)) for wi in w) + (dw - 1) * log(u)
    end
    # one entry, one full block of the compensated sums, and one entry more than two blocks,
    # with all entries near the bound
    for dw in (1, 32, 65)
        w = randn(R, dw)
        w .*= (1 - sqrt(eps(T))) ./ (dw == 65 ? abs.(w) : maximum(abs, w))
        point = vcat(one(T), Cones.vec_copyto!(zeros(T, Cones.vec_length(R, dw)), w))
        errors = setprecision(BigFloat, max(256, 4 * precision(T))) do
            return local_norm_errors(C(length(point)), barrier(dw), point)
        end
        @test maximum(errors) < 10 * sqrt(eps(T))
    end
    dw = 3
    return test_barrier(C(1 + Cones.vec_length(R, dw)), barrier(dw))
end

show_time_alloc(C::Type{<:Cones.EpiNormInf}) = show_time_alloc(C(9))

# EpiNormEucl
function test_oracles(C::Type{Cones.EpiNormEucl{T}}) where {T}
    for dw in [0, 1, 2, 5]
        test_oracles(C(1 + dw))
    end
    # dual points on both sides of the boundary
    cone = C(3)
    Cones.setup_data!(cone)
    for u in (4.5, 5.5)
        Cones.load_dual_point(cone, T[u, 3, 4])
        @test Cones.is_dual_feas(cone) == (u > 5)
    end
    return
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
    for dw in [0, 1, 2, 5]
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

# spectral norm cones at relative gap eps^(3/4), at a point whose eigen or singular value
# decomposition is exact: logarithmic homogeneity, the gradient, and Hessian and inverse
# products and roots against BigFloat on the gradient, the given directions and a random one,
# with (S⁻ᵀ r)'(S r) = r'r for the roots' shared output basis
function test_spectral_roots(cone::Cones.Cone{T}, cone_big, point, dirs) where {T}
    test_sqrt_hess_homogeneity(cone, point)
    dirs = vcat([copy(Cones.grad(cone))], dirs, [randn(T, length(point))])
    refs = setprecision(BigFloat, max(256, 4 * precision(T))) do
        Cones.setup_data!(cone_big)
        Cones.load_point(cone_big, big.(point))
        @test Cones.is_feas(cone_big)
        g_big = copy(Cones.grad(cone_big))
        H = Matrix(Cones.hess(cone_big))
        function ref(r)
            (Hr, Hir) = (H * big.(r), H \ big.(r))
            return (Hr, Hir, dot(big.(r), Hr), dot(big.(r), Hir))
        end
        return (g_big, map(ref, dirs))
    end
    (g_big, refs) = refs
    @test Cones.grad(cone) ≈ g_big rtol = 64 * eps(T)
    for (r, (Hr, Hir, rHr, rHir)) in zip(dirs, refs)
        @test Cones.hess_prod!(zero(r), r, cone) ≈ Hr rtol = 64 * eps(T)
        @test Cones.inv_hess_prod!(zero(r), r, cone) ≈ Hir rtol = 64 * eps(T)
        Sr = Cones.sqrt_hess_prod!(zero(r), r, cone)
        Mr = Cones.inv_sqrt_hess_prod!(zero(r), r, cone)
        @test sum(abs2, Sr) ≈ rHr rtol = 64 * eps(T)
        @test sum(abs2, Mr) ≈ rHir rtol = 64 * eps(T)
        @test dot(Mr, Sr) ≈ dot(r, r) atol = 64 * eps(T) * norm(Mr) * norm(Sr)
    end
    return
end

# W = I with d tied singular values at u = 1 + k eps: the gradient's first entry sums large,
# nearly equal terms, and the squared proximity at the dual point -g is about 0, with g from
# its closed form g = (-(d (u² + 1) / (u² - 1) + 1) / u, 2 I / (u² - 1)) in BigFloat
function test_tied_spectral(cone::Cones.Cone{T}, tovec, d::Int, k::Int) where {T}
    u = 1 + k * eps(T)
    (g1, gw) = setprecision(BigFloat, 4 * precision(T)) do
        ub = big(u)
        return (T(-(d * (ub^2 + 1) / (ub^2 - 1) + 1) / ub), T(2 / (ub^2 - 1)))
    end
    Id = Matrix{T}(I, d, d)
    Cones.setup_data!(cone)
    Cones.load_point(cone, vcat(u, tovec(Id)))
    Cones.load_dual_point(cone, -vcat(g1, tovec(gw * Id)))
    @test Cones.is_feas(cone)
    @test Cones.is_dual_feas(cone)
    @test Cones.grad(cone)[1] ≈ g1 rtol = 64 * eps(T)
    @test Cones.get_proxsqr(cone, one(T), true) < T(0.01)
    return
end

# at W = I and u = 1 + gap, the stored Hessian's quadratic form x'Hx = ν along the point,
# evaluated exactly to isolate the rounding of its entries, which leaves a few percent
function test_tied_spectral_hess(cone::Cones.Cone{T}, tovec, d::Int, gap::T) where {T}
    point = vcat(1 + gap, tovec(Matrix{T}(I, d, d)))
    Cones.setup_data!(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    # only the point's nonzero coordinates enter
    nz = findall(!iszero, point)
    xHx = setprecision(BigFloat, 4 * precision(T)) do
        x = big.(point[nz])
        return dot(x, big.(Cones.hess(cone)[nz, nz]) * x)
    end
    @test xHx ≈ Cones.get_nu(cone) rtol = T(0.1)
    return
end

# EpiNormSpectralTri
function test_oracles(C::Type{Cones.EpiNormSpectralTri{T, R}}) where {T, R}
    for d in [1, 2, 3, 5]
        test_oracles(C(1 + Cones.svec_length(R, d)))
    end

    if R <: Real
        svec_d(W) =
            Cones.smat_to_svec!(zeros(T, Cones.svec_length(size(W, 1))), W, sqrt(T(2)))
        k = (T == Float64 ? 449 : 242)
        test_tied_spectral(C(1 + Cones.svec_length(128)), svec_d, 128, k)
        gap = T(0.58) * sqrt(eps(T))
        if T == Float64
            test_tied_spectral_hess(C(1 + Cones.svec_length(32)), svec_d, 32, gap)
        end
    end

    # eigenvalues 1, -1 and 1/3 at u = 1 + gap; directions along the steep u - λ₁, the cross
    # pair of the two binding eigenvectors and u + λ₂
    gap = eps(T)^(T(3) / 4)
    tosvec(W) = Cones.smat_to_svec!(zeros(T, Cones.svec_length(R, 3)), W, sqrt(T(2)))
    point = vcat(1 + gap, tosvec(Matrix(Diagonal(R[1, -1, 1 // 3]))))
    cone = C(length(point))
    RB = (R <: Complex ? Complex{BigFloat} : BigFloat)
    cone_big = Cones.EpiNormSpectralTri{BigFloat, RB}(length(point))
    function E(i, j)
        M = zeros(R, 3, 3)
        M[i, j] = M[j, i] = 1
        return M
    end
    steep = vcat(one(T), tosvec(-E(1, 1)))
    cross = vcat(zero(T), tosvec(E(1, 2)))
    other = vcat(one(T), tosvec(E(2, 2)))
    test_spectral_roots(cone, cone_big, point, [steep, cross, other])
    return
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
function test_oracles(C::Type{Cones.EpiNormSpectral{T, R}}) where {T, R}
    for (dr, ds) in [(1, 1), (1, 2), (2, 2), (2, 4), (3, 4)]
        test_oracles(C(dr, ds))
    end

    if R <: Real
        test_tied_spectral(C(128, 128), vec, 128, T == Float64 ? 449 : 242)
        if T == Float64
            test_tied_spectral_hess(C(45, 45), vec, 45, T(1.83) * sqrt(eps(T)))
        end
    end

    # singular values 1, 1 and 1/3 at u = 1 + gap; directions along the steep u - σ₁, the
    # antisymmetric pair of the two binding singular vectors and the right null space
    gap = eps(T)^(T(3) / 4)
    tovec(W) = Cones.vec_copyto!(zeros(T, Cones.vec_length(R, 12)), W)
    E(i, j) = (M = zeros(R, 3, 4); M[i, j] = 1; M)
    point = vcat(1 + gap, tovec(E(1, 1) + E(2, 2) + E(3, 3) / 3))
    cone = C(3, 4)
    RB = (R <: Complex ? Complex{BigFloat} : BigFloat)
    cone_big = Cones.EpiNormSpectral{BigFloat, RB}(3, 4)
    steep = vcat(one(T), tovec(-E(1, 1)))
    pair = vcat(zero(T), tovec(E(1, 2) - E(2, 1)))
    null = vcat(zero(T), tovec(E(1, 4)))
    test_spectral_roots(cone, cone_big, point, [steep, pair, null])

    # a dual point near the boundary whose matrix has rank one, as at an optimal solution
    W = randn(R, 3) * randn(R, 4)'
    nuc = norm(W)
    Cones.load_dual_point(cone, vcat((1 + gap) * nuc, tovec(W)))
    @test Cones.is_dual_feas(cone)
    # singular values of about √2 and gap / √2
    W = E(1, 1) + E(2, 1) + gap * E(2, 2)
    Cones.load_dual_point(cone, vcat(sqrt(T(2)) + gap, tovec(W)))
    @test Cones.is_dual_feas(cone)
    Cones.load_dual_point(cone, vcat(sqrt(T(2)) + gap / 4, tovec(W)))
    @test !Cones.is_dual_feas(cone)
    return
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
    # setup and the matrix-free oracles store no ds x ds matrix, which only the explicit
    # Hessian needs
    ds = 500
    Cones.setup_data!(C(1, ds))
    cone = C(1, ds)
    @test 2 * @allocated(Cones.setup_data!(cone)) < Base.elsize(cone.W) * ds^2
    point = Cones.set_initial_point!(zeros(eltype(cone.point), Cones.dimension(cone)), cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test Cones.use_sqrt_hess_oracles(1, cone)
    prod = similar(point)
    Cones.hess_prod!(prod, point, cone)
    Cones.inv_hess_prod!(prod, point, cone)
    Cones.sqrt_hess_prod!(prod, point, cone)
    Cones.inv_sqrt_hess_prod!(prod, point, cone)
    Cones.dder3(cone, point)
    @test !isdefined(cone, :tempd2d2)
    return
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
    # the two square root oracles apply S and S⁻ᵀ
    dim = length(point)
    S = Cones.sqrt_hess_prod!(zeros(T, dim, dim), Matrix{T}(I, dim, dim), cone)
    S_invt = Cones.inv_sqrt_hess_prod!(zeros(T, dim, dim), Matrix{T}(I, dim, dim), cone)
    @test S' * S_invt ≈ I rtol = cbrt(eps(T))
    return
end

show_time_alloc(C::Type{<:Cones.MatrixEpiPerSquare}) = show_time_alloc(C(2, 2))

# GeneralizedPower
function test_oracles(C::Type{Cones.GeneralizedPower{T}}) where {T}
    for (du, dw) in [(2, 1), (3, 2), (4, 1), (2, 4)]
        test_oracles(C(rand_powers(T, du), dw))
    end
    # gap cbrt(eps): the slack's relative rounding error ~eps^(2/3) is below sqrt(eps)
    δ = cbrt(eps(T))
    test_sqrt_hess_homogeneity(C(T[1, 1], 1), T[1, 1, 1 - δ])
    test_sqrt_hess_homogeneity(C(T[1, 2], 2), vcat(ones(T, 2), fill(sqrt((1 - δ) / 2), 2)))
    test_sqrt_hess_third(C(T[1, 3], 1), T[6, 6, 6 * (1 - eps(T) ^ (T(3) / 4))])
    # x / 3 exact at gap 2^-(p/2): w's part carries the remainders of u's quotients
    δ = ldexp(one(T), -(precision(T) ÷ 2))
    test_sqrt_hess_third(C(T[1, 3], 1), T[6, 6, 6 * (1 - δ)], rtol = 16 * eps(T))
    cone_big = Cones.GeneralizedPower{BigFloat}(ones(BigFloat, 3), 2)
    w = fill(sqrt((1 - eps(T)^(T(3) / 4)) / 2), 2)
    test_inv_sqrt_grad(C(T[1, 6, 15], 2), cone_big, vcat(ones(T, 3), w))
    # at w = 0, as at the initial point
    cone = C(T[1, 1], 1)
    Cones.setup_data!(cone)
    Cones.load_point(cone, T[1, 1, 0])
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test Cones.use_sqrt_hess_oracles(3, cone)
    r = T[1, 2, 3]
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(r), r, cone)) ≈
          dot(r, Cones.hess_prod!(zero(r), r, cone))
    @test sum(abs2, Cones.inv_sqrt_hess_prod!(zero(r), r, cone)) ≈
          dot(r, Cones.inv_hess_prod!(zero(r), r, cone))
    # the rounded powers sum to 1 + e, and the roots are those of their normalization
    cone = C(T[1, 6, 15], 1)
    x = T[1, 1, 1, 1 - eps(T)]
    Cones.setup_data!(cone)
    Cones.load_point(cone, x)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test Cones.use_sqrt_hess_oracles(4, cone)
    cone_big = Cones.GeneralizedPower{BigFloat}(ones(BigFloat, 3), 1)
    ref = big_quad_form(cone, cone_big, unit_powers(cone), x, x)
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(x), x, cone)) ≈ ref rtol = sqrt(eps(T))
    # at x = s (1, 1, 1/2) for s near sqrt(floatmax), along h = t e₃ for a tiny t: the norm
    # term is divided by √z twice, as dividing by z underflows; the reference scales out t
    e = exponent(floatmax(T))
    x = exp2(T(e ÷ 2 - 4)) * T[1, 1, 0.5]
    t = exp2(T(-(e ÷ 5)))
    cone = C(ones(T, 2), 1)
    load_root_point(cone, x)
    cone_big = Cones.GeneralizedPower{BigFloat}(ones(BigFloat, 2), 1)
    ref = t * sqrt(big_quad_form(cone, cone_big, identity, x, T[0, 0, 1]))
    @test norm(Cones.sqrt_hess_prod!(zeros(T, 3), T[0, 0, t], cone)) ≈ ref rtol =
        sqrt(eps(T))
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
    point = vcat(u0, T.(fill(sqrt(z * (1 - big(1e-7)) / dw), dw)))
    @test local_norm_errors(cone, s -> barrier(s, β), point).dder3 < 1e-6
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
    test_sqrt_hess_homogeneity(C(T[1, 2]), T[1 - cbrt(eps(T)), 1, 1])
    test_sqrt_hess_third(C(T[1, 3]), T[6 * (1 - eps(T) ^ (T(3) / 4)), 6, 6])
    cone_big = Cones.HypoPowerMean{BigFloat}(ones(BigFloat, 3))
    test_inv_sqrt_grad(C(T[1, 6, 15]), cone_big, T[1 - eps(T) ^ (T(3) / 4), 1, 1, 1])
    # along x / 3 at gap √eps: the variance root centers the rounded quotients on their own
    # mean, as their remainders would shift them all alike, by an amount that ϕ / ζ scales
    cone = C(collect(T, 1:9))
    w = T.(exp.(sin.(1:9)))
    ϕ = exp(sum(big.(cone.α) .* log.(big.(w))))
    x = vcat(T(ϕ * (1 - sqrt(eps(T)))), w)
    cone_big = Cones.HypoPowerMean{BigFloat}(ones(BigFloat, 9))
    setpow! = (unit_powers(cone))
    test_sqrt_energy(cone, cone_big, x, x / 3, setpow! = setpow!, rtol = 8 * eps(T))
    # ϕ m overflows unless scaled before the division by ζ
    cone_big = Cones.HypoPowerMean{BigFloat}(ones(BigFloat, 2))
    test_sqrt_energy(C(T[1, 1]), cone_big, slack_overflow_witness(T)...)
    test_slack_gap_overflow(C(T[1, 1]))
    test_slack_row_range(C(T[1, 1]), T[-0.25, 0.375, 0.375])
    test_unit_mass_sums()
    # the slack row's cancellation carries the low part of α'(q ./ w)
    h = eps(T)^(T(3) / 4)
    cone = C(T[1, 6, 15])
    cone_big = Cones.HypoPowerMean{BigFloat}(ones(BigFloat, 3))
    a = ones(T, 4)
    b = T[-h, 0, 0, 0]
    test_sqrt_gram(cone, cone_big, unit_powers(cone), T[1 - h, 1, 1, 1], a, b)
    # powers whose rounded sum exceeds 1, where their own Hessian is indefinite: the roots
    # are those of the unit-sum powers, so |S x|² = ν
    t = eps(T) / 2
    cone = C(vcat(one(T), fill(t, 13)))
    x = vcat(1 - 3t, ones(T, 14))
    load_root_point(cone, x)
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(x), x, cone)) ≈ 15 rtol = sqrt(eps(T))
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
function test_oracles(C::Type{Cones.HypoGeoMean{T}}) where {T}
    for dw in [1, 2, 5]
        test_oracles(C(1 + dw))
    end
    test_sqrt_hess_homogeneity(C(3), T[1 - cbrt(eps(T)), 1, 1])
    # the inverse root's conservation sum, along a direction whose terms nearly cancel
    h = eps(T)^(T(3) / 4)
    x = T[1 - h, 1, 1]
    b = T(1.1) / h
    r = T[b, 1 - b / 2, 1 - b / 2]
    cone = C(3)
    Cones.setup_data!(cone)
    Cones.load_point(cone, x)
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test Cones.use_sqrt_hess_oracles(3, cone)
    cone_big = Cones.HypoGeoMean{BigFloat}(3)
    ref = big_quad_form(cone, cone_big, identity, x, r; inv = true)
    @test sum(abs2, Cones.inv_sqrt_hess_prod!(zero(r), r, cone)) ≈ ref rtol = sqrt(eps(T))
    # 1/3 is not exactly representable; the point's relative gap is √eps
    w = T[1, 2, 5]
    x = vcat(T(exp(sum(log, big.(w)) / 3) * (1 - sqrt(eps(T)))), w)
    prec = max(256, 4 * precision(T))
    cone_big = setprecision(() -> Cones.HypoGeoMean{BigFloat}(4), prec)
    test_uniform_root_energies(C(4), cone_big, x)
    # the inverse root along a perturbed gradient against the same formula in high precision
    # from the cone's ϕ and ζ: w .* r is centered with one rounding
    cone = C(4)
    Cones.setup_data!(cone)
    Cones.load_point(cone, x)
    @test Cones.is_feas(cone)
    @test Cones.use_sqrt_hess_oracles(4, cone)
    r = Cones.grad(cone) .* (1 .+ sqrt(eps(T)) * T[0, 1, -1, 2])
    y = Cones.inv_sqrt_hess_prod!(zero(r), r, cone)
    y_big = setprecision(prec) do
        (ϕ, ζ) = (big(cone.ϕ), big(cone.ζ))
        v = big.(w) .* big.(r[2:end])
        t = (ϕ * r[1] + sum(v)) / 3
        return vcat(-ζ * r[1], t .+ (v .- sum(v) / 3) / sqrt(1 + ϕ / (3 * ζ)))
    end
    @test y ≈ y_big rtol = 16 * eps(T)
    # u far below -ϕ, along w: removing a multiple of x must not scale u
    x = T[-floatmax(T) / 4, 1, 1]
    test_sqrt_energy(C(3), Cones.HypoGeoMean{BigFloat}(3), x, T[0, 10, 10])
    # ϕ m overflows unless scaled before the division by ζ
    (x, h) = slack_overflow_witness(T)
    test_sqrt_energy(C(3), Cones.HypoGeoMean{BigFloat}(3), x, h)
    test_slack_gap_overflow(C(3))
    return test_slack_row_range(C(3), T[-0.25, 0.375, 0.375])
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
    W = Matrix{R}(I, 2, 2)
    point = vcat(
        1 - cbrt(eps(T)),
        Cones.smat_to_svec!(zeros(T, Cones.svec_length(R, 2)), W, sqrt(T(2))),
    )
    test_sqrt_hess_homogeneity(C(length(point)), point)
    # a nearly radial direction near the boundary, where the slack row cancels; the
    # reference uses the exact exponent 1/d
    h = eps(T)^(T(3) / 4)
    sv(M) = Cones.smat_to_svec!(zeros(T, Cones.svec_length(R, size(M, 1))), M, sqrt(T(2)))
    x = vcat(1 - h, sv(Matrix{R}(I, 3, 3)))
    cone = C(length(x))
    cone_big =
        Cones.HypoRootdetTri{BigFloat, R == T ? BigFloat : Complex{BigFloat}}(length(x))
    a = vcat(T(0.1), sv(Matrix{R}(T(0.1) * I, 3, 3)))
    b = vcat(-h, zeros(T, length(x) - 1))
    test_sqrt_gram(cone, cone_big, identity, x, a, b)
    # side 3 with a nondiagonal W; the point's relative gap is √eps
    W = R[3 1 0; 1 2 1; 0 1 4]
    if R <: Complex
        W[1, 2] = 1 + im
        W[2, 1] = 1 - im
    end
    x = vcat(T(real(det(big.(W)))^(1 / big(3)) * (1 - sqrt(eps(T)))), sv(W))
    R_big = (R == T ? BigFloat : Complex{BigFloat})
    prec = max(256, 4 * precision(T))
    cone_big = setprecision(() -> Cones.HypoRootdetTri{BigFloat, R_big}(length(x)), prec)
    test_uniform_root_energies(C(length(x)), cone_big, x)
    # W with a nearly singular block, along u alone and along the other block alone
    v = sqrt(T(2)) * (1 - eps(T))
    x = vcat(T(-3), (R <: Complex ? T[1, v, 0, 1] : T[1, v, 1]))
    cone_big = setprecision(() -> Cones.HypoRootdetTri{BigFloat, R_big}(length(x)), prec)
    test_sqrt_energy(C(length(x)), cone_big, x, vcat(one(T), zeros(T, length(x) - 1)))
    # and along h holding that block exactly, with u independent: W's block whitens to I
    # only if no multiple of x is rounded into h first
    x = vcat(T(-3), sv(R[1 1; 1 1+eps(T)]))
    test_sqrt_energy(C(length(x)), cone_big, x, vcat(T(-1), x[2:end]))
    x = vcat(T(-3), sv(R[1 1 0; 1 1+9*eps(T) 0; 0 0 9]))
    cone_big = setprecision(() -> Cones.HypoRootdetTri{BigFloat, R_big}(length(x)), prec)
    test_sqrt_energy(C(length(x)), cone_big, x, vcat(zeros(T, length(x) - 1), one(T)))
    h = copy(x)
    h[end] = 3
    test_sqrt_energy(C(length(x)), cone_big, x, h)
    # numerically singular W, along x and along x with W's last entry zeroed, where
    # A = diag(1, 1, 0) exactly
    w = 1 + 2 * eps(T)
    x = (R <: Complex ? T[-1, 4.5, 0, 3, w, 0, 0, 0, 0, 9] : T[-1, 4.5, 3, w, 0, 0, 9])
    cone = C(length(x))
    load_root_point(cone, x)
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(x), x, cone)) ≈ 4 rtol = sqrt(eps(T))
    h = copy(x)
    h[end] = 0
    ref = abs2((2 * cone.ϕ / 3 + 1) / cone.ζ) + (6 + 2 * cone.η) / 3
    @test sum(abs2, Cones.sqrt_hess_prod!(zero(h), h, cone)) ≈ ref rtol = sqrt(eps(T))
    # u far below -ϕ, along W: removing a multiple of x must not scale u
    x = vcat(-floatmax(T) / 4, sv(Matrix{R}(I, 3, 3)))
    cone_big = Cones.HypoRootdetTri{BigFloat, R_big}(length(x))
    test_sqrt_energy(C(length(x)), cone_big, x, vcat(zero(T), 10 * x[2:end]))
    # ϕ m overflows unless scaled before the division by ζ
    (x, h) = slack_overflow_witness(T)
    (x, h) = (vcat(x[1], sv(diagm(R.(x[2:3])))), vcat(h[1], sv(diagm(R.(h[2:3])))))
    cone_big = Cones.HypoRootdetTri{BigFloat, R_big}(length(x))
    test_sqrt_energy(C(length(x)), cone_big, x, h)
    test_slack_gap_overflow(C(length(x)), v -> vcat(v[1], sv(diagm(R.(v[2:3])))))
    x = vcat(T(-0.25), sv(diagm(R[0.375, 0.375])))
    return test_slack_row_range(C(length(x)), x)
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
# check the central ray satisfies x = -grad F(x) in BigFloat, and that the rays computed
# in Float32 and in Float64 are within a few ulps of it
function test_central_ray(ray::Function, neg_grad::Function)
    for d in [1, 10^3, 10^6, 10^8]
        x = collect(ray(BigFloat(d)))
        @test x ≈ neg_grad(x..., d) rtol = 10 * sqrt(d) * eps(BigFloat)
        for T in (Float32, Float64)
            @test all(isapprox.(ray(T(d)), x, rtol = 10 * eps(T)))
        end
    end
end

function test_oracles(C::Type{Cones.HypoPerLog{T}}) where {T}
    function neg_grad(u, v, w, d)
        z = v * d * log(w / v) - u
        return [-1 / z, (d * log(w / v) - d) / z + 1 / v, (1 + v / z) / w]
    end
    test_central_ray(Cones.get_central_ray_hypoperlog, neg_grad)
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
    # divide the rounding of the (v, W) block by W, and the inverse root must not take p
    # through the rounded W⁻¹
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
        @test sum(abs2, Cones.inv_sqrt_hess_prod!(zero(b), b, cone)) ≈ dot(b, ref) rtol =
            1e-6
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
    function neg_grad(u, v, w, d)
        z = u - d * w * log(w / v)
        return [1 / z, w / v / z + 1 / v, 1 / w - (log(w / v) + 1) / z]
    end
    test_central_ray(Cones.get_central_ray_epirelentropy, neg_grad)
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

    # dder3 where w / z overflows
    cone = C(3)
    Cones.setup_data!(cone)
    Cones.load_point(cone, T[1 / 4, m, m])
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test Cones.dder3(cone, T[1 / 4, 0, 0]) ≈ T[4, 4, -4]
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
    test_barrier(C(5), barrier)
    # near the boundary
    (v, w) = (T[1.5, 0.75], T[0.7, 1.3])
    point = vcat(dot(w, log.(w ./ v)) + T(1e-7), v, w)
    @test local_norm_errors(C(5), barrier, point).dder3 < 1e-6
    return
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
    # partly clustered eigenvalues; the reference's rounding error grows like 1 / noise^3
    for noise in T[5e-6, 3e-4]
        tol = 100 * (eps(T) + eps(BigFloat) / noise^3)
        test_barrier(C(1 + 2 * dw), barrier, noise = noise, tol = tol, TFD = BigFloat)
    end
    # divided differences of log at close and distant eigenvalues of various scales,
    # including a pair whose ratio overflows
    s = 4 * sqrt(floatmax(T))
    λ = sort(T[1e8, 1e-12, 1 + 1e-9, 1.00001e-12, s, 1, inv(s)])
    dd(a, b) = (a == b ? inv(big(a)) : (log(big(a)) - log(big(b))) / (big(a) - big(b)))
    # references with 512 bits, which T = BigFloat needs
    ref(f, x...) = setprecision(() -> f(x...), BigFloat, 512)
    Δ2 = Cones.Δ2!(zeros(T, 7, 7), λ)
    @test all(isapprox.(Δ2, ref.(dd, λ, λ'), rtol = 10 * eps(T)))
    # Δ3 and Δ4 at partly clustered eigenvalues
    dd3(a, b, c) = (dd(a, b) - dd(b, c)) / (big(a) - big(c))
    dd4(a, b, c, d) = (dd3(a, b, c) - dd3(b, c, d)) / (big(a) - big(d))
    λ = T[1, 1 + 3e-3, 1 + 3.1e-3, 1 + 3.1001e-3, 1 + 3.1002e-3]
    Δ3 = Cones.Δ3!(zeros(T, 5, 5, 5), Cones.Δ2!(zeros(T, 5, 5), λ), λ)
    tol = 32 * eps(T)
    @test Δ3[1, 1, 2] ≈ ref(dd3, λ[1], λ[1], λ[2]) rtol = tol
    @test Δ3[2, 3, 4] ≈ ref(dd3, λ[2:4]...) rtol = tol
    @test Δ3[3, 4, 5] ≈ ref(dd3, λ[3:5]...) rtol = tol
    @test Cones.Δ4_ij!(zeros(T, 5, 5), 1, 2, Δ3, λ)[3, 4] ≈ ref(dd4, λ[1:4]...) rtol = tol
    @test Cones.Δ4_ij!(zeros(T, 5, 5), 2, 3, Δ3, λ)[1, 4] ≈ ref(dd4, λ[1:4]...) rtol = tol
    @test Cones.Δ4_ij!(zeros(T, 5, 5), 3, 4, Δ3, λ)[2, 5] ≈ ref(dd4, λ[2:5]...) rtol = tol
    # Δ3 and Δ4 on both sides of their series cutoff, a spread of a quarter of the mean
    for μ in (T[1, 1.1, 1.2, 1.24], T[1, 1.1, 1.2, 1.3])
        Δ3_μ = Cones.Δ3!(zeros(T, 4, 4, 4), Cones.Δ2!(zeros(T, 4, 4), μ), μ)
        @test Δ3_μ[1, 3, 4] ≈ ref(dd3, μ[[1, 3, 4]]...) rtol = tol
        @test Cones.Δ4_ij!(zeros(T, 4, 4), 1, 2, Δ3_μ, μ)[3, 4] ≈ ref(dd4, μ...) rtol = 4tol
    end
    # Δ4 over the widest gap, with k and l below i and j
    μ = T[1, 1 + 1e-6, 1 + 2e-6, 2]
    Δ3_μ = Cones.Δ3!(zeros(T, 4, 4, 4), Cones.Δ2!(zeros(T, 4, 4), μ), μ)
    @test Cones.Δ4_ij!(zeros(T, 4, 4), 3, 4, Δ3_μ, μ)[1, 2] ≈ ref(dd4, μ...) rtol = 4tol
    # near the boundary, where the slack is 1e-10 relative to the relative entropy
    T == Float64 || return
    V = Hermitian(R[2 1 0; 1 2 1; 0 1 2])
    W = Hermitian(R[4 1 0; 1 2 1; 0 1 1])
    point = zeros(T, 1 + 2 * dw)
    Cones.smat_to_svec!(view(point, 1 .+ (1:dw)), V, sqrt(T(2)))
    Cones.smat_to_svec!(view(point, (2 + dw):length(point)), W, sqrt(T(2)))
    x = big.(point)
    Vb = new_herm(x[1 .+ (1:dw)], dW, R)
    Wb = new_herm(x[(2 + dw):end], dW, R)
    point[1] = (1 + 1e-10) * real(dot(Wb, log(Wb) - log(Vb)))
    x[1] = point[1]
    cone = C(length(point))
    Cones.setup_data!(cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    # local norm of inv_hess_prod!(grad) + point, which is zero in exact arithmetic
    function inv_hess_err()
        e = big.(Cones.inv_hess_prod!(zero(point), Cones.grad(cone), cone)) + x
        f(t) = barrier(x + t * e)
        eHe = ForwardDiff.derivative(s -> ForwardDiff.derivative(f, s), zero(BigFloat))
        return sqrt(eHe / Cones.get_nu(cone))
    end
    Cones.grad(cone)
    @test Cones.update_hess_fact(cone)
    @test inv_hess_err() < 1e-3
    # the cached factorization stays valid after the Hessian is recomputed
    Cones.update_hess(cone)
    @test inv_hess_err() < 1e-3
    # V = W with eigenvalues 1 + 2^-30 and 2^-30, where the inverse Hessian needs both scales
    v = zeros(T, Cones.svec_length(R, 2))
    Cones.smat_to_svec!(v, Hermitian(R[0.5+2^-30 0.5; 0.5 0.5+2^-30]), sqrt(T(2)))
    point = vcat(one(T), v, v)
    cone = C(length(point))
    Cones.setup_data!(cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    @test Cones.inv_hess_prod!(zero(point), Cones.grad(cone), cone) ≈ -point rtol = 1e-6
    # the factorization still inverts this Hessian after another point is loaded
    g = -Cones.grad(cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, vcat(one(T), v, 1.1 * v))
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test ldiv!(cone.hess_fact, g) ≈ point rtol = 1e-6
    # at z = 2^-54 the Schur complement rounds to zero, so the factorization fails and the
    # inverse is NaN
    cone = C(3)
    Cones.setup_data!(cone)
    Cones.reset_data(cone)
    Cones.load_point(cone, T[2 ^ -54, 1, 1])
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test !Cones.update_hess_fact(cone)
    @test !Cones.update_hess_fact(cone) # a repeat call reports the same failure
    @test all(isnan, Cones.inv_hess(cone))
    @test_throws DimensionMismatch ldiv!(cone.hess_fact, ones(T, 4))
    @test size(cone.hess_fact, 1) == 3
    # the root oracles need a Cholesky factor, which a small array does not trigger
    Cones.reset_data(cone)
    Cones.load_point(cone, T[1, 1, 1])
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test !Cones.use_sqrt_hess_oracles(1, cone)
    @test !cone.hess_fact_updated
    @test Cones.use_sqrt_hess_oracles(3, cone)
    @test_throws DimensionMismatch Cones.sqrt_hess_prod!(zeros(T, 4), ones(T, 4), cone)
    @test_throws DimensionMismatch Cones.inv_sqrt_hess_prod!(zeros(T, 4), ones(T, 4), cone)
    # at z near eps(T), rounding can leave the Schur complement indefinite
    Cones.reset_data(cone)
    Cones.load_point(cone, T[5 * 2.0 ^ -58, 1, 1])
    @test Cones.is_feas(cone)
    Cones.grad(cone)
    @test Cones.update_hess_fact(cone)
    @test !(cone.hess_fact.S_fact isa Cholesky)
    @test !Cones.use_sqrt_hess_oracles(3, cone)
    # equal eigenvalues whose squares overflow
    point = fill(T(2)^512, 3)
    Cones.reset_data(cone)
    Cones.load_point(cone, point)
    @test Cones.is_feas(cone)
    g = Cones.grad(cone)
    @test point[1] * Cones.hess_prod!(zero(point), point, cone) ≈ T[1, 2, 0] atol = tol
    @test Cones.inv_hess_prod!(zero(point), g, cone) ≈ -point rtol = tol
    # equal eigenvalues whose cubes overflow, where Δ4 is subnormal
    μ = [T(2)^342]
    Δ3_μ = Cones.Δ3!(zeros(T, 1, 1, 1), Cones.Δ2!(zeros(T, 1, 1), μ), μ)
    Δ4_μ = Cones.Δ4_ij!(zeros(T, 1, 1), 1, 1, Δ3_μ, μ)[1, 1]
    @test Δ4_μ ≈ inv(3 * big(μ[1])^3) rtol = tol
    # a cluster whose sum overflows, where Δ3 and Δ4 underflow to zero
    μ = floatmax(T) / 2 * T[1, 1 + 1e-6, 1 + 2e-6, 1 + 3e-6]
    Δ3_μ = Cones.Δ3!(zeros(T, 4, 4, 4), Cones.Δ2!(zeros(T, 4, 4), μ), μ)
    @test all(iszero, Δ3_μ)
    @test all(iszero, Cones.Δ4_ij!(zeros(T, 4, 4), 1, 2, Δ3_μ, μ))
    R <: Real || return
    # clustered eigenvalues near the boundary, where the squared proximity of these dual
    # points (computed with 512 bits) exceeds the step search's bound 0.99^2
    for (b, h, t, prox) in ((1.00001, 0.4, 0.75, 1.76508), (1.000014, 0, 0.9, 1.62002))
        point = T[1e-12, 1, 0, b, 1, 0, b]
        cone = C(7)
        Cones.setup_data!(cone)
        Cones.reset_data(cone)
        Cones.load_point(cone, point)
        @test Cones.is_feas(cone)
        Cones.load_dual_point(cone, T[0, h, t, -h, h, t, -h] - Cones.grad(cone))
        @test Cones.get_proxsqr(cone, one(T), true) ≈ prox rtol = 1e-3
    end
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
    test_barrier(C(d, Ps), barrier)
    return test_hess_prod_slow(C(d, Ps), barrier)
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
    test_barrier(C(ds, d, Ps), barrier)
    return test_hess_prod_slow(C(ds, d, Ps), barrier)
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
    test_barrier(C(1 + ds, d, Ps), barrier)
    return test_hess_prod_slow(C(1 + ds, d, Ps), barrier)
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
    cone.hess_blocks[2] .*= -1
    cone.hess_blocks[3] .*= -1
    Cones.inv_hess_prod!(prod_vec, point, cone)
    @test !isa(cone.hess_diag_facts[1], Cholesky)
    @test !Cones.use_sqrt_hess_oracles(1, cone)
    @test Cones.hess_prod!(zero(point), prod_vec, cone) ≈ point

    # near the boundary, where the Hessian block at x₁ - x₂ is much larger than at x₁ + x₂
    gap = eps(T)^(T(3) / 8)
    (d, Ps) = rand_interp(1, 1, T)
    cone = C(2, d, Ps)
    Cones.setup_data!(cone)
    Cones.load_point(cone, vcat(ones(T, d), fill(1 - gap, d)))
    @test Cones.is_feas(cone)
    grad = Cones.grad(cone)
    @test Cones.inv_hess_prod!(zero(grad), grad, cone) ≈ -cone.point rtol = sqrt(gap)
    dir = T.(1:(2 * d))
    prod = Cones.inv_hess_prod!(zero(dir), dir, cone)
    @test dot(prod, Cones.hess_prod!(zero(dir), prod, cone)) ≈ dot(prod, dir) rtol = gap
    Hi = Cones.inv_hess(cone)
    @test Cones.use_sqrt_hess_oracles(2 * d, cone)
    S_invt =
        Cones.inv_sqrt_hess_prod!(zeros(T, 2 * d, 2 * d), Matrix{T}(I, 2 * d, 2 * d), cone)
    @test S_invt' * S_invt ≈ Hi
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
    test_barrier(C(1 + ds, d, Ps), barrier)
    return test_hess_prod_slow(C(1 + ds, d, Ps), barrier)
end

function show_time_alloc(C::Type{Cones.WSOSInterpEpiNormOne{T}}) where {T}
    return show_time_alloc(C(3, rand_interp(2, 1, T)...))
end
