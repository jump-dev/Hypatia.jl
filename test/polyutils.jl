#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
tests for PolyUtils module
=#

using Test
import Random
using LinearAlgebra
import Hypatia.PolyUtils
import Hypatia.PolyUtils.interpolate

# P has orthonormal columns, which span the columns of A
function test_orthonormal_basis(P::Matrix, A::AbstractMatrix)
    @test size(P) == size(A)
    @test P' * P ≈ I
    @test P * (P' * A) ≈ A
end

# the matrices span the weighted polynomials of the sum-of-squares terms
function test_interp_Ps(dom::PolyUtils.Domain, halfdeg::Int, interp::NamedTuple)
    n = PolyUtils.dimension(dom)
    gs = PolyUtils.weights(dom, interp.pts)
    @test length(interp.Ps) == 1 + length(gs)
    V = PolyUtils.make_chebyshev_vandermonde(PolyUtils.ref_pts(dom, interp.pts), halfdeg)
    test_orthonormal_basis(interp.Ps[1], V)
    for (P, g) in zip(interp.Ps[2:end], gs)
        test_orthonormal_basis(P, sqrt.(g) .* V[:, 1:PolyUtils.get_L(n, halfdeg - 1)])
    end
end

function test_interp_domain(T::Type{<:Real})
    Random.seed!(1)
    @testset "domain interpolation n = $n, halfdeg = $halfdeg" for (n, halfdeg) in
                                                                   ((1, 5), (2, 2), (3, 1))
        free_dom = PolyUtils.FreeDomain{T}(n)
        box_dom = PolyUtils.BoxDomain{T}(-ones(T, n), ones(T, n))
        ball_dom = PolyUtils.BallDomain{T}(ones(T, n), T(2))
        Q = rand(T, n, n)
        Q = Symmetric(Q * Q')
        ellip_dom = PolyUtils.EllipsoidDomain{T}(ones(T, n), Q)
        @test PolyUtils.ref_pts(ball_dom, ball_dom.c' .+ ball_dom.r * I(n)) ≈ I(n)
        @test PolyUtils.ref_pts(ellip_dom, ellip_dom.c' .+ inv(ellip_dom.QU)') ≈ I(n)

        for sample in (true, false)
            interp_options = (; sample = sample, sample_factor = 10)

            free = interpolate(free_dom, halfdeg; interp_options...)
            box = interpolate(box_dom, halfdeg; interp_options...)
            test_interp_Ps(free_dom, halfdeg, free)
            test_interp_Ps(box_dom, halfdeg, box)
            @test free.U == box.U
            @test size(box.pts) == size(free.pts)

            if sample
                ball = interpolate(ball_dom, halfdeg; interp_options...)
                ellip = interpolate(ellip_dom, halfdeg; interp_options...)
                test_interp_Ps(ball_dom, halfdeg, ball)
                test_interp_Ps(ellip_dom, halfdeg, ellip)
                @test free.U == ball.U == ellip.U
                @test size(ball.pts) == size(ellip.pts)
            end
        end
    end
end

function test_custom_matrices(T::Type{<:Real})
    # integer entries, and other matrix types
    P = [1 0; 1 1; 1 2]
    for A in (P, view(P, 1:2, :), Diagonal([1, 2]))
        test_orthonormal_basis(PolyUtils.orthonormal_basis(A), A)
    end
    Random.seed!(1)
    for R in (T, Complex{T})
        P = rand(R, 5, 3)
        test_orthonormal_basis(PolyUtils.orthonormal_basis(P), P)
        # badly scaled columns
        scaled_P = P .* (eps(T) / 16) .^ (0:2)'
        test_orthonormal_basis(PolyUtils.orthonormal_basis(scaled_P), P)
        # linearly dependent columns
        for A in (hcat(P, sum(P, dims = 2)), zeros(R, 5, 1), rand(R, 2, 3))
            @test_throws ArgumentError PolyUtils.orthonormal_basis(A)
        end
    end
end

function test_vandermonde(T::Type{<:Real})
    Random.seed!(1)
    @testset "vandermonde n = $n" for n in 1:3
        Q = Matrix{T}(4I, n, n) + ones(T, n, n)
        doms = (
            PolyUtils.FreeDomain{T}(n),
            PolyUtils.BoxDomain{T}(fill(T(1), n), fill(T(4), n)),
            PolyUtils.BallDomain{T}(fill(T(2), n), T(3)),
            PolyUtils.EllipsoidDomain{T}(fill(T(1), n), Q),
        )
        f(x) = x[1]^3 - 2 * x[1] * x[n] + 1
        for dom in doms
            (; pts, V) = interpolate(dom, 2, calc_V = true)
            @test PolyUtils.vandermonde(dom, pts, 4) ≈ V
            V2 = PolyUtils.vandermonde(dom, pts, 2)
            @test V2 ≈ V[:, 1:PolyUtils.get_L(n, 2)]
            @test PolyUtils.vandermonde(dom, pts, 0) == ones(T, size(pts, 1), 1)
            X = PolyUtils.sample(dom, 5)
            f_X = PolyUtils.vandermonde(dom, X, 4) / V * f.(eachrow(pts))
            @test f_X ≈ f.(eachrow(X))
            # integer points
            X = rand(1:4, 5, n)
            @test PolyUtils.vandermonde(dom, X, 4) == PolyUtils.vandermonde(dom, T.(X), 4)
        end
    end
end

function test_ball_sample(T::Type{<:Real})
    Random.seed!(1)
    npts = 10_000
    @testset "ball sample n = $n" for n in 1:3
        ball_dom = PolyUtils.BallDomain{T}(zeros(T, n), one(T))
        pts = PolyUtils.sample(ball_dom, npts)
        radii = [norm(pts[i, :]) for i in 1:npts]
        @test all(<=(1), radii)
        # fraction of a uniform sample within half the radius is 2^-n
        @test count(<=(T(0.5)), radii) / npts ≈ T(2)^-n atol = 0.02
    end
end

function test_box_bounds(T::Type{<:Real})
    @test_throws AssertionError PolyUtils.BoxDomain{T}(T[1], T[1])
    @test_throws AssertionError PolyUtils.BoxDomain{T}(T[0, 2], T[1, 1])
end

function test_complex_interp(T::Type{<:Real})
    Random.seed!(1)
    @testset "complex interp n = $n, halfdeg = $halfdeg" for (n, halfdeg) in
                                                             ((1, 3), (2, 2), (3, 1))
        gs = [z -> 1 - sum(abs2, z)]
        interp = interpolate(Complex{T}, halfdeg, n, gs, [1])
        (pts, Ps) = interp
        @test (pts, Ps) == (interp.pts, interp.Ps)
        @test length(Ps) == 2
        L = binomial(n + halfdeg, n)
        U = L^2
        @test length(pts) == U
        mons = [prod(z .^ a) for z in pts, a in PolyUtils.n_deg_exponents(n, halfdeg)]
        test_orthonormal_basis(Ps[1], mons)
        sub_mons = mons[:, 1:binomial(n + halfdeg - 1, n)]
        test_orthonormal_basis(Ps[2], sqrt.(gs[1].(pts)) .* sub_mons)
    end
end

function test_quadrature(T::Type{<:Real})
    # univariate
    @testset "quadrature n = 1, halfdeg = $halfdeg" for halfdeg in 1:4
        free_dom = PolyUtils.FreeDomain{T}(1)
        free = interpolate(free_dom, halfdeg, sample = false, get_quadr = true)
        pts_polys = [sum(free.pts[i, 1]^d for d in 0:(2 * halfdeg)) for i in 1:(free.U)]
        @test dot(free.w, pts_polys) ≈ sum(2 / (2i + 1) for i in 0:halfdeg)
    end

    # multivariate box
    @testset "quadrature n = $n, halfdeg = $halfdeg" for (n, halfdeg) in
                                                         ((1, 5), (2, 2), (3, 1))
        box_dom = PolyUtils.BoxDomain{T}(fill(-1, n), fill(3, n))
        @test PolyUtils.ref_pts(box_dom, [box_dom.l box_dom.u]') == [-1; 1] .* ones(T, 1, n)
        for sample in (false, true)
            box = interpolate(box_dom, halfdeg, sample = sample, get_quadr = true)
            @test sum(box.w) ≈ 2^n
            @test dot(box.w, box.pts[:, 1]) ≈ 2^n
            @test dot(box.w, abs2.(box.pts[:, 1])) ≈ 2^n * T(7) / 3
        end
    end
end
