#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run barrier tests
=#

using Test
using Printf
import Hypatia.Cones
include(joinpath(@__DIR__, "cone.jl"))

function cone_types(T::Type{<:Real})
    cones_T = [
        Cones.Nonnegative{T},
        Cones.PosSemidefTri{T, T},
        Cones.PosSemidefTri{T, Complex{T}},
        Cones.DoublyNonnegativeTri{T},
        Cones.PosSemidefTriSparse{Cones.PSDSparseDense, T, T},
        Cones.PosSemidefTriSparse{Cones.PSDSparseDense, T, Complex{T}},
        Cones.PosSemidefTriSparse{Cones.PSDSparseChordal, T, T},
        Cones.PosSemidefTriSparse{Cones.PSDSparseChordal, T, Complex{T}},
        Cones.LinMatrixIneq{T, T},
        Cones.LinMatrixIneq{T, Complex{T}},
        Cones.EpiNormInf{T, T},
        Cones.EpiNormInf{T, Complex{T}},
        Cones.EpiNormEucl{T},
        Cones.EpiPerSquare{T},
        Cones.EpiNormSpectralTri{T, T},
        Cones.EpiNormSpectralTri{T, Complex{T}},
        Cones.EpiNormSpectral{T, T},
        Cones.EpiNormSpectral{T, Complex{T}},
        Cones.MatrixEpiPerSquare{T, T},
        Cones.MatrixEpiPerSquare{T, Complex{T}},
        Cones.GeneralizedPower{T},
        Cones.HypoPowerMean{T},
        Cones.HypoGeoMean{T},
        Cones.HypoRootdetTri{T, T},
        Cones.HypoRootdetTri{T, Complex{T}},
        Cones.HypoPerLog{T},
        Cones.HypoPerLogdetTri{T, T},
        Cones.HypoPerLogdetTri{T, Complex{T}},
        Cones.EpiPerSepSpectral{Cones.VectorCSqr{T}, T},
        Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, T}, T},
        Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, Complex{T}}, T},
        Cones.EpiRelEntropy{T},
        Cones.EpiTrRelEntropyTri{T, T},
        Cones.EpiTrRelEntropyTri{T, Complex{T}},
        Cones.WSOSInterpNonnegative{T, T},
        Cones.WSOSInterpNonnegative{T, Complex{T}},
        Cones.WSOSInterpPosSemidefTri{T},
        Cones.WSOSInterpEpiNormEucl{T},
        Cones.WSOSInterpEpiNormOne{T},
    ]

    if Hypatia.USE_GPL_LIBS && T <: LinearAlgebra.BlasReal
        append!(
            cones_T,
            [
                Cones.PosSemidefTriSparse{Cones.PSDSparseCholmod, T, T},
                Cones.PosSemidefTriSparse{Cones.PSDSparseCholmod, T, Complex{T}},
            ],
        )
    end

    return cones_T
end

sep_spectral_funs = [
    Cones.NegLogSSF(),
    Cones.NegEntropySSF(),
    Cones.NegSqrtSSF(),
    Cones.NegPower01SSF(3 // 10),
    Cones.Power12SSF(1.5),
]

@testset "cone tests" begin
    @testset "separable spectral function values are type stable" begin
        @testset "$T $(Cones.pretty_name(h))" for T in (Float64, BigFloat),
            h in sep_spectral_funs

            xs = T[0.5, 1.5, 2]
            ys = (Cones.h_conj_dom_pos(h) ? xs : -xs)
            @test @inferred(Cones.h_val(xs, h)) isa T
            @test @inferred(Cones.h_conj(ys, h)) isa T
        end
    end

    @testset "chordal extension" begin
        Random.seed!(1)
        test_chordal_extension()
    end

    @testset "check_numerics" begin
        test_check_numerics()
    end

    # at x = (h(w) + s, 1, w) with w the ones vector or the identity, b = (0, 1, w) satisfies
    # b'H⁻¹b = ν - 1 for any slack s; check it through the inverse and both roots
    @testset "separable spectral metrics" begin
        T = Float64
        svec_I(R) = Cones.smat_to_svec!(
            zeros(T, Cones.svec_length(R, 3)),
            Matrix{R}(I, 3, 3),
            sqrt(T(2)),
        )
        reps = (
            (Cones.VectorCSqr{T}, ones(T, 3)),
            (Cones.MatrixCSqr{T, T}, svec_I(T)),
            (Cones.MatrixCSqr{T, Complex{T}}, svec_I(Complex{T})),
        )
        @testset "$Q $(Cones.pretty_name(h)) $dual" for (Q, w) in reps,
            h in sep_spectral_funs,
            dual in (false, true)

            cone = Cones.EpiPerSepSpectral{Q, T}(h, 3, use_dual = dual)
            Cones.setup_data!(cone)
            b = vcat(0, 1, w)
            Cones.load_point(cone, vcat(Cones.h_val(ones(T, 3), h) + sqrt(eps(T)), 1, w))
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            ν1 = Cones.get_nu(cone) - 1
            y = Cones.inv_hess_prod!(similar(b), b, cone)
            @test dot(b, y) ≈ ν1
            @test Cones.use_sqrt_hess_oracles(1, cone)
            z = Cones.inv_sqrt_hess_prod!(similar(b), b, cone)
            @test dot(z, z) ≈ ν1
            Cones.sqrt_hess_prod!(z, y, cone)
            @test dot(z, z) ≈ ν1
        end

        # near the slack normal, H⁻¹b must keep what is left after its large terms cancel:
        # for NegPower01(1 - a) at (-1 + s, 1, 1), b = (1.1875 / s) (1, a, 1 - a) is a
        # multiple of H e₁, so b'H⁻¹b = 1.1875²; for NegLog at (s, 1, 1),
        # H⁻¹ (p, 2 - p, 2 + p) = (s² p, 2, 2)
        @testset "$Q slack normal" for (Q, _) in reps
            (a, s) = (T(2)^-22, T(2)^-31)
            cone = Cones.EpiPerSepSpectral{Q, T}(
                Cones.NegPower01SSF(1 - a),
                1,
                use_dual = true,
            )
            Cones.setup_data!(cone)
            Cones.load_point(cone, T[-1 + s, 1, 1])
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            b = (T(1.1875) / s) * T[1, a, 1 - a]
            y = Cones.inv_hess_prod!(similar(b), b, cone)
            @test dot(b, y) ≈ T(1.1875)^2

            (s, p) = (T(2)^-34, T(2)^16)
            cone = Cones.EpiPerSepSpectral{Q, T}(Cones.NegLogSSF(), 1, use_dual = true)
            Cones.setup_data!(cone)
            Cones.load_point(cone, T[s, 1, 1])
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            Cones.inv_hess_prod!(y, T[p, 2 - p, 2 + p], cone)
            @test y[1] ≈ s^2 * p
            @test y[2:3] ≈ [2, 2]
        end

        # for NegLog at (a / 2, a, a), H⁻¹e₃ = a² (-1, 2, 3) / 5 is finite though a² is not
        @testset "$Q large point" for (Q, _) in reps
            a = T(2)^512
            cone = Cones.EpiPerSepSpectral{Q, T}(Cones.NegLogSSF(), 1)
            Cones.setup_data!(cone)
            Cones.load_point(cone, T[a / 2, a, a])
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            y = Cones.inv_hess_prod!(zeros(T, 3), T[0, 0, 1], cone)
            @test y ≈ T[-1, 2, 3] * (a / 5) * a
        end

        # H⁻¹ and L' map the slack's gradient (1, -σ, -∇h(W / v)) to ζ² e₁ and ζ e₁, and with the
        # cone's own σ and ∇h the large terms cancel exactly, also in W's eigenbasis
        mats = (
            (Cones.VectorCSqr{T}, T[1, 2, 3]),
            (Cones.MatrixCSqr{T, T}, T[2 1 0; 1 2 1; 0 1 2]),
            (Cones.MatrixCSqr{T, Complex{T}}, Complex{T}[2 im 0; -im 2 1; 0 1 2]),
        )
        @testset "$Q $(Cones.pretty_name(h)) slack gradient" for (Q, W) in mats,
            h in sep_spectral_funs

            (λ, w) = if W isa Vector
                (W, W)
            else
                (
                    eigvals(Hermitian(W)),
                    Cones.smat_to_svec!(
                        zeros(T, Cones.svec_length(eltype(W), 3)),
                        W,
                        sqrt(T(2)),
                    ),
                )
            end
            cone = Cones.EpiPerSepSpectral{Q, T}(h, 3)
            Cones.setup_data!(cone)
            Cones.load_point(cone, vcat(Cones.h_val(λ, h) + 1, 1, w))
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            y = Cones.inv_hess_prod!(zeros(T, 2 + length(w)), vcat(1, 0, w), cone)
            cache = Cones.get_cache(cone)
            b = vcat(1, -cache.σ, W isa Vector ? -cache.∇h : -cache.∇h_svec)
            @test Cones.inv_hess_prod!(y, b, cone) == vcat(abs2(cache.ζ), 0, zero(w))
            @test Cones.inv_sqrt_hess_prod!(y, b, cone) == vcat(cache.ζ, 0, zero(w))
        end
    end

    # near the boundary, at w and W far from the identity, the gradient g has g'H⁻¹g = ν
    # (logarithmic homogeneity); check it through the inverse and both roots
    @testset "log-cone metrics" begin
        T = Float64
        v = T(1.5)
        W = T[2 0.5 0.25; 0.5 1.5 0.5; 0.25 0.5 3]
        Wc = Complex{T}[2 0.5im 0.25; -0.5im 1.5 0.5; 0.25 0.5 3]
        svec(M) =
            Cones.smat_to_svec!(zeros(T, Cones.svec_length(eltype(M), 3)), M, sqrt(T(2)))
        cases = (
            (Cones.HypoPerLog{T}, T[0.5, 2, 3], sum(log, T[0.5, 2, 3] / v)),
            (Cones.HypoPerLogdetTri{T, T}, svec(W), logdet(W / v)),
            (Cones.HypoPerLogdetTri{T, Complex{T}}, svec(Wc), real(logdet(Wc / v))),
        )
        @testset "$C" for (C, w, ϕ) in cases
            cone = C(2 + length(w))
            Cones.setup_data!(cone)
            Cones.load_point(cone, vcat(v * ϕ - T(1e-6), v, w))
            @test Cones.is_feas(cone)
            g = Cones.grad(cone)
            ν = Cones.get_nu(cone)
            y = Cones.inv_hess_prod!(similar(g), g, cone)
            @test dot(g, y) ≈ ν
            @test Cones.use_sqrt_hess_oracles(1, cone)
            z = Cones.inv_sqrt_hess_prod!(similar(g), g, cone)
            @test dot(z, z) ≈ ν
            Cones.sqrt_hess_prod!(z, y, cone)
            @test dot(z, z) ≈ ν
        end

        # along the ray (0, v, w) of alternating pairs v = (1/2, 2), w = 1, the pair terms
        # of the first entry cancel, so the root's squared norm is exactly 2 per pair
        @testset "EpiRelEntropy radial pairs" for n in (32, 1024)
            cone = Cones.EpiRelEntropy{T}(1 + 2n)
            Cones.setup_data!(cone)
            v = T[isodd(i) ? 0.5 : 2 for i in 1:n]
            x = vcat(4eps(T), v, ones(T, n))
            Cones.load_point(cone, x)
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            a = vcat(0, x[2:end])
            z = Cones.sqrt_hess_prod!(similar(a), a, cone)
            @test dot(z, z) ≈ 2n
        end
    end

    # columns with one nonzero element do not use the general product U⁻ᴴ A U⁻¹, except off the
    # diagonal of a complex matrix
    @testset "PSD square root product, $R" for T in (Float32, Float64, BigFloat),
        R in (T, Complex{T})

        (side, rt2) = (4, sqrt(T(2)))
        dim = Cones.svec_length(R, side)
        smat(a) = Hermitian(Cones.svec_to_smat!(zeros(R, side, side), a, rt2), :U)
        svec(M) = Cones.smat_to_svec!(zeros(T, dim), M, rt2)
        Random.seed!(1)
        M = randn(R, side, side)
        X = M * M' + I
        cone = Cones.PosSemidefTri{T, R}(dim)
        Cones.setup_data!(cone)
        Cones.load_point(cone, svec(X))
        @test Cones.is_feas(cone)
        U = cholesky(Hermitian(X)).U

        # one nonzero in each position, two, all, and none
        units = Matrix(Diagonal(randn(T, dim)))
        two = units[:, 2] + units[:, dim]
        arr = hcat(randn(T, dim), units, two, zeros(T, dim), randn(T, dim))
        prod = Cones.sqrt_hess_prod!(similar(arr), arr, cone)
        for (prod_i, arr_i) in zip(eachcol(prod), eachcol(arr))
            @test prod_i ≈ svec(U' \ Matrix(smat(arr_i)) / U)
        end
    end

    @testset "PSD square root product, extreme values" begin
        function test_prod(R, point, arr, result)
            cone = Cones.PosSemidefTri{Float64, R}(length(point))
            Cones.setup_data!(cone)
            Cones.load_point(cone, point)
            @test Cones.is_feas(cone)
            @test Cones.sqrt_hess_prod!(similar(arr), arr, cone) ≈ result
        end

        for (R, identity) in ((Float64, [1, 0, 1]), (ComplexF64, [1, 0, 0, 1]))
            # a / x where a / 2 is zero
            test_prod(R, [1e-300], [nextfloat(0.0)], [nextfloat(0.0) / 1e-300])
            # a / x where 1 / x + 1 / x is infinite
            units = Matrix(1.0I, length(identity), length(identity))
            test_prod(R, 1e-308 * identity, 1e-308 * units, units)
        end

        # the zeros of U⁻ᴴ times an infinite a u
        test_prod(Float64, [1e-300, 0, 1e300], [0, 1e200, 0], [0, 1e200, 0])

        # a zero column where the computed U⁻ᴴ is infinite
        point = [2.0^-1060, sqrt(2) * 2.0^-21, 2.0^1019]
        test_prod(Float64, point, zeros(3), zeros(3))
    end

    println("starting oracle tests")
    @testset "oracle tests" begin
        real_types = [
            Float64,
            # Float32,
            # BigFloat,
        ]
        @testset "$cone" for T in real_types, cone in cone_types(T)
            println("$cone")
            Random.seed!(1)
            test_time = @elapsed test_oracles(cone)
            @printf("%8.2e seconds\n", test_time)
        end
    end

    println("\nstarting barrier tests")
    @testset "barrier tests" begin
        real_types = [
            Float64,
            # Float32,
            # BigFloat,
        ]
        @testset "$cone" for T in real_types, cone in cone_types(T)
            println("$cone")
            Random.seed!(1)
            test_time = @elapsed test_barrier(cone)
            @printf("%8.2e seconds\n", test_time)
        end
    end

    # println("\nstarting time/allocation measurements")
    # @testset "allocation tests" begin
    # real_types = [
    #     Float64,
    #     # Float32,
    #     # BigFloat,
    #     ]
    # @testset "$cone" for T in real_types, cone in cone_types(T)
    #     println("\n$cone")
    #     test_time = @elapsed show_time_alloc(cone)
    #     @printf("%8.2e seconds\n", test_time)
    # end
    # println()
    # end
end;
