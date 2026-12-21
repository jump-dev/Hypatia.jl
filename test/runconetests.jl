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

    @testset "check_numerics" begin
        test_check_numerics()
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

    println("starting oracle tests")
    @testset "oracle tests" begin
        real_types = [
            Float64,
            # Float32,
            # BigFloat,
        ]
        @testset "$cone" for T in real_types, cone in cone_types(T)
            println("$cone")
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
