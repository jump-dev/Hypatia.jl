#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
tests for MOI wrapper
=#

using Test
using LinearAlgebra
import SparseArrays
import Random
import MathOptInterface as MOI
import LowRankOpt as LRO
import Hypatia
import Hypatia.Cones

# Q is an orthonormal basis of the range of P
same_range(Q, P) = size(Q) == size(P) && Q' * Q ≈ I && Q * (Q' * P) ≈ P

# the short constructors build the same cones as the full ones
function test_short_constructors(moi_short, hyp_short, moi_cone, hyp_cone, args...)
    for (use_dual, moi, hyp) in (
        (false, moi_short(args...), hyp_short(args...)),
        (true, moi_short(args..., true), hyp_short(args..., use_dual = true)),
    )
        @test typeof(moi) == typeof(moi_cone)
        @test typeof(hyp) == typeof(hyp_cone)
        @test MOI.dimension(moi) == Cones.dimension(hyp) == MOI.dimension(moi_cone)
        @test moi.use_dual == use_dual
        @test Cones.use_dual_barrier(hyp) == !use_dual
    end
end

function test_moi_cones(T::Type{<:Real})
    Random.seed!(1)

    # MOI predefined cones

    @testset "PositiveSemidefiniteConeTriangle" begin
        moi_cone = MOI.Scaled(MOI.PositiveSemidefiniteConeTriangle(3))
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.PosSemidefTri{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 6
        @test !Cones.use_dual_barrier(hyp_cone)
    end

    @testset "NormInfinityCone" begin
        moi_cone = MOI.NormInfinityCone(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormInf{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test !Cones.use_dual_barrier(hyp_cone)
    end

    @testset "NormOneCone" begin
        moi_cone = MOI.NormOneCone(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormInf{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test Cones.use_dual_barrier(hyp_cone)
    end

    @testset "SecondOrderCone" begin
        for dim in (1, 3)
            moi_cone = MOI.SecondOrderCone(dim)
            hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
            @test hyp_cone isa Cones.EpiNormEucl{T}
            @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == dim
            @test !Cones.use_dual_barrier(hyp_cone)
        end
    end

    @testset "RotatedSecondOrderCone" begin
        for dim in (2, 3)
            moi_cone = MOI.RotatedSecondOrderCone(dim)
            hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
            @test hyp_cone isa Cones.EpiPerSquare{T}
            @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == dim
            @test !Cones.use_dual_barrier(hyp_cone)
        end
    end

    @testset "PowerCone" begin
        iT5 = inv(T(5))
        moi_cone = MOI.PowerCone{T}(iT5)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.GeneralizedPower{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test !Cones.use_dual_barrier(hyp_cone)
        @test hyp_cone.α == T[iT5, 1 - iT5]
    end

    @testset "DualPowerCone" begin
        iT5 = inv(T(5))
        moi_cone = MOI.DualPowerCone{T}(iT5)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.GeneralizedPower{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test Cones.use_dual_barrier(hyp_cone)
        @test hyp_cone.α == T[iT5, 1 - iT5]
    end

    @testset "GeometricMeanCone" begin
        moi_cone = MOI.GeometricMeanCone(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoGeoMean{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test !Cones.use_dual_barrier(hyp_cone)
    end

    @testset "DualGeometricMeanCone" begin
        moi_cone = MOI.DualGeometricMeanCone(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoGeoMean{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test Cones.use_dual_barrier(hyp_cone)
    end

    @testset "RootDetConeTriangle" begin
        moi_cone = MOI.Scaled(MOI.RootDetConeTriangle(3))
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoRootdetTri{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 7
        @test !Cones.use_dual_barrier(hyp_cone)
    end

    @testset "ExponentialCone" begin
        moi_cone = MOI.ExponentialCone()
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoPerLog{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test !Cones.use_dual_barrier(hyp_cone)
    end

    @testset "DualExponentialCone" begin
        moi_cone = MOI.DualExponentialCone()
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoPerLog{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test Cones.use_dual_barrier(hyp_cone)
    end

    @testset "LogDetConeTriangle" begin
        moi_cone = MOI.Scaled(MOI.LogDetConeTriangle(3))
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoPerLogdetTri{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 8
        @test !Cones.use_dual_barrier(hyp_cone)
    end

    @testset "RelativeEntropyCone" begin
        moi_cone = MOI.RelativeEntropyCone(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiRelEntropy{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test !Cones.use_dual_barrier(hyp_cone)
    end

    @testset "DualRelativeEntropyCone" begin
        moi_cone = MOI.DualRelativeEntropyCone(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiRelEntropy{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test Cones.use_dual_barrier(hyp_cone)
    end

    # Hypatia predefined cones

    @testset "Nonnegative" begin
        moi_cone = Hypatia.NonnegativeCone{T}(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.Nonnegative{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3

        @testset "Copy" begin
            @test copy(moi_cone) == moi_cone
        end
    end

    @testset "PosSemidefTri" begin
        moi_cone = Hypatia.PosSemidefTriCone{T, T}(6)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.PosSemidefTri{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 6

        moi_cone = Hypatia.PosSemidefTriCone{T, Complex{T}}(9)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.PosSemidefTri{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 9
    end

    @testset "DoublyNonnegativeTri" begin
        moi_cone = Hypatia.DoublyNonnegativeTriCone{T}(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.DoublyNonnegativeTri{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
    end

    @testset "PosSemidefTriSparse" begin
        side = 5
        (row_idxs, col_idxs, _) =
            SparseArrays.findnz(tril!(SparseArrays.sprand(Bool, side, side, 0.3)) + I)
        for (psdsparseimpl, realtypes) in Cones.PSDSparseImplList
            (T <: realtypes) || continue

            moi_cone = Hypatia.PosSemidefTriSparseCone{psdsparseimpl, T, T}(
                side,
                row_idxs,
                col_idxs,
            )
            hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
            @test hyp_cone isa Cones.PosSemidefTriSparse{psdsparseimpl, T, T}
            @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == length(row_idxs)

            moi_cone = Hypatia.PosSemidefTriSparseCone{psdsparseimpl, T, Complex{T}}(
                side,
                row_idxs,
                col_idxs,
            )
            hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
            @test hyp_cone isa Cones.PosSemidefTriSparse{psdsparseimpl, T, Complex{T}}
            @test MOI.dimension(moi_cone) ==
                  Cones.dimension(hyp_cone) ==
                  2 * length(row_idxs) - side
        end
    end

    @testset "LinMatrixIneq" begin
        As = [Matrix(one(T) * I, 2, 2), T[1 0; 0 -1]]
        moi_cone = Hypatia.LinMatrixIneqCone{T, T}(As)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.LinMatrixIneq{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 2
        @test hyp_cone.denseAs == As

        cAs = [Matrix(one(Complex{T}) * I, 2, 2), Complex{T}[1 0; 0 -1]]
        moi_cone = Hypatia.LinMatrixIneqCone{T, Complex{T}}(cAs)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.LinMatrixIneq{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 2
        @test hyp_cone.denseAs == cAs
    end

    @testset "EpiNormInf" begin
        moi_cone = Hypatia.EpiNormInfCone{T, T}(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormInf{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3

        moi_cone = Hypatia.EpiNormInfCone{T, Complex{T}}(5)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormInf{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 5
    end

    @testset "EpiNormEucl" begin
        moi_cone = Hypatia.EpiNormEuclCone{T}(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormEucl{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
    end

    @testset "EpiPerSquare" begin
        moi_cone = Hypatia.EpiPerSquareCone{T}(4)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiPerSquare{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 4
    end

    @testset "EpiNormSpectralTri" begin
        moi_cone = Hypatia.EpiNormSpectralTriCone{T, T}(4)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormSpectralTri{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 4

        moi_cone = Hypatia.EpiNormSpectralTriCone{T, Complex{T}}(5)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormSpectralTri{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 5
    end

    @testset "EpiNormSpectral" begin
        moi_cone = Hypatia.EpiNormSpectralCone{T, T}(2, 3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormSpectral{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 7

        moi_cone = Hypatia.EpiNormSpectralCone{T, Complex{T}}(2, 3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiNormSpectral{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 13
    end

    @testset "MatrixEpiPerSquare" begin
        moi_cone = Hypatia.MatrixEpiPerSquareCone{T, T}(2, 3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.MatrixEpiPerSquare{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 10

        moi_cone = Hypatia.MatrixEpiPerSquareCone{T, Complex{T}}(2, 3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.MatrixEpiPerSquare{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 17
    end

    @testset "GeneralizedPower" begin
        α = rand(T, 2)
        moi_cone = Hypatia.GeneralizedPowerCone{T}(α, 3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.GeneralizedPower{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 5
        @test hyp_cone.α == α ./ sum(α)
    end

    @testset "HypoPowerMean" begin
        α = rand(T, 2)
        moi_cone = Hypatia.HypoPowerMeanCone{T}(α)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoPowerMean{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test hyp_cone.α == α ./ sum(α)
    end

    @testset "HypoGeoMean" begin
        moi_cone = Hypatia.HypoGeoMeanCone{T}(3)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoGeoMean{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
    end

    @testset "HypoRootdetTri" begin
        moi_cone = Hypatia.HypoRootdetTriCone{T, T}(7)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoRootdetTri{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 7

        moi_cone = Hypatia.HypoRootdetTriCone{T, Complex{T}}(10)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoRootdetTri{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 10
    end

    @testset "HypoPerLog" begin
        moi_cone = Hypatia.HypoPerLogCone{T}(4)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoPerLog{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 4
    end

    @testset "HypoPerLogdetTri" begin
        moi_cone = Hypatia.HypoPerLogdetTriCone{T, T}(8)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoPerLogdetTri{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 8

        moi_cone = Hypatia.HypoPerLogdetTriCone{T, Complex{T}}(11)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.HypoPerLogdetTri{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 11
    end

    @testset "EpiPerSepSpectral" begin
        h_fun = Cones.NegEntropySSF()
        QTs = [Cones.VectorCSqr{T}, Cones.MatrixCSqr{T, T}, Cones.MatrixCSqr{T, Complex{T}}]
        for QT in QTs
            moi_cone = Hypatia.EpiPerSepSpectralCone{T}(h_fun, QT, 3)
            hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
            @test hyp_cone isa Cones.EpiPerSepSpectral{QT, T}
            @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone)
        end
    end

    @testset "EpiRelEntropy" begin
        moi_cone = Hypatia.EpiRelEntropyCone{T}(5)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiRelEntropy{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 5
    end

    @testset "EpiTrRelEntropyTriCone" begin
        moi_cone = Hypatia.EpiTrRelEntropyTriCone{T, T}(7)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiTrRelEntropyTri{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 7

        moi_cone = Hypatia.EpiTrRelEntropyTriCone{T, Complex{T}}(9)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        @test hyp_cone isa Cones.EpiTrRelEntropyTri{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 9
    end

    @testset "WSOSInterpNonnegative" begin
        Ps = [rand(T, 3, 2), rand(T, 3, 1)]
        moi_cone = Hypatia.WSOSInterpNonnegativeCone{T, T}(3, Ps)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        test_short_constructors(
            Hypatia.WSOSInterpNonnegativeCone,
            Cones.WSOSInterpNonnegative,
            moi_cone,
            hyp_cone,
            Ps,
        )
        @test hyp_cone isa Cones.WSOSInterpNonnegative{T, T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
        @test hyp_cone.Ps == Ps

        @testset "LowRankOpt" begin
            P = Ps[1]
            moi_cone = LRO.SetDotProducts{LRO.WITHOUT_SET}(
                MOI.PositiveSemidefiniteConeTriangle(2),
                LRO.TriangleVectorization.([
                    LRO.positive_semidefinite_factorization(P[1, :]),
                    LRO.positive_semidefinite_factorization(P[2, :]),
                    LRO.positive_semidefinite_factorization(P[3, :]),
                ]),
            )
            @test MOI.supports_constraint(
                Hypatia.Optimizer{T}(),
                MOI.VectorAffineFunction{T},
                typeof(moi_cone),
            )
            hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
            @test hyp_cone isa Cones.WSOSInterpNonnegative{T, T}
            @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
            @test same_range(only(hyp_cone.Ps), P)
            @test hyp_cone.use_dual_barrier

            moi_cone = LRO.LinearCombinationInSet{LRO.WITHOUT_SET}(
                MOI.PositiveSemidefiniteConeTriangle(2),
                LRO.TriangleVectorization.([
                    LRO.positive_semidefinite_factorization(P[1, :]),
                    LRO.positive_semidefinite_factorization(P[2, :]),
                    LRO.positive_semidefinite_factorization(P[3, :]),
                ]),
            )
            @test MOI.supports_constraint(
                Hypatia.Optimizer{T}(),
                MOI.VectorAffineFunction{T},
                typeof(moi_cone),
            )
            hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
            @test hyp_cone isa Cones.WSOSInterpNonnegative{T, T}
            @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 3
            @test same_range(only(hyp_cone.Ps), P)
            @test !hyp_cone.use_dual_barrier

            moi_cone = LRO.SetDotProducts{LRO.WITHOUT_SET}(
                MOI.PositiveSemidefiniteConeTriangle(2),
                LRO.TriangleVectorization.([
                    LRO.positive_semidefinite_factorization(P[k, [1, 1]]) for k in 1:3
                ]),
            )
            @test_throws ArgumentError Hypatia.cone_from_moi(T, moi_cone)

            # sparse vectors
            moi_cone = LRO.SetDotProducts{LRO.WITHOUT_SET}(
                MOI.PositiveSemidefiniteConeTriangle(2),
                LRO.TriangleVectorization.([
                    LRO.positive_semidefinite_factorization(SparseArrays.sparse(P[k, :])) for k in 1:3
                ]),
            )
            hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
            @test same_range(only(hyp_cone.Ps), P)
        end

        Ps = [rand(Complex{T}, 4, 3), rand(Complex{T}, 4, 2)]
        moi_cone = Hypatia.WSOSInterpNonnegativeCone{T, Complex{T}}(4, Ps)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        test_short_constructors(
            Hypatia.WSOSInterpNonnegativeCone,
            Cones.WSOSInterpNonnegative,
            moi_cone,
            hyp_cone,
            Ps,
        )
        @test hyp_cone isa Cones.WSOSInterpNonnegative{T, Complex{T}}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 4
        @test hyp_cone.Ps == Ps
    end

    @testset "WSOSInterpPosSemidefTri" begin
        Ps = [rand(T, 3, 2), rand(T, 3, 1)]
        moi_cone = Hypatia.WSOSInterpPosSemidefTriCone{T}(2, 3, Ps)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        test_short_constructors(
            Hypatia.WSOSInterpPosSemidefTriCone,
            Cones.WSOSInterpPosSemidefTri,
            moi_cone,
            hyp_cone,
            2,
            Ps,
        )
        @test hyp_cone isa Cones.WSOSInterpPosSemidefTri{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 9
        @test hyp_cone.Ps == Ps
    end

    @testset "WSOSInterpEpiNormOne" begin
        Ps = [rand(T, 3, 2), rand(T, 3, 1)]
        moi_cone = Hypatia.WSOSInterpEpiNormOneCone{T}(2, 3, Ps)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        test_short_constructors(
            Hypatia.WSOSInterpEpiNormOneCone,
            Cones.WSOSInterpEpiNormOne,
            moi_cone,
            hyp_cone,
            2,
            Ps,
        )
        @test hyp_cone isa Cones.WSOSInterpEpiNormOne{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 6
        @test hyp_cone.Ps == Ps
    end

    @testset "WSOSInterpEpiNormEucl" begin
        Ps = [rand(T, 3, 2), rand(T, 3, 1)]
        moi_cone = Hypatia.WSOSInterpEpiNormEuclCone{T}(2, 3, Ps)
        hyp_cone = Hypatia.cone_from_moi(T, moi_cone)
        test_short_constructors(
            Hypatia.WSOSInterpEpiNormEuclCone,
            Cones.WSOSInterpEpiNormEucl,
            moi_cone,
            hyp_cone,
            2,
            Ps,
        )
        @test hyp_cone isa Cones.WSOSInterpEpiNormEucl{T}
        @test MOI.dimension(moi_cone) == Cones.dimension(hyp_cone) == 6
        @test hyp_cone.Ps == Ps
    end

    return
end
