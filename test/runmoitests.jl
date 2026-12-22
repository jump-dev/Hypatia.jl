#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run MOI tests
=#

using Test
using LinearAlgebra
import MathOptInterface as MOI
import LowRankOpt as LRO
import Hypatia
include(joinpath(@__DIR__, "moicones.jl"))

# a set defined outside Hypatia, solved as a second-order cone
module ExternalSets
import Hypatia
import MathOptInterface as MOI

struct SOCSet{T <: Real} <: Hypatia.HypatiaCones{T}
    dim::Int
end

MOI.dimension(set::SOCSet) = set.dim

function Hypatia.cone_from_moi(::Type{T}, set::SOCSet{T}) where {T <: Real}
    return Hypatia.Cones.EpiNormEucl{T}(set.dim)
end

# not a bits type and without a copy method
struct WeightedSet{T <: Real} <: Hypatia.HypatiaCones{T}
    w::Vector{T}
end
end

@testset "MathOptInterface wrapper tests" begin
    @testset "MOI cone tests" begin
        println("starting MOI wrapper cone tests")
        real_types = [Float64, BigFloat]
        for T in real_types
            @testset "$T" begin
                println(T, " ...")
                test_moi_cones(T)
            end
        end
    end

    # min sum(x) subject to x - h in the set and x₃ ≥ 4, with A₁ = e₁e₁', A₂ = e₂e₂' and
    # A₃ = (1, 1)(1, 1)': the optimum is 1.5 (4 - h₃) + sum(h) for SetDotProducts and
    # 4 - h₃ + sum(h) for LinearCombinationInSet
    @testset "LowRankOpt constant change $S" for (S, opt_val) in [
        (LRO.SetDotProducts{LRO.WITHOUT_SET}, h -> 3 * (4 - h[3]) / 2 + sum(h)),
        (LRO.LinearCombinationInSet{LRO.WITHOUT_SET}, h -> 4 - h[3] + sum(h)),
    ]
        T = Float64
        P = T[1 0; 0 1; 1 1]
        set = S(
            MOI.PositiveSemidefiniteConeTriangle(2),
            LRO.TriangleVectorization.([
                LRO.positive_semidefinite_factorization(P[i, :]) for i in 1:3
            ]),
        )
        model = MOI.Utilities.CachingOptimizer(
            MOI.Utilities.UniversalFallback(MOI.Utilities.Model{T}()),
            Hypatia.Optimizer{T}(verbose = false),
        )
        x = MOI.add_variables(model, 3)
        x3_min = MOI.VectorAffineFunction(
            [MOI.VectorAffineTerm(1, MOI.ScalarAffineTerm(one(T), x[3]))],
            [-T(4)],
        )
        MOI.add_constraint(model, x3_min, MOI.Nonnegatives(1))
        ci = MOI.add_constraint(model, MOI.Utilities.vectorize(one(T) .* x), set)
        obj = MOI.ScalarAffineFunction(MOI.ScalarAffineTerm.(one(T), x), zero(T))
        MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(model, MOI.ObjectiveFunction{typeof(obj)}(), obj)
        for h in (zeros(T, 3), T[1, 2, 3])
            if !iszero(h)
                MOI.modify(model, ci, MOI.VectorConstantChange(-h))
                # the optimizer applied the change itself rather than being reset
                @test MOI.Utilities.state(model) == MOI.Utilities.ATTACHED_OPTIMIZER
            end
            MOI.optimize!(model)
            @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
            @test MOI.get(model, MOI.ObjectiveValue()) ≈ opt_val(h) rtol = 1e-6
            # the optimizer's slack reflects every entry of the changed constant
            attr = MOI.Utilities.AttributeFromOptimizer(MOI.ConstraintPrimal())
            @test MOI.get(model, attr, ci) ≈ MOI.get(model, MOI.VariablePrimal(), x) - h atol =
                1e-6
        end
    end

    @testset "Supports $T" for T in [Float64, BigFloat]
        model = Hypatia.Optimizer{T}()
        F = MOI.VectorAffineFunction{T}
        ext = Base.get_extension(Hypatia, :LowRankOptExt)
        for S in [
            ext._PrimalRankOnePSD{T, Vector{T}}
            ext._DualRankOnePSD{T, Vector{T}}
        ]
            @test MOI.supports_constraint(model, F, S)
        end
        # sets are supported only with the optimizer's number type
        U = (T == Float64 ? BigFloat : Float64)
        for S in (Hypatia.EpiNormEuclCone, ExternalSets.SOCSet)
            @test MOI.supports_constraint(model, F, S{T})
            @test !MOI.supports_constraint(model, F, S{U})
        end
        @test_throws ErrorException copy(ExternalSets.WeightedSet{T}(ones(T, 2)))
    end

    # min t subject to (t, 3, 4) and then (t, 5, 12) in the set
    @testset "external set $T" for T in [Float64, BigFloat]
        src = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{T}())
        t = MOI.add_variable(src)
        f = MOI.VectorAffineFunction(
            [MOI.VectorAffineTerm(1, MOI.ScalarAffineTerm(one(T), t))],
            T[0, 3, 4],
        )
        set = ExternalSets.SOCSet{T}(3)
        @test MOI.dimension(set) == Hypatia.Cones.dimension(Hypatia.cone_from_moi(T, set))
        ci = MOI.add_constraint(src, f, set)
        MOI.set(src, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(src, MOI.ObjectiveFunction{MOI.VariableIndex}(), t)
        tol = sqrt(sqrt(eps(T)))
        for model in (
            Hypatia.Optimizer{T}(),
            MOI.instantiate(Hypatia.Optimizer{T}, with_bridge_type = T),
        )
            MOI.set(model, MOI.Silent(), true)
            c = MOI.copy_to(model, src)[ci]
            for (k, (h, opt)) in enumerate(((T[0, 3, 4], 5), (T[0, 5, 12], 13)))
                if k > 1
                    MOI.modify(model, c, MOI.VectorConstantChange(h))
                end
                MOI.optimize!(model)
                @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
                @test MOI.get(model, MOI.ObjectiveValue()) ≈ opt atol = tol
                @test MOI.get(model, MOI.ConstraintPrimal(), c) ≈ vcat(opt, h[2:3]) atol =
                    tol
                @test MOI.get(model, MOI.ConstraintDual(), c) ≈ vcat(1, -h[2:3] / opt) atol =
                    tol
            end
        end
    end

    # min x[1] subject to x in the set and x[2:3] = (3, 4), as a JuMP model adds it
    @testset "external set of variables $T" for T in [Float64, BigFloat]
        model = MOI.instantiate(Hypatia.Optimizer{T}, with_bridge_type = T)
        MOI.set(model, MOI.Silent(), true)
        x = MOI.add_variables(model, 3)
        c = MOI.add_constraint(model, MOI.VectorOfVariables(x), ExternalSets.SOCSet{T}(3))
        MOI.add_constraint.(model, x[2:3], MOI.EqualTo.(T[3, 4]))
        MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(model, MOI.ObjectiveFunction{MOI.VariableIndex}(), x[1])
        MOI.optimize!(model)
        tol = sqrt(sqrt(eps(T)))
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.VariablePrimal(), x) ≈ T[5, 3, 4] atol = tol
        @test MOI.get(model, MOI.ConstraintDual(), c) ≈ vcat(1, -T[3, 4] / 5) atol = tol
    end

    @testset "tall $S with multi-term entries" for (S, f) in [
        (MOI.NormSpectralCone, opnorm),
        (MOI.NormNuclearCone, W -> sum(svdvals(W))),
    ]
        # some entries of W have two terms and one has none, so term indices
        # differ from output indices
        x0 = [1.0, 2.0, 3.0]
        W0 = [x0[1]+x0[2] x0[3]; 0.5*x0[1] 2*x0[2]; 4.0 -x0[1]]
        src = MOI.Utilities.Model{Float64}()
        t = MOI.add_variable(src)
        x = MOI.add_variables(src, 3)
        fix_x = MOI.Utilities.vectorize([1.0 * x[i] - x0[i] for i in 1:3])
        MOI.add_constraint(src, fix_x, MOI.Zeros(3))
        W = [
            1.0*x[1]+1.0*x[2] 1.0*x[3]
            0.5*x[1] 2.0*x[2]
            MOI.ScalarAffineFunction(MOI.ScalarAffineTerm{Float64}[], 4.0) -1.0*x[1]
        ]
        func = MOI.Utilities.vectorize(vcat(1.0 * t, vec(W)))
        ci = MOI.add_constraint(src, func, S(3, 2))
        MOI.set(src, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        obj = 1.0 * t
        MOI.set(src, MOI.ObjectiveFunction{typeof(obj)}(), obj)
        model = MOI.instantiate(Hypatia.Optimizer, with_bridge_type = Float64)
        MOI.set(model, MOI.Silent(), true)
        index_map = MOI.copy_to(model, src)
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ f(W0) rtol = 1e-6

        # change the constants of W[3, 1] and W[2, 2]
        new_consts = [0.0, 0, 0, -1, 0, 1, 0]
        MOI.modify(model, index_map[ci], MOI.VectorConstantChange(new_consts))
        MOI.optimize!(model)
        W1 = W0 + [0 0; 0 1; -5 0]
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ f(W1) rtol = 1e-6

        # change the coefficients of x[2] in W[1, 1] and W[2, 2]
        chg = MOI.MultirowChange(index_map[x[2]], [(2, 3.0), (6, 1.0)])
        MOI.modify(model, index_map[ci], chg)
        MOI.optimize!(model)
        W2 = W1 + [4 0; 0 -2; 0 0]
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ f(W2) rtol = 1e-6

        # restore the original function
        func0 = MOI.Utilities.map_indices(index_map, func)
        MOI.set(model, MOI.ConstraintFunction(), index_map[ci], func0)
        MOI.optimize!(model)
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ f(W0) rtol = 1e-6

        # a new shape would change the permutation of the function
        @test_throws MOI.SetAttributeNotAllowed MOI.set(
            model,
            MOI.ConstraintSet(),
            index_map[ci],
            S(2, 3),
        )
    end

    @testset "Hermitian PSD modify" begin
        src = MOI.Utilities.Model{Float64}()
        t = MOI.add_variable(src)
        terms = [MOI.VectorAffineTerm(i, MOI.ScalarAffineTerm(1.0, t)) for i in (1, 3)]
        func = MOI.VectorAffineFunction(terms, [1.0, 2.0, 3.0, 1.0])
        S = MOI.HermitianPositiveSemidefiniteConeTriangle(2)
        ci = MOI.add_constraint(src, func, S)
        MOI.set(src, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        obj = 1.0 * t
        MOI.set(src, MOI.ObjectiveFunction{typeof(obj)}(), obj)
        model = MOI.instantiate(Hypatia.Optimizer, with_bridge_type = Float64)
        MOI.set(model, MOI.Silent(), true)
        index_map = MOI.copy_to(model, src)
        MOI.optimize!(model)

        # t * I + [0 1+3im; 1-3im 0] is PSD iff t >= sqrt(10)
        new_consts = [0.0, 1, 0, 3]
        MOI.modify(model, index_map[ci], MOI.VectorConstantChange(new_consts))
        @test new_consts == [0, 1, 0, 3]
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ sqrt(10) rtol = 1e-6

        chg = MOI.MultirowChange(index_map[t], [(1, 0.0)])
        @test_throws MOI.Bridges.ModifyBridgeNotAllowed MOI.modify(
            model,
            index_map[ci],
            chg,
        )
    end

    # real types, tolerances, and tests to include for MOI.Test tests
    test_T = [
        (Float64, 2 * sqrt(sqrt(eps())), 4, String[], String[]),
        (
            BigFloat,
            2 * eps(BigFloat)^0.15,
            1,
            String["test_linear", "test_conic", "test_modification"],
            String["test_linear_INFEASIBLE_2",],
        ),
    ]

    @testset "MOI.Test tests: $T" for (T, tol_test, tol_relax, includes, excludes) in test_T
        println("\nstarting MOI.Test tests: $T")
        model = MOI.Bridges.full_bridge_optimizer(
            MOI.Utilities.CachingOptimizer(
                MOI.Utilities.UniversalFallback(MOI.Utilities.Model{T}()),
                Hypatia.Optimizer{T}(; default_tol_relax = tol_relax),
            ),
            T,
        )
        MOI.set(model, MOI.Silent(), true)
        config = MOI.Test.Config(
            T,
            atol = tol_test,
            rtol = tol_test,
            exclude = Any[
                MOI.ConstraintBasisStatus,
                MOI.VariableBasisStatus,
                MOI.ObjectiveBound,
                MOI.SolverVersion,
            ],
        )
        MOI.Test.runtests(
            model,
            config,
            include = includes,
            exclude = vcat(
                excludes,
                String[
                    # TODO(odow): unexpected failure, probably in the bridge layer
                    "test_model_UpperBoundAlreadySet",
                    "test_model_LowerBoundAlreadySet",
                ],
            ),
        )
        MOI.Test.runtests(model, config, test_module = LRO.Test)
    end
end;
