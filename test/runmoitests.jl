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

    # minimize x subject to x >= 1
    function lp_src()
        src = MOI.Utilities.Model{Float64}()
        x = MOI.add_variable(src)
        ci = MOI.add_constraint(
            src,
            MOI.Utilities.vectorize([1.0 * x - 1.0]),
            MOI.Nonnegatives(1),
        )
        MOI.set(src, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        obj = 1.0 * x
        MOI.set(src, MOI.ObjectiveFunction{typeof(obj)}(), obj)
        return (src, x, ci)
    end

    @testset "objective function with feasibility sense" begin
        model = MOI.instantiate(
            MOI.OptimizerWithAttributes(Hypatia.Optimizer, MOI.Silent() => true),
            with_bridge_type = Float64,
            with_cache_type = Float64,
        )
        x = MOI.add_variable(model)
        MOI.add_constraint(model, x, MOI.GreaterThan(1.0))
        F = MOI.ScalarAffineFunction{Float64}
        MOI.set(model, MOI.ObjectiveFunction{F}(), -1.0 * x + 7.0)
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.VariablePrimal(), x) > 1 - 1e-6
        MOI.modify(model, MOI.ObjectiveFunction{F}(), MOI.ScalarCoefficientChange(x, -2.0))
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        # the objective value of an infeasibility certificate is not zero
        MOI.add_constraint(model, 1.0 * x, MOI.LessThan(0.0))
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.INFEASIBLE
        @test MOI.get(model, MOI.DualObjectiveValue()) > 0
    end

    @testset "epigraph of a function of no entries $S" for S in [
        MOI.NormInfinityCone,
        MOI.NormOneCone,
        MOI.SecondOrderCone,
        MOI.RelativeEntropyCone,
        MOI.DualRelativeEntropyCone,
    ]
        cone = Hypatia.cone_from_moi(Float64, S(1))
        @test Hypatia.Cones.dimension(cone) == 1
    end

    @testset "epigraph of the norm of an empty matrix, use_dual = $use_dual" for use_dual in
                                                                                 (
        false,
        true,
    )
        set = Hypatia.EpiNormSpectralCone{Float64, Float64}(0, 3, use_dual)
        cone = Hypatia.cone_from_moi(Float64, set)
        @test Hypatia.Cones.dimension(cone) == 1
    end

    # minimize x subject to x = 1 or x ≥ 1, and a constraint without rows
    @testset "set of dimension zero $S, $set" for S in [
            MOI.Nonnegatives,
            MOI.PositiveSemidefiniteConeTriangle,
            MOI.HermitianPositiveSemidefiniteConeTriangle,
        ],
        set in (MOI.EqualTo(1.0), MOI.GreaterThan(1.0))

        T = Float64
        model = MOI.instantiate(Hypatia.Optimizer, with_bridge_type = T)
        MOI.set(model, MOI.Silent(), true)
        src = MOI.Utilities.Model{T}()
        x = MOI.add_variable(src)
        func = MOI.VectorAffineFunction(MOI.VectorAffineTerm{T}[], T[])
        ci = MOI.add_constraint(src, func, S(0))
        MOI.add_constraint(src, x, set)
        MOI.set(src, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(src, MOI.ObjectiveFunction{MOI.VariableIndex}(), x)
        index_map = MOI.copy_to(model, src)
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ 1 rtol = 1e-6
        @test MOI.get(model, MOI.ConstraintPrimal(), index_map[ci]) == T[]
        @test MOI.get(model, MOI.ConstraintDual(), index_map[ci]) == T[]
    end

    @testset "optimize again after changing an attribute" begin
        (src, x, _) = lp_src()
        model = MOI.instantiate(Hypatia.Optimizer, with_bridge_type = Float64)
        MOI.set(model, MOI.Silent(), true)
        index_map = MOI.copy_to(model, src)
        MOI.set(model, MOI.TimeLimitSec(), 0.0)
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.TIME_LIMIT
        MOI.set(model, MOI.TimeLimitSec(), nothing)
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(model, MOI.VariablePrimal(), index_map[x]) ≈ 1 rtol = 1e-6
    end

    @testset "statuses after modify" begin
        (src, x, ci) = lp_src()
        opt = Hypatia.Optimizer()
        MOI.set(opt, MOI.Silent(), true)
        index_map = MOI.copy_to(opt, src)
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.ResultCount()) == 1
        for i in (0, 2)
            @test MOI.get(opt, MOI.PrimalStatus(i)) == MOI.NO_SOLUTION
            @test MOI.get(opt, MOI.DualStatus(i)) == MOI.NO_SOLUTION
        end
        MOI.modify(opt, index_map[ci], MOI.VectorConstantChange([-2.0]))
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
        @test MOI.get(opt, MOI.ResultCount()) == 0
        @test MOI.get(opt, MOI.PrimalStatus()) == MOI.NO_SOLUTION
        @test MOI.get(opt, MOI.DualStatus()) == MOI.NO_SOLUTION
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(opt, MOI.VariablePrimal(), index_map[x]) ≈ 2 rtol = 1e-6

        # a new system solver after a modify needs the full setup
        MOI.modify(opt, index_map[ci], MOI.VectorConstantChange([-3.0]))
        syssolver = Hypatia.Solvers.QRCholDenseSystemSolver{Float64}()
        MOI.set(opt, MOI.RawOptimizerAttribute("syssolver"), syssolver)
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(opt, MOI.VariablePrimal(), index_map[x]) ≈ 3 rtol = 1e-6

        MOI.empty!(opt)
        @test MOI.get(opt, MOI.ResultCount()) == 0
        @test MOI.get(opt, MOI.BarrierIterations()) == 0
    end

    @testset "statuses of ill-posed models" begin
        # the primal result proves that the dual is ill-posed, and the reverse
        opt = Hypatia.Optimizer(verbose = false)
        MOI.copy_to(opt, lp_src()[1])
        MOI.optimize!(opt)
        unknown = MOI.UNKNOWN_RESULT_STATUS
        for (status, primal_status, dual_status) in (
            (Hypatia.Solvers.PrimalIllPosed, unknown, MOI.REDUCTION_CERTIFICATE),
            (Hypatia.Solvers.DualIllPosed, MOI.REDUCTION_CERTIFICATE, unknown),
            (Hypatia.Solvers.NearPrimalIllPosed, unknown, MOI.NEARLY_REDUCTION_CERTIFICATE),
            (Hypatia.Solvers.NearDualIllPosed, MOI.NEARLY_REDUCTION_CERTIFICATE, unknown),
        )
            opt.solver.status = status
            @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OTHER_LIMIT
            @test MOI.get(opt, MOI.PrimalStatus()) == primal_status
            @test MOI.get(opt, MOI.DualStatus()) == dual_status
        end

        # minimize x + 7 subject to [0 x 0; x y 0; 0 0 1 + x] positive semidefinite
        model = MOI.instantiate(
            MOI.OptimizerWithAttributes(Hypatia.Optimizer, MOI.Silent() => true),
            with_bridge_type = Float64,
        )
        (x, y) = MOI.add_variables(model, 2)
        terms = [
            MOI.VectorAffineTerm(i, MOI.ScalarAffineTerm(1.0, v)) for
            (i, v) in ((2, x), (3, y), (6, x))
        ]
        func = MOI.VectorAffineFunction(terms, [0.0, 0, 0, 0, 0, 1])
        ci = MOI.add_constraint(model, func, MOI.PositiveSemidefiniteConeTriangle(3))
        MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        obj = 1.0 * x + 7.0
        MOI.set(model, MOI.ObjectiveFunction{typeof(obj)}(), obj)
        MOI.optimize!(model)
        # neither the primal nor the dual has a strictly feasible point, so both claims are right
        if MOI.get(model, MOI.RawStatusString()) == "PrimalIllPosed"
            @test MOI.get(model, MOI.DualStatus()) == MOI.REDUCTION_CERTIFICATE
            Z = MOI.get(model, MOI.ConstraintDual(), ci)
            @test Z[1] > 0 && maximum(abs, Z[2:6]) < 1e-6 * Z[1]
        else
            @test MOI.get(model, MOI.RawStatusString()) == "DualIllPosed"
            @test MOI.get(model, MOI.PrimalStatus()) == MOI.REDUCTION_CERTIFICATE
            (x_val, y_val) = MOI.get.(model, MOI.VariablePrimal(), (x, y))
            @test y_val > 0 && abs(x_val) < 1e-6 * y_val
        end
        # the result is a direction, so the objective values do not include the constant
        @test MOI.get(model, MOI.ObjectiveValue()) ≈ MOI.get(model, MOI.VariablePrimal(), x)
        @test MOI.get(model, MOI.DualObjectiveValue()) ≈
              -MOI.get(model, MOI.ConstraintDual(), ci)[6]
    end

    @testset "discarded iterate then modify and solve" begin
        (src, x, ci) = lp_src()
        opt = Hypatia.Optimizer()
        MOI.set(opt, MOI.Silent(), true)
        index_map = MOI.copy_to(opt, src)
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.ResultCount()) == 1

        # an iterate with nonpositive tau gives no result
        Hypatia.Solvers.setup_solver(opt.solver)
        @test MOI.get(opt, MOI.ResultCount()) == 0
        opt.solver.point.tau[] = -1
        opt.solver.status = Hypatia.Solvers.NumericalFailure
        Hypatia.Solvers.postprocess(opt.solver)
        @test MOI.get(opt, MOI.ResultCount()) == 0
        @test MOI.get(opt, MOI.PrimalStatus()) == MOI.NO_SOLUTION

        MOI.modify(opt, index_map[ci], MOI.VectorConstantChange([-2.0]))
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(opt, MOI.ResultCount()) == 1
        @test MOI.get(opt, MOI.VariablePrimal(), index_map[x]) ≈ 2 rtol = 1e-6
    end

    @testset "NaN or infinite data" begin
        (src, x, ci) = lp_src()
        opt = Hypatia.Optimizer()
        MOI.set(opt, MOI.Silent(), true)
        index_map = MOI.copy_to(opt, src)
        for constant in (NaN, -2.0, -Inf, -3.0)
            MOI.modify(opt, index_map[ci], MOI.VectorConstantChange([constant]))
            MOI.optimize!(opt)
            if isfinite(constant)
                @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
                x_val = MOI.get(opt, MOI.VariablePrimal(), index_map[x])
                @test x_val ≈ -constant rtol = 1e-6
            else
                @test MOI.get(opt, MOI.TerminationStatus()) == MOI.INVALID_MODEL
                @test MOI.get(opt, MOI.RawStatusString()) == "NonfiniteData"
                @test MOI.get(opt, MOI.ResultCount()) == 0
                @test MOI.get(opt, MOI.PrimalStatus()) == MOI.NO_SOLUTION
                @test MOI.get(opt, MOI.DualStatus()) == MOI.NO_SOLUTION
            end
        end
        # an objective is ignored with feasibility sense
        MOI.set(src, MOI.ObjectiveSense(), MOI.FEASIBILITY_SENSE)
        index_map = MOI.copy_to(opt, src)
        obj_attr = MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}()
        MOI.modify(opt, obj_attr, MOI.ScalarConstantChange(Inf))
        MOI.modify(opt, obj_attr, MOI.ScalarCoefficientChange(index_map[x], NaN))
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
    end

    @testset "optimize again with another system solver" begin
        opt = Hypatia.Optimizer()
        MOI.set(opt, MOI.Silent(), true)
        MOI.copy_to(opt, first(lp_src()))
        G = opt.solver.orig_model.G
        MOI.optimize!(opt)
        @test opt.solver.orig_model.G === G # the original model is not modified
        @test opt.solver.model.G isa Matrix
        syssolver = Hypatia.Solvers.SymIndefDenseSystemSolver{Float64}()
        MOI.set(opt, MOI.RawOptimizerAttribute("syssolver"), syssolver)
        MOI.optimize!(opt)
        @test !(opt.solver.model.G isa Matrix)
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
    end

    @testset "options are checked before solving" begin
        message = "ArgumentError: `init_tol_qr` is -1.0 but must be nonnegative"
        @test_throws message Hypatia.Optimizer(; init_tol_qr = -1)
        opt = Hypatia.Optimizer()
        MOI.copy_to(opt, first(lp_src()))
        MOI.set(opt, MOI.Silent(), true)
        MOI.set(opt, MOI.RawOptimizerAttribute("preprocess"), false)
        syssolver = Hypatia.Solvers.QRCholDenseSystemSolver{Float64}()
        MOI.set(opt, MOI.RawOptimizerAttribute("syssolver"), syssolver)
        @test_throws "ArgumentError: the `QRChol` system solvers" MOI.optimize!(opt)
        # the automatic choice of the system solver follows `preprocess`
        MOI.set(opt, MOI.RawOptimizerAttribute("syssolver"), nothing)
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
    end

    @testset "certificates of contradictory equalities" begin
        opt = Hypatia.Optimizer()
        @test MOI.get(opt, MOI.ResultCount()) == 0
        MOI.set(opt, MOI.Silent(), true)

        # y = 1 and 1000 y = 2000, one of which is removed by the preprocessing
        src = MOI.Utilities.Model{Float64}()
        y = MOI.add_variable(src)
        cis = map(((1.0, 1.0), (1000.0, 2000.0))) do (a, b)
            func = MOI.Utilities.vectorize([a * y - b])
            return MOI.add_constraint(src, func, MOI.Zeros(1))
        end
        index_map = MOI.copy_to(opt, src)
        @test MOI.get(opt, MOI.ResultCount()) == 0
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.RawStatusString()) == "PrimalInfeasible"
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.INFEASIBLE
        @test MOI.get(opt, MOI.ResultCount()) == 1
        @test MOI.get(opt, MOI.PrimalStatus()) == MOI.INFEASIBLE_POINT
        @test MOI.get(opt, MOI.DualStatus()) == MOI.INFEASIBILITY_CERTIFICATE
        (dual1, dual2) =
            [only(MOI.get(opt, MOI.ConstraintDual(), index_map[ci])) for ci in cis]
        @test dual1 < 0 && dual2 ≈ -dual1 / 1000
        @test MOI.get(opt, MOI.DualObjectiveValue()) ≈ -dual1

        # minimize y without constraints
        MOI.empty!(opt)
        src = MOI.Utilities.Model{Float64}()
        y = MOI.add_variable(src)
        MOI.set(src, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(src, MOI.ObjectiveFunction{MOI.VariableIndex}(), y)
        index_map = MOI.copy_to(opt, src)
        MOI.optimize!(opt)
        @test MOI.get(opt, MOI.RawStatusString()) == "DualInfeasible"
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.DUAL_INFEASIBLE
        @test MOI.get(opt, MOI.ResultCount()) == 1
        @test MOI.get(opt, MOI.PrimalStatus()) == MOI.INFEASIBILITY_CERTIFICATE
        @test MOI.get(opt, MOI.DualStatus()) == MOI.INFEASIBLE_POINT
        @test MOI.get(opt, MOI.VariablePrimal(), index_map[y]) < 0
    end

    @testset "Silent takes precedence over verbose" begin
        verbose = MOI.RawOptimizerAttribute("verbose")
        opt = Hypatia.Optimizer(verbose = false)
        MOI.set(opt, MOI.Silent(), false)
        @test !MOI.get(opt, verbose)

        opt = Hypatia.Optimizer()
        MOI.set(opt, MOI.Silent(), true)
        MOI.set(opt, verbose, true)
        @test MOI.get(opt, MOI.Silent())
        MOI.copy_to(opt, first(lp_src()))
        output = mktemp() do path, io
            redirect_stdout(() -> MOI.optimize!(opt), io)
            close(io)
            return read(path, String)
        end
        @test isempty(output)
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(opt, verbose)
    end

    @testset "solve again with another tolerance" begin
        # maximize x + y for (1, x, y) in the second-order cone
        T = Float64
        (src, opt) = (MOI.Utilities.Model{T}(), Hypatia.Optimizer())
        xy = MOI.add_variables(src, 2)
        func = MOI.Utilities.operate(vcat, T, one(T), (one(T) .* xy)...)
        MOI.add_constraint(src, func, MOI.SecondOrderCone(3))
        MOI.set(src, MOI.ObjectiveSense(), MOI.MAX_SENSE)
        obj = one(T) * xy[1] + one(T) * xy[2]
        MOI.set(src, MOI.ObjectiveFunction{typeof(obj)}(), obj)
        MOI.set(opt, MOI.Silent(), true)
        MOI.copy_to(opt, src)
        num_iters = map((1e-4, 1e-8, 1e-12)) do tol
            MOI.set(opt, MOI.RawOptimizerAttribute("tol"), tol)
            MOI.optimize!(opt)
            @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMAL
            for attr in (MOI.ObjectiveValue(), MOI.DualObjectiveValue())
                @test MOI.get(opt, attr) ≈ sqrt(2) atol = 3 * tol
            end
            return MOI.get(opt, MOI.BarrierIterations())
        end
        @test issorted(num_iters, lt = <=)
    end

    @testset "RawOptimizerAttribute" begin
        opt = Hypatia.Optimizer()
        tol = MOI.RawOptimizerAttribute("tol")
        @test MOI.supports(opt, tol)
        MOI.set(opt, tol, 1e-5)
        @test MOI.get(opt, tol) == 1e-5
        @test opt.solver.tol == 1e-5
        # the error for another name lists the options
        message = "The options are verbose, iter_limit, time_limit, tol, "
        for name in ("not_an_option", "status", "tol_feas")
            attr = MOI.RawOptimizerAttribute(name)
            @test !MOI.supports(opt, attr)
            @test_throws MOI.UnsupportedAttribute{typeof(attr)} MOI.get(opt, attr)
            @test_throws message MOI.get(opt, attr)
            @test_throws message MOI.set(opt, attr, 1)
        end

        # every option is a constructor keyword argument and can be set
        option_names = Hypatia.Solvers.option_names
        options = [name => getproperty(opt.solver, name) for name in option_names]
        @test Hypatia.Optimizer(; options...) isa Hypatia.Optimizer
        for (name, value) in options
            attr = MOI.RawOptimizerAttribute(String(name))
            @test MOI.supports(opt, attr)
            @test isnothing(MOI.set(opt, attr, value))
            @test MOI.get(opt, attr) === value
        end
    end

    @testset "unsupported data" begin
        T = Float64
        # the error from copying a model with one variable x ≥ 0 after `change`
        function test_copy_throws(change, err)
            src = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{T}())
            x = MOI.add_variable(src)
            f = MOI.Utilities.operate(vcat, T, one(T) * x)
            ci = MOI.add_constraint(src, f, MOI.Nonnegatives(1))
            change(src, x, ci)
            @test_throws err MOI.copy_to(Hypatia.Optimizer{T}(), src)
        end

        attr = MOI.ObjectiveFunction{MOI.ScalarQuadraticFunction{T}}()
        for sense in (MOI.FEASIBILITY_SENSE, MOI.MIN_SENSE)
            test_copy_throws(MOI.UnsupportedAttribute(attr)) do src, x, _
                MOI.set(src, MOI.ObjectiveSense(), sense)
                MOI.set(src, attr, one(T) * x * x)
            end
        end
        attr = MOI.Test.UnknownModelAttribute()
        test_copy_throws(MOI.UnsupportedAttribute(attr)) do src, _, _
            MOI.set(src, attr, 1)
        end
        attr = MOI.Test.UnknownVariableAttribute()
        test_copy_throws(MOI.UnsupportedAttribute(attr)) do src, x, _
            MOI.set(src, attr, x, 1)
        end
        attr = MOI.Test.UnknownConstraintAttribute()
        test_copy_throws(MOI.UnsupportedAttribute(attr)) do src, _, ci
            MOI.set(src, attr, ci, 1)
        end
        (F, S) = (MOI.VariableIndex, MOI.GreaterThan{T})
        test_copy_throws(MOI.UnsupportedConstraint{F, S}) do src, x, _
            MOI.add_constraint(src, x, S(0))
        end
    end

    @testset "SolverVersion" begin
        version = MOI.get(Hypatia.Optimizer(), MOI.SolverVersion())
        @test VersionNumber(version) == pkgversion(Hypatia)
    end

    # real types, tolerances, and tests to include for MOI.Test tests
    test_T = [
        (Float64, 2 * sqrt(sqrt(eps())), String[]),
        (
            BigFloat,
            2 * eps(BigFloat)^0.15,
            String["test_linear", "test_conic", "test_modification"],
        ),
    ]

    @testset "MOI.Test tests: $T" for (T, tol_test, includes) in test_T
        println("\nstarting MOI.Test tests: $T")
        model = MOI.Bridges.full_bridge_optimizer(
            MOI.Utilities.CachingOptimizer(
                MOI.Utilities.UniversalFallback(MOI.Utilities.Model{T}()),
                Hypatia.Optimizer{T}(),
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
            ],
        )
        MOI.Test.runtests(model, config, include = includes)
        MOI.Test.runtests(model, config, test_module = LRO.Test)
    end
end;
