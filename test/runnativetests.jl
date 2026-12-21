#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run native instance tests from test/nativeinstances.jl and display basic benchmarks
=#

using Test
using Printf
import Hypatia
import Hypatia.Solvers
include(joinpath(@__DIR__, "nativeinstances.jl"))
include(joinpath(@__DIR__, "nativesets.jl"))

# default options to solvers
default_options = (
    # verbose = true,
    verbose = false,
    default_tol_relax = 10,
)

all_reals = [Float32, Float64, BigFloat]
diff_reals = [Float64, BigFloat]

string_nameof(T) = string(nameof(T))

function test_instance_solver(
    inst_name::String,
    T::Type{<:Real},
    options::NamedTuple,
    test_info::String = "",
)
    test_info = "$inst_name $T $test_info"
    @testset "$test_info" begin
        println(test_info, " ...")
        solver = Solvers.Solver{T}(; options...)
        test_time = @elapsed eval(Symbol(inst_name))(T, solver = solver)
        @printf("%8.2e seconds\n", test_time)
    end
    return nothing
end

@testset "native tests" begin
    @testset "default options tests" begin
        println("starting default options tests")
        inst_defaults = vcat(inst_preproc, inst_infeas, inst_cones_many)
        for inst_name in inst_defaults
            test_instance_solver(inst_name, Float64, default_options)
        end
    end

    @testset "no preprocess tests" begin
        println("\nstarting no preprocess tests")
        for inst_name in inst_cones_few
            T = Float64
            options = (;
                default_options...,
                rescale = false,
                preprocess = false,
                reduce = false,
                syssolver = Solvers.SymIndefDenseSystemSolver{T}(),
            )
            test_instance_solver(inst_name, T, options)
        end
    end

    @testset "indirect solvers tests" begin
        println("\nstarting indirect solvers tests")
        for inst_name in inst_indirect, T in diff_reals
            options = (;
                default_options...,
                init_use_indirect = true,
                preprocess = false,
                reduce = false,
                syssolver = Solvers.SymIndefIndirectSystemSolver{T}(),
                tol_feas = 1e-4,
                tol_rel_opt = 1e-4,
                tol_abs_opt = 1e-4,
                tol_infeas = 1e-6,
            )
            test_instance_solver(inst_name, T, options)
        end
    end

    @testset "system solvers tests" begin
        println("\nstarting system solvers tests")
        syssolvers = [
            (Solvers.NaiveDenseSystemSolver, diff_reals),
            (Solvers.NaiveSparseSystemSolver, [Float64]),
            (Solvers.NaiveElimDenseSystemSolver, diff_reals),
            (Solvers.NaiveElimSparseSystemSolver, [Float64]),
            (Solvers.SymIndefDenseSystemSolver, all_reals),
            (Solvers.SymIndefSparseSystemSolver, [Float64]),
            (Solvers.QRCholDenseSystemSolver, all_reals),
        ]
        # default sparse caches use GPL UMFPACK/CHOLMOD
        Hypatia.USE_GPL_LIBS || filter!(s -> !(s[2] == [Float64]), syssolvers)
        for inst_name in inst_minimal,
            (syssolver, real_types) in syssolvers,
            T in real_types

            options = (; default_options..., syssolver = syssolver{T}(), reduce = false)
            test_instance_solver(inst_name, T, options, string_nameof(syssolver))
        end
    end

    @testset "elimination with use_inv_hess = false" begin
        T = Float64
        dense(use_inv_hess) = Solvers.NaiveElimDenseSystemSolver{T}(; use_inv_hess)
        options = (; default_options..., reduce = false)
        syssolver = dense(false)
        @test !syssolver.use_inv_hess
        test_instance_solver(
            "epinormeucl1",
            T,
            (; options..., syssolver),
            "forward elimination",
        )

        # With rescaling off, G remains a UniformScaling.
        test_instance_solver(
            "epipersquare2",
            T,
            (; options..., syssolver, rescale = false),
            "implicit G",
        )

        # An integer G reaches the cones' Hessian products as an array of T.
        c = T[-1, 0, 0, 0, 0]
        A = T[0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1]
        b = T[1, 1, 0, 1]
        cones = Cone{T}[Cones.HypoPerLogdetTri{T, T}(5)]
        solver = Solvers.Solver{T}(; options..., syssolver, rescale = false)
        r = build_solve_check(c, A, b, -I, zeros(T, 5), cones, test_tol(T); solver)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 0 atol = test_tol(T)

        # Both forms eliminate the same equations, so their first steps agree.
        function first_steps(use_inv_hess)
            c = T[0, -1, -1]
            A = T[10 0 0; 0 10 0]
            b = T[10, 10 / sqrt(T(2))]
            G = Matrix{T}(-I, 3, 3)
            cones = Cone{T}[Cones.EpiNormEucl{T}(3)]
            solver = Solvers.Solver{T}(;
                options...,
                iter_limit = 2,
                syssolver = dense(use_inv_hess),
            )
            r = build_solve_check(c, A, b, G, T[1, 0, 0], cones, test_tol(T); solver)
            @test r.num_iters == 2
            return vcat(r.x, r.y, r.z, r.s)
        end
        @test first_steps(false) ≈ first_steps(true)

        if Hypatia.USE_GPL_LIBS
            # Sparse elimination supports only the inverse form.
            fallback = @test_logs (:warn, r"NaiveElimSparseSystemSolver") begin
                Solvers.NaiveElimSparseSystemSolver{T}(use_inv_hess = false)
            end
            @test fallback.use_inv_hess
        end
    end

    @testset "PredOrCentStepper tests" begin
        verbose = true
        println("\nstarting PredOrCentStepper tests (with printing)")

        # adjustment and curve search
        use_adj_curv = [(false, false), (true, false), (true, true)]
        for inst_name in inst_minimal, (adj, curv) in use_adj_curv, T in diff_reals
            stepper = Solvers.PredOrCentStepper{T}(;
                use_adjustment = adj,
                use_curve_search = curv,
            )
            options = (; default_options..., verbose = verbose, stepper = stepper)
            test_instance_solver(inst_name, T, options, "adj=$adj curv=$curv")
        end

        # other options
        for inst_name in inst_minimal
            T = Float64
            stepper = Solvers.PredOrCentStepper{T}(;
                # stepper options
                use_adjustment = false,
                use_curve_search = false,
                max_cent_steps = 8,
                pred_prox_bound = 0.0332,
                # searcher options
                min_prox = 0.0,
                prox_bound = 0.2844,
                use_max_prox = false,
                alpha_sched = [0.9999 * 0.7^i for i in 0:22],
            )
            options = (; default_options..., verbose = verbose, stepper = stepper)
            test_instance_solver(inst_name, T, options, "other")
        end
    end

    @testset "CombinedStepper tests" begin
        verbose = true
        println("\nstarting CombinedStepper tests (with printing)")
        shifts = [0, 2]
        for inst_name in inst_minimal, shift in shifts, T in diff_reals
            options = (;
                default_options...,
                verbose = verbose,
                stepper = Solvers.CombinedStepper{T}(shift_sched = shift),
            )
            test_instance_solver(inst_name, T, options, "shift=$shift")
        end
    end

    @testset "model modification tests" begin
        println("\nstarting model modification tests")
        syssolvers = [
            (Solvers.SymIndefDenseSystemSolver, diff_reals),
            (Solvers.SymIndefSparseSystemSolver, [Float64]),
            (Solvers.QRCholDenseSystemSolver, diff_reals),
        ]
        Hypatia.USE_GPL_LIBS || filter!(s -> !(s[2] == [Float64]), syssolvers)
        for inst_name in inst_modify,
            (syssolver, real_types) in syssolvers,
            T in real_types,
            rescale in (false, true),
            preprocess in (false, true),
            reduce in (false, true)

            if !preprocess
                reduce && continue
                syssolver == Solvers.QRCholDenseSystemSolver && continue
                # dependent equalities are checked for consistency only if preprocessing
                inst_name in ("modify4", "modify5") && continue
            end
            options = (;
                default_options...,
                syssolver = syssolver{T}(),
                rescale = rescale,
                preprocess = preprocess,
                reduce = reduce,
            )
            test_instance_solver(inst_name, T, options)
        end
    end
end;
