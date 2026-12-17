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

        if Hypatia.USE_GPL_LIBS
            @testset "sparse LHS matches dense" begin
                T = Float64
                # diagonal, sparse and dense (inverse) Hessians in both orientations
                cones = Cone{T}[
                    Cones.Nonnegative{T}(3),
                    Cones.EpiNormInf{T, T}(4, use_dual = true),
                    Cones.EpiRelEntropy{T}(5),
                    Cones.HypoPerLog{T}(4, use_dual = true),
                    Cones.EpiNormInf{T, Complex{T}}(5),
                    Cones.EpiRelEntropy{T}(7, use_dual = true),
                    Cones.HypoPerLog{T}(3),
                ]
                q = sum(Cones.dimension, cones)
                Random.seed!(1)
                c = rand(T, q)
                A = sparse(rand(T, 2, q))
                b = rand(T, 2)
                G = sparse(-one(T) * I, q, q)
                model = Hypatia.Models.Model{T}(c, A, b, G, rand(T, q), cones)
                for (sparse_type, dense_type) in [
                    (Solvers.NaiveSparseSystemSolver, Solvers.NaiveDenseSystemSolver),
                    (
                        Solvers.NaiveElimSparseSystemSolver,
                        Solvers.NaiveElimDenseSystemSolver,
                    ),
                    (Solvers.SymIndefSparseSystemSolver, Solvers.SymIndefDenseSystemSolver),
                ]
                    solver = Solvers.Solver{T}(;
                        verbose = false,
                        iter_limit = 3,
                        reduce = false,
                        syssolver = sparse_type{T}(),
                    )
                    Solvers.load(solver, model)
                    Solvers.solve(solver)
                    @test Solvers.get_status(solver) == Solvers.IterationLimit
                    dense = dense_type{T}()
                    Solvers.load(dense, solver)
                    Solvers.update_lhs(dense, solver)
                    Solvers.update_lhs(solver.syssolver, solver)

                    if sparse_type == Solvers.NaiveSparseSystemSolver
                        @test Matrix(solver.syssolver.lhs) == dense.lhs
                    elseif sparse_type == Solvers.NaiveElimSparseSystemSolver
                        @test Matrix(solver.syssolver.lhs_sub) == dense.lhs_sub
                    else
                        # the sparse LHS has a diagonal perturbation in the x and y blocks
                        lhs = Matrix(solver.syssolver.lhs_sub)
                        n_p = solver.model.n + solver.model.p
                        lhs[diagind(lhs)[1:n_p]] .= 0
                        @test lhs == tril(dense.lhs_sub.data)
                    end
                end
            end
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
