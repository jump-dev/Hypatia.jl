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
)

# instances with relaxed default tolerances. hyporootdettri3 has no strictly feasible point, and the
# line search can reject good steps close to the solution of doublynonnegativetri1
inst_relaxed = Dict("hyporootdettri3" => 100, "doublynonnegativetri1" => 10)

all_reals = [Float32, Float64, BigFloat]
diff_reals = [Float64, BigFloat]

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

# system solver with inaccurate solutions, to test the refinement of the directions
struct InaccurateSystemSolver{T <: Real} <: Solvers.SystemSolver{T}
    syssolver::Solvers.SymIndefDenseSystemSolver{T}
    perturb!::Function # of the solution, given whether it is for the refinement
end

function Solvers.load(s::InaccurateSystemSolver, solver::Solvers.Solver)
    Solvers.load(s.syssolver, solver)
    return s
end

function Solvers.update_lhs(s::InaccurateSystemSolver, solver::Solvers.Solver)
    return Solvers.update_lhs(s.syssolver, solver)
end

function Solvers.solve_system(s::InaccurateSystemSolver, solver::Solvers.Solver, sol, rhs)
    Solvers.solve_system(s.syssolver, solver, sol, rhs)
    s.perturb!(sol, rhs === solver.stepper.temp)
    return sol
end

# cache for a sparse symmetric system with only the methods that the HSL and Pardiso extensions
# have, whose tests need licenses
mutable struct BunchKaufmanCache{T <: Real} <: Hypatia.SparseSymCache{T}
    analyzed::Bool
    fact::BunchKaufman{T}
    BunchKaufmanCache{T}() where {T <: Real} = new{T}(false)
end

Hypatia.int_type(::BunchKaufmanCache) = Int
Hypatia.free_memory(::BunchKaufmanCache) = nothing

function Hypatia.update_fact(cache::BunchKaufmanCache, A::SparseMatrixCSC)
    cache.fact = bunchkaufman(Symmetric(Matrix(A), :L), check = false)
    return issuccess(cache.fact)
end

function Hypatia.inv_prod(cache::BunchKaufmanCache, x::Vector, ::SparseMatrixCSC, b::Vector)
    return ldiv!(x, cache.fact, b)
end

# stepper with a given function for the step
struct StubStepper{T <: Real} <: Solvers.Stepper{T}
    step::Function
end

Solvers.load(stepper::StubStepper, ::Solvers.Solver) = stepper
Solvers.expect_improvement(::StubStepper) = true
Solvers.step(stepper::StubStepper, solver::Solvers.Solver) = stepper.step(solver)

# real number that cannot be converted to a float, to test an interrupted modification
struct NoFloatReal <: Real end

# system solver that fails in the second iteration
struct FailingLHSSystemSolver{T <: Real} <: Solvers.SystemSolver{T}
    syssolver::Solvers.SystemSolver{T}
end

function Solvers.load(s::FailingLHSSystemSolver, solver::Solvers.Solver)
    Solvers.load(s.syssolver, solver)
    return s
end

function Solvers.update_lhs(s::FailingLHSSystemSolver, solver::Solvers.Solver)
    return Solvers.update_lhs(s.syssolver, solver) && solver.num_iters < 1
end

function Solvers.solve_system(s::FailingLHSSystemSolver, solver::Solvers.Solver, sol, rhs)
    return Solvers.solve_system(s.syssolver, solver, sol, rhs)
end

# system solver that cannot be loaded, to test an interrupted setup
struct FailingSystemSolver{T <: Real} <: Solvers.QRCholSystemSolver{T} end

Solvers.load(::FailingSystemSolver, ::Solvers.Solver) = error("load failed")

# a linear operator that only has products and cannot be converted to a matrix. The products fail
# after the number in max_prods, since a solve should end
struct ProductOperator{T <: Real, S <: AbstractMatrix{T}} <: LinearMaps.LinearMap{T}
    matrix::S
    max_prods::Base.RefValue{Int}
end

Base.size(op::ProductOperator) = size(op.matrix)

LinearAlgebra.adjoint(op::ProductOperator) = ProductOperator(op.matrix', op.max_prods)

LinearAlgebra.transpose(op::ProductOperator) = op'

function LinearMaps._unsafe_mul!(y, op::ProductOperator, x::AbstractVector)
    op.max_prods[] -= 1
    op.max_prods[] >= 0 || error("the solve does not end")
    return mul!(y, op.matrix, x)
end

LinearMaps._unsafe_mul!(_, ::ProductOperator, ::Number) = error("converted to a matrix")

SparseArrays.sparse(::ProductOperator) = error("converted to a sparse matrix")

# options for the ways in which the setup handles the equalities
function setup_options(T::Type{<:Real}, syssolver = nothing)
    return (
        (; syssolver, reduce = false),
        (; syssolver, reduce = true),
        (; syssolver = Solvers.SymIndefIndirectSystemSolver{T}()),
    )
end

function get_log(solver::Solvers.Solver)
    return mktemp() do path, io
        redirect_stdout(() -> Solvers.solve(solver), io)
        flush(io)
        return read(path, String)
    end
end

@testset "native tests" begin
    @testset "printing" begin
        cones = Hypatia.Cones.Cone{Float64}[
            Hypatia.Cones.EpiNormEucl{Float64}(3),
            Hypatia.Cones.Nonnegative{Float64}(2),
            Hypatia.Cones.EpiNormEucl{Float64}(3),
            Hypatia.Cones.EpiNormEucl{Float64}(4),
        ]
        c = Float64[1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0]
        A = Float64[0 1 0 0 0 0 0 0 0 0 0 0]
        model = Hypatia.Models.Model{Float64}(c, A, [1.0], -1.0I, zeros(12), cones)
        sizes = "12 variables, 1 equality constraint and 4 cones"
        @test repr(model) == "$(typeof(model)) with $sizes"

        solver = Solvers.Solver{Float64}()
        @test repr(solver) == "$(typeof(solver)): NotLoaded"
        Solvers.load(solver, model)
        @test repr(solver) == "$(typeof(solver)): Loaded; $sizes"
        log = get_log(solver)
        @test occursin(
            """
            Problem with $sizes:
            3-dimensional Euclidean norm cone (2 times).
            2-dimensional nonnegative cone.
            4-dimensional Euclidean norm cone.
            Solving with 11 variables and 0 equality constraints after preprocessing.
            """,
            log,
        )
        @test repr(solver) == "$(typeof(solver)): Optimal; $sizes"

        # nothing to preprocess, and one iteration
        model = Hypatia.Models.Model{Float64}(
            Float64[1, 0, 0],
            zeros(0, 3),
            Float64[],
            -1.0I,
            zeros(3),
            cones[1:1],
        )
        solver = Solvers.Solver{Float64}(iter_limit = 1)
        Solvers.load(solver, model)
        log = get_log(solver)
        @test occursin("3 variables, 0 equality constraints and 1 cone:\n3-dim", log)
        @test !occursin("after preprocessing", log)
        @test occursin("after 1 iteration and", log)
    end

    @testset "rescaling by the sizes of the variables, $T" for T in all_reals
        function rescale(c, A, b, G, h, cones)
            solver = Solvers.Solver{T}(verbose = false)
            solver.model = Hypatia.Models.Model{T}(T.(c), A, T.(b), G, T.(h), cones)
            @test Solvers.rescale_data(solver)
            return solver
        end
        nonneg(q) = Cone{T}[Cones.Nonnegative{T}(q)]
        no_A(n) = (zeros(T, 0, n), T[])

        # minimize 3x with 5x >= 2, where the estimated sizes have 5x = s = 2 and 5z = 3
        solver = rescale([3], no_A(1)..., fill(-T(5), 1, 1), [-2], nonneg(1))
        @test solver.h_scale ≈ T[sqrt(T(10) / 3)]
        @test solver.c_scale ≈ 5 ./ solver.h_scale
        @test solver.data_scale ≈ sqrt(T(5) / 6)
        @test solver.model.G ≈ fill(-1, 1, 1)
        @test solver.model.c ≈ [1]
        @test solver.model.h ≈ [-1]

        # minimize h'x with x - h in the cones, where the sizes of s and z are h. The barrier
        # parameters are 1 and 2, so mu is the cube root of 1 * 16 * 16. Without c, or without h,
        # one of the sizes is not fixed by the data, and mu is one, so the mean scale of the cones is
        # the mean size of s, or the inverse of that of z
        h = T[1, 4, 4, 4]
        G = -Matrix{T}(I, 4, 4)
        cones = Cone{T}[Cones.Nonnegative{T}(1), Cones.EpiNormEucl{T}(3)]
        mean = cbrt(T(16))
        for (c0, h0, data_scale, h_mean) in
            ((h, -h, inv(mean), 1), (zero(h), -h, 1, mean), (h, zero(h), 1, inv(mean)))
            solver = Solvers.Solver{T}(verbose = false)
            solver.model = Hypatia.Models.Model{T}(c0, no_A(4)..., G, h0, cones)
            A = solver.model.A
            @test Solvers.rescale_data(solver, A, G, max_change = 10 * eps(T))
            @test solver.data_scale ≈ data_scale rtol = 1e-6
            @test cbrt(solver.h_scale[1] * solver.h_scale[2]^2) ≈ h_mean rtol = 1e-6
            iszero(c0) || iszero(h0) || @test solver.h_scale ≈ ones(4) rtol = 1e-6
        end
        # 5x = s = 2 and z = 1 / 2 without c, and 5z = 3 and s = 5 / 3 without h
        for (c0, h0, h_scale) in ((0, -2, T(2)), (3, 0, T(5 // 3)))
            solver = rescale([c0], no_A(1)..., fill(-T(5), 1, 1), [h0], nonneg(1))
            @test solver.h_scale ≈ [h_scale]
            @test solver.c_scale ≈ [5 / h_scale]
            @test solver.data_scale ≈ 1
            @test solver.model.c ≈ [sign(c0)]
            @test solver.model.h ≈ [sign(h0)]
        end

        # data that are no powers of the units below, some zeros, and a row of G of zeros
        (n, p) = (4, 2)
        cones = Cone{T}[
            Cones.Nonnegative{T}(2),
            Cones.EpiNormEucl{T}(3),
            Cones.PosSemidefTri{T, T}(3),
        ]
        c = T[3, -1, 2, 2]
        b = T[2, 1]
        h = T[1, 0, 3, 1, 2, 2, -1, 1]
        A = T[1 2 0 -1; 0 3 1 2]
        G = T[
            -1 0 2 1
            2 1 0 1
            0 0 0 0
            1 -2 1 0
            0 2 1 1
            3 1 1 -1
            1 2 -1 0
            0 1 2 2
        ]
        old = rescale(c, A, b, G, h, cones)
        @test old.h_scale[3] == old.h_scale[4] == old.h_scale[5]
        @test old.h_scale[6] == old.h_scale[7] == old.h_scale[8]
        @test old.model.A ≈ Diagonal(old.b_scale) \ A / Diagonal(old.c_scale)
        @test old.model.G ≈ Diagonal(old.h_scale) \ G / Diagonal(old.c_scale)
        @test maximum(abs, vcat(old.model.A, old.model.G); dims = 1) ≈ ones(1, n)
        A_sparse = sparse(A)
        A_sparse[1, 3] = 1
        A_sparse[1, 3] = 0 # stored
        @test nnz(A_sparse) == count(!iszero, A) + 1
        for (Am, Gm) in ((A_sparse, sparse(G)), (A_sparse, G), (A, sparse(G)))
            solver = rescale(c, Am, b, Gm, h, cones)
            Am === A || @test nnz(solver.model.A) == nnz(A_sparse)
            @test solver.model.A ≈ old.model.A
            @test solver.model.G ≈ old.model.G
            @test solver.data_scale ≈ old.data_scale
        end

        # other units of the variables, equalities, cones and rows of the nonnegative cone, of b
        # and h together, and of c. The scaled data stay the same, up to the tolerance for the
        # sizes, and 1 / data_scale changes by the square root d of the unit of the objective.
        # Without c, or without b and h, data_scale is one
        (x_unit, y_unit) = (Diagonal(T[1, 32, 1 // 8, 2]), Diagonal(T[1 // 4, 16]))
        z_unit = Diagonal(T[8, 1 // 16, 4, 4, 4, 1 // 2, 1 // 2, 1 // 2])
        (rhs_unit, obj_unit) = (T(1 // 4), T(64))
        for (c0, b0, h0, d) in (
            (c, b, h, 4),
            (zero(c), b, h, 1),
            (c, zero(b), zero(h), 1),
            (zero(c), zero(b), zero(h), 1),
        )
            old = rescale(c0, A, b0, G, h0, cones)
            new = rescale(
                obj_unit * x_unit * c0,
                y_unit * A * x_unit,
                rhs_unit * y_unit * b0,
                z_unit * G * x_unit,
                rhs_unit * z_unit * h0,
                cones,
            )
            for k in (:c, :A, :b, :G, :h)
                @test getfield(new.model, k) ≈ getfield(old.model, k) rtol = 0.1
            end
            @test new.data_scale ≈ old.data_scale / d rtol = 0.1
        end

        # a cone in no dual equation does not change data_scale, and its s is as large as h, so its
        # scaled h is the same for other units of h and of c
        G[3:5, :] .= 0
        old = rescale(c, A, b, G, h, cones)
        new = rescale(64 * c, A, b, G, h .* T[1, 1, 64, 64, 64, 1, 1, 1], cones)
        @test new.data_scale ≈ old.data_scale / 8 rtol = 0.1
        @test new.model.h ≈ old.model.h rtol = 0.1

        # no cones, no variables, or no data other than zeros
        @test isempty(rescale(c, A, b, no_A(n)[1], T[], Cone{T}[]).h_scale)
        @test isempty(
            rescale(T[], zeros(T, 0, 0), T[], zeros(T, 2, 0), T[1, 2], nonneg(2)).c_scale,
        )
        solver = rescale(zeros(T, n), no_A(n)..., zeros(T, 2, n), zeros(T, 2), nonneg(2))
        @test solver.c_scale == ones(T, n)
        @test solver.h_scale == ones(T, 2)
        @test solver.data_scale == 1
    end

    @testset "other units give the same iterates, $T" for T in all_reals
        # the sizes are found accurately here, by the keyword argument max_change
        function get_scaled(c, A, b, G, h, cones)
            solver = Solvers.Solver{T}(verbose = false)
            solver.model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
            @test Solvers.rescale_data(solver, A, G, max_change = 10 * eps(T))
            return (solver.model, solver.data_scale)
        end
        function solve_scaled(model; options...)
            solver = Solvers.Solver{T}(; verbose = false, rescale = false, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            return solver
        end

        Random.seed!(1)
        (n, p, q) = (5, 2, 12)
        cones = Cone{T}[
            Cones.Nonnegative{T}(3),
            Cones.EpiNormEucl{T}(3),
            Cones.PosSemidefTri{T, T}(6),
        ]
        groups = [1, 2, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5]
        (c, A, b, G, h) =
            (randn(T, n), randn(T, p, n), randn(T, p), randn(T, q, n), randn(T, q))
        units(k) = Diagonal(T(8) .^ (2 * rand(T, k) .- 1))
        (x_unit, y_unit, group_units) = (units(n), units(p), units(5).diag)
        z_unit = Diagonal(group_units[groups])
        (obj_unit, rhs_unit) = T.((50, 2))
        tol = cbrt(eps(T))
        for (c0, b0, h0, d) in (
            (c, b, h, sqrt(obj_unit * rhs_unit)),
            (zero(c), b, h, 1),
            (c, zero(b), zero(h), 1),
        )
            (model1, scale1) = get_scaled(c0, A, b0, G, h0, cones)
            (model2, scale2) = get_scaled(
                obj_unit * x_unit * c0,
                y_unit * A * x_unit,
                rhs_unit * y_unit * b0,
                z_unit * G * x_unit,
                rhs_unit * z_unit * h0,
                cones,
            )
            for k in (:c, :A, :b, :G, :h)
                @test getfield(model2, k) ≈ getfield(model1, k) rtol = tol
            end
            @test scale2 ≈ scale1 / d rtol = tol
            for reduce in (false, true), iter_limit in (0, 1, 3)
                solver1 = solve_scaled(model1; reduce, iter_limit)
                solver2 = solve_scaled(model2; reduce, iter_limit)
                @test Solvers.get_num_iters(solver1) == iter_limit
                @test solver2.point.vec ≈ solver1.point.vec rtol = 10 * tol
            end
        end

        # also until the end, for models that are infeasible or ill-posed
        rt2 = sqrt(T(2))
        no_A = zeros(T, 0, 2)
        for (c, G, h, cone, statuses) in (
            # minimize x₁ + x₂ subject to 2 <= x₁ + 3x₂ <= 1 and x₁ >= 0
            (
                T[1, 1],
                T[-1 -3; 1 3; -1 0],
                T[-2, 1, 0],
                Cones.Nonnegative{T}(3),
                (Solvers.PrimalInfeasible,),
            ),
            # minimize x₁ subject to [0 x₁ 0; x₁ x₂ 0; 0 0 1 + x₁] positive semidefinite
            (
                T[1, 0],
                T[0 0; -rt2 0; 0 -1; 0 0; 0 0; -1 0],
                T[0, 0, 0, 0, 0, 1],
                Cones.PosSemidefTri{T, T}(6),
                (Solvers.PrimalIllPosed, Solvers.DualIllPosed),
            ),
        )
            (model1, _) = get_scaled(c, no_A, T[], G, h, Cone{T}[cone])
            x_unit = Diagonal(T[4, 1 // 2])
            (c, G, h) = (1024 * x_unit * c, 8 * G * x_unit, 1024 * 8 * h)
            (model2, _) = get_scaled(c, no_A, T[], G, h, Cone{T}[cone])
            (solver1, solver2) = solve_scaled.((model1, model2))
            @test Solvers.get_status(solver1) in statuses
            @test Solvers.get_status(solver2) == Solvers.get_status(solver1)
            # the sizes of BigFloats are less accurate after 100 passes, which can change the count
            @test Solvers.get_num_iters(solver2) ≈ Solvers.get_num_iters(solver1) atol = 1
        end
    end

    @testset "objectives in other units, $T" for T in all_reals
        # minimize 3x₁ + 4x₂ subject to x₂ = 2 and x₁ >= |x₂|, with an offset of the objective
        tol = test_tol(T)
        (c, A, b, h) = (T[3, 4], T[0 1], T[2], T[0, 0])
        G = -Matrix{T}(I, 2, 2)
        cones = Cone{T}[Cones.EpiNormEucl{T}(2)]
        for reduce in (false, true), (c_unit, b_unit) in ((1, 1), (4, 4), (1 // 64, 1 // 4))
            solver = Solvers.Solver{T}(; verbose = false, reduce)
            obj_offset = T(5)
            (c1, b1) = (c_unit * c, b_unit * b)
            r = build_solve_check(c1, A, b1, G, h, cones, tol; obj_offset, solver)
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ 14 * c_unit * b_unit + 5 rtol = tol
            @test r.x ≈ [2, 2] * b_unit rtol = tol
            @test r.z ≈ [3, -3] * c_unit rtol = sqrt(tol)
            # the scales are kept for a modified model
            (c1, b1) = (2 * c1, 4 * b1)
            Solvers.modify_c(solver, c1)
            Solvers.modify_b(solver, b1)
            already_loaded = true
            r = build_solve_check(
                c1,
                A,
                b1,
                G,
                h,
                cones,
                tol;
                obj_offset,
                solver,
                already_loaded,
            )
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ 14 * 8 * c_unit * b_unit + 5 rtol = tol
            @test r.x ≈ [8, 8] * b_unit rtol = tol
            # the objective of the last iterate, for the reduced model
            @test solver.measures.primal_obj ≈ r.primal_obj rtol = tol
            # tau and kappa of the solution, in the original units
            (; point, result) = solver
            @test result.tau[] == 1
            @test result.kap[] ≈ point.kap[] / point.tau[] / solver.data_scale^2

            # the tolerances for the gap are for the original objective, and the relative one is not
            # relative to less than one. We solve with both zero, and then with values near the gap.
            # With a larger tolerance for the residuals, only the gap decides
            solver.iter_limit = Solvers.get_num_iters(solver)
            solver.tol_feas *= 10
            (solver.tol_abs_opt, solver.tol_rel_opt) = (0, 0)
            Solvers.modify_c(solver, c1)
            Solvers.solve(solver)
            (; measures) = solver
            obj_unit = solver.point.tau[] * solver.data_scale^2
            gap = measures.gap_t / obj_unit
            min_obj = min(abs(measures.primal_obj_t), abs(measures.dual_obj_t)) / obj_unit
            @test (min_obj < 1) == (c_unit < 1)
            for (factor, is_optimal) in ((2, true), (1 // 2, false)),
                is_abs in (false, true)

                solver.tol_abs_opt = is_abs * factor * gap
                solver.tol_rel_opt = !is_abs * factor * gap / max(1, min_obj)
                Solvers.modify_c(solver, c1)
                Solvers.solve(solver)
                @test (Solvers.get_status(solver) == Solvers.Optimal) == is_optimal
            end
        end
    end

    @testset "equality with a small dual variable, $T" for T in (Float32, Float64)
        # x[1] = 1 and y[1] is about as small as c[1], but its equality is as important as others.
        # The size of the other product of s and z is 4, so data_scale is 1 / 2
        c = T[10 * eps(T), -4]
        h = T[1]
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        for reduce in (false, true), is_sparse in (false, true)
            is_sparse && !(Hypatia.USE_GPL_LIBS && T == Float64) && continue
            (A, G) = (T[1 0], T[0 1])
            is_sparse && ((A, G) = sparse.((A, G)))
            solver = Solvers.Solver{T}(;
                verbose = false,
                reduce,
                syssolver = Solvers.QRCholDenseSystemSolver{T}(),
                use_dense_model = !is_sparse,
            )
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, T[1], G, h, cones))
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_x(solver) ≈ ones(2) atol = 1e-3
            data_scale = solver.data_scale
            @test data_scale ≈ 0.5 rtol = 0.1
            # it is kept with the scales if the setup is used again, and not for another model
            Solvers.modify_h(solver, T[2])
            Solvers.solve(solver)
            @test solver.data_scale == data_scale
            @test Solvers.get_x(solver) ≈ T[1, 2] atol = 1e-3
            solver.rescale = false
            Solvers.load(solver, Hypatia.Models.Model{T}(T[1, -1], A, T[1], G, h, cones))
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test solver.data_scale == 1
        end
    end

    @testset "rescaling near the limits of the number type" begin
        T = Float32
        no_cones = Cone{T}[]
        for t in T[2.0 ^ 70, 2.0 ^ -80], is_sparse in (false, true)
            # the scaled c[2] would be t^2 / 2, which is infinite or zero, so nothing is scaled
            (c, A, b) = (T[0, t], T[1 1; 1 -1], T[t, t])
            is_sparse && (A = sparse(A))
            G = zeros(T, 0, 2)
            solver = Solvers.Solver{T}(; verbose = false, use_dense_model = !is_sparse)
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, T[], no_cones))
            Solvers.solve(solver)
            @test !solver.used_rescaling
            @test solver.data_scale == 1
            (; full_model) = solver
            @test (full_model.c, full_model.A, full_model.b) == (c, A, b)
            @test Solvers.get_x(solver) ≈ [t, 0]
        end
        # the scaled c[1] would be about t^4, the scaled c of the second model finite but not its
        # square, and the factor of the objective would be w^2 or w^(-2) in the others
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        no_A = zeros(T, 0, 1)
        (t, u, v, w) = T.((2.0^35, 2.0^-64, 31 // 32, 2.0^70))
        for (c, A, b, G, h) in (
                (T[t, inv(t)], T[1 0], T[t], T[0 -1], T[-inv(t)]),
                (T[1, -1, u], T[1 v 0; v 1 0], T[1, -1], T[0 0 -1], T[-u]),
                (T[inv(w)], no_A, T[], T[-1;;], T[-inv(w)]),
                (T[w], no_A, T[], T[-1;;], T[-w]),
            ),
            is_sparse in (false, true)

            is_sparse && ((A, G) = sparse.((A, G)))
            solver = Solvers.Solver{T}(;
                verbose = false,
                reduce = false,
                iter_limit = 0,
                syssolver = Solvers.SymIndefDenseSystemSolver{T}(),
                use_dense_model = !is_sparse,
            )
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, h, cones))
            Solvers.solve(solver)
            @test !solver.used_rescaling
            @test solver.data_scale == 1
            @test solver.model.c == c
            @test all(isfinite, solver.point.vec)
        end
        # x₁ = 1 and x₁ = 1 / 2 contradict each other, also after scaling. The scales of these rows
        # divided by data_scale are about 0.6 t and 1.2 t, which would both be rounded to t
        t = nextfloat(zero(T))
        (A, G, h) = (Float64[t 0; 2t 0], T[0 -1], T[-2.0 ^ -60])
        solver = Solvers.Solver{T}(verbose = false)
        solver.model = Hypatia.Models.Model{T}(T[3t, 1], A, T[t, t], G, h, cones)
        @test Solvers.rescale_data(solver)
        (; A, b) = solver.model
        @test b[1] / A[1, 1] ≈ 2 * b[2] / A[2, 1]
        # the cone has s = t and z = 1 / t and so the scale t, but s / z is infinite or zero
        for t in T[2.0 ^ 80, 2.0 ^ -80]
            solver = Solvers.Solver{T}(verbose = false)
            solver.model =
                Hypatia.Models.Model{T}([inv(t)], zeros(T, 0, 1), T[], T[-1;;], [-t], cones)
            @test Solvers.rescale_data(solver)
            @test solver.h_scale ≈ [t]
            @test solver.c_scale ≈ [inv(t)]
            @test solver.data_scale ≈ 1
        end
        # the scale and data_scale would be 1e-50, which is zero in T
        solver = Solvers.Solver{T}(verbose = false)
        solver.model =
            Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], [-1e-100;;], T[-1], cones)
        @test !Solvers.rescale_data(solver)
        # an integer that is not a Float64
        T = BigFloat
        k = 2^53 + 1
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        solver = Solvers.Solver{T}(verbose = false)
        solver.model =
            Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], [-k;;], T[-1], cones)
        @test Solvers.rescale_data(solver)
        @test solver.c_scale .* solver.h_scale ≈ [k]
    end

    @testset "rescaling with wider entries" begin
        # the square root of an entry beyond floatmax(Float32) is representable
        T = Float32
        for G in (sparse(fill(-1e40, 1, 1)), Matrix{Real}(fill(-1e40, 1, 1)), -1e40 * I)
            solver = Solvers.Solver{T}(verbose = false)
            cones = [Cones.Nonnegative{T}(1)]
            solver.model =
                Hypatia.Models.Model{T}(T[0], zeros(T, 0, 1), T[], G, T[0], cones)
            Hypatia.Models.convert_matrices!(solver.model, false)
            @test Solvers.rescale_data(solver)
            @test solver.c_scale ≈ T[sqrt(2e40)]
            @test solver.h_scale ≈ T[sqrt(5e39)]
            @test solver.model.G ≈ [-1;;] rtol = 1e-6
        end
        # the absolute value of typemin(Int32) is not an Int32
        for G in (sparse(fill(typemin(Int32), 1, 1)), fill(typemin(Int32), 1, 1))
            solver = Solvers.Solver{T}(verbose = false)
            cones = [Cones.Nonnegative{T}(1)]
            solver.model =
                Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], G, T[-1], cones)
            @test Solvers.rescale_data(solver)
            @test solver.c_scale ≈ solver.h_scale ≈ T[sqrt(T(2)^31)]
        end
        # the entries have type T after rescaling
        for G in (sparse(fill(-1e40, 1, 1)), fill(-1e40, 1, 1), -1e40 * I),
            syssolver in
            (Solvers.QRCholDenseSystemSolver{T}(), Solvers.SymIndefDenseSystemSolver{T}()),
            use_dense_model in (false, true)

            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model =
                Hypatia.Models.Model{T}(T[1e20], zeros(T, 0, 1), T[], G, T[-1e20], cones)
            solver = Solvers.Solver{T}(; verbose = false, syssolver, use_dense_model)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1
        end
    end

    if Hypatia.USE_GPL_LIBS
        # the sparse QR factorization also permutes the rows
        @testset "least squares initial x, sparse data" begin
            T = Float64
            Random.seed!(1)
            (n, p) = (8, 3)
            A1 = sprandn(T, p, n, 0.5) + sparse(one(T) * I, p, n)
            G1 = sparse(-one(T) * I, n, n)
            for dep in (0, 2), # number of dependent dual equalities
                syssolver in
                (Solvers.SymIndefSparseSystemSolver, Solvers.QRCholDenseSystemSolver),
                modified in (false, true)

                (A, G) = (hcat(A1, A1[:, 1:dep]), hcat(G1, G1[:, 1:dep]))
                b = A * T.(1:(n + dep))
                c = A' * ones(T, p) - G' * ones(T, n)
                cones = Cone{T}[Cones.Nonnegative{T}(n)]
                model = Hypatia.Models.Model{T}(c, A, b, G, zeros(T, n), cones)
                solver = Solvers.Solver{T}(;
                    verbose = false,
                    iter_limit = 0,
                    reduce = false,
                    rescale = false,
                    use_dense_model = false,
                    syssolver = syssolver{T}(),
                )
                Solvers.load(solver, model)
                Solvers.solve(solver)
                if modified
                    Solvers.modify_b(solver, 2 * b)
                    Solvers.solve(solver)
                end
                (point, model) = (solver.point, solver.model)
                AG = Matrix(vcat(model.A, model.G))
                @test point.x ≈ AG \ vcat(model.b, model.h - point.s)
            end
        end
    end

    @testset "setup defaults and repeated setup" begin
        T = Float64
        # the defaults depend on the current system solver, and given values are kept
        (c, A, b, G, h) = (T[0, 1], sparse(T[1 0]), T[1], sparse(T[0 -1]), T[0])
        model = Hypatia.Models.Model{T}(c, A, b, G, h, Cone{T}[Cones.Nonnegative{T}(1)])
        solver = Solvers.Solver{T}(verbose = false)
        symindef = Solvers.SymIndefDenseSystemSolver{T}()
        for (option, value, reduced, is_dense) in (
            (:syssolver, solver.syssolver, true, true),
            (:syssolver, symindef, false, false),
            (:use_dense_model, true, false, true),
            (:syssolver, Solvers.QRCholDenseSystemSolver{T}(), true, true),
            (:reduce, false, false, true),
            (:use_dense_model, false, false, false),
            (:use_dense_model, nothing, false, true),
            (:reduce, nothing, true, true),
        )
            setproperty!(solver, option, value)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test solver.config.reduce == iszero(solver.model.p) == reduced
            @test isnothing(solver.reduction) == !reduced
            @test solver.config.use_dense_model == (solver.model.G isa Matrix) == is_dense
        end
        @test isnothing(solver.reduce) && isnothing(solver.use_dense_model)

        # a solve that reuses the setup starts from the same state as the first solve
        cones = Cone{T}[Cones.EpiNormEucl{T}(3)]
        (A, b) = (T[1 1 1], T[4])
        model = Hypatia.Models.Model{T}(T[4, 2, 1], A, b, -one(T) * I, zeros(T, 3), cones)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test solver.reuse_setup
        (iters, obj) = (Solvers.get_num_iters(solver), Solvers.get_primal_obj(solver))
        Solvers.modify_b(solver, b)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_num_iters(solver) == iters
        @test Solvers.get_primal_obj(solver) == obj

        # a system solver of the user does not reuse the setup
        syssolver = InaccurateSystemSolver{T}(
            Solvers.SymIndefDenseSystemSolver{T}(),
            (_, _) -> nothing,
        )
        solver = Solvers.Solver{T}(; verbose = false, syssolver)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test !solver.reuse_setup
        Solvers.modify_b(solver, 2 * b)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 2 * obj rtol = 1e-6

        # after modifying b, the start is that of a new setup, also if the preprocessing reorders
        # the equalities
        G = Matrix{T}(-I, 2, 2)
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        for (G, syssolver_type, y_keep_idxs) in (
            (G, Solvers.SymIndefDenseSystemSolver, [2, 1]),
            (LinearMaps.LinearMap(G), Solvers.SymIndefIndirectSystemSolver, [1, 2]),
        )
            starts = map((T[1, 4], T[1, 2])) do b
                (c, A, h) = (zeros(T, 2), T[1 0; 0 2], ones(T, 2))
                model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
                # the rescaling depends on b
                options = (; verbose = false, iter_limit = 0, rescale = false)
                solver =
                    Solvers.Solver{T}(; options..., syssolver = syssolver_type{T}())
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test solver.reuse_setup && solver.y_keep_idxs == y_keep_idxs
                if b != T[1, 4]
                    Solvers.modify_b(solver, T[1, 4])
                    Solvers.solve(solver)
                end
                return Solvers.get_x(solver)
            end
            @test starts[1] ≈ starts[2]
        end
    end

    @testset "modifying entries of vectors that are shared" begin
        # minimize x subject to x = 1 and x ≥ 1
        T = Float64
        (v, w) = (T[1], T[-1])
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(v, T[1;;], v, T[-1;;], w, cones)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.modify_b(solver, [1], T[2])
        Solvers.modify_h(solver, [1], T[0])
        Solvers.modify_obj_offset(solver, T(1))
        Solvers.solve(solver)
        @test Solvers.get_primal_obj(solver) ≈ 3
        for modify in (Solvers.modify_c, Solvers.modify_b)
            modify(solver, v)
            modify(solver, [1], T[4])
        end
        Solvers.modify_h(solver, w)
        Solvers.modify_h(solver, [1], T[0])
        Solvers.solve(solver)
        @test Solvers.get_primal_obj(solver) ≈ 17
        @test (v, w) == (T[1], T[-1])
        @test (model.c, model.b, model.h, model.obj_offset) == (T[1], T[1], T[-1], 0)
    end

    @testset "certificate after modifying a reduced model" begin
        # minimize x₂ subject to x₁ = 1 and x₂ ≥ 0, then maximize x₂
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[0, 1], T[1 0], T[1], T[0 -1], T[0], cones)
        solver = Solvers.Solver{T}(verbose = false, reduce = true)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_x(solver) ≈ T[1, 0] atol = 1e-6
        Solvers.modify_c(solver, T[0, -1])
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.DualInfeasible
        # x₁ is zero in the certificate
        x = Solvers.get_x(solver)
        @test x[2] > 0
        @test abs(x[1]) < 1e-6 * x[2]
    end

    @testset "modify and solve after an interrupted setup" begin
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1;;], T[0], cones)
        solver = Solvers.Solver{T}(verbose = false, syssolver = FailingSystemSolver{T}())
        Solvers.load(solver, model)
        @test_throws "load failed" Solvers.solve(solver)
        # the setup is repeated, not reused
        Solvers.modify_h(solver, T[-1])
        @test_throws "load failed" Solvers.solve(solver)
    end

    @testset "consistency check with large data" begin
        # x₁ is fixed to 1 and x₂ is free with zero cost
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        (A, b, c) = (T[2401 0], T[2401], T[2.0 ^ 28, 0])
        model = Hypatia.Models.Model{T}(c, A, b, zeros(T, 1, 2), T[1], cones)
        for reduce in (false, true)
            solver = Solvers.Solver{T}(; verbose = false, reduce = reduce)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 2.0^28
        end
    end

    @testset "consistency check with nearly parallel equalities" begin
        # the solution of the first two equalities is about 10⁶, so it has large rounding errors,
        # and the last two equalities are x₃ = 1 and x₃ = 1 or 2
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        A = T[1 1 0; 1 1+1e-6 0; 0 0 1; 0 0 1]
        for (b_last, primal_status, dual_status) in (
                (1, Solvers.Optimal, Solvers.Optimal),
                (2, Solvers.PrimalInfeasible, Solvers.DualInfeasible),
            ),
            reduce in (false, true)

            b = T[1, 2, 1, b_last]
            for (c, A, b, status) in (
                (zeros(T, 3), A, b, primal_status),
                (b, Matrix(A'), zeros(T, 3), dual_status),
            )
                G = zeros(T, 1, length(c))
                model = Hypatia.Models.Model{T}(c, A, b, G, T[1], cones)
                solver = Solvers.Solver{T}(; verbose = false, reduce = reduce)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == status
            end
        end
    end

    @testset "numbers of independent equalities, $T" for T in all_reals
        # the last primal or dual equality is the sum of two others, up to a distance relative to
        # their size. Small and large entries are not rescaled. In the dual case with `reduce`, one
        # variable is left, and if `distance` is zero, its coefficients are rounding errors relative
        # to G
        M = T[cospi(T(i^2 * j) / 7 + T(i * j) / 5) for i in 1:12, j in 1:5]
        for scale in (eps(T), inv(eps(T))),
            distance in (zero(T), 10^5 * eps(T)),
            is_dual in (false, true),
            type in (Matrix, sparse),
            reduce in (false, true)

            (A, G) = (M[1:4, :], M[5:12, :])
            if is_dual
                foreach(N -> N[:, 5] = N[:, 1] + N[:, 2] + distance * N[:, 5], (A, G))
            else
                A[4, :] = A[1, :] + A[2, :] + distance * A[4, :]
            end
            (A, G) = (type(scale * A), type(scale * G))
            (c, b) = (-A' * ones(T, 4) - G' * ones(T, 8), A * ones(T, 5))
            cones = Cone{T}[Cones.Nonnegative{T}(8)]
            model = Hypatia.Models.Model{T}(c, A, b, G, ones(T, 8), cones)
            syssolver = Solvers.QRCholDenseSystemSolver{T}()
            options = (; syssolver, reduce, rescale = false, use_dense_model = false)
            solver = Solvers.Solver{T}(; default_options..., options..., iter_limit = 0)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            (num_y, num_x) = length.((solver.y_keep_idxs, solver.x_keep_idxs))
            reduce && (num_x += num_y) # the variables that were eliminated
            num_dependent = Int(iszero(distance))
            @test num_y == (is_dual ? 4 : 4 - num_dependent)
            @test num_x == (is_dual ? 5 - num_dependent : 5)
        end

        # large entries of an eliminated equality do not matter for the dual equalities
        (A, G) = (T[inv(eps(T)) 0 0], T[0 1 0; 0 0 1])
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        model = Hypatia.Models.Model{T}(zeros(T, 3), A, T[0], G, ones(T, 2), cones)
        options = (; reduce = true, rescale = false, iter_limit = 0)
        solver = Solvers.Solver{T}(; default_options..., options...)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test length(solver.x_keep_idxs) == 2
    end

    @testset "queries without a result" begin
        T = Float64
        solver = Solvers.Solver{T}(verbose = false)
        function test_no_result(status)
            @test Solvers.get_status(solver) == status
            @test !Solvers.has_result(solver)
            @test isnan(Solvers.get_primal_obj(solver))
            @test isnan(Solvers.get_dual_obj(solver))
            message = "no result for the current model (status $status)"
            for query in (Solvers.get_x, Solvers.get_y, Solvers.get_z, Solvers.get_s)
                @test_throws message query(solver)
            end
        end
        function test_no_solve(status)
            test_no_result(status)
            @test iszero(Solvers.get_num_iters(solver))
            @test iszero(Solvers.get_solve_time(solver))
        end
        test_no_solve(Solvers.NotLoaded)

        # minimize x subject to x ≥ 0, x = 1 and x = b₂
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[1], T[1; 1;;], T[1, 1], T[-1;;], T[0], cones)
        function solve_consistent()
            Solvers.solve(solver)
            @test Solvers.has_result(solver)
            @test Solvers.get_x(solver) ≈ T[1]
        end
        Solvers.load(solver, model)
        test_no_solve(Solvers.Loaded)
        solve_consistent()
        # an old result is not returned for modified data
        for modify in (
            () -> Solvers.modify_c(solver, T[2]),
            () -> Solvers.modify_c(solver, [1], T[2]),
            () -> Solvers.modify_b(solver, T[1, 1]),
            () -> Solvers.modify_b(solver, [2], T[1]),
            () -> Solvers.modify_h(solver, T[1]),
            () -> Solvers.modify_h(solver, [1], T[1]),
            () -> Solvers.modify_obj_offset(solver, T(1)),
        )
            modify()
            test_no_solve(Solvers.Modified)
            solve_consistent()
        end
        # a modification that fails keeps the result
        @test_throws DimensionMismatch Solvers.modify_c(solver, T[])
        @test_throws BoundsError Solvers.modify_h(solver, [2], T[0])
        @test Solvers.get_x(solver) ≈ T[1]

        # an exception in a step, and a failed step to a point whose tau is not positive
        Solvers.modify_h(solver, T[1])
        solver.stepper = StubStepper{T}(solver -> error("step failed"))
        @test_throws "step failed" Solvers.solve(solver)
        test_no_result(Solvers.SolveCalled)
        for tau in (0, -1), return_val in (false, true)
            Solvers.modify_h(solver, T[1])
            solver.stepper = StubStepper{T}() do solver
                # for tau = -1, this is the solution after the division by tau
                solver.point.vec .= 0
                solver.point.s .= tau
                solver.point.tau[] = tau
                return return_val
            end
            Solvers.solve(solver)
            test_no_result(Solvers.NumericalFailure)
        end

        # contradictory equalities have a certificate, which is found in the setup
        Solvers.modify_b(solver, T[1, 2])
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.PrimalInfeasible
        @test iszero(Solvers.get_num_iters(solver))
        (y, dual_obj) = (Solvers.get_y(solver), Solvers.get_dual_obj(solver))
        @test dual_obj > 0
        @test y ≈ dual_obj * [1, -1]
        Solvers.load(solver, model)
        test_no_solve(Solvers.Loaded)
    end

    @testset "failed step that changes a nearly optimal iterate" begin
        # minimize x subject to x ≥ 1
        T = Float64
        for new_x in (1, 2)
            stepper = StubStepper{T}() do solver
                point = solver.point
                if solver.num_iters == 1
                    point.x .= new_x
                    return false
                end
                point.vec .= 1
                point.s .= point.kap .= 1e-6
                return true
            end
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            (c, A, b, G, h) = (T[1], zeros(T, 0, 1), T[], T[-1;;], T[-1])
            solver = Solvers.Solver{T}(; verbose = false, rescale = false, stepper)
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, h, cones))
            Solvers.solve(solver)
            status = (new_x == 1 ? Solvers.NearOptimal : Solvers.NumericalFailure)
            @test Solvers.get_status(solver) == status
        end
    end

    @testset "stop if no status gets closer, $T" for T in all_reals
        # minimize x subject to G x + s = h and s ≥ 0, with a function that sets the iterates
        function solve_points(set_point, G, h; tols...)
            stepper = StubStepper{T}() do solver
                solver.point.vec .= 1
                set_point(solver.point, solver.num_iters + 1)
                return true
            end
            cones = Cone{T}[Cones.Nonnegative{T}(length(h))]
            (c, A, b) = (T[1], zeros(T, 0, 1), T[])
            options = (; near_factor = 1, rescale = false, stepper)
            solver = Solvers.Solver{T}(; verbose = false, options..., tols...)
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, h, cones))
            Solvers.solve(solver)
            return (Solvers.get_status(solver), Solvers.get_num_iters(solver))
        end
        # for x ≥ 1, with the solution except for s, kappa and z
        function solve_with(get_s, get_kap = get_s, get_z = i -> 1; tols...)
            return solve_points(T[-1;;], T[-1]; tols...) do point, i
                point.s .= get_s(i)
                point.kap .= get_kap(i)
                return point.z .= get_z(i)
            end
        end

        # the solution gets closer very slowly, or not at all in nine iterations
        for (num_iters, factor) in ((100, 0.9999), (11, 1))
            result = solve_with(i -> i < num_iters ? T(factor)^i / 2 : eps(T))
            @test result == (Solvers.Optimal, num_iters)
        end
        # it is never closer than in the first iteration: at the same distance, which is larger than
        # at the initial point, or alternately at this and at a larger one, or with a smaller kappa
        half(i) = T(0.5)
        for functions in ((i -> 2,), (i -> isodd(i) ? 0.5 : 0.75,), (half, i -> half(i)^i))
            @test solve_with(functions...) == (Solvers.SlowProgress, 11)
        end
        # the gap 1 - z/2 gets smaller, but the residual of s has a larger ratio, which does not
        get_z(i) = 1 - inv(T(20 * i))
        tols = (; tol_feas = T(0.001), tol_rel_opt = T(0.01), tol_abs_opt = T(0.01))
        @test solve_with(half, half, get_z; tols...) == (Solvers.SlowProgress, 11)
        # for 0 ≤ x ≤ 2^12, with residuals of zero and objective values r and -r: the gap 2 r is
        # halved in each iteration, but relative to max(1, r) only after 12 iterations
        result =
            solve_points(T[-1; 1;;], T[0, 2 ^ 12]; tols..., tol_feas = zero(T)) do point, i
                r = T(2)^(12 - i)
                point.x .= r
                point.s .= (r, 2^12 - r)
                return point.z .= (1 + r / 2^12, r / 2^12)
            end
        @test result == (Solvers.Optimal, 20)
    end

    @testset "invalid options" begin
        T = Float64
        syssolver = Solvers.QRCholDenseSystemSolver{T}()
        for (options, message) in (
            (
                (; preprocess = false, syssolver),
                "system solvers require `preprocess = true`",
            ),
            ((; preprocess = false, reduce = true), "`reduce = true` requires"),
            (
                (; reduce = true, syssolver = Solvers.SymIndefIndirectSystemSolver{T}()),
                "`reduce = true` factorizes `A`",
            ),
            ((; near_factor = 0.5), "`near_factor` is 0.5"),
            ((; tol_feas = -1), "`tol_feas` is -1.0"),
            ((; init_tol_qr = NaN), "`init_tol_qr` is NaN"),
        )
            @test_throws message Solvers.Solver{T}(; options...)
        end
    end

    @testset "sizes of the data" begin
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1), Cones.EpiNormEucl{T}(2)]
        (c, A, b, G, h) = (ones(T, 2), ones(T, 1, 2), T[1], ones(T, 3, 2), ones(T, 3))
        for (data, message) in (
            ((c, A', b, G, h), "`A` has size (2, 1) but `b` has length 1 and `c` has"),
            ((c, I, b, G, h), "`A` has size (2, 2) but `b` has length 1 and `c` has"),
            ((c, A, b, sparse(G'), h), "`G` has size (2, 3) but `h` has length 3"),
            ((c, A, b, -I, h), "`G` has size (2, 2) but `h` has length 3"),
            ((c, A, b, ones(T, 4, 2), ones(T, 4)), "cones sum to 3 but `h` has length 4"),
        )
            err = @test_throws DimensionMismatch Hypatia.Models.Model{T}(data..., cones)
            @test occursin(message, err.value.msg)
        end
    end

    @testset "types of A and G, $T" for T in all_reals
        # a solve works with a Matrix{T}, or with a SparseMatrixCSC{T, Int} without stored zeros
        cones = Cone{T}[Cones.Nonnegative{T}(3)]
        for x in T[2, 0, NaN, Inf], (i, j) in ((1, 1), (1, 2), (3, 3))
            M = T[1 2 0; 2 3 4; 0 4 5]
            M[i, j] = M[j, i] = x
            M_sp = sparse(M)
            wrappers = (identity, adjoint, Symmetric, UpperTriangular, M -> view(M, :, 1:3))
            banded = (
                Diagonal(M),
                Diagonal(view(M, :, 1)),
                Bidiagonal(M, :U),
                Bidiagonal(M, :L),
                Tridiagonal(M),
                SymTridiagonal(diag(M), diag(M, 1)),
            )
            for (matrices, type) in (
                    ((big.(M), view(cat(M, M; dims = 3), :, :, 1)), Matrix{T}),
                    ((f(M) for f in wrappers), Matrix{T}),
                    ((big.(M_sp), (f(M_sp) for f in wrappers)...), SparseMatrixCSC{T, Int}),
                    ((SparseMatrixCSC{T, Int32}(M_sp), banded...), SparseMatrixCSC{T, Int}),
                    ((x * I,), SparseMatrixCSC{T, Int}),
                ),
                G in matrices

                (c, A, h) = (ones(T, 3), zeros(T, 0, 3), ones(T, 3))
                model = Hypatia.Models.Model{T}(c, A, T[], G, h, cones)
                Hypatia.Models.convert_matrices!(model, false)
                Hypatia.Models.convert_entries!(model)
                @test model.G isa type
                @test isequal(Matrix(model.G), Matrix{T}(G isa UniformScaling ? G(3) : G))
                @test !issparse(model.G) || nnz(model.G) == count(!iszero, model.G)
                names = Hypatia.Models.nonfinite_data(model)
                @test (names == (:G,)) == any(!isfinite, model.G)
            end
        end
    end

    @testset "NaN or infinite data, $T" for T in all_reals
        # minimize x₁ + 2x₂ subject to x₁ + x₂ = 1 and x ≥ 0
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        data = (; c = T[1, 2], A = T[1 1], b = T[1], G = T[-1 0; 0 -1], h = T[0, 0])
        function load_model(options; obj_offset = zero(T), new_data...)
            (; c, A, b, G, h) = merge(data, new_data)
            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones; obj_offset)
            solver = Solvers.Solver{T}(; verbose = false, options...)
            Solvers.load(solver, model)
            return solver
        end
        # `names` are the data with NaN or infinite entries after the setup
        function test_solve(solver, names)
            Solvers.solve(solver)
            is_good = isempty(names)
            status = (is_good ? Solvers.Optimal : Solvers.NonfiniteData)
            @test Solvers.get_status(solver) == status
            @test Hypatia.Models.nonfinite_data(solver.model) == names
            @test Solvers.has_result(solver) == is_good
            return
        end

        sparse_options = (;
            use_dense_model = false,
            reduce = false,
            syssolver = Solvers.SymIndefDenseSystemSolver{T}(),
        )
        for options in ((;), (; rescale = false), sparse_options),
            x in T[NaN, Inf, -Inf],
            new_data in (
                (; c = T[1, x]),
                (; b = T[x]),
                (; h = T[x, 0]),
                (; obj_offset = x),
                (; A = T[1 x]),
                (; A = sparse(T[1 x])),
                (; A = T[1, x]'),
                (; G = T[-1 0; x -1]),
                (; G = sparse(T[-1 0; x -1])'),
                (; G = Diagonal(T[-1, x])),
                (; G = x * I),
                (; c = T[x, 1], G = T[-1 0; x -1]),
            )

            test_solve(load_model(options; new_data...), keys(new_data))
        end

        # linear operators that are converted to matrices
        test_solve(load_model((;); A = LinearMaps.LinearMap(T[NaN 1])), (:A,))
        test_solve(load_model((;); G = LinearMaps.LinearMap(T[-1 0; Inf -1])), (:G,))

        # entries that are too large for T, unless rescaling makes them small enough
        M = 2 * big(floatmax(T)) # infinite if T is BigFloat, which has no wider type
        for new_data in (T == BigFloat ? () : ((; A = [M M]), (; G = -M * I)))
            test_solve(load_model((; rescale = false); new_data...), keys(new_data))
            square_data = map(X -> M * X, new_data)
            test_solve(load_model((;); square_data...), keys(new_data))
        end

        # modified data, which can become too large when they are rescaled
        small = (; c = T[1, 1e-4], A = T[1 1e-4], G = T[-1 0; 0 -1e-4])
        solver = load_model((;); small...)
        test_solve(solver, ())
        for (modify, name, bad, good) in (
            (Solvers.modify_c, :c, T[1, NaN], small.c),
            (Solvers.modify_c, :c, T[1, floatmax(T)], small.c),
            (Solvers.modify_b, :b, T[Inf], T[1]),
            (Solvers.modify_h, :h, T[NaN, 0], T[0, 0]),
            (Solvers.modify_obj_offset, :obj_offset, T(NaN), T(0)),
        )
            @test solver.reuse_setup
            modify(solver, bad)
            test_solve(solver, (name,))
            modify(solver, good)
            test_solve(solver, ())
        end
    end

    @testset "vectors of any real type" begin
        # minimize x₁ + 2x₂ + 3 subject to x₁ + x₂ = 1 and x ≥ 0
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        model =
            Hypatia.Models.Model{T}(1:2, [1 1], [1], -I, spzeros(2), cones, obj_offset = 3)
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_primal_obj(solver) ≈ 4 atol = 1e-6
        # minimize 2x₁ + 3x₂ + 1 subject to x₁ + x₂ = 2 and x ≥ (0, 1)
        Solvers.modify_c(solver, 2:3)
        Solvers.modify_b(solver, [1], [2])
        # indices that do not start at 1
        Solvers.modify_h(solver, view([5, 0, -1], Base.IdentityUnitRange(2:3)))
        Solvers.modify_obj_offset(solver, 1)
        Solvers.solve(solver)
        @test Solvers.get_primal_obj(solver) ≈ 6 atol = 1e-6

        # nothing is modified if there is an error
        @test_throws DimensionMismatch Solvers.modify_b(solver, T[])
        @test_throws DimensionMismatch Solvers.modify_h(solver, [2], [1, 0])
        @test_throws BoundsError Solvers.modify_h(solver, [2, 3], [1, 0])
        @test_throws MethodError Solvers.modify_c(solver, Real[1, NoFloatReal()])
        orig_model = solver.orig_model
        @test orig_model.c == 2:3 && orig_model.b == [2] && orig_model.h == [0, -1]
        @test Solvers.get_status(solver) == Solvers.Optimal
    end

    @testset "equalities without variables" begin
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        for A in (zeros(T, 2, 0), spzeros(T, 2, 0)), reduce in (false, true)
            model =
                Hypatia.Models.Model{T}(T[], A, zeros(T, 2), zeros(T, 1, 0), T[1], cones)
            use_dense_model = A isa Matrix
            solver = Solvers.Solver{T}(; verbose = false, reduce, use_dense_model)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test isempty(Solvers.get_x(solver))
            @test Solvers.get_y(solver) == zeros(T, 2)
        end
    end

    @testset "absolute gap of the solution, not of the scaled point" begin
        T = Float64
        for scale in (1e4, 1e8)
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(
                [scale],
                zeros(T, 0, 1),
                T[],
                T[-1;;],
                [-inv(scale)],
                cones,
            )
            solver = Solvers.Solver{T}(verbose = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1 atol = 1e-7
        end
    end

    @testset "repeated cone object" begin
        T = Float64
        cones = fill(Cones.Nonnegative{T}(1), 2)
        model =
            Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1; 1;;], T[-1, 2], cones)
        @test model.cones[1] !== model.cones[2]
        solver = Solvers.Solver{T}(verbose = false)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 1 atol = 1e-7
    end

    @testset "sparse symmetric factorization of the user, $T" for T in (Float32, Float64)
        # min -x - 2y : x + y <= 4, 3x + y <= 6, x >= 0, y >= 0
        cones = Cone{T}[Cones.Nonnegative{T}(4)]
        G = sparse(T[1 1; 3 1; -1 0; 0 -1])
        model =
            Hypatia.Models.Model{T}(T[-1, -2], zeros(T, 0, 2), T[], G, T[4, 6, 0, 0], cones)
        fact_cache = BunchKaufmanCache{T}()
        syssolver = Solvers.SymIndefSparseSystemSolver{T}(; fact_cache)
        solver = Solvers.Solver{T}(; verbose = false, syssolver)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ -8 rtol = sqrt(eps(T))
    end

    if Hypatia.USE_GPL_LIBS
        @testset "shifts of a sparse matrix" begin
            T = Float64
            unit = sqrt(eps(T))
            (x, y, z) = (1:3, 4:4, 5:14)
            # the last variable and all rows of the second cone have no entries
            A = sparse(T[2 -1 0])
            G = sparse([1, 7, 5, 6, 8], [1, 1, 2, 2, 2], T[1, 1e6, 1e-6, -2, 3], 10, 3)
            cones = Cone{T}[
                Cones.Nonnegative{T}(1),
                Cones.EpiNormEucl{T}(3),
                Cones.EpiNormEucl{T}(6),
            ]
            # the last cone has added rows
            @test Solvers.is_split.(cones) == [false, false, true]
            model =
                Hypatia.Models.Model{T}(zeros(T, 3), A, zeros(T, 1), G, zeros(T, 10), cones)
            points = [T[0.5], T[2.0 ^ 15, 2.0 ^ 15 - 2.0 ^ -15, 0], T[4, 1, 2, 0, 1, 0]]

            function load_points(solver)
                Solvers.load(solver, model)
                for (cone, point) in zip(cones, points)
                    Cones.setup_data!(cone)
                    Cones.load_point(cone, point)
                    Cones.reset_data(cone)
                    @test Cones.is_feas(cone)
                    Cones.grad(cone)
                end
                Solvers.update(solver, model)
                return diag(solver.lhs)
            end
            # a factorization with pivots only has shifts in place of zeros
            pivoting = load_points(Solvers.Sparse{T}(; fact_cache = BunchKaufmanCache{T}()))
            @test pivoting[1:4] == unit * [1, 1, 1, -1]
            @test pivoting[5:8] == -reduce(vcat, diag.(Cones.inv_hess.(cones[1:2])))
            solver = Solvers.Sparse{T}()
            shifted = load_points(solver)
            # absolute sums of the rows, 1 for an empty row
            x_sums = [3 + 1e6, 1 + 1e-6 + 2 + 3, 1]
            z_sums = [1, 1, 1, 1, 1e-6, 2, 1e6, 3, 1, 1]
            @test shifted[x] == unit * x_sums
            @test shifted[y] == [-unit * 3]
            for (j, sum_j) in zip(z, z_sums)
                @test shifted[j] == pivoting[j] - (unit * sum_j + eps(T) * abs(pivoting[j]))
            end
            @test shifted[15:end] == pivoting[15:end] == [1, -1]

            # the block of the second cone is singular because of rounding
            block = Matrix(Symmetric(Cones.inv_hess(cones[2]), :U))
            @test block[1, 1] == block[1, 2] == block[2, 2]
            @test Solvers.factorize_lhs(solver, model)
            fact = solver.fact_cache.cholmod
            pivots = invpermute!(diag(fact), fact.p)
            @test all(>(0), pivots[[x; 15]]) && all(<(0), pivots[[y; z; 16]])
        end

        @testset "errors of a sparse factorization without pivots" begin
            T = Float64
            # many independent models with 4 variables and 6 parallel inequalities
            G = blockdiag(
                [sparse([inv(i) * sqrt(j + k) for i in 1:6, j in 1:4]) for k in 1:40]...,
            )
            (q, n) = size(G)
            # the same data, one row that is large, and large or small units
            one_row = Diagonal([i == 100 ? 1e6 : 1.0 for i in 1:q])
            for D in (I, one_row, 1e6 * I, 1e-6 * I), s in (1e-8, 1e-3, 1.0)
                cones = Cone{T}[Cones.Nonnegative{T}(q)]
                model = Hypatia.Models.Model{T}(
                    zeros(T, n),
                    zeros(T, 0, n),
                    T[],
                    sparse(D * G),
                    zeros(T, q),
                    cones,
                )
                solver = Solvers.Sparse{T}()
                Solvers.load(solver, model)
                Cones.setup_data!(cones[1])
                Cones.load_point(cones[1], fill(T(s), q))
                Cones.reset_data(cones[1])
                @test Cones.is_feas(cones[1])
                Cones.grad(cones[1])
                Solvers.update(solver, model)
                @test Solvers.factorize_lhs(solver, model)
                fact = solver.fact_cache.cholmod
                pivots = invpermute!(diag(fact), fact.p)
                @test all(>=(0.5), pivots[1:n] ./ solver.shifts[1:n])
                @test all(<=(-0.5), pivots[(n + 1):end] ./ solver.shifts[(n + 1):end])
            end
        end

        @testset "equations of the cones for a factorization with shifts" begin
            # the Hessian of the first cone is large, so a small error of s is large in its equation
            T = Float64
            cones = Cone{T}[
                Cones.Nonnegative{T}(3),
                Cones.EpiNormEucl{T}(3),
                Cones.HypoPerLog{T}(3, use_dual = true),
            ]
            G = sparse(T[cos(i * j) for i in 1:9, j in 1:4])
            model = Hypatia.Models.Model{T}(
                ones(T, 4),
                ones(T, 1, 4),
                ones(T, 1),
                G,
                ones(T, 9),
                cones,
            )
            syssolver = Solvers.SymIndefSparseSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, iter_limit = 0, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            for (cone, scale) in zip(solver.model.cones, (1e-6, 1e-3, 1))
                Cones.load_point(cone, scale * Cones.set_initial_point!(zeros(T, 3), cone))
                Cones.reset_data(cone)
                @test Cones.is_feas(cone)
                Cones.grad(cone)
            end
            @test Solvers.update_lhs(syssolver, solver)
            rhs = Solvers.Point(solver.model)
            rhs.vec .= sin.(eachindex(rhs.vec))
            dir = solver.stepper.dir
            Solvers.solve_system(syssolver, solver, dir, rhs)
            res = Solvers.apply_lhs(solver.stepper, solver).s - rhs.s
            @test norm(res) < 1e-10 * norm(dir.vec)
        end

        @testset "failed sparse factorization" begin
            T = Float64
            cache = Hypatia.CHOLMODSymCache{T}()
            for (pivot, is_success) in ((0, false), (-1, true), (0, false), (-1, true))
                A = sparse([1, 2], [1, 2], T[1, pivot])
                @test Hypatia.update_fact(cache, A) == is_success
            end

            G = sparse(T[1 1; 3 1; -1 0; 0 -1])
            (c, A, b, h) = (T[-1, -2], zeros(T, 0, 2), T[], T[4, 6, 0, 0])
            cones = Cone{T}[Cones.Nonnegative{T}(4)]
            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
            for x in (0, NaN)
                syssolver = Solvers.SymIndefSparseSystemSolver{T}()
                solver = Solvers.Solver{T}(; verbose = false, syssolver)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == Solvers.Optimal
                # the columns of the variables are not set again for a modified model
                Solvers.modify_c(solver, 2 * c)
                @test solver.reuse_setup
                (; lhs) = syssolver.block_solver
                lhs.nzval[1:(lhs.colptr[3] - 1)] .= x
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == Solvers.NumericalFailure
            end
        end

        @testset "shifts of a modified model" begin
            T = Float64
            G = sparse(T[1 1; 3 1; -1 0; 0 -1])
            (c, A, b, h) = (T[-1, -2], zeros(T, 0, 2), T[], T[4, 6, 0, 0])
            get_model(G) =
                Hypatia.Models.Model{T}(c, A, b, G, h, Cone{T}[Cones.Nonnegative{T}(4)])
            syssolver = Solvers.SymIndefSparseSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, rescale = false, syssolver)
            Solvers.load(solver, get_model(G))
            Solvers.solve(solver)
            x = Solvers.get_x(solver)
            shifts = syssolver.block_solver.shifts
            @test shifts == sqrt(eps(T)) * [5, 3, 2, 4, 1, 1]

            # the shifts depend only on A and G, and a solve does not change them
            for c_new in (-c, c)
                Solvers.modify_c(solver, c_new)
                @test solver.reuse_setup
                Solvers.solve(solver)
                @test syssolver.block_solver.shifts === shifts
            end
            @test Solvers.get_x(solver) == x
            Solvers.load(solver, get_model(2 * G))
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test syssolver.block_solver.shifts == 2 * shifts
        end

        @testset "large sparse models with tight tolerances" begin
            # concave regression: the distance of values on d / 2 points to d observations
            T = Float64
            d = 2000
            m = div(d, 2)
            for (cone, h_cone, spread) in (
                (Cones.EpiNormEucl{T}(1 + d), T[0], 0.7),
                (Cones.EpiPerSquare{T}(2 + d), T[0, 1], 0.4),
            )
                points = [round(Int, m / 2 * (1 + spread * cos(2i) * cos(i))) for i in 1:d]
                b = [1 - (2 * points[i] / m - 1)^2 + cos(3i) / 10 for i in 1:d]
                second_diffs = spdiagm(
                    m - 2,
                    m,
                    0 => ones(T, m - 2),
                    1 => fill(T(-2), m - 2),
                    2 => ones(T, m - 2),
                )
                G = [
                    sparse([1], [1], T[-1], length(h_cone), 1 + m)
                    spzeros(T, d) -sparse(1:d, points, one(T), d, m)
                    spzeros(T, m) -sparse(one(T) * I, m, m)
                    spzeros(T, m - 2) second_diffs
                ]
                model = Hypatia.Models.Model{T}(
                    [one(T); zeros(T, m)],
                    zeros(T, 0, 1 + m),
                    T[],
                    G,
                    [h_cone; -b; zeros(T, 2m - 2)],
                    Cone{T}[cone, Cones.Nonnegative{T}(2m - 2)],
                )
                solver = Solvers.Solver{T}(;
                    verbose = false,
                    tol_rel_opt = 1e-10,
                    tol_abs_opt = 1e-18,
                    tol_feas = 1e-10,
                )
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test solver.config.syssolver isa Solvers.SymIndefSparseSystemSolver{T}
                @test Solvers.get_status(solver) == Solvers.Optimal
            end
        end

        @testset "copy of a solver with a sparse factorization" begin
            # the factorization of a copy is not freed with the original
            T = Float64
            G = sparse(-one(T) * I, 3, 3)
            cones = Cone{T}[Cones.Nonnegative{T}(3)]
            model = Hypatia.Models.Model{T}(
                ones(T, 3),
                ones(T, 1, 3),
                T[6],
                G,
                zeros(T, 3),
                cones,
            )
            syssolver = Solvers.SymIndefSparseSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            solver2 = deepcopy(solver)
            (cache, cache2) =
                map(s -> s.syssolver.block_solver.fact_cache, (solver, solver2))
            @test cache.analyzed && !cache2.analyzed
            @test Solvers.get_x(solver2) == Solvers.get_x(solver)
            Solvers.modify_c(solver2, T[1, 2, 3])
            Solvers.solve(solver2)
            @test Solvers.get_status(solver2) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver2) ≈ 6 atol = 1e-6
        end
    end

    @testset "UniformScaling and LinearMap data" begin
        T = Float64
        (c, b, h) = (T[2, 1], T[1], zeros(T, 2))
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        (A_op, G_op) = LinearMaps.LinearMap.((T[1 1], Matrix{T}(-I, 2, 2)))
        syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
        indirect = (; syssolver)
        for (A, b, G, opt_val) in (
                (I, T[1, 2], -I, 4),
                (T[1 1], T[1], -I, 1),
                (T[1 1], T[1], G_op, 1),
                (A_op, T[1], T[-1 0; 0 -1], 1),
                (A_op, T[1], G_op, 1),
                (zeros(T, 0, 2), T[], G_op, 0),
            ),
            rescale in (false, true),
            options in ((;), indirect)

            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
            solver = Solvers.Solver{T}(; verbose = false, rescale, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ opt_val atol = 1e-6
            isempty(options) && @test solver.used_rescaling == rescale

            # solve again after modifying the model
            Solvers.modify_h(solver, T[1, 1])
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            shift = (A === I ? 0 : isempty(b) ? 3 : 1)
            @test Solvers.get_primal_obj(solver) ≈ opt_val - shift atol = 1e-6
        end

        # options that need matrices, which an operator is converted to by use_dense_model
        for (A, G, options) in (
            (T[1 1], G_op, (; syssolver = Solvers.SymIndefDenseSystemSolver{T}())),
            (T[1 1], G_op, (; use_dense_model = false)),
        )
            solver = Solvers.Solver{T}(; verbose = false, options...)
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, h, cones))
            @test_throws "requires `use_dense_model = true`" Solvers.solve(solver)
            # the option can be corrected without loading the model again
            solver.use_dense_model = true
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
        end

        # dependent equalities with an operator G
        for (b, status) in ((T[1, 2], Solvers.Optimal), (T[1, 3], Solvers.PrimalInfeasible))
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            model = Hypatia.Models.Model{T}(c, T[1 1; 2 2], b, G_op, h, cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
            status == Solvers.Optimal && continue
            y = Solvers.get_y(solver)
            @test y ≈ y[1] * [1, -0.5]
            @test Solvers.get_dual_obj(solver) ≈ -dot(b, y) > 0
        end
    end

    @testset "reason for stopping with a near status" begin
        # minimize the norm of x subject to sum(x) = 6
        T = Float64
        cones = Cone{T}[Cones.EpiNormEucl{T}(4)]
        (c, A, G) = (T[1, 0, 0, 0], T[0 1 1 1], -one(T) * I)
        model = Hypatia.Models.Model{T}(c, A, T[6], G, zeros(T, 4), cones)
        for (near_factor, status) in (
            (1, r"IterationLimit after 1 iteration and [0-9.]+ seconds"),
            (
                1e12,
                r"NearOptimal after 1 iteration and [0-9.]+ seconds \(stopped by IterationLimit\)",
            ),
        )
            solver = Solvers.Solver{T}(; iter_limit = 1, near_factor)
            Solvers.load(solver, model)
            @test occursin("status is " * status * "\n", get_log(solver))
        end
    end

    @testset "contradictory equalities with large data" begin
        # after rescaling, the terms of each equality are about one, and so is the contradiction
        T = Float32
        M = T(2)^22
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        unbounded = (T[16, 0, 1], T[1 0 0; 0 M M], T[256, 0])
        infeasible = (T[256, 0], T[1 0; 0 M; 0 M], T[16, 0, 1])
        for ((c, A, b), status) in
            ((unbounded, Solvers.DualInfeasible), (infeasible, Solvers.PrimalInfeasible)),
            options in setup_options(T)

            G = zeros(T, 1, length(c))
            model = Hypatia.Models.Model{T}(c, A, b, G, T[1], cones)
            solver = Solvers.Solver{T}(; verbose = false, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end

        # a contradiction that is less than tol_feas relative to the largest entry of b or c,
        # which a solution may violate, also for equalities that are not dependent
        (c_small, A_small) = (T[4, 0, 1 / 2048], T[1 0 0; 0 1 1])
        # a larger one in equalities with large terms that cancel, or with huge entries
        A = T[1 1 0; 1 1 0; 0 1/1024 0]
        (b, c) = (T[0, 1 / 8, 1], T[0, 0, 1])
        # small ones in equalities with large terms, or next to an unrelated large entry
        A5 = sparse(T[2 0 0; 0 2 0; 1 -1 0; 1 -1 0])
        b5 = T[2.0 ^ 27, 2.0 ^ 27, 0, 1]
        A4 = T[1 1 0 0; 1 1 0 0; 0 1/64 0 0; 0 0 1 0]
        b4 = T[0, 1 / 2048, 1 / 16, 4]
        M = floatmax(T)
        for (c, A, b, G, h, status) in (
                (c_small, A_small, T[16, 0], T[0 0 0], T[1], Solvers.Optimal),
                (T[16, 0], Matrix(A_small'), c_small, T[0 0], T[1], Solvers.Optimal),
                (c, A, b, T[0 0 -1], T[-4096], Solvers.PrimalInfeasible),
                (T[0, 0, 1], A5, b5, T[0 0 -1], T[0], Solvers.Optimal),
                (T[0, 0, 0, 1], A4, b4, T[0 0 0 -1], T[0], Solvers.Optimal),
                (b, zeros(T, 0, 3), T[], Matrix(A'), ones(T, 3), Solvers.DualInfeasible),
                (
                    T[1],
                    ones(T, 2, 1),
                    T[3 * (M / 4), 5 * (M / 8)],
                    T[0;;],
                    T[1],
                    Solvers.PrimalInfeasible,
                ),
            ),
            options in setup_options(T)

            cones = Cone{T}[Cones.Nonnegative{T}(length(h))]
            model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
            solver = Solvers.Solver{T}(;
                verbose = false,
                rescale = false,
                use_dense_model = false,
                options...,
            )
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end
    end

    @testset "removed and eliminated constraints" begin
        # the preprocessing removes the second equality or a column, or it eliminates both
        # equalities, but a solution must satisfy all constraints. Where that needs more than the
        # working precision, the solver may stop without one, but no other claim is right. It can
        # reach the iteration limit, since changes of rounding errors look like progress
        T = Float64
        stopped = (
            Solvers.NearOptimal,
            Solvers.SlowProgress,
            Solvers.NumericalFailure,
            Solvers.IterationLimit,
        )
        A = T[1 0; 1 1e-13]
        A_rot = T[5999999.2 8000000.6; 6000000 8000000]
        for (c, A, b, G, h, opt_val, other_statuses) in (
                # the only solution is (0, 10)
                (T[0, 0], A, T[0, 1e-12], T[0 -1], T[1], 0, ()),
                # minimize x₂, where only the second equality excludes -10⁹
                (T[0, 1], A, T[0, 0], T[0 -1], T[1e9], 0, stopped),
                # minimize -10⁻⁶ x₂ subject to x₁ + 10⁻¹⁶ x₂ ≤ -10⁻⁶ and x₁ ≥ 0
                (
                    T[0, -1e-6],
                    zeros(T, 0, 2),
                    T[],
                    T[1 1e-16; -1 0],
                    T[-1e-6, 0],
                    1e4,
                    stopped,
                ),
                # minimize 2 * 10⁻⁸ x₁ subject to x₁ ≥ -10¹³ and x₂ + x₃ = 0
                (T[2e-8, 0, 0], T[0 1 1], T[0], T[-1e-13 0 0], T[1], -2e5, stopped),
                # c is the second row of A, so the objective value is the second entry of b
                (T[6000000, 8000000], A_rot, T[1e9, 1], T[0 0], T[1], 1, stopped),
                # nothing is removed, but another order of the rows has other rounding errors
                (
                    T[0, -1, -(2.0 ^ -15)],
                    T[1 0 0; 0.5 2.0^-40 0; 0.25 0 0.5],
                    zeros(T, 3),
                    zeros(T, 1, 3),
                    T[1],
                    0,
                    stopped,
                ),
                # the direction [1, -1, 0] contradicts a dual equality, but it is no certificate. It
                # is nearly one, since the model is unbounded without the entry -10⁻¹³
                (
                    T[0, 1e-3, 0],
                    T[1 1 0],
                    T[1],
                    T[0 -1e-13 1; 0 0 -1],
                    T[1e-13, 1],
                    -1e10,
                    (stopped..., Solvers.NearDualInfeasible),
                ),
            ),
            is_sparse in (false, true),
            options in setup_options(T, Solvers.QRCholDenseSystemSolver{T}()),
            rescale in (false, true)

            is_sparse && ((A, G) = sparse.((A, G)))
            cones = Cone{T}[Cones.Nonnegative{T}(length(h))]
            solver = Solvers.Solver{T}(;
                verbose = false,
                rescale,
                use_dense_model = !is_sparse,
                options...,
            )
            Solvers.load(solver, Hypatia.Models.Model{T}(c, A, b, G, h, cones))
            Solvers.solve(solver)
            status = Solvers.get_status(solver)
            if status == Solvers.Optimal
                @test Solvers.get_primal_obj(solver) ≈ opt_val atol = 1e-6 rtol = 1e-6
                test_optimal(solver, 1)
            else
                @test status in other_statuses
                status == Solvers.NearOptimal && test_optimal(solver, solver.near_factor)
            end
        end

        # the third iterate is nearly optimal only for the model without the third equality. It
        # must not become a certificate, although it nearly is one, because it is a solution
        (c, A, b) = (T[0, 1, 0], T[1 1 0; 1 1+1e-9 0; 0 0 1e-13], T[1, 2, 1e-4])
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(c, A, b, T[0 0 1], T[1], cones)
        options = (; verbose = false, rescale = false, reduce = true, iter_limit = 3)
        solver = Solvers.Solver{T}(; options...)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.IterationLimit
    end

    @testset "certificates of contradictory equalities, $T" for T in all_reals
        # the two equalities of the primal or the dual are the same, except for the violation, which
        # is accepted if a solution may violate any equality as much. Without the rescaling, the
        # coefficients cancel exactly, so the certificate also proves a small violation
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        M = ones(T, 2, 1)
        for violation in T[1, 1e-4, 1e-9],
            is_primal in (true, false),
            options in setup_options(T)

            v = [1, 1 + violation]
            (c, A, b) = (is_primal ? (zeros(T, 1), M, v) : (v, Matrix(M'), zeros(T, 1)))
            G = zeros(T, 1, length(c))
            model = Hypatia.Models.Model{T}(c, A, b, G, T[1], cones)
            solver = Solvers.Solver{T}(; verbose = false, rescale = false, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            if violation < solver.tol_feas
                @test Solvers.get_status(solver) == Solvers.Optimal
                continue
            end
            (status, u, obj) = if is_primal
                (Solvers.PrimalInfeasible, Solvers.get_y(solver), -Solvers.get_dual_obj(solver))
            else
                (Solvers.DualInfeasible, Solvers.get_x(solver), Solvers.get_primal_obj(solver))
            end
            @test Solvers.get_status(solver) == status
            @test iszero(Solvers.get_num_iters(solver))
            @test u ≈ u[2] * [-1, 1]
            @test obj ≈ dot(v, u) < 0
        end
    end

    @testset "contradictions found from products, $T" for T in all_reals
        # minimize x_1 + 2*x_2 + 3*x_3 subject to sum(x) = b_1, 2*sum(x) = b_2, x ≥ 0. A factor of c
        # and b makes data_scale different from one if the model is rescaled
        max_prods = Ref(0)
        A = T[1 1 1; 2 2 2]
        G = Matrix{T}(-I, 3, 3)
        cones = Cone{T}[Cones.Nonnegative{T}(3)]
        for is_operator in (false, true), rescale in (false, true)
            used_rescaling = rescale && !is_operator
            factor = T(used_rescaling ? 2^20 : 1)
            (A_i, G_i) = (is_operator ? ProductOperator.((A, G), Ref(max_prods)) : (A, G))
            (c, b) = factor .* (T[1, 2, 3], T[1, 2])
            model = Hypatia.Models.Model{T}(c, A_i, b, G_i, zeros(T, 3), cones)
            syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, syssolver, rescale)
            Solvers.load(solver, model)
            for b_i in (b, factor * T[1, 1], b)
                Solvers.modify_b(solver, b_i)
                max_prods[] = 100_000
                Solvers.solve(solver)
                @test (solver.data_scale == 1) == !used_rescaling
                if b_i == b
                    @test Solvers.get_status(solver) == Solvers.Optimal
                    @test Solvers.get_primal_obj(solver) ≈ factor^2 rtol = test_tol(T)
                    continue
                end
                # found before the first iteration, and true for the given data
                @test Solvers.get_status(solver) == Solvers.PrimalInfeasible
                @test iszero(Solvers.get_num_iters(solver))
                (y, z) = (Solvers.get_y(solver), Solvers.get_z(solver))
                obj = -dot(b_i, y)
                @test Solvers.get_dual_obj(solver) ≈ obj > 0
                @test iszero(z)
                @test norm(A' * y, Inf) <= 10 * solver.tol_infeas * obj
            end
        end

        # dependent rows with rounding errors, where a more accurate direction can be a worse one
        for rescale in (false, true), k in 1:20
            A_k = [sqrt(T((i + k) * j)) for i in 1:3, j in 1:3]
            model =
                Hypatia.Models.Model{T}(ones(T, 3), A_k, T[1, 0, 0], G, zeros(T, 3), cones)
            syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
            solver =
                Solvers.Solver{T}(; verbose = false, iter_limit = 0, syssolver, rescale)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.PrimalInfeasible
        end

        # a direction that proves nothing changes nothing. It is (1, -1, 0), for the dual equalities
        # x₁ + x₂ and x₁ + (1 + δ) x₂, where δ is from G, and the cost of x₂ is small
        solvers = map((true, false)) do preprocess
            syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
            options = (; preprocess, rescale = false, iter_limit = 3)
            solver = Solvers.Solver{T}(; verbose = false, syssolver, options...)
            (c, δ) = (T[0, 2 * solver.tol_feas, 0], 50 * eps(T))
            G = T[0 -δ 1; 0 0 -1]
            cones = Cone{T}[Cones.Nonnegative{T}(2)]
            model = Hypatia.Models.Model{T}(c, T[1 1 0], T[1], G, T[δ, 1], cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            return solver
        end
        @test Solvers.get_status(solvers[1]) == Solvers.get_status(solvers[2])
        @test Solvers.get_num_iters(solvers[1]) == Solvers.get_num_iters(solvers[2]) > 0
        @test solvers[1].result.vec == solvers[2].result.vec
        (; model, result) = solvers[1]
        AG = [model.A; model.G]
        @test !Solvers.prove_contradiction(solvers[1], AG', model.c, result.x)
        @test iszero(result.vec)
        # the same for equalities that hold exactly, after the product for their residual
        max_prods[] = 1
        op = ProductOperator(T[1 1 0], max_prods)
        @test !Solvers.prove_contradiction(solvers[1], op, zeros(T, 1), result.y)
    end

    @testset "operators with wider numbers than the solver" begin
        # minimize x subject to a*x = b, g*x ≤ h
        T = Float32
        op(x) = ProductOperator(fill(Float64(x), 1, 1), Ref(1000))
        (no_A, no_b) = (zeros(T, 0, 1), T[])
        for (A, b, G, h, status) in (
            (op(1), T[1], T[-1;;], 0, Solvers.Optimal),
            (op(0), T[1], T[-1;;], 0, Solvers.PrimalInfeasible),
            (T[1;;], T[1], op(-1), 0, Solvers.Optimal),
            (no_A, no_b, op(-1), -1, Solvers.Optimal),
            (no_A, no_b, op(0), 1, Solvers.DualInfeasible),
        )
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            Solvers.load(solver, Hypatia.Models.Model{T}(T[1], A, b, G, T[h], cones))
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
            status == Solvers.Optimal &&
                @test Solvers.get_primal_obj(solver) ≈ 1 rtol = test_tol(T)
        end
    end

    @testset "dependent dual equalities, types of G" begin
        # minimize x₂ subject to x₂ ≥ 0, where x₁ is free with zero cost
        T = Float64
        for G in (T[0 -1], sparse(T[0 -1]), T[0, -1]')
            solver = Solvers.Solver{T}(;
                verbose = false,
                rescale = false,
                use_dense_model = false,
            )
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(T[0, 1], zeros(T, 0, 2), T[], G, T[0], cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 0 atol = 1e-6
        end
    end

    @testset "refinement of the directions, $T" for T in all_reals
        # minimize the norm of x subject to sum(x) = 6
        model() = Hypatia.Models.Model{T}(
            T[1, 0, 0, 0],
            T[0 1 1 1],
            T[6],
            -one(T) * I,
            zeros(T, 4),
            Cone{T}[Cones.EpiNormEucl{T}(4)],
        )
        # fixed point refinement diverges for the first perturbation, and no refinement is
        # possible for the second
        scale_x!(sol, is_refinement) = (sol.x .*= 2:5)
        function make_nonfinite!(sol, is_refinement)
            sol.x .*= (is_refinement ? T(NaN) : 1 + eps(T)^T(0.75))
            return sol
        end
        for perturb! in (scale_x!, make_nonfinite!)
            syssolver =
                InaccurateSystemSolver{T}(Solvers.SymIndefDenseSystemSolver{T}(), perturb!)
            solver = Solvers.Solver{T}(; verbose = false, reduce = false, syssolver)
            Solvers.load(solver, model())
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ sqrt(T(12)) rtol = test_tol(T)
            @test Solvers.get_num_iters(solver) <= 20
        end

        # the solve stops at the current point if the residual of a direction is NaN, which
        # can happen for a finite direction: -c'x - κ and -b'y overflow with opposite signs
        steppers = (Solvers.CombinedStepper{T}, Solvers.PredOrCentStepper{T})
        for (stepper, num_dirs) in zip(steppers, (4, 2)), failed_dir in 1:num_dirs
            num_solves = 0
            function spoil!(sol, is_refinement)
                is_refinement || (num_solves += 1)
                num_solves == failed_dir || return sol
                sol.x .= floatmax(T)
                sol.y .= -floatmax(T)
                sol.kap[] = floatmax(T)
                return sol
            end
            syssolver =
                InaccurateSystemSolver{T}(Solvers.SymIndefDenseSystemSolver{T}(), spoil!)
            solver = Solvers.Solver{T}(; verbose = false, stepper = stepper(), syssolver)
            Solvers.load(solver, model())
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.NumericalFailure
            @test Solvers.get_num_iters(solver) == 0
            @test all(isfinite, Solvers.get_x(solver))
        end
    end

    @testset "refinement for each kind of equation, $T" for T in all_reals
        # the solutions and the corrections for the refinement are changed by the two functions
        function solve_spoiled(spoil!, model; spoil_correction! = identity, opts...)
            function perturb!(sol, is_refinement)
                (is_refinement ? spoil_correction! : spoil!)(sol)
                return sol
            end
            syssolver =
                InaccurateSystemSolver{T}(Solvers.SymIndefDenseSystemSolver{T}(), perturb!)
            options = (; default_options..., opts..., syssolver, rescale = false)
            solver = Solvers.Solver{T}(; options..., reduce = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            return solver
        end

        # minimize the norm of x + h subject to sum(x) = 6
        cones = Cone{T}[Cones.EpiNormEucl{T}(4)]
        (c, A, G) = (T[1, 0, 0, 0], T[0 1 1 1], -one(T) * I)
        # with a large h, the residual of G x + s = h is large at the first iterates. The error of z
        # also changes the residual of x, whose size is much smaller
        model = Hypatia.Models.Model{T}(c, A, T[6], G, T[0, 1e4, 1e4, 1e4], cones)
        solver = solve_spoiled(model; iter_limit = 1) do sol
            return sol.z .+= T[0, 1, -1, 0] / 10
        end
        @test norm(solver.x_residual[2:4], Inf) < 1e-3
        # the error of x and s only changes the equation of the cone
        model = Hypatia.Models.Model{T}(c, A, T[6], G, zeros(T, 4), cones)
        function spoil_cone!(sol)
            change = norm(sol.s) * T[0, 1, -1, 0]
            sol.x .+= change
            return sol.s .+= change
        end
        # infinite tolerances for the gap or the feasibility, with y and z[2:4] equal to zero at the
        # initial point, do not make the directions less accurate
        options = ((;), (; tol_abs_opt = T(Inf)), (; tol_feas = T(Inf)))
        solvers = [solve_spoiled(spoil_cone!, model; opts...) for opts in options]
        @test all(Solvers.get_status(solver) == Solvers.Optimal for solver in solvers)
        @test Solvers.get_num_iters(solvers[1]) <= 20
        @test allequal(Solvers.get_num_iters(solver) for solver in solvers)

        # minimize a x1 + x2 subject to x1 >= 1 / a and a x2 >= a for a small a: the products of the
        # small residuals with the large x1 and z2 change both objective values by the same amount,
        # which is only much larger than the tolerance for BigFloat
        if T == BigFloat
            a = eps(T)^T(0.4)
            cones = Cone{T}[Cones.Nonnegative{T}(2)]
            (c, G, h) = (T[a, 1], T[-1 0; 0 -a], [-inv(a), -a])
            model = Hypatia.Models.Model{T}(c, zeros(T, 0, 2), T[], G, h, cones)
            solver = solve_spoiled(model) do sol
                change = sol.x[2] * T(1e-6)
                sol.z[1] += a * change
                return sol.x[2] += change
            end
            @test Solvers.get_status(solver) == Solvers.Optimal
        end

        # minimize x subject to x >= 1. The error of x leaves no residual for the cone, and the
        # correction has a tiny one
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1;;], T[-1], cones)
        spoil_correction!(sol) = (sol.s .+= eps(T) / 1024)
        solver = solve_spoiled(model; spoil_correction!, iter_limit = 1) do sol
            return sol.x .+= inv(T(1024))
        end
        @test norm(solver.z_residual, Inf) <= 10 * eps(T)

        # tolerances of zero, also negative zero, with iterates that have no residuals
        solver = solve_spoiled(identity, model; tol_feas = 0, tol_illposed = -zero(T))
        @test Solvers.get_status(solver) == Solvers.Optimal
        # and with y and the gap equal to zero, or with a variable fixed at a large value
        no_cones = (zeros(T, 2), T[1 1; 1 -1], T[1, 1], zeros(T, 0, 2), T[], Cone{T}[])
        large_x = (T[1, 0], T[1 0], [floatmax(T) / 64], T[0 -1], T[0], cones)
        for data in (no_cones, large_x)
            model = Hypatia.Models.Model{T}(data...)
            solver = solve_spoiled(identity, model; tol_rel_opt = 0, tol_abs_opt = 0)
            @test Solvers.get_status(solver) == Solvers.Optimal
        end
    end

    @testset "directions that allow no step, $T" for T in all_reals
        # minimize the norm of x subject to sum(x) = 6
        cones = Cone{T}[Cones.EpiNormEucl{T}(4)]
        (c, A, G) = (T[1, 0, 0, 0], T[0 1 1 1], -one(T) * I)
        model = Hypatia.Models.Model{T}(c, A, T[6], G, zeros(T, 4), cones)
        # tau is negative after a step with a spoiled direction, which the refinement cannot
        # repair. The first direction of an iteration is the one for centering without adjustment,
        # which allows a step only if it is not spoiled
        for (num_good, num_iters) in ((1, 1), (0, 0))
            num_solves = 0
            function spoil!(sol, is_refinement)
                is_refinement && return fill!(sol.vec, 0)
                num_solves += 1
                num_solves > num_good && (sol.tau[] = -abs2(inv(eps(T))))
                return sol
            end
            syssolver =
                InaccurateSystemSolver{T}(Solvers.SymIndefDenseSystemSolver{T}(), spoil!)
            stepper = Solvers.CombinedStepper{T}()
            options = (; verbose = false, stepper, syssolver)
            solver = Solvers.Solver{T}(; options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.NumericalFailure
            @test Solvers.get_num_iters(solver) == num_iters
            @test stepper.cent_only && stepper.unadj_only
            @test all(isfinite, Solvers.get_x(solver))
        end
    end

    @testset "failed factorization of the linear system, $T" for T in all_reals
        # minimize the norm of x subject to sum(x) = 6
        cones = Cone{T}[Cones.EpiNormEucl{T}(4)]
        (c, A, G) = (T[1, 0, 0, 0], T[0 1 1 1], -one(T) * I)
        model = Hypatia.Models.Model{T}(c, A, T[6], G, zeros(T, 4), cones)
        for stepper in (Solvers.CombinedStepper{T}(), Solvers.PredOrCentStepper{T}())
            syssolver = FailingLHSSystemSolver{T}(Solvers.SymIndefDenseSystemSolver{T}())
            solver =
                Solvers.Solver{T}(; verbose = false, near_factor = 1, stepper, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.NumericalFailure
            @test Solvers.get_num_iters(solver) == 1
            @test all(isfinite, Solvers.get_x(solver))
        end
    end

    @testset "Optimal only if the objective values agree, $T" for T in all_reals
        # minimize c x subject to x >= 1 / c, for a small c: since x is large, the dual objective
        # value z / c is inaccurate even if the residual c - z is small
        c = eps(T)^T(0.4)
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}([c], zeros(T, 0, 1), T[], T[-1;;], [-inv(c)], cones)
        for syssolver in
            (Solvers.QRCholDenseSystemSolver{T}(), Solvers.SymIndefDenseSystemSolver{T}())
            solver = Solvers.Solver{T}(; verbose = false, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1 rtol = 2 * solver.tol_rel_opt
            @test Solvers.get_dual_obj(solver) ≈ 1 rtol = 2 * solver.tol_rel_opt
        end
    end

    @testset "objective values wrong by the same amount, $T" for T in all_reals
        # minimize c x subject to x >= h: with rescaling, the initial point is x = h + 1 / delta
        # and z = delta, so s'z = 1, but the objective values c x and h z are both too large by
        # about 1 and agree up to delta, because the small residual z - c is multiplied by x
        delta = eps(T)^T(0.3)
        c = delta * (1 - delta)
        h = inv(delta)^2
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}([c], zeros(T, 0, 1), T[], T[-1;;], [-h], cones)
        for syssolver in
            (Solvers.QRCholDenseSystemSolver{T}(), Solvers.SymIndefDenseSystemSolver{T}())
            solver = Solvers.Solver{T}(; verbose = false, rescale = true, syssolver)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_num_iters(solver) > 0 # not the initial point
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ c * h rtol = 2 * solver.tol_rel_opt
            @test Solvers.get_dual_obj(solver) ≈ c * h rtol = 2 * solver.tol_rel_opt
        end
    end

    @testset "Optimal at a given point, $T" for T in all_reals
        # one variable, one equality and one inequality, with the data and the point set below
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        model = Hypatia.Models.Model{T}(T[1], T[1;;], T[1], T[-1;;], T[0], cones)
        syssolver = Solvers.SymIndefDenseSystemSolver{T}()
        options = (; preprocess = false, rescale = false, iter_limit = 0, syssolver)
        solver = Solvers.Solver{T}(; verbose = false, options...)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        function is_optimal(c, A, b, G, h, point)
            for m in (solver.model, solver.full_model)
                (m.c[1], m.A[1], m.b[1], m.G[1], m.h[1]) = (c, A, b, G, h)
            end
            solver.point.vec .= point
            Solvers.calc_measures(solver, map(v -> inv(1 + abs(v)), (c, b, h)))
            return Solvers.convergence_status(solver) == Solvers.Optimal
        end
        tol = solver.tol_rel_opt

        # at x = y = z = 1, both objective values are 1 and s'z is 0.3 tolerances; for the nearby
        # model, the primal value is larger by dx, and the dual value by dy + dz
        for (dx, dy, dz, optimal) in (
            (1.2, 0.4, 0.5, false),
            (-0.9, -0.6, -0.6, false),
            (0.9, 0.5, 0.1, true),
            (0.9, 0.1, 0.5, true),
        )
            (dx, dy, dz) = tol .* T.((dx, dy, dz))
            half = T(0.5)
            point = half * [1, 1, 1, 1, dx - dy - dz, 1] # x, y, z, tau, s, kappa
            (A, G) = (-half - dy, -half - dx + dy)
            @test is_optimal(one(T), A, -half, G, -half, point) == optimal
        end

        # the objective values c x / tau and -b y / tau overflow, and are opposite or equal
        (x, c, tau) = (floatmax(T) / 4, tol / 4, tol / 32)
        for y in (c, -c)
            @test !is_optimal(c, tau, x, zero(T), zero(T), [x, y, 0, tau, 0, 1])
        end
    end

    @testset "infeasible only with a certificate, $T" for T in all_reals
        nn = Cones.Nonnegative{T}
        soc = Cones.EpiNormEucl{T}
        (Id, no_eq) = (Matrix{T}(I, 2, 2), (zeros(T, 0, 2), T[]))
        no_eq_1 = (zeros(T, 0, 1), T[])
        M = 2 / sqrt(eps(T))
        solvable = (Solvers.Optimal, Solvers.NearOptimal)
        infeasible = (Solvers.PrimalInfeasible,)
        unbounded = (Solvers.DualInfeasible,)
        for (statuses, c, A, b, G, h, cones, options) in (
            # any dual, or primal, solution has a small residual as a certificate of infeasibility,
            # relative to its objective value: minimize M x₁ + x₂ subject to x₁ ≥ M, x₂ ≥ 0, and
            # minimize -M x₁ - x₂ subject to x₁ + x₃ = M, x₂ + x₄ = 1, x ≥ 0
            (solvable, [M, 1], no_eq..., -Id, [-M, 0], [nn(2)], (;)),
            (solvable, [-M, -1, 0, 0], [Id Id], [M, 1], -I(4), zeros(4), [nn(4)], (;)),
            # rows of G that are zero: 0 x ≥ 1 and 0 ≤ x ≤ 1, then (1, 2) in the second-order cone
            # and x ≤ 1, and minimize -x₂ subject to 0 x₁ ≤ 0, |x₁| ≤ 1, x₂ ≥ 0
            (infeasible, [1], no_eq_1..., [0; -1; 1;;], [-1, 0, 1], [nn(3)], (;)),
            (infeasible, [0], no_eq_1..., [0; 0; 1;;], [1, 2, 1], [soc(2), nn(1)], (;)),
            (
                unbounded,
                [0, -1],
                no_eq...,
                [0 0; 0 -1; 0 0; -1 0],
                [0, 0, 1, 0],
                [nn(2), soc(2)],
                (;),
            ),
            # a column of zeros, which preprocessing would remove: minimize -x₂ subject to
            # 0 ≤ x₁ ≤ 1
            (
                unbounded,
                [0, -1],
                no_eq...,
                [-1 0; 1 0],
                [0, 1],
                [nn(2)],
                (; preprocess = false),
            ),
            # only equalities: 2 x = 1, 3 x = 0
            (infeasible, [1], [2; 3;;], [1, 0], no_eq_1..., [], (; preprocess = false)),
            # the initial z = 1 is a certificate of infeasibility if tau is not compared: x = -3 is
            # feasible, but the objective value of z is positive from rounding, and x = 1 is
            # feasible within the tolerance
            (
                solvable,
                [0],
                no_eq_1...,
                [1; eps(T) / 2; -1;;],
                -3 * [1, eps(T) / 2, -1],
                [nn(3)],
                (; rescale = false),
            ),
            (solvable, [1], no_eq_1..., [-1; 1;;], [-1, 1 - 8 * eps(T)], [nn(2)], (;)),
        )
            # without preprocessing, BigFloat needs independent columns for the initial point
            T == BigFloat && haskey(options, :preprocess) && continue
            data = map(v -> T.(v), (c, A, b, G, h))
            syssolver = Solvers.SymIndefDenseSystemSolver{T}()
            solver = Solvers.Solver{T}(; verbose = false, syssolver, options...)
            Solvers.load(solver, Hypatia.Models.Model{T}(data..., Cone{T}[cones...]))
            Solvers.solve(solver)
            @test Solvers.get_status(solver) in statuses
        end

        # the certificate that is returned, for G as a linear operator or a matrix with one row that
        # is stored as an adjoint. The products with the third operator return their input
        eq = (ones(T, 1, 1), zeros(T, 1))
        identity_map =
            LinearMaps.LinearMap{T}(identity, 1; issymmetric = true, ismutating = false)
        for (status, c, (A, b), G, h) in (
            # minimize x subject to x ≥ 1, x ≤ 0, and minimize -x subject to x ≥ 1, x ≥ 0
            (
                Solvers.PrimalInfeasible,
                1,
                no_eq_1,
                LinearMaps.LinearMap(T[-1; 1;;]),
                [-1, 0],
            ),
            (
                Solvers.DualInfeasible,
                -1,
                no_eq_1,
                LinearMaps.LinearMap(T[-1; -1;;]),
                [-1, 0],
            ),
            # x = 0 and x ≤ -1
            (Solvers.PrimalInfeasible, 0, eq, identity_map, [-1]),
            # minimize x subject to x = 0, x ≥ 1, and minimize -x subject to x ≥ 0
            (Solvers.PrimalInfeasible, 1, eq, T[-1]', [-1]),
            (Solvers.DualInfeasible, -1, no_eq_1, T[-1]', [0]),
        )
            cones = Cone{T}[nn(length(h))]
            model = Hypatia.Models.Model{T}(T[c], A, b, G, T.(h), cones)
            (syssolver, options) = if G isa AbstractMatrix
                (Solvers.SymIndefDenseSystemSolver{T}(), (;))
            else
                options = (; rescale = false)
                (Solvers.SymIndefIndirectSystemSolver{T}(), options)
            end
            solver = Solvers.Solver{T}(; verbose = false, syssolver, options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
            (x, y) = (Solvers.get_x(solver), Solvers.get_y(solver))
            (z, s) = (Solvers.get_z(solver), Solvers.get_s(solver))
            if status == Solvers.PrimalInfeasible
                obj = -dot(b, y) - dot(h, z)
                res = mul!(A' * y, G', z, true, true)
            else
                obj = -c * only(x)
                res = mul!(copy(s), G, x, true, true)
            end
            @test obj > 0
            @test norm(res, Inf) <= sqrt(eps(T)) * obj
        end
    end

    @testset "ill-posed only with a certificate, $T" for T in all_reals
        rt2 = sqrt(T(2))
        psd = Cones.PosSemidefTri{T, T}(6)
        no_eq = (zeros(T, 0, 2), T[])
        function get_solver(c, A, b, G, h, cone; options...)
            solver = Solvers.Solver{T}(; verbose = false, options...)
            model = Hypatia.Models.Model{T}(c, A, b, G, h, Cone{T}[cone])
            Solvers.load(solver, model)
            Solvers.solve(solver)
            return solver
        end

        # minimize x₁ subject to [0 x₁ 0; x₁ x₂ 0; 0 0 1 + x₁] positive semidefinite, so x₁ = 0,
        # but the optimal value of the dual is -1; and the dual as a primal model, with a
        # solution 16 times as large. Neither the primal nor the dual has a strictly feasible
        # point, so both claims are right
        (c, h) = (T[1, 0], T[0, 0, 0, 0, 0, 1])
        G = T[0 0; -rt2 0; 0 -1; 0 0; 0 0; -1 0]
        syssolver = Solvers.SymIndefDenseSystemSolver{T}()
        for args in (
            (c, no_eq..., G, h, psd),
            (h, Matrix(G'), -16 * c, -one(T) * I, zeros(T, 6), psd),
        )
            for options in ((;), (; rescale = false, preprocess = false, syssolver))
                solver = get_solver(args...; options...)
                status = Solvers.get_status(solver)
                @test status in (Solvers.PrimalIllPosed, Solvers.DualIllPosed)
                test_illposed(solver, 100 * solver.tol_illposed)
                is_primal = (status == Solvers.PrimalIllPosed)
                v = (is_primal ? Solvers.get_z(solver) : Solvers.get_s(solver))
                @test isposdef(Symmetric(Cones.svec_to_smat!(zeros(T, 3, 3), v, rt2)))

                # the point one iteration earlier satisfies the relaxed conditions
                iter_limit = Solvers.get_num_iters(solver) - 1
                solver = get_solver(args...; options..., iter_limit, near_factor = 100)
                near = (is_primal ? Solvers.NearPrimalIllPosed : Solvers.NearDualIllPosed)
                @test Solvers.get_status(solver) == near
                test_illposed(solver, 100 * solver.near_factor * solver.tol_illposed)
            end
        end

        # the first model with a third variable, which has cost 1 and is equal to 1024
        args = (T[1, 0, 1], T[0 0 1], T[1024], [G zeros(T, 6)], 16 * h, psd)
        for reduce in (true, false)
            solver = get_solver(args...; reduce)
            @test Solvers.get_status(solver) == Solvers.DualIllPosed
            test_illposed(solver, 100 * solver.tol_illposed)

            # a z that is zero except for the first entry proves that the primal is ill-posed
            solver.point.tau[] = 2
            solver.point.y .= 0
            solver.point.z .= (1:6 .== 1)
            Solvers.calc_measures(solver, (one(T), one(T), one(T)))
            for status in (Solvers.PrimalIllPosed, Solvers.NearPrimalIllPosed)
                solver.status = status
                Solvers.undo_preprocessing(solver, false)
                Solvers.postprocess(solver)
                test_direction(solver, solver.tol_illposed)
            end
        end

        # maximize 5e-5 x subject to -100 ≤ x and 1.0005e-3 x ≤ 100. The dual has a strictly feasible
        # point if the data change by at most 1e-3 relative to the size of the column
        lp = (T[-5] / 10^5, zeros(T, 0, 1), T[], T[-1; 10005 // 10^7;;], T[100, 100])
        for options in (
            (; tol_illposed = 1e-3, near_factor = 1),
            (; tol_illposed = 1e-6, iter_limit = 8),
        )
            solver = get_solver(lp..., Cones.Nonnegative{T}(2); options...)
            @test !contains(string(Solvers.get_status(solver)), "IllPosed")
        end

        # maximize x₁ subject to 0 ≤ x₁ ≤ 16 x₂ and x₂ ≤ 16, with tau and kappa below the tolerance
        # before the solution is found
        lp = (T[-1, 0], no_eq..., T[1 -16; 0 1; -1 0], T[0, 16, 0], Cones.Nonnegative{T}(3))
        solver = get_solver(lp...; tol_illposed = 0.1)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ -256 rtol = 2 * solver.tol_rel_opt
    end

    @testset "no claim without finite values" begin
        # minimize -10 x₃ subject to 10 x₁ = 0, v x₁ ≤ x₂, x₂ ≤ -v x₁ and ε x₃ ≤ 0 with a very
        # large v and a very small ε, which is ill-posed. The multiplier of the equality overflows
        # in a solution, which is divided by tau, but not in a certificate
        T = Float64
        (v, ε) = (0.9 * floatmax(T), 1e-12)
        G = T[v -1 0; v 1 0; 0 0 ε]
        cones = Cone{T}[Cones.Nonnegative{T}(3)]
        lp = Hypatia.Models.Model{T}(
            T[0, 0, -10],
            T[10 0 0],
            zeros(T, 1),
            G,
            zeros(T, 3),
            cones,
        )
        # a positive rank tolerance would remove the columns that are small relative to v
        options = (; verbose = false, rescale = false, init_tol_qr = 0)
        for iter_limit in (1000, 12)
            solver = Solvers.Solver{T}(; options..., iter_limit)
            Solvers.load(solver, lp)
            Solvers.solve(solver)
            status = Solvers.get_status(solver)
            if status == Solvers.PrimalIllPosed
                (y, z) = (big.(Solvers.get_y(solver)), big.(Solvers.get_z(solver)))
                @test norm(lp.A' * y + G' * z, Inf) <= solver.tol_illposed * v * sum(z)
            else
                @test status in (Solvers.IterationLimit, Solvers.NumericalFailure)
                @test !Solvers.has_result(solver)
            end
        end
    end

    @testset "sizes of rows and columns, $T" for T in all_reals
        A = T[0 0 -4]
        G = T[0 0 2; 0 0 0; 0 -3 0; 0 0 1; 0 0 0; 0 0 0]
        (c, b, h) = (ones(T, 3), ones(T, 1), ones(T, 6))
        cones = Cone{T}[Cones.Nonnegative{T}(3), Cones.EpiNormEucl{T}(3)]
        get_sizes(A, G) = Solvers.data_sizes(Hypatia.Models.Model{T}(c, A, b, G, h, cones))
        for (A, G) in ((A, G), (sparse(A), sparse(G)))
            @test get_sizes(A, G) == ([0, 3, 4], [4, 2, 0, 3, 1, 0, 0])
        end
        # a change of each entry relative to the smaller of the sizes of its row and column, or to
        # the other one if one is zero, against the sums
        (tol, v) = (T(2)^-10, T[3, -1, 0, 2])
        (sizes1, sizes2) = (T[4, 0, 1 // 2, 1], T[1, 8, 4, 0])
        changes = T[1 4 4 4; 1 8 4 8; 1//2 1//2 1//2 1//2; 1 1 1 1]
        for (row_sizes, col_sizes, w) in
            ((sizes1, sizes2, changes), (sizes2, sizes1, changes'))
            for i in 1:4, factor in (1, 1 + 2 * eps(T))
                res = tol * w * abs.(v)
                res[i] *= -factor
                is_zero = Solvers.is_zero_nearby(res, row_sizes, col_sizes, v, tol)
                @test is_zero == (factor == 1)
            end
        end
        # a limit that overflows proves nothing
        @test !Solvers.is_zero_nearby(T[0], [floatmax(T)], [floatmax(T)], T[2 / tol], tol)
        # the entries of a linear operator are not known
        (A_op, G_op) = LinearMaps.LinearMap.((A, G))
        @test isnothing(get_sizes(A_op, G))
        @test isnothing(get_sizes(A, G_op))
    end

    @testset "certificates at a given point, $T" for T in all_reals
        # the status and the near status of a model with a nonnegative cone at a given point
        function get_statuses((c, A, b, G, h), (x, y, z, s), tau, kap)
            cones = Cone{T}[Cones.Nonnegative{T}(length(h))]
            data = map(v -> T.(v), (c, A, b, G, h))
            syssolver = Solvers.SymIndefDenseSystemSolver{T}()
            options = (; preprocess = false, rescale = false, iter_limit = 0)
            solver = Solvers.Solver{T}(;
                verbose = false,
                near_factor = 10,
                syssolver,
                options...,
            )
            Solvers.load(solver, Hypatia.Models.Model{T}(data..., cones))
            Solvers.solve(solver)
            point = solver.point
            foreach((u, v) -> u .= v, (point.x, point.y, point.z, point.s), (x, y, z, s))
            (point.tau[], point.kap[]) = (tau, kap)
            Solvers.calc_measures(solver, (one(T), one(T), one(T)))
            return map(near -> Solvers.convergence_status(solver; near), (false, true))
        end
        tol = Solvers.Solver{T}().tol_illposed
        primal = (Solvers.PrimalIllPosed, Solvers.NearPrimalIllPosed)
        dual = (Solvers.DualIllPosed, Solvers.NearDualIllPosed)
        G = -I(3)
        dual_point(scale, val) = (fill(val, 3), 0, 0, fill(scale * val, 3)) # G x + s = 0

        # a residual or the objective value, relative to the size of the data and the point, tau or
        # kappa is half or twice as large as allowed. The solution is so large for val = 64 that
        # tau and kappa are not compared with the size of the point
        for scale in (1, 64, 1 // 64), val in (1, 64), i in 0:4
            limits = [i == k ? 2 : 0.5 for k in 1:4]
            (res, obj, tau, kap) = tol .* T.(limits)
            # the entries of z or x add up to 3 val
            data = map(
                v -> scale .* v,
                (ones(3), [1 + 3 * res 1 1], [1], G, [3 * obj - 1, 0, 0]),
            )
            statuses = get_statuses(data, (0, val, val, 0), tau, kap)
            @test statuses == (i == 0 ? primal[1] : nothing, primal[2])
            data = map(
                v -> scale .* v,
                ([1 + 3 * obj, 0, -1], [1 + res -1 0], [1], G, zeros(3)),
            )
            statuses = get_statuses(data, dual_point(scale, val), tau, kap)
            @test statuses == (i == 0 ? dual[1] : nothing, dual[2])
        end

        # the objective value is small relative to the entries of h or c, but not to those of A
        # and G
        tau = kap = tol / 2
        obj = 32 * tol
        data = (ones(3), ones(1, 3), [1], G, [obj - 64, 63, 0])
        @test get_statuses(data, (0, 1, 1, 0), tau, kap) == primal
        # a residual is not compared with the entries of h
        data = (ones(3), [1 + 4 * tol 1 1], [1], G, [obj - 64, 63, 0])
        @test get_statuses(data, (0, 1, 1, 0), tau, kap) == (nothing, primal[2])
        data = ([obj + 64, 0, -64], [1 -1 0], [1], G, zeros(3))
        @test get_statuses(data, dual_point(1, 1), tau, kap) == dual

        # the third column is the sum of the others, so -G x is 0 and not close to s
        data = ([1, 1, 2], [1 1 2], [1], [-1 0 -1; 0 -1 -1; 0 0 0], zeros(3))
        point = ([1, 1, -1], 0, 0, fill(tol / 8, 3))
        @test get_statuses(data, point, tau, kap) == (nothing, nothing)

        # zero vectors prove nothing
        @test get_statuses(data, (0, 0, 0, 0), tau, kap) == (nothing, nothing)
        # neither does a certificate that lies only on a zero row of G
        data = ([1], ones(1, 1), [0], [0; -1;;], [0, 1])
        @test get_statuses(data, (0, 0, [1, 0], 0), tau, kap) == (nothing, nothing)

        # no claim if a limit overflows and the residual or the objective value does not
        v = 2 * (floatmax(T) / 5)
        data = (ones(3), ones(1, 3), [1], v * G, zeros(3))
        @test get_statuses(data, (0, 0, 1, 0), tau, kap) == (nothing, nothing)
        data = (ones(3), ones(1, 3), [0], G, [v, v, -v])
        @test get_statuses(data, (0, 1, 1, 0), tau, kap) == (nothing, nothing)
        data = ([v, v, -v], [1 -1 0], [1], G, zeros(3))
        @test get_statuses(data, dual_point(1, 1), tau, kap) == (nothing, nothing)

        # the tests do not become stricter with the number of rows and columns
        n = 100
        v = [1; zeros(n - 2); -1]
        data = (ones(n), ones(1, n), [0], -I(n), v)
        @test get_statuses(data, (0, 1, 1, 0), tau, kap) == primal
        data = (v, v', [1], -I(n), zeros(n))
        @test get_statuses(data, (1, 0, 0, 1), tau, kap) == dual

        # the same for infeasibility and the size of the residuals relative to the objective value,
        # or to the sizes of the entries with a large objective value, and for the limit of tau
        (; tol_infeas, tol_feas, tol_tau_infeas) = Solvers.Solver{T}()
        ill_posed = primal
        primal = (Solvers.PrimalInfeasible, Solvers.NearPrimalInfeasible)
        dual = (Solvers.DualInfeasible, Solvers.NearDualInfeasible)
        large = 100 * tol_feas / tol_infeas
        for val in (1, 64), k in (0.9, 2, 20), i in 1:3
            expected(both) = (k < 1 ? both[1] : nothing, k < 10 ? both[2] : nothing)
            obj = (i == 2 ? large : one(T))
            tau = (i == 3 ? k * tol_tau_infeas : tol_tau_infeas / 2)
            # the last two rows of G are zero, and only the first of them is in the certificate. The
            # terms of the sum for the first column are 1 + res for A, and 1, 1 and
            # 3 + 3 * res for G
            res = (k * tol_infeas, 6 * k * tol_feas, zero(T))[i]
            rows = [-1 0; 0 -1//64; 0 0; 0 0]
            data = ([1, 1], [1 + res 1], [-58 - obj], rows, [64, 0, -2, 0])
            point = (0, val, val * [1, 64, 3, 0], 0)
            @test get_statuses(data, point, tau, 1) == expected(primal)
            # the sums for x = (1, -64) are 2 + res_y + 4 for the row of A, and 1 + 4 for the
            # first of G
            rows = [-1 0; 0 1//16]
            for (size_sum, in_A) in ((6, true), (5, false))
                res = (k * tol_infeas, size_sum * k * tol_feas, zero(T))[i]
                (res_y, res_z) = (in_A ? (res, 0) : (0, res))
                data = ([-obj, 0], [2 + res_y 1//32], [1], rows, [1, 1])
                point = (val * [1, -64], 0, 0, val * [1 + res_z, 4])
                @test get_statuses(data, point, tau, 1) == expected(dual)
            end
        end

        # a column with one small entry, so its residual is not small relative to it. The claim that
        # the model is ill-posed is still true, but only made if tau and kappa are both small
        data = (ones(2), zeros(0, 2), zeros(0), [-1 0; 1 0; 0 tol^2/2], [-tol, 0, 0])
        @test get_statuses(data, (0, zeros(0), 1, 0), kap, kap) == ill_posed
        @test get_statuses(data, (0, zeros(0), 1, 0), kap, 1) == (nothing, nothing)

        # the certificates for x = (1, 0, 0) and for z = (0, 1, 1, 0). The first one is only used if
        # the third entry of G'z, the residual of the other one, is not small relative to the size
        # of the third column
        val = tol_infeas / 2
        for (size, expected) in ((1, primal), (val, dual))
            G_rows = [-1 0 0; 0 -1 val; 0 1 0; 0 0 -size]
            data = ([-1, 0, 0], zeros(0, 3), zeros(0), G_rows, [0, -1, 0, 0])
            point = ([1, 0, 0], zeros(0), [0, 1, 1, 0], [1, 0, 0, 0])
            @test get_statuses(data, point, eps(T), 1) == expected
        end

        # an objective value that overflows proves nothing
        v = floatmax(T)
        data = (ones(3), ones(1, 3), [0], G, [-v, -v, 0])
        @test get_statuses(data, (0, 1, 1, 0), eps(T), 1) == (nothing, nothing)
        data = ([-v, 0, -v], [1 -1 0], [1], G, zeros(3))
        @test get_statuses(data, dual_point(1, 1), eps(T), 1) == (nothing, nothing)
    end

    @testset "not ill-posed with a linear operator, $T" for T in (Float32, Float64)
        # minimize -x subject to eps(T) x + s = 0, where the size of G is not known
        (c, h, cones) = (-ones(T, 1), zeros(T, 1), Cone{T}[Cones.Nonnegative{T}(1)])
        G = LinearMaps.LinearMap(fill(eps(T), 1, 1))
        syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
        options = (; rescale = false)
        solver = Solvers.Solver{T}(; verbose = false, syssolver, options...)
        model = Hypatia.Models.Model{T}(c, zeros(T, 0, 1), T[], G, h, cones)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test !contains(string(Solvers.get_status(solver)), "IllPosed")
    end

    @testset "singular Hessian of a cone, $T" for T in all_reals
        # the barriers depend only on sums of some variables, and the entries of the Hessians at
        # the initial points are powers of 4, for which the factorizations have no rounding
        for use_dual in (false, true),
            cone in (
                Cones.LinMatrixIneq{T, T}(fill(Matrix{T}(I, 4, 4), 2); use_dual),
                Cones.WSOSInterpEpiNormOne{T}(2, 4, fill(ones(T, 4, 1), 2); use_dual),
            )

            Cones.setup_data!(cone)
            point = zeros(T, Cones.dimension(cone))
            Cones.set_initial_point!(point, cone)
            Cones.load_point(cone, point)
            @test Cones.is_feas(cone)
            @test all(isnan, Cones.inv_hess_prod!(zero(point), Cones.grad(cone), cone))
            @test all(isnan, Cones.inv_hess(cone))
            # so the line search accepts no point
            Cones.load_dual_point(cone, -2 * Cones.grad(cone))
            @test isnan(Cones.get_proxsqr(cone, one(T), true))

            # a solve ends with a status, which depends on the rounding
            (c, A, G) = (T[1], zeros(T, 0, 1), -point[:, :])
            model = Hypatia.Models.Model{T}(c, A, T[], G, point, Cone{T}[cone])
            syssolvers = Solvers.SystemSolver{T}[Solvers.SymIndefDenseSystemSolver{T}()]
            if T == Float64 && Hypatia.USE_GPL_LIBS
                push!(syssolvers, Solvers.SymIndefSparseSystemSolver{T}())
            end
            for syssolver in syssolvers
                solver = Solvers.Solver{T}(; verbose = false, syssolver)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) != Solvers.SolveCalled
            end
        end
    end

    @testset "progress if residuals are zero or proportional to tau, $T" for T in all_reals
        # x₁ = -1, x ≥ 0 is infeasible, and so is x₁ + x₂ = -2, x ≥ 0, for which the initial point is
        # a certificate except for tau if reduce = true. Minimizing -x₂ with x₁ = 1, x₂ ≥ 0 is
        # unbounded
        for (c, A, b, G, status) in (
                (T[0, 0], T[1 0], T[-1], T[-1 0; 0 -1], Solvers.PrimalInfeasible),
                (T[1, 0], T[1 1], T[-2], T[-1 0; 0 -1], Solvers.PrimalInfeasible),
                (T[0, -1], T[1 0], T[1], T[0 -1], Solvers.DualInfeasible),
            ),
            reduce in (false, true)

            q = size(G, 1)
            cones = Cone{T}[Cones.Nonnegative{T}(q)]
            model = Hypatia.Models.Model{T}(c, A, b, G, zeros(T, q), cones)
            solver = Solvers.Solver{T}(; verbose = false, reduce)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == status
        end
    end

    @testset "dependent dual equalities, G a multiple of I" begin
        # minimize x₁ subject to x₁ = 1, where x₂ is free with zero cost
        T = Float64
        cones = Cone{T}[Cones.Nonnegative{T}(2)]
        syssolver = Solvers.SymIndefDenseSystemSolver{T}()
        solver =
            Solvers.Solver{T}(; verbose = false, rescale = false, syssolver = syssolver)
        model =
            Hypatia.Models.Model{T}(T[1, 0], T[1 0], T[1], zero(T) * I, ones(T, 2), cones)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ 1
    end

    @testset "QRChol without rescaling, types of A and G" begin
        # minimize x₂ subject to x₂ ≥ 0, and x₁ = 1 unless A is empty
        T = Float64
        As = [T[1 0], sparse(T[1 0]), sparse(Int32[1], Int32[1], T[1], 1, 2)]
        Gs = [T[0 -1], sparse(T[0 -1]), T[0, -1]', -one(T) * I]
        for A in vcat(As, [zeros(T, 0, 2)]), G in Gs, reduce in (false, true)
            q = (G isa UniformScaling ? 2 : 1)
            iszero(size(A, 1)) && q == 1 && continue
            b = ones(T, size(A, 1))
            cones = Cone{T}[Cones.Nonnegative{T}(q)]
            solver = Solvers.Solver{T}(;
                verbose = false,
                reduce = reduce,
                rescale = false,
                use_dense_model = false,
            )
            model = Hypatia.Models.Model{T}(T[0, 1], A, b, G, zeros(T, q), cones)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 0 atol = 1e-6
        end
    end

    @testset "centered points near the boundary" begin
        # minimize x₂ subject to x₁ = x₃ = 1 and x - (1, 0, 1) in the dual of the doubly nonnegative
        # cone. Near the solution the product with the inverse Hessian is inaccurate along the
        # gradient, which must not stop the steps, for any rounding of the data
        for seed in 1:50
            rng = Random.Xoshiro(seed)
            round_data(v) = v .* (1 .+ 4 * eps() .* randn(rng, 3))
            (c, h) = (round_data([0, 1, 0]), round_data([1, 0, 1]))
            cones = Cone{Float64}[Cones.DoublyNonnegativeTri{Float64}(3, use_dual = true)]
            model = Hypatia.Models.Model{Float64}(
                c,
                [1 0 0; 0 0 1],
                ones(2),
                -1.0 * I,
                h,
                cones,
            )
            solver = Solvers.Solver{Float64}(; verbose = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_num_iters(solver) <= 10
        end
    end

    # minimize t subject to β h + t d in the cone, where h is on the boundary and β is large:
    # the solution is t = 0, and relative to their size, all points with a small t are very
    # close to the boundary. For BigFloat, also with a large c: the gap relative to the objective
    # can then stay as large for many iterations, although the gap gets smaller
    @testset "solution on the boundary, $T" for T in all_reals
        β = T(2)^round(Int, -log2(eps(T)) / 4)
        for (cone, d, h) in (
                (Cones.EpiNormEucl{T}(3), 1, T[1, 1, 0]),
                (Cones.EpiNormEucl{T}(3), 1, T[1, 3 // 5, 4 // 5]),
                (Cones.EpiNormInf{T, T}(3), 1, T[1, 1, 1]),
                (Cones.HypoGeoMean{T}(3), -1, T[1, 1, 1]),
            ),
            c in (T == BigFloat ? (1, 2^24) : (1,))

            G = reshape(T[-d, 0, 0], 3, 1)
            cones = Cone{T}[cone]
            model = Hypatia.Models.Model{T}(T[c], zeros(T, 0, 1), T[], G, β * h, cones)
            solver = Solvers.Solver{T}(verbose = false)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 0 atol = 2 * β * c * solver.tol_rel_opt
        end
    end

    @testset "default options tests" begin
        println("starting default options tests")
        inst_defaults = vcat(inst_preproc, inst_infeas, inst_cones_many)
        for inst_name in inst_defaults
            default_tol_relax = get(inst_relaxed, inst_name, nothing)
            options = (; default_options..., default_tol_relax)
            test_instance_solver(inst_name, Float64, options)
        end
    end

    @testset "no preprocess tests" begin
        println("\nstarting no preprocess tests")
        for inst_name in inst_cones_few
            T = Float64
            # the solutions of the linear systems are less accurate with these options
            default_tol_relax = (inst_name == "wsosinterpepinormone1" ? 10 : nothing)
            options = (;
                default_options...,
                rescale = false,
                preprocess = false,
                reduce = false,
                syssolver = Solvers.SymIndefDenseSystemSolver{T}(),
                default_tol_relax,
            )
            test_instance_solver(inst_name, T, options)
        end
    end

    @testset "singular LHS, dependent equalities" begin
        T = Float64
        n = 6
        model = Hypatia.Models.Model{T}(
            T.(1:n),
            ones(T, 2, n),
            fill(T(n), 2),
            Matrix{T}(-I, n, n),
            zeros(T, n),
            Cone{T}[Cones.Nonnegative{T}(n)],
        )
        solver = Solvers.Solver{T}(;
            verbose = false,
            iter_limit = 30,
            preprocess = false,
            reduce = false,
            rescale = false,
            syssolver = Solvers.SymIndefDenseSystemSolver{T}(),
        )
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test Solvers.get_primal_obj(solver) ≈ n atol = 1e-5
    end

    @testset "indirect solvers tests" begin
        println("\nstarting indirect solvers tests")
        for inst_name in vcat(inst_preproc, inst_indirect), T in diff_reals
            syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
            test_instance_solver(inst_name, T, (; default_options..., syssolver))
        end
    end

    @testset "residuals of iterative solves, $T" for T in all_reals
        max_prods = Ref(0)
        for convert_op in (Matrix, sparse)
            op = ProductOperator(ones(T, 2, 2), Ref(1000))
            @test_throws ErrorException convert_op(op)
        end

        # the solver at the initial point
        function get_solver(A, b, G, h, cones)
            model = Hypatia.Models.Model{T}(ones(T, size(G, 2)), A, b, G, h, cones)
            syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
            options = (; preprocess = false, rescale = false)
            solver =
                Solvers.Solver{T}(; verbose = false, iter_limit = 0, syssolver, options...)
            Solvers.load(solver, model)
            max_prods[] = 1000
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.IterationLimit
            return solver
        end

        # solve for rhs_sub from sol_sub, and return the largest ratio of a residual to its limit
        # that the solver reports, which is the true one
        function get_ratio(solver, max_res; tau = one(T))
            (; rhs_sub, sol_sub, block_solver) = solver.config.syssolver
            fill!(solver.max_res.vec, max_res)
            max_prods[] = 1000
            ratio = Solvers.solve_iterative(block_solver, solver, sol_sub, rhs_sub, tau)
            max_prods[] = 1000
            (; model) = solver
            x_res = rhs_sub.x - model.A' * sol_sub.y - model.G' * sol_sub.z
            y_res = rhs_sub.y - model.A * sol_sub.x
            true_res = norm([x_res; y_res], Inf)
            @test ratio * (max_res / (2 * tau)) ≈ true_res atol = 1000 * eps(T)
            return ratio
        end

        cones = Cone{T}[
            Cones.Nonnegative{T}(3),
            Cones.EpiNormInf{T, T}(4, use_dual = true),
            Cones.EpiRelEntropy{T}(5),
        ]
        # the last equality depends on the others, and is smaller
        A = T[1 1 1 1 1 1; 1 -1 0 0 2 0; 2 0 1 1 3 1] ./ T[1, 1, 64]
        b = A * ones(T, 6)
        G = T[mod(i * j^2, 7) - 3 + 2 * (i == j) for i in 1:12, j in 1:6]
        # the last column can also depend on the others
        dep = Matrix{T}(I, 6, 6)
        dep[:, 6] = T[1, 2, 3, 0, 0, 0] / 8
        rhs_x = T.(1:6)
        rhs_z = T[mod(5i, 7) for i in 1:12]

        for (A, G, has_sol) in ((A, G, true), (A * dep, G * dep, false)),
            is_operator in (false, true)

            A_data = (is_operator ? ProductOperator(A, max_prods) : A)
            solver =
                get_solver(A_data, b, ProductOperator(G, max_prods), ones(T, 12), cones)
            W = zeros(T, 12, 12)
            for (cone_k, idxs_k) in zip(solver.model.cones, solver.model.cone_idxs)
                is_dual = Cones.use_dual_barrier(cone_k)
                W[idxs_k, idxs_k] = (is_dual ? Cones.inv_hess : Cones.hess)(cone_k)
            end
            (; rhs_sub, sol_sub) = solver.config.syssolver
            (; x, z) = sol_sub

            function solve_rhs(max_res, rhs_x, rhs_y)
                rhs_sub.x .= rhs_x
                rhs_sub.y .= rhs_y
                rhs_sub.z .= rhs_z
                fill!(sol_sub.vec, 0)
                ratio = get_ratio(solver, max_res; tau = T(1) / 8)
                @test z ≈ W * G * x - rhs_z
                return ratio
            end

            max_res = sqrt(eps(T))
            rhs_y = A * T[1, 2, 3, 1, 2, 3]
            # contradictory equalities
            @test 1 < solve_rhs(max_res, rhs_x, rhs_y + [0, 0, 1]) < Inf
            # the columns only allow a solution if they are independent
            @test (solve_rhs(max_res, rhs_x, rhs_y) <= 1) == has_sol
            if has_sol
                # x is unique
                K = [G'*W*G A[1:2, :]'; A[1:2, :] zeros(T, 2, 2)]
                sol = Symmetric(K) \ [rhs_x + G' * rhs_z; rhs_y[1:2]]
                @test x ≈ sol[1:6] rtol = 100 * max_res
                # the solve ends at the rounding errors if the limits are below them
                @test 1 < solve_rhs(4 * floatmin(T), rhs_x, rhs_y) < Inf
                @test x ≈ sol[1:6] rtol = 1000 * eps(T)
            end

            # there is no solution if a right-hand side is not finite
            for val in (NaN, Inf)
                rhs_sub.x[1] = val
                fill!(sol_sub.vec, 0)
                (; block_solver) = solver.config.syssolver
                ratio =
                    Solvers.solve_iterative(block_solver, solver, sol_sub, rhs_sub, one(T))
                @test isinf(ratio) && all(isnan, sol_sub.vec)
            end
        end

        # the second product with G is the first one of conjugate gradients. If it is wrong, the next
        # solution is worse than the start, so the start is returned
        num_prods = Ref(0)
        wrong_prod = Ref(0)
        get_prod(x) = (G * x) / ((num_prods[] += 1) == wrong_prod[] ? 1024 : 1)
        G_op = LinearMaps.LinearMap{T}(get_prod, y -> G' * y, 12, 6)
        solver = get_solver(zeros(T, 0, 6), T[], G_op, ones(T, 12), cones)
        (; rhs_sub, sol_sub) = solver.config.syssolver
        rhs_sub.x .= rhs_x
        rhs_sub.z .= rhs_z
        ratios = map((0, 2)) do wrong
            wrong_prod[] = wrong
            num_prods[] = 0
            fill!(sol_sub.vec, 1)
            ratio = get_ratio(solver, eps(T)^2)
            @test num_prods[] > 3
            @test (sol_sub.x == ones(T, 6)) == (wrong == 2)
            return ratio
        end
        @test ratios[1] < ratios[2] < Inf

        # the largest entries of the start or of the right-hand side cancel in the solution
        cones = Cone{T}[Cones.Nonnegative{T}(1)]
        for (p, sol_y, rhs_z) in ((1, 4 / eps(T), 0), (0, 0, 2 / eps(T)))
            solver = get_solver(ones(T, p, 1), ones(T, p), ones(T, 1, 1), T[2], cones)
            (; rhs_sub, sol_sub) = solver.config.syssolver
            fill!(rhs_sub.vec, 0)
            rhs_sub.x .= 1
            rhs_sub.z .= rhs_z
            fill!(sol_sub.vec, 0)
            sol_sub.y .= sol_y
            get_ratio(solver, one(T))
        end
        # the limits can be zero
        fill!(rhs_sub.vec, 0)
        fill!(sol_sub.vec, 0)
        @test iszero(get_ratio(solver, zero(T)))

        # no variables
        for p in (0, 1)
            solver = get_solver(zeros(T, p, 0), zeros(T, p), zeros(T, 1, 0), T[1], cones)
            (; rhs_sub, sol_sub) = solver.config.syssolver
            fill!(rhs_sub.vec, 1)
            fill!(sol_sub.vec, 0)
            @test get_ratio(solver, one(T)) == 2 * p
            @test sol_sub.z == [-1]
            # z is not finite, which the residuals do not show
            rhs_sub.z .= Inf
            (; block_solver) = solver.config.syssolver
            ratio = Solvers.solve_iterative(block_solver, solver, sol_sub, rhs_sub, one(T))
            @test isinf(ratio) && all(isnan, sol_sub.vec)
        end
    end

    @testset "iterative solve with underflow" begin
        # the squares of the smallest entries of the residual underflow in the curvature. So the
        # first step is 1.5 times too long, and without a test for this, the residual changes its
        # sign in every step after it, and never gets smaller
        T = Float64
        n = 72
        max_prods = Ref(1000)
        G = ProductOperator(Matrix{T}(ldexp(one(T), -507) * I, n, n), max_prods)
        cones = Cone{T}[Cones.Nonnegative{T}(n)]
        model =
            Hypatia.Models.Model{T}(zeros(T, n), zeros(T, 0, n), T[], G, ones(T, n), cones)
        syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
        options = (; rescale = false)
        solver = Solvers.Solver{T}(; verbose = false, iter_limit = 0, syssolver, options...)
        Solvers.load(solver, model)
        Solvers.solve(solver)
        @test Cones.hess(only(solver.model.cones)) ≈ I
        (; rhs_sub, sol_sub, block_solver) = syssolver
        fill!(rhs_sub.vec, 0)
        rhs_sub.x .= ldexp.([fill(3, 3); fill(1, 5); fill(0.5, 64)], -30)
        fill!(sol_sub.vec, 0)
        fill!(solver.max_res.vec, 1e-30)
        ratio = Solvers.solve_iterative(block_solver, solver, sol_sub, rhs_sub, one(T))
        @test 1 < ratio < Inf
    end

    @testset "iterative solves with dependent rows or columns, $T" for T in all_reals
        max_prods = Ref(0)
        function get_solver(c, A, b, G; rescale)
            cones = Cone{T}[Cones.Nonnegative{T}(size(G, 1))]
            model = Hypatia.Models.Model{T}(c, A, b, G, zeros(T, size(G, 1)), cones)
            syssolver = Solvers.SymIndefIndirectSystemSolver{T}()
            options = (; preprocess = false, rescale, syssolver)
            solver = Solvers.Solver{T}(; verbose = false, options...)
            Solvers.load(solver, model)
            return solver
        end
        function check_solve(solver, is_consistent)
            max_prods[] = 100_000
            Solvers.solve(solver)
            status = Solvers.get_status(solver)
            if is_consistent
                @test status == Solvers.Optimal
                @test Solvers.get_primal_obj(solver) ≈ 1 rtol = 10 * solver.tol_rel_opt
            else
                # a certificate is not always found, but the solve ends. NearOptimal allows relative
                # residuals of 0.35 for Float32, so it is no error there
                @test status != Solvers.Optimal
                @test T == Float32 || status != Solvers.NearOptimal
            end
            # the next solve does not start from a solution that is not finite
            fill!(solver.config.syssolver.sol_const.vec, NaN)
            return
        end

        for rescale in (false, true)
            # minimize sum_i i*x_i subject to sum(x) = b_1, 2*sum(x) = b_2, x ≥ 0. After rescaling,
            # the rows are only equal except for rounding errors
            A = T[i for i in 1:2, j in 1:6]
            G = Matrix{T}(-I, 6, 6)
            for (A, G) in ((A, G), ProductOperator.((A, G), Ref(max_prods)))
                solver = get_solver(T.(1:6), A, T[1, 2], G; rescale)
                for (b, is_consistent) in
                    ((T[1, 2], true), (T[-2, 1], false), (T[1, 2], true))
                    Solvers.modify_b(solver, b)
                    check_solve(solver, is_consistent)
                end
            end
        end

        # minimize x_1 + 2*x_2 + c_3*x_3 subject to sum(x) = 1, x_1 + x_3 ≥ 0, x_2 ≥ 0, which is
        # unbounded unless c_3 = 1. The last three do not end for BigFloat, Float64 and Float32 if the
        # solver goes on although x does not change
        G = ProductOperator(T[-1 0 -1; 0 -1 0], max_prods)
        for c_3 in (1, 3, 9, 17, 52, 144)
            solver = get_solver(T[1, 2, c_3], T[1 1 1], T[1], G; rescale = false)
            check_solve(solver, c_3 == 1)
        end
    end

    @testset "system solvers tests" begin
        println("\nstarting system solvers tests")
        syssolvers = [
            (Solvers.SymIndefDenseSystemSolver, all_reals),
            (Solvers.SymIndefSparseSystemSolver, [Float64]),
            (Solvers.QRCholDenseSystemSolver, all_reals),
        ]
        # the default sparse cache uses CHOLMOD, which is GPL
        Hypatia.USE_GPL_LIBS || filter!(s -> !(s[2] == [Float64]), syssolvers)
        for inst_name in inst_minimal,
            (syssolver, real_types) in syssolvers,
            T in real_types

            options = (; default_options..., syssolver = syssolver{T}(), reduce = false)
            name = Solvers.solver_name(options.syssolver)
            test_instance_solver(inst_name, T, options, name)
        end

        # minimize x subject to x ≥ 1, where the transpose of G is a vector
        for (syssolver, _) in syssolvers
            T = Float64
            cones = Cone{T}[Cones.Nonnegative{T}(1)]
            model = Hypatia.Models.Model{T}(T[1], zeros(T, 0, 1), T[], T[-1]', T[-1], cones)
            solver = Solvers.Solver{T}(
                verbose = false,
                syssolver = syssolver{T}(),
                reduce = false,
            )
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1
        end

        # the 6x6 system in (x, y, z, tau, s, kap) at the top of systemsolvers/common.jl
        function full_matrix(solver::Solvers.Solver{T}) where {T <: Real}
            (; n, p, q, c, A, b, G, h, cones, cone_idxs) = solver.model
            # the equations of the cones are Z*z + S*s = srhs. The cones have the point divided by
            # sqrt(mu), where the Hessian is mu*H_k
            (Z, S) = (Matrix{T}(I, q, q), Matrix{T}(I, q, q))
            for (cone_k, idxs_k) in zip(cones, cone_idxs)
                H = (Cones.use_dual_barrier(cone_k) ? Z : S)
                H[idxs_k, idxs_k] = Cones.hess(cone_k)
            end
            O(i, j) = zeros(T, i, j)
            return Matrix(
                [
                    O(n, n) A' G' c O(n, q) O(n, 1)
                    -A O(p, p) O(p, q) b O(p, q) O(p, 1)
                    -G O(q, p) O(q, q) h -I(q) O(q, 1)
                    -c' -b' -h' 0 O(1, q) -1
                    O(q, n) O(q, p) Z O(q, 1) S O(q, 1)
                    O(1, n + p + q) solver.mu / solver.point.tau[]^2 O(1, q) 1
                ],
            )
        end

        @testset "matrices and directions" begin
            T = Float64
            # diagonal, sparse and dense (inverse) Hessians in both orientations
            mixed_cones = Cone{T}[
                Cones.Nonnegative{T}(3),
                Cones.EpiNormInf{T, T}(4, use_dual = true),
                Cones.EpiRelEntropy{T}(5),
                Cones.HypoPerLog{T}(4, use_dual = true),
                Cones.EpiNormInf{T, Complex{T}}(5),
                Cones.EpiRelEntropy{T}(7, use_dual = true),
                Cones.HypoPerLog{T}(3),
            ]
            # the sparse system solver adds two rows for each of the first two cones
            split_cones = Cone{T}[
                Cones.EpiNormEucl{T}(20),
                Cones.HypoGeoMean{T}(9, use_dual = true),
                Cones.HypoPerLog{T}(4),
            ]
            for (cones, p) in ((mixed_cones, 0), (mixed_cones, 2), (split_cones, 2)),
                iter_limit in (0, 3)

                q = sum(Cones.dimension, cones)
                n = div(q, 2)
                Random.seed!(1)
                (A, G) = (sparse(rand(T, p, n)), sprandn(T, q, n, 0.5))
                (c, b, h) = (rand(T, n), rand(T, p), rand(T, q))
                model = Hypatia.Models.Model{T}(c, A, b, G, h, cones)
                syssolver = Solvers.SymIndefDenseSystemSolver{T}()
                solver = Solvers.Solver{T}(; default_options..., iter_limit, syssolver)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == Solvers.IterationLimit

                function get_lhs(syssolver)
                    Solvers.load(syssolver, solver)
                    @test Solvers.update_lhs(syssolver, solver)
                    return syssolver.block_solver.lhs
                end
                dense_lhs = Matrix(get_lhs(syssolver))
                if Hypatia.USE_GPL_LIBS && cones === mixed_cones
                    sparse_lhs = Matrix(get_lhs(Solvers.SymIndefSparseSystemSolver{T}()))
                    @test tril(sparse_lhs, -1) == tril(dense_lhs, -1)
                    shifts = abs.(diag(sparse_lhs - dense_lhs))
                    @test all(0 .< shifts .< 1e-6 * (1 .+ abs.(diag(dense_lhs))))
                end

                # the directions are those of a dense LU factorization of the 6x6 system
                rhs = Solvers.Point(solver.model)
                rhs.vec .= rand(T, length(rhs.vec))
                full_dir = lu(full_matrix(solver)) \ rhs.vec
                dir = solver.stepper.dir
                dir.vec .= full_dir
                @test Solvers.apply_lhs(solver.stepper, solver).vec ≈ rhs.vec
                # the largest residuals for the iterative solver
                fill!(solver.max_res.vec, 1e-10)
                test_solvers = [
                    (Solvers.SymIndefDenseSystemSolver{T}(), 1e-8),
                    (Solvers.QRCholDenseSystemSolver{T}(use_dual_form = false), 1e-8),
                    (Solvers.QRCholDenseSystemSolver{T}(use_dual_form = true), 1e-8),
                    (Solvers.SymIndefIndirectSystemSolver{T}(), 1e-8),
                ]
                Hypatia.USE_GPL_LIBS &&
                    push!(test_solvers, (Solvers.SymIndefSparseSystemSolver{T}(), 1e-4))
                for (syssolver, tol) in test_solvers
                    Solvers.load(syssolver, solver)
                    @test Solvers.update_lhs(syssolver, solver)
                    fill!(dir.vec, NaN)
                    Solvers.solve_system(syssolver, solver, dir, rhs)
                    @test dir.vec ≈ full_dir rtol = tol
                    @test Solvers.apply_lhs(solver.stepper, solver).vec ≈ rhs.vec rtol = tol
                end
            end
        end
    end

    @testset "primal and dual form of QRChol" begin
        println("\nstarting tests of the forms of QRChol")
        for (inst_names, real_types) in
            ((inst_minimal, all_reals), (inst_cones_few, [Float64])),
            inst_name in inst_names,
            T in real_types,
            use_dual_form in (false, true)

            syssolver = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form)
            default_tol_relax = get(inst_relaxed, inst_name, nothing)
            options = (; default_options..., default_tol_relax, syssolver)
            test_instance_solver(inst_name, T, options, "use_dual_form = $use_dual_form")
        end
    end

    @testset "directions of QRChol, $T" for T in all_reals
        test_rand(k) = T[cospi(T(i^2) / 7 + T(i) / 5) for i in 1:k]
        # the direction for a right-hand side solves the full system, in either form
        function test_direction(A, G, cones, use_dual_form; opts...)
            (p, (q, n)) = (size(A, 1), size(G))
            # some equalities can be dependent, but they are all consistent
            c = -Matrix(A)' * test_rand(p) - Matrix(G)' * test_rand(q)
            b = Matrix(A) * test_rand(n)
            model = Hypatia.Models.Model{T}(c, A, b, G, test_rand(q), cones)
            syssolver = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form)
            options = (; default_options..., opts..., syssolver, iter_limit = 0)
            solver = Solvers.Solver{T}(; options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            # the numbers of variables of the two forms, after the reduction
            dim_primal = rank(Matrix([A; G])) - rank(Matrix(A))
            dim_dual = q - dim_primal
            is_dual = dim_primal > 0 && something(use_dual_form, dim_dual < dim_primal)
            @test size(syssolver.lhs_sub, 1) == (is_dual ? dim_dual : dim_primal)
            @test Solvers.update_lhs(syssolver, solver)
            rhs = Solvers.Point(solver.model)
            rhs.vec .= test_rand(length(rhs.vec))
            dir = solver.stepper.dir
            fill!(dir.vec, NaN)
            Solvers.solve_system(syssolver, solver, dir, rhs)
            # the residual of each block of equations is small compared to its terms; the Hessians at the
            # initial point and their inverses are of size about 1
            res = Solvers.apply_lhs(solver.stepper, solver)
            (; A, b, c, G, h) = solver.model
            (x, y, z, tau, s, kap) = norm.((dir.x, dir.y, dir.z, dir.tau, dir.s, dir.kap))
            sizes = (
                x = norm(A) * y + norm(G) * z + norm(c) * tau,
                y = norm(A) * x + norm(b) * tau,
                z = norm(G) * x + norm(h) * tau + s,
                tau = norm(c) * x + norm(b) * y + norm(h) * z + kap,
                s = z + s,
                kap = tau + kap,
            )
            for (block, block_size) in pairs(sizes)
                res_norm = norm(getproperty(res, block) - getproperty(rhs, block))
                @test res_norm <= 50 * eps(T) * block_size
            end
        end

        cones = Cone{T}[
            Cones.Nonnegative{T}(3),
            Cones.EpiNormInf{T, T}(4, use_dual = true),
            Cones.EpiRelEntropy{T}(5),
            Cones.EpiRelEntropy{T}(5, use_dual = true),
            Cones.PosSemidefTri{T, T}(6),
            Cones.HypoPerLog{T}(4, use_dual = true),
            # a cone with an explicit Hessian
            Cones.LinMatrixIneq{T, T}([Matrix{T}(I, 2, 2), T[1 0; 0 -1], T[0 1; 1 0]]),
        ]
        q = sum(Cones.dimension, cones)
        half = div(q, 2)
        test_matrix(m, n) =
            T[3 * (i == j) + cospi(T(i * j) / 7 + T(i) / 5) for i in 1:m, j in 1:n]
        for (n, p) in
            ((0, 0), (5, 0), (5, 2), (5, 5), (half, 0), (half + 1, 0), (q, 0), (q + 4, 4)),
            use_dual_form in (nothing, false, true)

            M = test_matrix(p + q, n)
            test_direction(M[1:p, :], M[(p + 1):end, :], cones, use_dual_form)
        end

        # types of A and G, with dependent and zero rows and columns
        cones = Cone{T}[Cones.Nonnegative{T}(4), Cones.EpiNormEucl{T}(5)]
        M = test_matrix(12, 5)
        M[6, :] .= 0
        (A, G) = (M[1:3, :], M[4:12, :])
        A_dep = [A; A[1:1, :] - A[2:2, :]; zeros(T, 1, 5)]
        add_cols(M) = [M M[:, 1] + M[:, 2] zero(M[:, 1])]
        for A in (A[1:0, :], A_dep),
            add in (identity, add_cols),
            type in (Matrix, sparse, M -> permutedims(M)'),
            use_dual_form in (false, true),
            rescale in (false, true)

            opts = (; rescale, use_dense_model = false)
            test_direction(type(add(A)), type(add(G)), cones, use_dual_form; opts...)
        end

        # the dual form at a point where the Hessian has large or small entries
        function get_direction(c, G, point, rhs, refine)
            (q, n) = size(G)
            cone = Cones.Nonnegative{T}(q)
            model = Hypatia.Models.Model{T}(
                c,
                zeros(T, 0, n),
                T[],
                G,
                zeros(T, q),
                Cone{T}[cone],
            )
            syssolver = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form = true)
            options = (; default_options..., syssolver, rescale = false, iter_limit = 0)
            solver = Solvers.Solver{T}(; options...)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            Cones.load_point(cone, point)
            Cones.reset_data(cone)
            @test Cones.is_feas(cone)
            Cones.grad(cone)
            (solver.mu, solver.point.tau[]) = (1, 1)
            fill!(solver.max_res.vec, 10 * eps(T))
            @test Solvers.update_lhs(syssolver, solver)
            stepper = solver.stepper
            stepper.rhs.vec .= rhs
            if refine
                @test Solvers.get_directions(stepper, solver)
            else
                Solvers.solve_system(syssolver, solver, stepper.dir, stepper.rhs)
            end
            @test Solvers.apply_lhs(stepper, solver).vec ≈ rhs
            return stepper.dir
        end
        large = T(2)^(div(precision(T), 2) + 1)
        # z is rounded to 1, for which the equation of the cone gives s = 0 instead of -1
        rounded =
            get_direction([1 / abs2(large)], T[-1;;], [large], T[-1, 0, 1, 1, 0], false)
        @test rounded.s ≈ [-1]
        # s for v = 0 is abs2(large), but the final s is 1, so the digits of s cancel before the refinement
        unit = T[0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
        refined = get_direction(zeros(T, 2), T[1 0; 0 1; 1 0], [large, 1, 1], unit, true)
        @test refined.x ≈ [-1, 0]
        @test refined.s ≈ [1, 0, 1]
    end

    @testset "form of QRChol for a model with equalities, $T" for T in all_reals
        # without the reduction, the setup does not have the QR factorization of G, which the dual form
        # needs, even if all equalities are removed because they are dependent
        for G in (T[-1;;], T[-1 0; 0 -1; -1 -1]), num_eq in (0, 1), reduce in (false, true)
            (q, n) = size(G)
            h = [zeros(T, q - 1); -one(T)]
            cones = Cone{T}[Cones.Nonnegative{T}(q)]
            (A, b) = (zeros(T, num_eq, n), zeros(T, num_eq))
            model = Hypatia.Models.Model{T}(ones(T, n), A, b, G, h, cones)
            syssolver = Solvers.QRCholDenseSystemSolver{T}()
            solver = Solvers.Solver{T}(; default_options..., syssolver, reduce)
            Solvers.load(solver, model)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ 1 atol = sqrt(sqrt(eps(T)))
            is_dual = reduce || iszero(num_eq)
            @test size(syssolver.lhs_sub, 1) == (is_dual ? q - n : n)
        end
    end

    @testset "factorizations for the dual form of QRChol, $T" for T in all_reals
        # more than one block of reflectors, and reflectors that are the identity
        M = T[cospi(T(i * j) / 7 + T(i) / 5) for i in 1:70, j in 1:40]
        for F in (M, M[1:40, :], -Matrix{T}(I, 40, 40), [Matrix{T}(I, 40, 40); M])
            Q = qr(F, ColumnNorm()).Q
            Q_block = Solvers.block_reflectors(Q)
            rhs = T[i - 2j for i in 1:size(F, 1), j in 1:3]
            tol = 1000 * eps(T) * norm(rhs)
            @test norm(Q_block * rhs - Q * rhs) <= tol
            @test norm(Q_block' * rhs - Q' * rhs) <= tol
        end

        # singular, but positive definite after a relative change of the diagonal by rounding errors
        mat = Symmetric(ones(T, 3, 3), :U)
        for retry in (false, true)
            fact = Hypatia.posdef_fact_copy!(zero(mat), mat, true, retry)
            @test (fact isa Cholesky) == retry
        end
        # not positive semidefinite
        mat = Symmetric(T[1 2; 2 1], :U)
        fact = Hypatia.posdef_fact_copy!(zero(mat), mat, true, true)
        @test !(fact isa Cholesky)
        @test fact \ T[3, 3] ≈ ones(T, 2)
    end

    @testset "QRChol with modified data, $T" for T in all_reals
        # the setup is only reused if no equalities were removed, and the result is the same
        A = T[1 1 1 1; 1 2 3 4]
        (c, b, h) = (T[3, 1, 4, 1], A * ones(T, 4), zeros(T, 4))
        (c_new, b_new, h_new) = (T[1, 5, 1, 5], A * T[1, 2, 2, 1], T[1, 0, 2, 0] / 8)
        for use_dual_form in (false, true), E in (T[1 0; 0 1], T[1 0; 0 1; 1 1])
            function get_solver(c, b, h)
                cones = Cone{T}[Cones.Nonnegative{T}(4)]
                model = Hypatia.Models.Model{T}(c, E * A, E * b, -one(T) * I, h, cones)
                syssolver = Solvers.QRCholDenseSystemSolver{T}(; use_dual_form)
                options = (; default_options..., syssolver, rescale = false)
                solver = Solvers.Solver{T}(; options...)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                return solver
            end
            solver = get_solver(c, b, h)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test solver.reuse_setup == (size(E, 1) == 2)
            Solvers.modify_c(solver, c_new)
            Solvers.modify_b(solver, E * b_new)
            Solvers.modify_h(solver, h_new)
            Solvers.solve(solver)
            fresh = get_solver(c_new, b_new, h_new)
            @test Solvers.get_status(solver) == Solvers.get_status(fresh) == Solvers.Optimal
            @test Solvers.get_num_iters(solver) == Solvers.get_num_iters(fresh)
            @test Solvers.get_x(solver) ≈ Solvers.get_x(fresh)
        end
    end

    @testset "choice of the system solver, $T" for T in (Float32, Float64)
        (Dense, Sparse, SymIndefDense) = (
            Solvers.QRCholDenseSystemSolver{T},
            Solvers.SymIndefSparseSystemSolver{T},
            Solvers.SymIndefDenseSystemSolver{T},
        )
        has_sparse = (T == Float64 && Hypatia.USE_GPL_LIBS)
        # minimize the sum of x subject to x ≥ 1, and with one constraint on the sum
        n = 100
        function get_model(A, G)
            (b, cones) = (sum(A, dims = 2)[:], Cone{T}[Cones.Nonnegative{T}(n)])
            return Hypatia.Models.Model{T}(ones(T, n), A, b, G, -ones(T, n), cones)
        end
        function used_syssolver(solver, obj = n)
            Solvers.solve(solver)
            @test Solvers.get_status(solver) == Solvers.Optimal
            @test Solvers.get_primal_obj(solver) ≈ obj rtol = sqrt(sqrt(eps(T)))
            return solver.config.syssolver
        end
        function used_syssolver(model::Hypatia.Models.Model; options...)
            solver = Solvers.Solver{T}(; default_options..., options...)
            Solvers.load(solver, model)
            return used_syssolver(solver)
        end

        G = sparse(-one(T) * I, n, n)
        for A in (spzeros(T, 0, n), sparse(ones(T, 1, n)))
            # the type of the data does not matter
            G_op = LinearMaps.LinearMap(Matrix(G))
            for G2 in (G, Matrix(G), -I, Symmetric(G), G', UpperTriangular(G), G_op),
                A2 in (A, Matrix(A)),
                rescale in (false, true)

                syssolver = used_syssolver(get_model(A2, G2); rescale)
                @test syssolver isa (has_sparse ? Sparse : Dense)
            end
            # each option is used, also if the system solver has to be another one for it
            model = get_model(A, G)
            syssolver = Dense()
            @test used_syssolver(model; syssolver) === syssolver
            for (options, S) in (
                ((; reduce = true), Dense),
                ((; use_dense_model = true), Dense),
                ((; reduce = false), has_sparse ? Sparse : Dense),
                # without equalities, G stays sparse and the matrix of the dual form is empty
                (
                    (; use_dense_model = false),
                    has_sparse && size(A, 1) == 1 ? Sparse : Dense,
                ),
                ((; preprocess = false), has_sparse ? Sparse : SymIndefDense),
                ((; preprocess = false, use_dense_model = true), SymIndefDense),
            )
                @test used_syssolver(model; options...) isa S
            end
        end

        # a modified model keeps the system solver, but another model can need another one
        solver = Solvers.Solver{T}(; default_options...)
        Solvers.load(solver, get_model(spzeros(T, 0, n), G))
        syssolver = used_syssolver(solver)
        @test syssolver isa (has_sparse ? Sparse : Dense)
        Solvers.modify_h(solver, fill(T(-2), n))
        @test used_syssolver(solver, 2n) === syssolver
        G_full = T[-(i == j) - cos(i * j) / 2n for i in 1:n, j in 1:n]
        Solvers.load(solver, get_model(spzeros(T, 0, n), G_full))
        Solvers.solve(solver)
        @test Solvers.get_status(solver) == Solvers.Optimal
        @test solver.config.syssolver isa Dense
        @test isnothing(solver.syssolver)

        # entries that are zero as numbers of type T do not count
        for (x, S) in ((big"1e-400", has_sparse ? Sparse : Dense), (big"1e-6", Dense))
            G_wide = BigFloat[i == j ? -1 : x for i in 1:n, j in 1:n]
            @test used_syssolver(get_model(spzeros(T, 0, n), G_wide)) isa S
        end
    end

    if Hypatia.USE_GPL_LIBS
        @testset "operations of a sparse factorization" begin
            T = Float64
            cache = Hypatia.SparseSymCache{T}()
            (n, k) = (20, 5)
            @test Hypatia.fact_ops(cache, sparse(tril(ones(n, n)))) == sum(abs2, 1:n)
            # no fill if the dense column is eliminated last
            arrow = sparse([1:n; fill(k, n)], [1:n; 1:n], 1.0)
            @test Hypatia.fact_ops(cache, sparse(tril(arrow + arrow'))) == 4 * (n - 1) + 1

            # the system solver used for a model. The choice is made in the setup
            function get_syssolver(model; options...)
                solver = Solvers.Solver{T}(; default_options..., iter_limit = 0, options...)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                return solver.config.syssolver
            end
            (Dense, Sparse) =
                (Solvers.QRCholDenseSystemSolver{T}, Solvers.SymIndefSparseSystemSolver{T})

            # the lower bound for G = [-I; 0] with n columns, for one other cone and an orthant. The
            # other cone has a dense inverse Hessian, or 3 entries in each column and 2 added rows.
            # Either part of the bound can be larger
            full_cone(d) = Cones.HypoRootdetTri{T, T}(d)
            for (n, d, q, S, cone) in (
                (100, 2, 500, Sparse, full_cone(2)),
                (100, 22, 100, Dense, full_cone(22)),
                (100, 22, 100, Sparse, Cones.EpiNormEucl{T}(22)),
            )
                (A, G) = (spzeros(T, 0, n), sparse(1:n, 1:n, -one(T), q, n))
                cones = Cone{T}[cone, Cones.Nonnegative{T}(q - d)]
                model = Hypatia.Models.Model{T}(ones(T, n), A, T[], G, ones(T, q), cones)
                is_split = Solvers.is_split(cone)
                (cone_nz, cone_ops) = if is_split
                    (3d + 2, (3d + 2)^2 / (d + 2))
                else
                    (d * (d + 1) / 2, sum(abs2, 1:d))
                end
                bounds = (
                    (2n + cone_nz + (q - d))^2 / (n + q + 2 * is_split),
                    cone_ops + (q - d),
                )
                @test (bounds[1] > bounds[2]) == (d == 2 || is_split)
                @test Solvers.min_factor_ops(model) ≈ maximum(bounds)
                block_solver = Solvers.SymIndefSparseSystemSolver{T}().block_solver
                Solvers.load(block_solver, model)
                @test Hypatia.fact_ops(cache, block_solver.lhs) >= maximum(bounds)
                @test get_syssolver(model) isa S
            end

            # the number of operations is that of the dense system solver used otherwise
            n = 100
            cones = Cone{T}[full_cone(22), Cones.Nonnegative{T}(n - 22)]
            for p in (0, 1),
                (options, S) in (
                    ((;), Dense),
                    # the matrix has side p + 2n
                    ((; preprocess = false), Sparse),
                    # with equalities, the matrix has side n - p, and otherwise q - n = 0
                    ((; reduce = false), p == 1 ? Sparse : Dense),
                )

                model = Hypatia.Models.Model{T}(
                    ones(n),
                    ones(p, n),
                    ones(p),
                    -I,
                    ones(n),
                    cones,
                )
                @test get_syssolver(model; options...) isa S
            end

            # the inverse Hessian of this cone is dense only in the first column and row
            n = 100
            G = sparse(2:(n + 1), 1:n, -one(T), n + 1, n)
            cones = Cone{T}[Cones.EpiRelEntropy{T}(n + 1)]
            (A, h) = (spzeros(T, 0, n), ones(T, n + 1))
            model = Hypatia.Models.Model{T}(ones(T, n), A, T[], G, h, cones)
            @test get_syssolver(model) isa Sparse
        end
    end

    @testset "vector cones with two added rows, $T" for T in (Float32, Float64)
        weights(n) = fill(inv(T(n)), n)
        function get_cones(q, use_dual)
            return Cone{T}[
                Cones.EpiNormInf{T, T}(q),
                Cones.EpiNormEucl{T}(q),
                Cones.EpiPerSquare{T}(q),
                Cones.HypoPerLog{T}(q; use_dual),
                Cones.GeneralizedPower{T}(weights(3), q - 3; use_dual),
                Cones.HypoPowerMean{T}(weights(q - 1); use_dual),
                Cones.HypoGeoMean{T}(q; use_dual),
            ]
        end

        # they take fewer entries from dimension 6 on
        @test all(!Solvers.is_split, get_cones(5, false))
        @test all(Solvers.is_split, get_cones(6, false))
        # the block of the third cone is the Hessian, which has fewer entries
        other_cones = Cone{T}[
            Cones.Nonnegative{T}(6),
            Cones.PosSemidefTri{T, T}(6),
            Cones.EpiNormInf{T, T}(6; use_dual = true),
            Cones.EpiNormInf{T, Complex{T}}(7),
        ]
        @test !any(Solvers.is_split, other_cones)

        # two of these cones and one with a full block between them
        for use_dual in (false, true), cone in get_cones(7, use_dual)
            cones =
                Cone{T}[cone, Cones.PosSemidefTri{T, T}(6), last(get_cones(6, !use_dual))]
            qs = Cones.dimension.(cones)
            n = sum(qs)
            function initial_point(cone)
                Cones.setup_data!(cone)
                return Cones.set_initial_point!(zeros(T, Cones.dimension(cone)), cone)
            end
            # minimize a linear function over the points of the cones with a'x = 1. This set is
            # bounded because a is in the interior of the dual cones
            a = reduce(vcat, initial_point.(cones))
            c = T[cospi(T(i) / 3) for i in 1:n]
            function solve_model(syssolver)
                model = Hypatia.Models.Model{T}(c, a', ones(T, 1), -I, zeros(T, n), cones)
                solver = Solvers.Solver{T}(; default_options..., syssolver)
                Solvers.load(solver, model)
                Solvers.solve(solver)
                @test Solvers.get_status(solver) == Solvers.Optimal
                return solver
            end
            has_cholmod = (T == Float64 && Hypatia.USE_GPL_LIBS)
            fact_cache =
                (has_cholmod ? Hypatia.SparseSymCache{T}() : BunchKaufmanCache{T}())
            syssolver = Solvers.SymIndefSparseSystemSolver{T}(; fact_cache)
            tol = sqrt(sqrt(eps(T)))
            (solver, dense_solver) =
                solve_model.((syssolver, Solvers.SymIndefDenseSystemSolver{T}()))
            (obj, dense_obj) = Solvers.get_primal_obj.((solver, dense_solver))
            @test obj ≈ dense_obj atol = tol rtol = tol

            # the directions agree with those of the dense solver
            (; model) = solver
            (; block_solver) = syssolver
            dense = Solvers.Dense{T}()
            Solvers.load(dense, model)
            for cone in model.cones
                Cones.set_initial_point!(cone.point, cone)
                cone.point .+= c[eachindex(cone.point)] / 10
                Cones.reset_data(cone)
                @test Cones.is_feas(cone)
                Cones.grad(cone)
            end
            for s in (block_solver, dense)
                Solvers.update(s, model)
                @test Solvers.factorize_lhs(s, model)
            end
            for i in 1:2
                rhs = T[cospi(T(i * j) / 7) for j in 1:(2n + 1)]
                (sol, dense_sol) = (zero(rhs), zero(rhs))
                Solvers.solve_blocks(block_solver, sol, rhs)
                Solvers.solve_blocks(dense, dense_sol, rhs)
                @test sol ≈ dense_sol rtol = tol
            end

            # the entries are those of I, A, G and the cones. Each pivot has the right sign for every
            # order of elimination. The added rows can be first or last
            (; lhs) = block_solver
            nnz_data = (n + 1) + count(!iszero, a) + n
            @test nnz(lhs) == nnz_data + (3 * qs[1] + 2) + 21 + (3 * qs[3] + 2)
            (x, y, z, new) = (1:n, n + 1, (n + 2):(2n + 1), (2n + 2):(2n + 5))
            signs = [ones(n); -ones(n + 1); 1; 1; -1; -1]
            K = Symmetric(lhs, :L) + Diagonal([tol * signs[1:(n + 1)]; zeros(n + 4)])
            for perm in
                ([x; y; z; new], [new; x; y; z], [z; new; y; x], [reverse(new); z; x; y])
                mat = Matrix(K)[perm, perm]
                for j in axes(mat, 1)
                    @test mat[j, j] * signs[perm[j]] > 0
                    rest = (j + 1):size(mat, 1)
                    mat[rest, rest] -= mat[rest, j] * mat[j, rest]' / mat[j, j]
                end
            end

            # without these cones, the block solver loaded again needs no larger vectors
            (A, G, h) = (zeros(T, 0, 1), ones(T, 6, 1), zeros(T, 6))
            model = Hypatia.Models.Model{T}(T[1], A, T[], G, h, cones[2:2])
            Solvers.load(block_solver, model)
            @test isempty(block_solver.rhs) && isempty(block_solver.sol)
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
            (Solvers.SymIndefIndirectSystemSolver, all_reals),
        ]
        Hypatia.USE_GPL_LIBS || filter!(s -> !(s[2] == [Float64]), syssolvers)
        for inst_name in inst_modify,
            (syssolver, real_types) in syssolvers,
            T in real_types,
            rescale in (false, true),
            preprocess in (false, true),
            reduce in (false, true)

            reduce && syssolver == Solvers.SymIndefIndirectSystemSolver && continue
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
