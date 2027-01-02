#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
native test instances
=#

using Test
import Random
using LinearAlgebra
import LinearAlgebra.BlasReal
using SparseArrays
import LinearMaps
import CliqueTrees
import GenericLinearAlgebra.svdvals
import DynamicPolynomials
import Hypatia
import Hypatia.PolyUtils
import Hypatia.Cones
import Hypatia.Cones.Cone
import Hypatia.Solvers

# for epipersepspectral instances
sep_spectral_funs = [
    Cones.NegLogSSF(),
    Cones.NegEntropySSF(),
    Cones.NegSqrtSSF(),
    Cones.NegPower01SSF(3 // 10),
    Cones.Power12SSF(1.5),
]

test_tol(::Type{T}) where {T} = sqrt(sqrt(eps(T)))

# test that M' * u + p = 0 and v' * u + q = 0 after a change of each entry of M by at most tol
# relative to the largest absolute value in its row, and of v relative to that or to itself
function test_close_model(M, v, u, p, q, tol)
    sizes = maximum(abs, M; dims = 2)
    v = reshape(v, :, 1)
    for (N, N_sizes, r) in ((M, sizes, p), (v, max.(sizes, abs.(v)), [q]))
        sum_sizes = dot(N_sizes, abs.(u))
        change = -(N_sizes .* sign.(u)) * (N' * u + r)' / sum_sizes
        @test all(abs.(change) .<= tol * N_sizes)
        @test norm((N + change)' * u + r, Inf) <= 100 * eps(BigFloat) * sum_sizes
    end
    return
end

# result of a solver for the rescaled model
function rescaled_result(solver::Solvers.Solver)
    (x, y, z, s) =
        map(f -> f(solver), (Solvers.get_x, Solvers.get_y, Solvers.get_z, Solvers.get_s))
    solver.used_rescaling || return (x, y, z, s)
    (; c_scale, b_scale, h_scale) = solver
    return solver.data_scale .* (x .* c_scale, y .* b_scale, z .* h_scale, s ./ h_scale)
end

# test that the result of a solver is optimal for the rescaled model with all constraints, with
# tolerances that are larger by a factor
function test_optimal(solver::Solvers.Solver, factor::Real)
    (; c, A, b, G, h) = solver.full_model
    (x, y, z, s) = rescaled_result(solver)
    (res_x, res_y, res_z) = (A' * y + G' * z + c, A * x - b, G * x + s - h)
    for (res, v) in ((res_x, c), (res_y, b), (res_z, h))
        @test norm(res, Inf) <= factor * solver.tol_feas * (1 + norm(v, Inf))
    end
    (p_obj, d_obj) = (dot(c, x), -dot(b, y) - dot(h, z))
    nearby_objs = (p_obj - dot(x, res_x), d_obj - dot(y, res_y) - dot(z, res_z))
    (min_obj, max_obj) = extrema((p_obj, d_obj, nearby_objs...))
    unit = solver.data_scale^2 # of the objective
    tol_rel = solver.tol_rel_opt * max(unit, min(abs(p_obj), abs(d_obj)))
    @test max_obj - min_obj <= factor * max(solver.tol_abs_opt * unit, tol_rel)
end

# test that the result of a solver with a primal or dual ill-posed status, or a near one, proves it
# for the rescaled model, and that it is a direction for the original one
function test_illposed(solver::Solvers.Solver{T}, tol::Real) where {T <: Real}
    model = solver.full_model
    (c, A, b, G, h) = map(name -> big.(getproperty(model, name)), (:c, :A, :b, :G, :h))
    (x, y, z, s) = map(v -> big.(v), rescaled_result(solver))
    status = Solvers.get_status(solver)
    is_near = status in (Solvers.NearPrimalIllPosed, Solvers.NearDualIllPosed)
    model_tol = (is_near ? solver.near_factor : 1) * solver.tol_illposed
    # the solver computes the residuals with rounding errors
    model_tol += 2 * (model.n + model.p + model.q) * eps(T)
    if status in (Solvers.PrimalIllPosed, Solvers.NearPrimalIllPosed)
        test_close_model(Matrix(G), h, z, A' * y, dot(b, y), model_tol)
    else
        test_close_model([A; G]', c, x, [zero(b); s], 0, model_tol)
    end
    return test_direction(solver, tol)
end

# test the result of a solver with a primal or dual ill-posed status, where b, h and c have an
# effect only on the objective values, and which is not divided by tau
function test_direction(solver::Solvers.Solver{T}, tol::Real) where {T <: Real}
    (; c, A, b, G, h) = Solvers.get_model(solver)
    h_scale = (solver.used_rescaling ? solver.h_scale : ones(T, length(h)))
    @test Solvers.get_z(solver) ≈ solver.point.z ./ h_scale / solver.data_scale
    @test Solvers.get_s(solver) ≈ solver.point.s .* h_scale / solver.data_scale
    if Solvers.get_status(solver) in (Solvers.PrimalIllPosed, Solvers.NearPrimalIllPosed)
        (y, z) = (Solvers.get_y(solver), Solvers.get_z(solver))
        @test norm(A' * y + G' * z, Inf) <= tol * norm(z, Inf)
        @test Solvers.get_dual_obj(solver) ≈ -dot(b, y) - dot(h, z) atol =
            tol * norm(z, Inf)
    else
        (x, s) = (Solvers.get_x(solver), Solvers.get_s(solver))
        @test norm(A * x, Inf) <= tol * norm(s, Inf)
        @test norm(G * x + s, Inf) <= tol * norm(s, Inf)
        @test Solvers.get_primal_obj(solver) ≈ dot(c, x) atol = tol * norm(s, Inf)
    end
    return
end

# build model, solve, test conic certificates, and return solve information
function build_solve_check(
    c::Vector{T},
    A,
    b::Vector{T},
    G,
    h::Vector{T},
    cones::Vector{Cone{T}},
    tol::Real;
    obj_offset::T = zero(T),
    solver::Solvers.Solver{T} = Solvers.Solver{T}(),
    already_loaded::Bool = false,
) where {T <: Real}
    if already_loaded
        model = Solvers.get_model(solver)
    else
        model = Hypatia.Models.Model{T}(c, A, b, G, h, cones, obj_offset = obj_offset)
        Solvers.load(solver, model)
    end
    Solvers.solve(solver)

    status = Solvers.get_status(solver)
    primal_obj = Solvers.get_primal_obj(solver)
    dual_obj = Solvers.get_dual_obj(solver)
    if Solvers.has_result(solver)
        x = Solvers.get_x(solver)
        y = Solvers.get_y(solver)
        z = Solvers.get_z(solver)
        s = Solvers.get_s(solver)
    else
        x = y = z = s = T[]
    end

    rt_tol = sqrt(tol)
    if status == Solvers.Optimal
        @test primal_obj ≈ dual_obj atol = tol rtol = tol
        @test dot(c, x) + obj_offset ≈ primal_obj atol = tol rtol = tol
        @test -dot(b, y) - dot(h, z) + obj_offset ≈ dual_obj atol = tol rtol = tol
        @test A * x ≈ b atol = tol rtol = tol
        @test G * x + s ≈ h atol = tol rtol = tol
        @test G' * z + A' * y ≈ -c atol = tol rtol = tol
        @test dot(s, z) ≈ zero(T) atol = rt_tol rtol = rt_tol
    elseif status == Solvers.PrimalInfeasible
        cert_obj = -dot(b, y) - dot(h, z)
        @test cert_obj ≈ dual_obj rtol = tol
        @test 0 < cert_obj < Inf
        @test norm(G' * z + A' * y, Inf) <= tol * cert_obj
    elseif status == Solvers.DualInfeasible
        cert_obj = dot(c, x)
        @test cert_obj ≈ primal_obj rtol = tol
        @test -Inf < cert_obj < 0
        @test norm(G * x + s, Inf) <= tol * -cert_obj
        @test norm(A * x, Inf) <= tol * -cert_obj
    elseif status in (Solvers.PrimalIllPosed, Solvers.DualIllPosed)
        test_illposed(solver, tol)
    end

    solve_time = Solvers.get_solve_time(solver)
    num_iters = Solvers.get_num_iters(solver)

    return (
        solver = solver,
        model = model,
        status = status,
        solve_time = solve_time,
        num_iters = num_iters,
        primal_obj = primal_obj,
        dual_obj = dual_obj,
        x = x,
        y = y,
        s = s,
        z = z,
    )
end

function dimension1(T; options...)
    tol = test_tol(T)
    c = T[-1, 0]
    A = zeros(T, 0, 2)
    b = T[]
    G = T[1 0]
    h = T[1]
    cones = Cone{T}[Cones.Nonnegative{T}(1)]

    for use_sparse in (false, true)
        if use_sparse
            A = sparse(A)
            G = sparse(G)
        end
        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ -1 atol = tol rtol = tol
        @test r.x ≈ [1, 0] atol = tol rtol = tol
        @test isempty(r.y)
    end
end

function consistent1(T; options...)
    Random.seed!(1)
    (n, p, q) = (30, 15, 30)
    c = zeros(T, n)
    A = rand(T(-9):T(9), p, n)
    G = Matrix{T}(10I, q, n)
    rnd1 = rand(T)
    rnd2 = rand(T)
    A[11:15, :] = rnd1 * A[1:5, :] - rnd2 * A[6:10, :]
    b = vec(sum(A, dims = 2))
    rnd1 = rand(T)
    rnd2 = rand(T)
    A[:, 11:15] = rnd1 * A[:, 1:5] - rnd2 * A[:, 6:10]
    G[:, 11:15] = rnd1 * G[:, 1:5] - rnd2 * G[:, 6:10]
    c[11:15] = rnd1 * c[1:5] - rnd2 * c[6:10]
    h = zeros(T, q)
    cones = Cone{T}[Cones.Nonnegative{T}(q)]

    r = build_solve_check(c, A, b, G, h, cones, test_tol(T); options...)
    @test r.status == Solvers.Optimal
end

function inconsistent1(T; options...)
    Random.seed!(1)
    (n, p, q) = (30, 15, 30)
    c = rand(T(0):T(9), n)
    A = rand(T(-9):T(9), p, n)
    G = Matrix{T}(-I, q, n)
    b = rand(T, p)
    rnd1 = rand(T)
    rnd2 = rand(T)
    A[11:15, :] = rnd1 * A[1:5, :] - rnd2 * A[6:10, :]
    b[11:15] = 2 * (rnd1 * b[1:5] - rnd2 * b[6:10])
    h = zeros(T, q)
    cones = Cone{T}[Cones.Nonnegative{T}(q)]

    r = build_solve_check(c, A, b, G, h, cones, test_tol(T); options...)
    @test r.status == Solvers.PrimalInfeasible
end

function inconsistent2(T; options...)
    Random.seed!(1)
    (n, p, q) = (30, 15, 30)
    c = rand(T(0):T(9), n)
    A = rand(T(-9):T(9), p, n)
    G = Matrix{T}(-I, q, n)
    b = rand(T, p)
    rnd1 = rand(T)
    rnd2 = rand(T)
    A[:, 11:15] = rnd1 * A[:, 1:5] - rnd2 * A[:, 6:10]
    G[:, 11:15] = rnd1 * G[:, 1:5] - rnd2 * G[:, 6:10]
    c[11:15] = 2 * (rnd1 * c[1:5] - rnd2 * c[6:10])
    h = zeros(T, q)
    cones = Cone{T}[Cones.Nonnegative{T}(q)]

    r = build_solve_check(c, A, b, G, h, cones, test_tol(T); options...)
    @test r.status == Solvers.DualInfeasible
end

function primalinfeas1(T; options...)
    tol = test_tol(T)
    c = T[1, 0]
    A = T[1 1]
    b = [-T(2)]
    G = SparseMatrixCSC(-one(T) * I, 2, 2)
    h = zeros(T, 2)
    cones = Cone{T}[Cones.Nonnegative{T}(2)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.PrimalInfeasible
end

function primalinfeas2(T; options...)
    tol = test_tol(T)
    c = T[1, 1, 1]
    A = zeros(T, 0, 3)
    b = T[]
    G = vcat(SparseMatrixCSC(-one(T) * I, 3, 3), Diagonal([one(T), one(T), -one(T)]))
    h = vcat(zeros(T, 3), one(T), one(T), -T(2))
    cones = Cone{T}[Cones.EpiNormEucl{T}(3), Cones.Nonnegative{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.PrimalInfeasible
end

function primalinfeas3(T; options...)
    tol = test_tol(T)
    c = zeros(T, 3)
    A = SparseMatrixCSC(-one(T) * I, 3, 3)
    b = [one(T), one(T), T(3)]
    G = SparseMatrixCSC(-one(T) * I, 3, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.HypoPerLog{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.PrimalInfeasible
end

function dualinfeas1(T; options...)
    tol = test_tol(T)
    c = T[-1, -1, 0]
    A = zeros(T, 0, 3)
    b = T[]
    G = repeat(SparseMatrixCSC(-one(T) * I, 3, 3), 2, 1)
    h = zeros(T, 6)
    cones = Cone{T}[Cones.EpiNormInf{T, T}(3), Cones.EpiNormInf{T, T}(3, use_dual = true)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.DualInfeasible
end

function dualinfeas2(T; options...)
    tol = test_tol(T)
    c = T[-1, 0]
    A = zeros(T, 0, 2)
    b = T[]
    G = T[-1 0; 0 0; 0 -1]
    h = T[0, 1, 0]
    cones = Cone{T}[Cones.EpiPerSquare{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.DualInfeasible
end

function dualinfeas3(T; options...)
    tol = test_tol(T)
    c = T[0, 1, 1, 0]
    A = zeros(T, 0, 4)
    b = T[]
    G = SparseMatrixCSC(-one(T) * I, 4, 4)
    h = zeros(T, 4)
    cones = Cone{T}[Cones.EpiPerSquare{T}(4)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.DualInfeasible
end

# the ray is in the interior of the cone, so the dual point converges to zero
function dualinfeas4(T; options...)
    tol = test_tol(T)
    # the rays are [3, 1, 1] for the first cone and [2, 2, 1] for the others
    for cone in (
        Cones.EpiNormEucl{T}(3),
        Cones.EpiPerSquare{T}(3),
        Cones.GeneralizedPower{T}(T[1, 1] / 2, 1),
    )
        c = T[-1, 0, 0]
        A = T[1 1 -4]
        b = T[1]
        G = Matrix{T}(-I, 3, 3)
        h = zeros(T, 3)

        r = build_solve_check(c, A, b, G, h, Cone{T}[cone], tol; options...)
        @test r.status == Solvers.DualInfeasible
    end
end

# the cone constraint is strictly slack at the optimum, so its dual point converges to zero
function slackcone1(T; options...)
    tol = test_tol(T)
    for cone in (
        Cones.EpiNormEucl{T}(3),
        Cones.EpiPerSquare{T}(3),
        Cones.GeneralizedPower{T}(T[1, 1] / 2, 1),
    )
        c = T[-1]
        A = zeros(T, 0, 1)
        b = T[]
        G = T[1; 0; 0; -1;;]
        h = T[1, 1000, 100, 0]
        cones = Cone{T}[Cones.Nonnegative{T}(1), cone]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ -1 atol = tol rtol = tol
        @test r.s ≈ [0, 1000, 100, 1] atol = tol rtol = tol
        @test norm(r.z[2:4]) ≈ 0 atol = tol
    end
end

function nonnegative1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (n, p, q) = (6, 3, 6)
    c = rand(T(0):T(9), n)
    A = rand(T(-9):T(9), p, n)
    b = vec(sum(A, dims = 2))
    G = SparseMatrixCSC(-one(T) * I, q, n)
    h = zeros(T, q)
    cones = Cone{T}[Cones.Nonnegative{T}(q)]

    r = build_solve_check(c, A, b, G, h, cones, tol; obj_offset = one(T), options...)
    @test r.status == Solvers.Optimal
end

function nonnegative2(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (n, p, q) = (5, 2, 10)
    c = rand(T(0):T(9), n)
    A = rand(T(1):T(9), p, n)
    b = vec(sum(A, dims = 2))
    G = rand(T, q, n) - Matrix(T(2) * I, q, n)
    h = vec(sum(G, dims = 2))
    cones = Cone{T}[Cones.Nonnegative{T}(q)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
end

function nonnegative3(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (n, p, q) = (15, 6, 15)
    c = rand(T(0):T(9), n)
    A = rand(T(-9):T(9), p, n)
    b = vec(sum(A, dims = 2))
    G = -one(T) * I
    h = zeros(T, q)
    cones = Cone{T}[Cones.Nonnegative{T}(q)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
end

function nonnegative4(T; options...)
    tol = test_tol(T)
    c = T[-2, 0]
    A = zeros(T, 0, 2)
    b = zeros(T, 0)
    G = sparse([1, 1, 2, 3], [1, 2, 2, 2], T[1, -1, 1, -1], 3, 2)
    h = T[0, 2, 0]
    cones = Cone{T}[Cones.Nonnegative{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -4 atol = tol rtol = tol
    @test r.x ≈ [2, 2] atol = tol rtol = tol
    @test r.s ≈ [0, 0, 2] atol = tol rtol = tol
    @test r.z ≈ [2, 2, 0] atol = tol rtol = tol
end

function possemideftri1(T; options...)
    tol = test_tol(T)
    c = T[0, -1, 0]
    A = T[1 0 0; 0 0 1]
    b = T[0.5, 1]
    G = -one(T) * I
    h = zeros(T, 3)
    cones = Cone{T}[Cones.PosSemidefTri{T, T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -one(T) atol = tol rtol = tol
    @test r.x[2] ≈ one(T) atol = tol rtol = tol
end

function possemideftri2(T; options...)
    tol = test_tol(T)
    c = T[0, -1, 0]
    A = T[1 0 1]
    b = T[0]
    G = Diagonal(-one(T) * I, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.PosSemidefTri{T, T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
    @test norm(r.x) ≈ 0 atol = tol rtol = tol
end

function possemideftri3(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    c = T[1]
    A = zeros(T, 0, 1)
    b = T[]
    rand_mat = Hermitian(rand(T, 2, 2), :U)
    G = reshape(T[-1, 0, -1], 3, 1)
    h = -Cones.smat_to_svec!(zeros(T, 3), rand_mat, rt2)
    cones = Cone{T}[Cones.PosSemidefTri{T, T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    eig_max = maximum(eigvals(rand_mat))
    @test r.primal_obj ≈ eig_max atol = tol rtol = tol
    @test r.x[1] ≈ eig_max atol = tol rtol = tol
end

function possemideftri4(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    s = 3
    rand_mat = Hermitian(rand(T, s, s), :U)
    dim = sum(1:s)
    c = -Cones.smat_to_svec!(zeros(T, dim), rand_mat, rt2)
    A = reshape(Cones.smat_to_svec!(zeros(T, dim), Matrix{T}(I, s, s), rt2), 1, dim)
    b = T[1]
    G = Diagonal(-one(T) * I, dim)
    h = zeros(T, dim)
    cones = Cone{T}[Cones.PosSemidefTri{T, T}(dim)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    eig_max = maximum(eigvals(rand_mat))
    @test r.primal_obj ≈ -eig_max atol = tol rtol = tol
end

function possemideftri5(T; options...)
    tol = test_tol(T)
    Trt2 = sqrt(T(2))
    Trt2i = inv(Trt2)
    c = T[1, 0, 0, 1]
    A = T[0 0 1 0]
    b = T[1]
    G = Diagonal(-one(T) * I, 4)
    h = zeros(T, 4)
    cones = Cone{T}[Cones.PosSemidefTri{T, Complex{T}}(4)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ Trt2 atol = tol rtol = tol
    @test r.x ≈ [Trt2i, 0, 1, Trt2i] atol = tol rtol = tol
end

function possemideftri6(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    c = T[1]
    A = zeros(T, 0, 1)
    b = T[]
    rand_mat = Hermitian(rand(Complex{T}, 2, 2), :U)
    G = reshape(T[-1, 0, 0, -1], 4, 1)
    h = -Cones.smat_to_svec!(zeros(T, 4), rand_mat, rt2)
    cones = Cone{T}[Cones.PosSemidefTri{T, Complex{T}}(4)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    eig_max = maximum(eigvals(rand_mat))
    @test r.primal_obj ≈ eig_max atol = tol rtol = tol
    @test r.x[1] ≈ eig_max atol = tol rtol = tol
end

function possemideftri7(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    side = 3
    rand_mat = Hermitian(rand(Complex{T}, side, side), :U)
    dim = abs2(side)
    c = -Cones.smat_to_svec!(zeros(T, dim), rand_mat, rt2)
    A = reshape(
        Cones.smat_to_svec!(zeros(T, dim), Matrix{Complex{T}}(I, side, side), rt2),
        1,
        dim,
    )
    b = T[1]
    G = Diagonal(-one(T) * I, dim)
    h = zeros(T, dim)
    cones = Cone{T}[Cones.PosSemidefTri{T, Complex{T}}(dim)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    eig_max = maximum(eigvals(rand_mat))
    @test r.primal_obj ≈ -eig_max atol = tol rtol = tol
end

function possemideftri8(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    c = T[1]
    A = zeros(T, 0, 1)
    b = T[]
    G = zeros(T, 15, 1)
    G[[1, 3, 6, 10, 15]] .= -1
    h = zeros(T, 15)
    @. h[[7, 8, 9, 11, 12, 13]] = rt2 * [1, 1, 0, 1, -1, 1]
    cones = Cone{T}[Cones.PosSemidefTri{T, T}(15)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    rt3 = sqrt(T(3))
    @test r.primal_obj ≈ rt3 atol = tol rtol = tol
    @test r.s ≈ [rt3, 0, rt3, 0, 0, rt3, rt2, rt2, 0, rt3, rt2, -rt2, rt2, 0, rt3] atol =
        tol rtol = tol
    inv6 = inv(T(6))
    rt2inv6 = rt2 / 6
    invrt6 = inv(rt2 * rt3)
    @test r.z ≈ [
        inv6,
        -rt2inv6,
        inv6,
        rt2inv6,
        -rt2inv6,
        inv6,
        0,
        0,
        0,
        0,
        -invrt6,
        invrt6,
        -invrt6,
        0,
        inv(T(2)),
    ] atol = tol rtol = tol
end

function possemideftri9(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    inv2 = inv(T(2))
    c = vcat(one(T), zeros(T, 9))
    A = zeros(T, 0, 10)
    b = T[]
    G = zeros(T, 16, 10)
    G[1, 2] = G[1, 4] = G[1, 7] = G[1, 8] = G[1, 10] = inv2
    G[1, 1] = G[2, 2] = G[4, 4] = G[7, 7] = G[11, 8] = G[16, 10] = -1
    G[3, 3] = G[5, 5] = G[6, 6] = G[15, 9] = -rt2
    h = zeros(T, 16)
    @. h[[8, 9, 10, 12, 13, 14]] = rt2 * [1, 1, 0, 1, -1, 1]
    cones = Cone{T}[Cones.Nonnegative{T}(1), Cones.PosSemidefTri{T, T}(15)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    rt3 = sqrt(T(3))
    @test r.primal_obj ≈ rt2 + rt3 atol = tol rtol = tol
    invrt2 = inv(rt2)
    invrt3 = inv(rt3)
    @test r.s ≈ [
        0,
        invrt2 + invrt3,
        1 - rt2 / rt3,
        invrt2 + invrt3,
        rt2 * invrt3,
        -rt2 * invrt3,
        invrt3,
        rt2,
        rt2,
        0,
        rt2,
        rt2,
        -rt2,
        rt2,
        0,
        rt3,
    ] atol = tol rtol = tol
    invrt6 = invrt2 * invrt3
    @test r.z ≈ [
        1,
        inv2,
        0,
        inv2,
        0,
        0,
        inv2,
        -inv2,
        -inv2,
        0,
        inv2,
        -invrt6,
        invrt6,
        -invrt6,
        0,
        inv2,
    ] atol = tol rtol = tol
end

function doublynonnegativetri1(T; options...)
    tol = test_tol(T)
    n = q = 3
    c = T[0, 1, 0]
    A = T[1 0 0; 0 0 1]
    b = ones(T, 2)
    G = SparseMatrixCSC(-one(T) * I, q, n)
    for use_dual in (false, true)
        h = (use_dual ? T[1, 0, 1] : zeros(T, q))
        cones = Cone{T}[Cones.DoublyNonnegativeTri{T}(q, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        # the dual cone contains matrices with negative off-diagonal entries
        x2 = (use_dual ? -2 * sqrt(T(2)) : zero(T))
        @test r.primal_obj ≈ x2 atol = tol rtol = tol
        @test r.x ≈ T[1, x2, 1] atol = tol rtol = tol
    end
end

function doublynonnegativetri2(T; options...)
    tol = test_tol(T)
    c = T[0, -1, 0]
    A = T[1 0 0; 0 0 1]
    b = T[1.0, 1.5]
    G = -one(T) * I
    h = [-inv(T(2)), zero(T), -inv(T(2))]
    cones = Cone{T}[Cones.DoublyNonnegativeTri{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -one(T) atol = tol rtol = tol
    @test r.x[2] ≈ one(T) atol = tol rtol = tol
end

function doublynonnegativetri3(T; options...)
    tol = test_tol(T)
    c = ones(T, 3)
    A = T[1 0 1]
    b = T[0]
    G = Diagonal(-one(T) * I, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.DoublyNonnegativeTri{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
    @test norm(r.x) ≈ 0 atol = tol rtol = tol
end

function possemideftrisparse1(T; options...)
    for (psdsparseimpl, realtypes) in Cones.PSDSparseImplList
        (T <: realtypes) || continue

        tol = test_tol(T)
        c = T[0, -1, 0]
        A = T[1 0 0; 0 0 1]
        b = T[0.5, 1]
        G = -one(T) * I
        h = zeros(T, 3)
        row_idxs = [1, 2, 2]
        col_idxs = [1, 1, 2]
        cones =
            Cone{T}[Cones.PosSemidefTriSparse{psdsparseimpl, T, T}(2, row_idxs, col_idxs)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ -one(T) atol = tol rtol = tol
        @test r.x[2] ≈ one(T) atol = tol rtol = tol
    end
end

function possemideftrisparse2(T; options...)
    for (psdsparseimpl, realtypes) in Cones.PSDSparseImplList
        (T <: realtypes) || continue

        tol = test_tol(T)
        Trt2 = sqrt(T(2))
        Trt2i = inv(Trt2)
        c = T[1, 0, 0, 1]
        A = T[0 0 1 0]
        b = T[1]
        G = Diagonal(-one(T) * I, 4)
        h = zeros(T, 4)
        row_idxs = [1, 2, 2]
        col_idxs = [1, 1, 2]
        cones = Cone{T}[Cones.PosSemidefTriSparse{psdsparseimpl, T, Complex{T}}(
            2,
            row_idxs,
            col_idxs,
        )]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ Trt2 atol = tol rtol = tol
        @test r.x ≈ [Trt2i, 0, 1, Trt2i] atol = tol rtol = tol
    end
end

function possemideftrisparse3(T; options...)
    for (psdsparseimpl, realtypes) in Cones.PSDSparseImplList
        (T <: realtypes) || continue

        tol = test_tol(T)
        rt2 = sqrt(T(2))
        Random.seed!(1)
        for is_complex in (false, true), side in [1, 2, 5, 20]
            R = (is_complex ? Complex{T} : T)
            if psdsparseimpl == Cones.PSDSparseChordal
                diags = (-k => rand(R, side - k) for k in 0:min(2, side - 1))
                rand_mat_L = spdiagm(diags...)
            else
                rand_mat_L = tril!(sprand(R, side, side, inv(sqrt(side))) + I)
            end
            (row_idxs, col_idxs, vals) = findnz(rand_mat_L)
            dim = (is_complex ? (2 * length(row_idxs) - side) : length(row_idxs))
            c = zeros(T, dim)
            A = zeros(T, 1, dim)
            idx = 1
            for (i, v) in enumerate(vals) # scale
                if row_idxs[i] == col_idxs[i]
                    c[idx] = -real(v)
                    A[idx] = 1
                else
                    c[idx] = -rt2 * real(v)
                    if is_complex
                        idx += 1
                        c[idx] = -rt2 * imag(v)
                    end
                end
                idx += 1
            end
            b = T[1]
            G = Diagonal(-one(T) * I, dim)
            h = zeros(T, dim)
            cones = Cone{T}[Cones.PosSemidefTriSparse{psdsparseimpl, T, R}(
                side,
                row_idxs,
                col_idxs,
                use_dual = true,
            )]

            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            eig_max = maximum(eigvals(Hermitian(Matrix(rand_mat_L), :L)))
            @test r.primal_obj ≈ -eig_max atol = tol rtol = tol
        end
    end
end

function possemideftrisparse4(T; options...)
    for (psdsparseimpl, realtypes) in Cones.PSDSparseImplList
        (T <: realtypes) || continue
        (psdsparseimpl == Cones.PSDSparseChordal) && continue # the pattern is not chordal

        tol = test_tol(T)
        rt2 = sqrt(T(2))
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        G = zeros(T, 10, 1)
        G[[1, 2, 3, 6, 10]] .= -1
        h = zeros(T, 10)
        @. h[[4, 5, 7, 8, 9]] = rt2 * [1, 1, 1, -1, 1]
        row_idxs = [1, 2, 3, 4, 4, 4, 5, 5, 5, 5]
        col_idxs = [1, 2, 3, 1, 2, 4, 1, 2, 3, 5]
        cones =
            Cone{T}[Cones.PosSemidefTriSparse{psdsparseimpl, T, T}(5, row_idxs, col_idxs)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        rt3 = sqrt(T(3))
        @test r.primal_obj ≈ rt3 atol = tol rtol = tol
        @test r.s ≈ [rt3, rt3, rt3, rt2, rt2, rt3, rt2, -rt2, rt2, rt3] atol = tol rtol =
            tol
        inv6 = inv(T(6))
        rt2inv6 = rt2 / 6
        invrt6 = inv(rt2 * rt3)
        @test r.z ≈ [inv6, inv6, inv6, 0, 0, 0, -invrt6, invrt6, -invrt6, inv(T(2))] atol =
            tol rtol = tol
    end
end

function possemideftrisparse5(T; options...)
    for (psdsparseimpl, realtypes) in Cones.PSDSparseImplList
        (T <: realtypes) || continue
        (psdsparseimpl == Cones.PSDSparseChordal) && continue # the pattern is not chordal

        tol = test_tol(T)
        rt2 = sqrt(T(2))
        inv2 = inv(T(2))
        c = vcat(one(T), zeros(T, 5))
        A = zeros(T, 0, 6)
        b = T[]
        G = vcat(Matrix(-one(T) * I, 6, 6), zeros(T, 6, 6))
        G[1, 2:end] .= inv2
        h = vcat(zeros(T, 6), rt2 * [1, 1, 0, 1, -1, 1])
        row_idxs = [1, 2, 3, 4, 5, 4, 4, 4, 5, 5, 5]
        col_idxs = [1, 2, 3, 4, 5, 1, 2, 3, 1, 2, 3]
        cones = Cone{T}[
            Cones.Nonnegative{T}(1),
            Cones.PosSemidefTriSparse{psdsparseimpl, T, T}(
                5,
                row_idxs,
                col_idxs,
                use_dual = true,
            ),
        ]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        rt3 = sqrt(T(3))
        @test r.primal_obj ≈ rt2 + rt3 atol = tol rtol = tol
        invrt2 = inv(rt2)
        invrt3 = inv(rt3)
        @test r.s ≈ [
            0,
            invrt2 + invrt3,
            invrt2 + invrt3,
            invrt3,
            rt2,
            rt3,
            rt2,
            rt2,
            0,
            rt2,
            -rt2,
            rt2,
        ] atol = tol rtol = tol
        invrt6 = invrt2 * invrt3
        @test r.z ≈
              [1, inv2, inv2, inv2, inv2, inv2, -inv2, -inv2, 0, -invrt6, invrt6, -invrt6] atol =
            tol rtol = tol
    end
end

function possemideftrisparse6(T; options...)
    tol = test_tol(T)
    # maximize ⟨C, X⟩ with tr(X) = 1, where C is the adjacency matrix of a cycle of four
    # vertices, whose pattern is not chordal. The optimal value is 1 if X is PSD and zero off
    # the pattern, and the largest eigenvalue of C, which is 2, if X is PSD-completable
    side = 4
    row_idxs = [1, 2, 3, 4, 2, 3, 4, 4]
    col_idxs = [1, 2, 3, 4, 1, 2, 3, 1]
    is_diag = (row_idxs .== col_idxs)
    (ext_rows, ext_cols) = Cones.chordal_extension(side, row_idxs, col_idxs)
    ext_dim = length(ext_rows)
    @test ext_dim == length(row_idxs) + 1

    for (use_dual, opt_val) in ((false, 1), (true, 2)),
        (psdsparseimpl, realtypes) in Cones.PSDSparseImplList

        (T <: realtypes) || continue
        # the added element is zero, or a new variable if completable
        num_new = (use_dual ? 1 : 0)
        c = vcat(-sqrt(T(2)) * .!is_diag, zeros(T, num_new))
        A = T.(hcat(is_diag', zeros(T, 1, num_new)))
        G = -Matrix{T}(I, ext_dim, length(c))
        cones = Cone{T}[Cones.PosSemidefTriSparse{psdsparseimpl, T, T}(
            side,
            ext_rows,
            ext_cols,
            use_dual = use_dual,
        )]
        r = build_solve_check(c, A, T[1], G, zeros(T, ext_dim), cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ -opt_val atol = tol rtol = tol
    end
end

function linmatrixineq1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    for side in [2, 4], R in [T, Complex{T}]
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        G = zeros(T, 2, 1)
        G[1, 1] = -1
        h = T[0, 2]
        A_1_half = rand(R, side, side)
        A_1 = A_1_half * A_1_half' + 2I
        F = eigen(A_1)
        val_1 = F.values[end]
        vec_1 = F.vectors[:, end]
        As = [A_1, -vec_1 * vec_1']
        cones = Cone{T}[Cones.LinMatrixIneq{T, R}(As)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 2 / val_1 atol = tol rtol = tol
        @test r.s ≈ [2 / val_1, 2] atol = tol rtol = tol
    end
end

function linmatrixineq2(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    for R in (T, Complex{T}), dim in (2, 3)
        c = ones(T, dim - 1)
        A = zeros(T, 0, dim - 1)
        b = T[]
        G = vcat(spzeros(T, 1, dim - 1), sparse(-one(T) * I, dim - 1, dim - 1))
        h = zeros(T, dim)
        h[1] = 1
        As = Matrix{R}[]
        for _ in 1:dim
            A_half = rand(R, 3, 3)
            push!(As, A_half * A_half')
        end
        As[1] += I
        cones = Cone{T}[Cones.LinMatrixIneq{T, R}(As)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj < 0
    end
end

function linmatrixineq3(T; options...)
    dense1 = T[1 0; 0 1]
    dense2 = T[1 0; 0 -1]
    sparse1 = sparse(dense1)
    sparse2 = sparse(dense2)

    As_list = [[dense1, dense2], [sparse1, sparse2]]

    for As in As_list, R in (T, Complex{T})
        if !(T <: BlasReal) && any(a -> a isa SparseMatrixCSC, As)
            continue # can only use sparse with BlasReal
        end
        tol = test_tol(T)
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        G = zeros(T, 2, 1)
        G[1, 1] = -1
        h = T[0, -1]
        cones = Cone{T}[Cones.LinMatrixIneq{T, R}([R.(A_i) for A_i in As])]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 1 atol = tol rtol = tol
        @test r.s ≈ [1, -1] atol = tol rtol = tol
    end
end

function epinorminf1(T; options...)
    tol = test_tol(T)
    Tirt2 = inv(sqrt(T(2)))
    c = T[0, -1, -1]
    A = T[1 0 0; 0 1 0]
    b = [one(T), Tirt2]
    G = SparseMatrixCSC(-one(T) * I, 3, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.EpiNormInf{T, T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 - Tirt2 atol = tol rtol = tol
    @test r.x ≈ [1, Tirt2, 1] atol = tol rtol = tol
    @test r.y ≈ [1, 1] atol = tol rtol = tol
end

function epinorminf2(T; options...)
    tol = test_tol(T)
    l = 3
    L = 2l + 1
    c = collect(T, (-l):l)
    A = spzeros(T, 2, L)
    A[1, 1] = A[1, L] = A[2, 1] = 1
    A[2, L] = -1
    b = T[0, 0]
    G = [
        spzeros(T, 1, L)
        sparse(one(T) * I, L, L)
        spzeros(T, 1, L)
        sparse(T(2) * I, L, L)
    ]
    h = zeros(T, 2L + 2)
    h[1] = 1
    h[L + 2] = 1
    cones = Cone{T}[
        Cones.EpiNormInf{T, T}(L + 1, use_dual = true),
        Cones.EpiNormInf{T, T}(L + 1, use_dual = false),
    ]

    r = build_solve_check(c, A, b, G, h, cones, tol; obj_offset = one(T), options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -l + 2 atol = tol rtol = tol
    @test r.x[2] ≈ 0.5 atol = tol rtol = tol
    @test r.x[end - 1] ≈ -0.5 atol = tol rtol = tol
    @test sum(abs, r.x) ≈ 1 atol = tol rtol = tol
end

function epinorminf3(T; options...)
    tol = test_tol(T)
    c = T[1, 0, 0, 0, 0, 0]
    A = zeros(T, 0, 6)
    b = zeros(T, 0)
    G = Diagonal(-one(T) * I, 6)
    h = zeros(T, 6)

    for use_dual in (false, true)
        cones = Cone{T}[Cones.EpiNormInf{T, T}(6, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 0 atol = tol rtol = tol
        @test norm(r.x) ≈ 0 atol = tol rtol = tol
    end
end

function epinorminf4(T; options...)
    tol = test_tol(T)
    c = T[0, 1, -1]
    A = T[1 0 0; 0 1 0]
    b = T[1, -0.4]
    G = -one(T) * I
    h = zeros(T, 3)
    cones = Cone{T}[Cones.EpiNormInf{T, T}(3, use_dual = true)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    @test r.x ≈ [1, -0.4, 0.6] atol = tol rtol = tol
    @test r.y ≈ [1, 0] atol = tol rtol = tol
end

function epinorminf5(T; options...)
    tol = test_tol(T)
    c = T[0, -1, -1, -1, -1]
    A = T[1 0 0 0 0; 0 1 0 0 0; 0 0 0 1 0; 0 0 0 0 1]
    b = T[2, 0, 1, 0]
    G = SparseMatrixCSC(-one(T) * I, 5, 5)
    h = zeros(T, 5)
    cones = Cone{T}[Cones.EpiNormInf{T, Complex{T}}(5)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -3 atol = tol rtol = tol
    @test r.x ≈ [2, 0, 2, 1, 0] atol = tol rtol = tol
end

function epinorminf6(T; options...)
    tol = test_tol(T)
    c = T[1, 0, 0, 0, 0, 0, 0]
    A = zeros(T, 0, 7)
    b = zeros(T, 0)
    G = -one(T) * I
    h = zeros(T, 7)

    for use_dual in (false, true)
        cones = Cone{T}[Cones.EpiNormInf{T, Complex{T}}(7, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 0 atol = tol rtol = tol
        @test norm(r.x) ≈ 0 atol = tol rtol = tol
    end
end

function epinorminf7(T; options...)
    tol = test_tol(T)
    c = T[1, -1, 1, 1]
    A = T[1 0 0 0; 0 1 0 0; 0 0 1 0]
    b = T[-0.4, 0.3, -0.3]
    G = vcat(zeros(T, 1, 4), Diagonal(T[-1, -1, -1, -1]))
    h = T[1, 0, 0, 0, 0]
    cones = Cone{T}[Cones.EpiNormInf{T, Complex{T}}(5, use_dual = true)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1.4 atol = tol rtol = tol
    @test r.x ≈ [-0.4, 0.3, -0.3, -0.4] atol = tol rtol = tol
    @test r.y ≈ [0, 0.25, -0.25] atol = tol rtol = tol
    @test r.z ≈ [1.25, 1, -0.75, 0.75, 1] atol = tol rtol = tol
end

function epinormeucl1(T; options...)
    tol = test_tol(T)
    Trt2 = sqrt(T(2))
    Tirt2 = inv(Trt2)
    c = T[0, -1, -1]
    A = T[10 0 0; 0 10 0]
    b = T[10, 10Tirt2]
    G = Matrix{T}(-I, 3, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.EpiNormEucl{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -Trt2 atol = tol rtol = tol
    @test r.x ≈ [1, Tirt2, Tirt2] atol = tol rtol = tol
    @test r.y ≈ [Trt2 / 10, 0] atol = tol rtol = tol
end

function epinormeucl2(T; options...)
    tol = test_tol(T)
    c = T[0, -1, -1]
    A = T[1 0 0]
    b = T[0]
    G = -one(T) * I
    h = zeros(T, 3)
    cones = Cone{T}[Cones.EpiNormEucl{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
    @test norm(r.x) ≈ 0 atol = tol rtol = tol
end

function epinormeucl3(T; options...)
    tol = test_tol(T)
    c = T[1, 0, 0]
    A = T[0 1 0]
    b = T[1]
    G = Diagonal(-one(T) * I, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.EpiNormEucl{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 1 atol = tol rtol = tol
    @test r.x ≈ [1, 1, 0] atol = tol rtol = tol
end

function epipersquare1(T; options...)
    tol = test_tol(T)
    c = T[0, 0, -1, -1]
    A = T[1 0 0 0; 0 1 0 0]
    b = T[0.5, 1]
    G = Matrix{T}(-I, 4, 4)
    h = zeros(T, 4)
    cones = Cone{T}[Cones.EpiPerSquare{T}(4)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -sqrt(T(2)) atol = tol rtol = tol
    @test r.x[3:4] ≈ [1, 1] / sqrt(T(2)) atol = tol rtol = tol
end

function epipersquare2(T; options...)
    tol = test_tol(T)
    Tirt2 = inv(sqrt(T(2)))
    c = T[0, 0, -1]
    A = T[1 0 0; 0 1 0]
    b = T[Tirt2 / 2, Tirt2]
    G = -one(T) * I
    h = zeros(T, 3)
    cones = Cone{T}[Cones.EpiPerSquare{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; obj_offset = -one(T), options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -Tirt2 - 1 atol = tol rtol = tol
    @test r.x[2] ≈ Tirt2 atol = tol rtol = tol
end

function epipersquare3(T; options...)
    tol = test_tol(T)
    c = T[0, 1, -1, -1]
    A = T[1 0 0 0]
    b = T[0]
    G = SparseMatrixCSC(-one(T) * I, 4, 4)
    h = zeros(T, 4)
    cones = Cone{T}[Cones.EpiPerSquare{T}(4)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
    @test norm(r.x) ≈ 0 atol = tol rtol = tol
end

function epipersquare4(T; options...)
    tol = test_tol(T)
    c = zeros(T, 7)
    c[1] = -1
    A = zeros(T, 0, 7)
    b = zeros(T, 0)
    G = sparse(
        [1, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [1, 7, 2, 3, 4, 2, 3, 5, 4, 7, 6, 5, 6, 7],
        T[1, -0.5, 1, 1, 1, -1, -1, -1, -1, -0.5, -1, -1, -1, -1],
        11,
        7,
    )
    h = zeros(T, 11)
    h[2] = 3
    cones = Cone{T}[
        Cones.Nonnegative{T}(2),
        Cones.EpiPerSquare{T}(3),
        Cones.EpiPerSquare{T}(3),
        Cones.EpiPerSquare{T}(3),
    ]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    rt2 = sqrt(T(2))
    @test r.x ≈ [1, 1, 1, 1, rt2, rt2, 2] atol = tol rtol = tol
    @test r.s ≈ [0, 0, 1, 1, rt2, 1, 1, rt2, rt2, rt2, 2] atol = tol rtol = tol
    inv3 = inv(T(3))
    rt2inv3 = inv3 * rt2
    @test r.z ≈
          [1, inv3, inv3, inv3, -rt2inv3, inv3, inv3, -rt2inv3, rt2inv3, rt2inv3, -2 * inv3] atol =
        tol rtol = tol
end

function epinormspectraltri1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    rt2 = sqrt(T(2))
    Xd = 4
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = Cones.svec_length(R, Xd)
        c = vcat(one(T), zeros(T, dim))
        A = hcat(zeros(T, dim, 1), Matrix{T}(I, dim, dim))
        b = rand(T, dim)
        G = -one(T) * I
        h = vcat(zero(T), rand(T, dim))

        for use_dual in (false, true)
            cones = Cone{T}[Cones.EpiNormSpectralTri{T, R}(1 + dim, use_dual = use_dual)]

            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal

            S = zeros(R, Xd, Xd)
            @views Cones.svec_to_smat!(S, r.s[2:end], rt2)
            prim_eigvals = eigvals(Hermitian(S, :U))
            Z = zero(S)
            @views Cones.svec_to_smat!(Z, r.z[2:end], rt2)
            dual_eigvals = eigvals(Hermitian(Z, :U))
            if use_dual
                @test sum(abs, prim_eigvals) ≈ r.s[1] atol = tol rtol = tol
                @test maximum(abs, dual_eigvals) ≈ r.z[1] atol = tol rtol = tol
            else
                @test maximum(abs, prim_eigvals) ≈ r.s[1] atol = tol rtol = tol
                @test sum(abs, dual_eigvals) ≈ r.z[1] atol = tol rtol = tol
            end
        end
    end
end

function epinormspectraltri2(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    rt2 = sqrt(T(2))
    Xd = 4
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = Cones.svec_length(R, Xd)
        mat = rand(R, Xd, Xd)
        c = zeros(T, dim)
        Cones.smat_to_svec!(c, mat, rt2)
        c .*= -1
        A = zeros(T, 0, dim)
        b = T[]
        G = vcat(zeros(T, 1, dim), Matrix{T}(-I, dim, dim))
        h = vcat(one(T), zeros(T, dim))

        for use_dual in (false, true)
            cones = Cone{T}[Cones.EpiNormSpectralTri{T, R}(1 + dim, use_dual = use_dual)]
            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            vals = eigvals(Hermitian(mat, :U))
            if use_dual
                @test r.primal_obj ≈ -maximum(abs, vals) atol = tol rtol = tol
            else
                @test r.primal_obj ≈ -sum(abs, vals) atol = tol rtol = tol
            end
        end
    end
end

function epinormspectraltri3(T; options...)
    tol = test_tol(T)
    for is_complex in (false, true), Xd in (1, 2, 3, 5)
        R = (is_complex ? Complex{T} : T)
        dim = Cones.svec_length(R, Xd)
        c = fill(-one(T), dim)
        A = zeros(T, 0, dim)
        b = T[]
        G = vcat(zeros(T, 1, dim), Matrix{T}(-I, dim, dim))
        h = zeros(T, dim + 1)

        for use_dual in (false, true)
            cones = Cone{T}[Cones.EpiNormSpectralTri{T, R}(1 + dim, use_dual = use_dual)]
            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ 0 atol = tol rtol = tol
            @test norm(r.x) ≈ 0 atol = tol rtol = tol
        end
    end
end

function epinormspectral1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (Xn, Xm) = (3, 4)
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = Cones.vec_length(R, Xn * Xm)
        c = vcat(one(T), zeros(T, dim))
        A = hcat(zeros(T, dim, 1), Matrix{T}(I, dim, dim))
        b = rand(T, dim)
        G = -one(T) * I
        h = vcat(zero(T), rand(T, dim))

        for use_dual in (false, true)
            cones = Cone{T}[Cones.EpiNormSpectral{T, R}(Xn, Xm, use_dual = use_dual)]

            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal

            S = zeros(R, Xn, Xm)
            @views Cones.vec_copyto!(S, r.s[2:end])
            prim_svdvals = svdvals(S)
            Z = zero(S)
            @views Cones.vec_copyto!(Z, r.z[2:end])
            dual_svdvals = svdvals(Z)
            if use_dual
                @test sum(prim_svdvals) ≈ r.s[1] atol = tol rtol = tol
                @test dual_svdvals[1] ≈ r.z[1] atol = tol rtol = tol
            else
                @test prim_svdvals[1] ≈ r.s[1] atol = tol rtol = tol
                @test sum(dual_svdvals) ≈ r.z[1] atol = tol rtol = tol
            end
        end
    end
end

function epinormspectral2(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (Xn, Xm) = (3, 4)
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = Cones.vec_length(R, Xn * Xm)
        mat = rand(R, Xn, Xm)
        c = zeros(T, dim)
        Cones.vec_copyto!(c, mat)
        c .*= -1
        A = zeros(T, 0, dim)
        b = T[]
        G = vcat(zeros(T, 1, dim), Matrix{T}(-I, dim, dim))
        h = vcat(one(T), zeros(T, dim))

        for use_dual in (false, true)
            cones = Cone{T}[Cones.EpiNormSpectral{T, R}(Xn, Xm, use_dual = use_dual)]
            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            if use_dual
                @test r.primal_obj ≈ -svdvals(mat)[1] atol = tol rtol = tol
            else
                @test r.primal_obj ≈ -sum(svdvals(mat)) atol = tol rtol = tol
            end
        end
    end
end

function epinormspectral3(T; options...)
    tol = test_tol(T)
    for is_complex in (false, true), (Xn, Xm) in ((1, 1), (1, 3), (2, 2), (3, 4))
        R = (is_complex ? Complex{T} : T)
        dim = Cones.vec_length(R, Xn * Xm)
        c = fill(-one(T), dim)
        A = zeros(T, 0, dim)
        b = T[]
        G = vcat(zeros(T, 1, dim), Matrix{T}(-I, dim, dim))
        h = zeros(T, dim + 1)

        for use_dual in (false, true)
            cones = Cone{T}[Cones.EpiNormSpectral{T, R}(Xn, Xm, use_dual = use_dual)]
            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ 0 atol = tol rtol = tol
            @test norm(r.x) ≈ 0 atol = tol rtol = tol
        end
    end
end

function epinormspectral4(T; options...)
    tol = test_tol(T)
    c = T[1]
    A = zeros(T, 0, 1)
    b = T[]
    G = zeros(T, 7, 1)
    G[1, 1] = -1
    h = T[0, 1, 1, 1, -1, 0, 1]

    rt2 = sqrt(T(2))
    rt3 = sqrt(T(3))
    invrt2 = inv(rt2)
    invrt3 = inv(rt3)
    for use_dual in (false, true)
        cones = Cone{T}[Cones.EpiNormSpectral{T, T}(2, 3, use_dual = use_dual)]
        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        if use_dual
            @test r.primal_obj ≈ rt2 + rt3 atol = tol rtol = tol
            @test r.s ≈ T[rt2 + rt3, 1, 1, 1, -1, 0, 1] atol = tol rtol = tol
            @test r.z ≈ T[1, -invrt2, -invrt3, -invrt2, invrt3, 0, -invrt3] atol = tol rtol =
                tol
        else
            @test r.primal_obj ≈ rt3 atol = tol rtol = tol
            @test r.s ≈ T[rt3, 1, 1, 1, -1, 0, 1] atol = tol rtol = tol
            @test r.z ≈ T[1, 0, -invrt3, 0, invrt3, 0, -invrt3] atol = tol rtol = tol
        end
    end
end

function matrixepipersquare1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    for is_complex in (false, true), (Xn, Xm) in [(1, 1), (1, 3), (2, 2), (2, 3)]
        R = (is_complex ? Complex{T} : T)
        per_idx = 1 + Cones.svec_length(R, Xn)
        dim = per_idx + Cones.vec_length(R, Xn * Xm)
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        G = zeros(T, dim, 1)
        G[per_idx] = -1
        h = zeros(T, dim)
        @views Cones.smat_to_svec!(h[1:(per_idx - 1)], Matrix{R}(I, Xn, Xn), sqrt(T(2)))
        W = rand(R, Xn, Xm)
        @views Cones.vec_copyto!(h[(per_idx + 1):end], W)
        WWt = Hermitian(W * W')
        dual_epi = tr(WWt) / 2
        primal_epi = svdvals(WWt)[1] / 2

        for use_dual in (false, true)
            cones = Cone{T}[Cones.MatrixEpiPerSquare{T, R}(Xn, Xm, use_dual = use_dual)]
            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj >= 0
            if use_dual
                @test r.primal_obj ≈ dual_epi atol = tol rtol = tol
                @test r.s[per_idx] ≈ dual_epi atol = tol rtol = tol
                @test r.z[per_idx] ≈ 1 atol = tol rtol = tol
            else
                @test r.primal_obj ≈ primal_epi atol = tol rtol = tol
                @test r.s[per_idx] ≈ primal_epi atol = tol rtol = tol
                @test r.z[per_idx] ≈ 1 atol = tol rtol = tol
            end
        end
    end
end

function matrixepipersquare2(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (Xn, Xm) = (2, 3)
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        per_idx = 1 + Cones.svec_length(R, Xn)
        dim = per_idx + Cones.vec_length(R, Xn * Xm)
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        G = zeros(T, dim, 1)
        G[per_idx] = -1
        h = zeros(T, dim)
        U_half = rand(R, Xn, Xn)
        U = Hermitian(U_half * U_half')
        @views Cones.smat_to_svec!(h[1:(per_idx - 1)], U.data, sqrt(T(2)))
        W = rand(R, Xn, Xm)
        @views Cones.vec_copyto!(h[(per_idx + 1):end], W)

        for use_dual in (false, true)
            cones = Cone{T}[Cones.MatrixEpiPerSquare{T, R}(Xn, Xm, use_dual = use_dual)]
            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj >= 0
            if use_dual
                @test 2 * r.s[per_idx] ≈ tr(W' * (U \ W)) atol = tol rtol = tol
            else
                primal_viol = Hermitian(2 * r.s[per_idx] * U - W * W')
                @test minimum(eigvals(primal_viol)) ≈ 0 atol = tol rtol = tol
            end
        end
    end
end

function matrixepipersquare3(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (Xn, Xm) = (3, 4)
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        per_idx = 1 + Cones.svec_length(R, Xn)
        W_dim = Cones.vec_length(R, Xn * Xm)
        dim = per_idx + W_dim
        c = ones(T, W_dim)
        A = zeros(T, 0, W_dim)
        b = T[]
        G = vcat(zeros(T, per_idx, W_dim), Matrix{T}(-10I, W_dim, W_dim))
        h = zeros(T, dim)
        U_half = rand(R, Xn, Xn)
        U = Hermitian(U_half * U_half')
        @views Cones.smat_to_svec!(h[1:(per_idx - 1)], U.data, sqrt(T(2)))

        for use_dual in (false, true)
            cones = Cone{T}[Cones.MatrixEpiPerSquare{T, R}(Xn, Xm, use_dual = use_dual)]
            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            # the perspective variable is zero, so there is no interior point and the values may
            # not reach the tolerances
            @test r.status in (Solvers.Optimal, Solvers.NearOptimal, Solvers.SlowProgress)
            @test Solvers.has_result(r.solver)
            @test norm(r.x) ≈ 0 atol = 2tol rtol = 2tol
        end
    end
end

function generalizedpower1(T; options...)
    tol = test_tol(T)
    c = T[0, 0, 1]
    A = T[1 0 0; 0 1 0]
    b = T[0.5, 1]
    G = Matrix{T}(-I, 3, 3)
    h = zeros(T, 3)

    for use_dual in (false, true)
        cones = Cone{T}[Cones.GeneralizedPower{T}(ones(T, 2) / 2, 1, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ (use_dual ? -sqrt(T(2)) : -inv(sqrt(T(2)))) atol = tol rtol =
            tol
        @test r.x[3] ≈ (use_dual ? -sqrt(T(2)) : -inv(sqrt(T(2)))) atol = tol rtol = tol
        @test r.x[1:2] ≈ [0.5, 1] atol = tol rtol = tol
    end
end

function generalizedpower2(T; options...)
    tol = test_tol(T)
    c = T[0, 0, -1, -1]
    A = T[0 1 0 0; 1 0 0 0]
    b = T[0.5, 1]
    G = -one(T) * I
    h = zeros(T, 4)

    for use_dual in (false, true)
        cones = Cone{T}[Cones.GeneralizedPower{T}(ones(T, 2) / 2, 2, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ (use_dual ? -T(2) : -1) atol = tol rtol = tol
        @test norm(r.x[3:4]) ≈ (use_dual ? sqrt(T(2)) : inv(sqrt(T(2)))) atol = tol rtol =
            tol
        @test r.x[3:4] ≈ (use_dual ? ones(T, 2) : fill(inv(T(2)), 2)) atol = tol rtol = tol
        @test r.x[1:2] ≈ [1, 0.5] atol = tol rtol = tol
    end
end

function generalizedpower3(T; options...)
    tol = test_tol(T)
    l = 4
    c = vcat(fill(T(10), l), zeros(T, 2))
    A = T[zeros(T, 1, l) one(T) zero(T); zeros(T, 1, l) zero(T) one(T)]
    G = SparseMatrixCSC(-T(10) * I, l + 2, l + 2)
    h = zeros(T, l + 2)

    for use_dual in (false, true)
        b = [one(T), zero(T)]
        cones =
            Cone{T}[Cones.GeneralizedPower{T}(fill(inv(T(l)), l), 2, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ (use_dual ? 10 : 10 * T(l)) atol = tol rtol = tol
        @test r.x[1:l] ≈ (use_dual ? fill(inv(T(l)), l) : ones(l)) atol = tol rtol = tol
    end
end

function generalizedpower4(T; options...)
    tol = test_tol(T)
    l = 4
    c = ones(T, l)
    A = zeros(T, 0, l)
    b = zeros(T, 0)
    G = [zeros(T, 3, l); Matrix{T}(-I, l, l)]
    h = zeros(T, l + 3)

    for use_dual in (false, true)
        cones =
            Cone{T}[Cones.GeneralizedPower{T}(fill(inv(T(l)), l), 3, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 0 atol = tol rtol = tol
        @test norm(r.x) ≈ 0 atol = tol rtol = tol
    end
end

# TODO test with non-equal αs
function hypopowermean1(T; options...)
    tol = test_tol(T)
    c = T[-1, 0, 0]
    A = T[0 0 1; 0 1 0]
    b = T[0.5, 1]
    G = -one(T) * I
    h = zeros(T, 3)

    for use_dual in (false, true)
        cones = Cone{T}[Cones.HypoPowerMean{T}(ones(T, 2) / 2, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ (use_dual ? 0 : -inv(sqrt(T(2)))) atol = tol rtol = tol
        @test r.x[2:3] ≈ [1, 0.5] atol = tol rtol = tol
    end
end

function hypopowermean2(T; options...)
    tol = test_tol(T)
    l = 4
    c = vcat(zero(T), ones(T, l))
    A = T[one(T) zeros(T, 1, l)]
    G = SparseMatrixCSC(-one(T) * I, l + 1, l + 1)
    h = zeros(T, l + 1)

    for use_dual in (false, true)
        b = use_dual ? [-one(T)] : [one(T)]
        cones = Cone{T}[Cones.HypoPowerMean{T}(fill(inv(T(l)), l), use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ (use_dual ? 1 : l) atol = tol rtol = tol
        @test r.x[2:end] ≈ (use_dual ? fill(inv(T(l)), l) : ones(l)) atol = tol rtol = tol
    end
end

function hypopowermean3(T; options...)
    tol = test_tol(T)
    l = 4
    c = ones(T, l)
    A = zeros(T, 0, l)
    b = zeros(T, 0)
    G = [zeros(T, 1, l); Matrix{T}(-I, l, l)]
    h = zeros(T, l + 1)

    for use_dual in (false, true)
        cones = Cone{T}[Cones.HypoPowerMean{T}(fill(inv(T(l)), l), use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 0 atol = tol rtol = tol
        @test norm(r.x) ≈ 0 atol = tol rtol = tol
    end
end

function hypopowermean4(T; options...)
    tol = test_tol(T)
    c = T[-1, 0, 0, 0]
    A = zeros(T, 0, 4)
    b = zeros(T, 0)
    G = vcat(Matrix{T}(-I, 4, 4), T[0, 1, 1, 1]')
    h = T[0, 0, 0, 0, 3]
    cones = Cone{T}[Cones.HypoPowerMean{T}(fill(inv(T(3)), 3)), Cones.Nonnegative{T}(1)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    @test r.x ≈ [1, 1, 1, 1] atol = tol rtol = tol
    @test r.s ≈ [1, 1, 1, 1, 0] atol = tol rtol = tol
    @test r.z ≈ vcat(-1, fill(inv(T(3)), 4)) atol = tol rtol = tol
end

function hypopowermean5(T; options...)
    tol = test_tol(T)
    c = T[-2, 0]
    A = zeros(T, 0, 2)
    b = zeros(T, 0)
    G = sparse([1, 2, 3], [1, 2, 2], T[-1, -1, 1], 3, 2)
    h = T[0, 0, 2]
    cones = Cone{T}[Cones.HypoPowerMean{T}([one(T)]), Cones.Nonnegative{T}(1)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -4 atol = tol rtol = tol
    @test r.x ≈ [2, 2] atol = tol rtol = tol
    @test r.s ≈ [2, 2, 0] atol = tol rtol = tol
    @test r.z ≈ [-2, 2, 2] atol = tol rtol = tol
end

function hypopowermean6(T; options...)
    tol = test_tol(T)
    c = zeros(T, 10)
    c[1] = -1
    A = hcat(zeros(T, 9), Matrix{T}(I, 9, 9))
    b = ones(T, 9)
    G = -one(T) * I
    h = zeros(T, 10)
    cones = Cone{T}[Cones.HypoPowerMean{T}(fill(inv(T(9)), 9))]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    @test r.x ≈ ones(T, 10) atol = tol rtol = tol
    @test r.z ≈ vcat(-one(T), fill(inv(T(9)), 9)) atol = tol rtol = tol
    @test r.y ≈ fill(inv(T(9)), 9) atol = tol rtol = tol
end

function hypogeomean1(T; options...)
    tol = test_tol(T)
    c = T[-1, 0, 0]
    A = T[0 0 1; 0 1 0]
    b = T[0.5, 1]
    G = -one(T) * I
    h = zeros(T, 3)

    for use_dual in (false, true)
        cones = Cone{T}[Cones.HypoGeoMean{T}(3, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ (use_dual ? 0 : -inv(sqrt(T(2)))) atol = tol rtol = tol
        @test r.x[2:3] ≈ [1, 0.5] atol = tol rtol = tol
    end
end

function hypogeomean2(T; options...)
    tol = test_tol(T)
    l = 4
    c = vcat(zero(T), ones(T, l))
    A = T[one(T) zeros(T, 1, l)]
    G = SparseMatrixCSC(-one(T) * I, l + 1, l + 1)
    h = zeros(T, l + 1)

    for use_dual in (false, true)
        b = use_dual ? [-one(T)] : [one(T)]
        cones = Cone{T}[Cones.HypoGeoMean{T}(l + 1, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ (use_dual ? 1 : l) atol = tol rtol = tol
        @test r.x[2:end] ≈ (use_dual ? fill(inv(T(l)), l) : ones(l)) atol = tol rtol = tol
    end
end

function hypogeomean3(T; options...)
    tol = test_tol(T)
    l = 4
    c = ones(T, l)
    A = zeros(T, 0, l)
    b = zeros(T, 0)
    G = [zeros(T, 1, l); Matrix{T}(-I, l, l)]
    h = zeros(T, l + 1)

    for use_dual in (false, true)
        cones = Cone{T}[Cones.HypoGeoMean{T}(l + 1, use_dual = use_dual)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ 0 atol = tol rtol = tol
        @test norm(r.x) ≈ 0 atol = tol rtol = tol
    end
end

function hypogeomean4(T; options...)
    tol = test_tol(T)
    c = T[-1, 0, 0, 0]
    A = zeros(T, 0, 4)
    b = zeros(T, 0)
    G = vcat(Matrix{T}(-I, 4, 4), T[0, 1, 1, 1]')
    h = T[0, 0, 0, 0, 3]
    cones = Cone{T}[Cones.HypoGeoMean{T}(4), Cones.Nonnegative{T}(1)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    @test r.x ≈ [1, 1, 1, 1] atol = tol rtol = tol
    @test r.s ≈ [1, 1, 1, 1, 0] atol = tol rtol = tol
    @test r.z ≈ vcat(-1, fill(inv(T(3)), 4)) atol = tol rtol = tol
end

function hypogeomean5(T; options...)
    tol = test_tol(T)
    c = T[-2, 0]
    A = zeros(T, 0, 2)
    b = zeros(T, 0)
    G = sparse([1, 2, 3], [1, 2, 2], T[-1, -1, 1], 3, 2)
    h = T[0, 0, 2]
    cones = Cone{T}[Cones.HypoGeoMean{T}(2), Cones.Nonnegative{T}(1)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -4 atol = tol rtol = tol
    @test r.x ≈ [2, 2] atol = tol rtol = tol
    @test r.s ≈ [2, 2, 0] atol = tol rtol = tol
    @test r.z ≈ [-2, 2, 2] atol = tol rtol = tol
end

function hypogeomean6(T; options...)
    tol = test_tol(T)
    c = zeros(T, 10)
    c[1] = -1
    A = hcat(zeros(T, 9), Matrix{T}(I, 9, 9))
    b = ones(T, 9)
    G = -one(T) * I
    h = zeros(T, 10)
    cones = Cone{T}[Cones.HypoGeoMean{T}(10)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    @test r.x ≈ ones(T, 10) atol = tol rtol = tol
    @test r.z ≈ vcat(-one(T), fill(inv(T(9)), 9)) atol = tol rtol = tol
    @test r.y ≈ fill(inv(T(9)), 9) atol = tol rtol = tol
end

function hyporootdettri1(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    side = 3
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 1 + Cones.svec_length(R, side)
        c = T[-1]
        A = zeros(T, 0, 1)
        b = T[]
        G = Matrix{T}(-I, dim, 1)
        mat_half = rand(R, side, side)
        mat = mat_half * mat_half'
        h = zeros(T, dim)
        Cones.smat_to_svec!(view(h, 2:dim), mat, rt2)
        cones = Cone{T}[Cones.HypoRootdetTri{T, R}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.x[1] ≈ -r.primal_obj atol = tol rtol = tol
        sol_mat = zeros(R, side, side)
        Cones.svec_to_smat!(sol_mat, r.s[2:end], rt2)
        @test det(cholesky!(Hermitian(sol_mat, :U)))^inv(T(side)) ≈ r.s[1] atol = tol rtol =
            tol
        Cones.svec_to_smat!(sol_mat, r.z[2:end] .* T(side), rt2)
        @test det(cholesky!(Hermitian(sol_mat, :U)))^inv(T(side)) ≈ -r.z[1] atol = tol rtol =
            tol
    end
end

function hyporootdettri2(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    side = 4
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 1 + Cones.svec_length(R, side)
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        G = Matrix{T}(-I, dim, 1)
        mat_half = rand(R, side, side)
        mat = mat_half * mat_half'
        h = zeros(T, dim)
        Cones.smat_to_svec!(view(h, 2:dim), mat, rt2)
        cones = Cone{T}[Cones.HypoRootdetTri{T, R}(dim, use_dual = true)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.x[1] ≈ r.primal_obj atol = tol rtol = tol
        sol_mat = zeros(R, side, side)
        Cones.svec_to_smat!(sol_mat, r.s[2:end] .* T(side), rt2)
        @test det(cholesky!(Hermitian(sol_mat, :U)))^inv(T(side)) ≈ -r.s[1] atol = tol rtol =
            tol
        Cones.svec_to_smat!(sol_mat, r.z[2:end], rt2)
        @test det(cholesky!(Hermitian(sol_mat, :U)))^inv(T(side)) ≈ r.z[1] atol = tol rtol =
            tol
    end
end

function hyporootdettri3(T; options...)
    # max u: u <= rootdet(W) where W is not full rank
    tol = eps(T)^0.15
    rt2 = sqrt(T(2))
    Random.seed!(1)
    side = 3
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 1 + Cones.svec_length(R, side)
        c = T[-1]
        A = zeros(T, 0, 1)
        b = T[]
        G = SparseMatrixCSC(-one(T) * I, dim, 1)
        mat_half = T(0.2) * rand(R, side, side - 1)
        mat = mat_half * mat_half'
        h = zeros(T, dim)
        Cones.smat_to_svec!(view(h, 2:dim), mat, rt2)
        cones = Cone{T}[Cones.HypoRootdetTri{T, R}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        # W is singular, so there is no interior point
        @test r.status in (Solvers.Optimal, Solvers.NearOptimal, Solvers.PrimalIllPosed)
        r.status == Solvers.PrimalIllPosed && continue # the result is a direction
        @test r.primal_obj ≈ 0 atol = tol rtol = tol
        @test r.x[1] ≈ zero(T) atol = tol rtol = tol
    end
end

function hyporootdettri4(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    c = T[-1, 0, 0, 0]
    A = zeros(T, 0, 4)
    b = T[]
    G = zeros(T, 6, 4)
    G[1, 1] = G[2, 2] = G[4, 4] = -1
    G[3, 3] = -rt2
    G[5, 2] = G[6, 4] = 1
    h = T[0, 0, 0, 0, 1, 1]
    cones = Cone{T}[Cones.HypoRootdetTri{T, T}(4), Cones.Nonnegative{T}(2)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    @test r.x ≈ [1, 1, 0, 1] atol = tol rtol = tol
    @test r.z ≈ [-1, 0.5, 0, 0.5, 0.5, 0.5] atol = tol rtol = tol
end

function hypoperlog1(T; options...)
    tol = test_tol(T)
    Texph = exp(T(0.5))
    c = T[1, 1, 1]
    A = T[0 1 0; 1 0 0]
    b = T[2, 1]
    G = -one(T) * I
    h = zeros(T, 3)
    cones = Cone{T}[Cones.HypoPerLog{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 2 * Texph + 3 atol = tol rtol = tol
    @test r.x ≈ [1, 2, 2 * Texph] atol = tol rtol = tol
    @test r.y ≈ -[1 + Texph / 2, 1 + Texph] atol = tol rtol = tol
    @test r.z ≈ c + A' * r.y atol = tol rtol = tol
end

function hypoperlog2(T; options...)
    tol = test_tol(T)
    c = T[-1, 0, 0]
    A = T[0 1 0]
    b = T[0]
    G = Diagonal(-one(T) * I, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.HypoPerLog{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
end

function hypoperlog3(T; options...)
    tol = test_tol(T)
    c = T[1, 1, 1]
    A = zeros(T, 0, 3)
    b = zeros(T, 0)
    G = sparse([1, 2, 3, 4], [1, 2, 3, 1], -ones(T, 4))
    h = zeros(T, 4)
    cones = Cone{T}[Cones.HypoPerLog{T}(3), Cones.Nonnegative{T}(1)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
    @test norm(r.x) ≈ 0 atol = tol rtol = tol
    @test isempty(r.y)
end

function hypoperlog4(T; options...)
    tol = test_tol(T)
    Texp2 = exp(T(-2))
    c = T[0, 0, 1]
    A = T[0 1 0; 1 0 0]
    b = T[1, -1]
    G = SparseMatrixCSC(-one(T) * I, 3, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.HypoPerLog{T}(3, use_dual = true)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ Texp2 atol = tol rtol = tol
    @test r.x ≈ [-1, 1, Texp2] atol = tol rtol = tol
end

function hypoperlog5(T; options...)
    tol = test_tol(T)
    Tlogq = log(T(0.25))
    c = T[-1, 0, 0]
    A = T[0 1 1]
    b = T[1]
    G = sparse([1, 3, 4], [1, 2, 3], -ones(T, 3))
    h = T[0, 1, 0, 0]
    cones = Cone{T}[Cones.HypoPerLog{T}(4)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -Tlogq atol = tol rtol = tol
    @test r.x ≈ [Tlogq, 0.5, 0.5] atol = tol rtol = tol
    @test r.y ≈ [2] atol = tol rtol = tol
end

function hypoperlog6(T; options...)
    tol = test_tol(T)
    c = T[-1, 0, 0]
    A = zeros(T, 0, 3)
    b = zeros(T, 0)
    G = sparse([1, 3, 4], [1, 2, 3], -ones(T, 3))
    h = zeros(T, 4)
    cones = Cone{T}[Cones.HypoPerLog{T}(4)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
    @test r.x[1] ≈ 0 atol = tol rtol = tol
    @test isempty(r.y)
end

function hypoperlog7(T; options...)
    tol = test_tol(T)
    c = zeros(T, 4)
    c[1] = -2
    A = zeros(T, 0, 4)
    b = zeros(T, 0)
    G = sparse(
        [1, 2, 2, 3, 4, 5, 6],
        [2, 1, 3, 4, 4, 3, 2],
        T[1, 1, -1, -1, -1, -1, -1],
        6,
        4,
    )
    h = zeros(T, 6)
    h[1] = 2
    cones = Cone{T}[Cones.Nonnegative{T}(3), Cones.HypoPerLog{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -4 atol = tol rtol = tol
    @test r.x ≈ [2, 2, 2, 0] atol = tol rtol = tol
    @test r.s ≈ [0, 0, 0, 0, 2, 2] atol = tol rtol = tol
    @test r.z ≈ [2, 2, 2, -2, -2, 2] atol = tol rtol = tol
end

function hypoperlogdettri1(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    side = 4
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 2 + Cones.svec_length(R, side)
        c = T[-1, 0]
        A = T[0 1]
        b = T[1]
        G = Matrix{T}(-I, dim, 2)
        mat_half = rand(R, side, side)
        mat = mat_half * mat_half' + I
        h = zeros(T, dim)
        Cones.smat_to_svec!(view(h, 3:dim), mat, rt2)
        cones = Cone{T}[Cones.HypoPerLogdetTri{T, R}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.x[1] ≈ -r.primal_obj atol = tol rtol = tol
        @test r.x[2] ≈ 1 atol = tol rtol = tol
        sol_mat = zeros(R, side, side)
        Cones.svec_to_smat!(sol_mat, r.s[3:end] / r.s[2], rt2)
        @test r.s[2] * logdet(cholesky!(Hermitian(sol_mat, :U))) ≈ r.s[1] atol = tol rtol =
            tol
        Cones.svec_to_smat!(sol_mat, -r.z[3:end] / r.z[1], rt2)
        @test r.z[1] * (logdet(cholesky!(Hermitian(sol_mat, :U))) + T(side)) ≈ r.z[2] atol =
            tol rtol = tol
    end
end

function hypoperlogdettri2(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    side = 2
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 2 + Cones.svec_length(R, side)
        c = T[0, 1]
        A = T[1 0]
        b = T[-1]
        G = Matrix{T}(-I, dim, 2)
        mat_half = rand(R, side, side)
        mat = mat_half * mat_half'
        h = zeros(T, dim)
        Cones.smat_to_svec!(view(h, 3:dim), mat, rt2)
        cones = Cone{T}[Cones.HypoPerLogdetTri{T, R}(dim, use_dual = true)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.x[2] ≈ r.primal_obj atol = tol rtol = tol
        @test r.x[1] ≈ -1 atol = tol rtol = tol
        sol_mat = zeros(R, side, side)
        Cones.svec_to_smat!(sol_mat, -r.s[3:end] / r.s[1], rt2)
        @test r.s[1] * (logdet(cholesky!(Hermitian(sol_mat, :U))) + T(side)) ≈ r.s[2] atol =
            tol rtol = tol
        Cones.svec_to_smat!(sol_mat, r.z[3:end] / r.z[2], rt2)
        @test r.z[2] * logdet(cholesky!(Hermitian(sol_mat, :U))) ≈ r.z[1] atol = tol rtol =
            tol
    end
end

function hypoperlogdettri3(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    Random.seed!(1)
    side = 3
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 2 + Cones.svec_length(R, side)
        c = T[-1, 0]
        A = T[0 1]
        b = T[0]
        G = SparseMatrixCSC(-one(T) * I, dim, 2)
        mat_half = rand(R, side, side)
        mat = mat_half * mat_half'
        h = zeros(T, dim)
        Cones.smat_to_svec!(view(h, 3:dim), mat, rt2)
        cones = Cone{T}[Cones.HypoPerLogdetTri{T, R}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.x[1] ≈ -r.primal_obj atol = tol rtol = tol
        @test norm(r.x) ≈ 0 atol = tol rtol = tol
    end
end

function hypoperlogdettri4(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    c = T[-1, 0, 0, 0, 0]
    A = zeros(T, 1, 5)
    A[1, 2] = 1
    b = T[1]
    G = zeros(T, 7, 5)
    G[1, 1] = G[2, 2] = G[3, 3] = G[5, 5] = -1
    G[4, 4] = -rt2
    G[6, 3] = G[7, 5] = 1
    h = T[0, 0, 0, 0, 0, 1, 1]
    cones = Cone{T}[Cones.HypoPerLogdetTri{T, T}(5), Cones.Nonnegative{T}(2)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
    @test r.x ≈ [0, 1, 1, 0, 1] atol = tol rtol = tol
    @test r.y ≈ [-2] atol = tol rtol = tol
    @test r.z ≈ [-1, -2, 1, 0, 1, 1, 1] atol = tol rtol = tol
end

function epipersepspectral_vector1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    for d in [1, 3]
        dim = 2 + d
        w = rand(T, d) .+ 1
        c = T[1]
        A = zeros(T, 0, 1)
        b = zeros(T, 0)
        G = zeros(T, dim, 1)
        G[1, 1] = -1
        h = zeros(T, dim)
        h[2] = 1
        h[3:end] .= w

        for h_fun in sep_spectral_funs
            cones = Cone{T}[Cones.EpiPerSepSpectral{Cones.VectorCSqr{T}, T}(h_fun, d)]

            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ Cones.h_val(w, h_fun) atol = tol rtol = tol
        end
    end
end

function epipersepspectral_vector2(T; options...)
    tol = test_tol(T)
    for d in [2, 4]
        dim = 2 + d
        c = zeros(T, dim)
        c[1] = 1
        A = zeros(T, 1, dim)
        A[1, 1] = 1
        b = zeros(T, 1)
        G = Matrix{T}(-I, dim, dim)
        h = zeros(T, dim)

        for h_fun in sep_spectral_funs
            cones = Cone{T}[Cones.EpiPerSepSpectral{Cones.VectorCSqr{T}, T}(
                h_fun,
                d,
                use_dual = true,
            )]

            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ 0 atol = tol rtol = tol
            @test r.x[1:2] ≈ [0, 1] atol = tol rtol = tol
        end
    end
end

function epipersepspectral_vector3(T; options...)
    tol = test_tol(T)
    c = T[1]
    A = zeros(T, 0, 1)
    b = zeros(T, 0)
    G = Matrix{T}(-I, 4, 1)
    h = T[0, 5, 2, 3]

    for h_fun in sep_spectral_funs
        cones = Cone{T}[Cones.EpiPerSepSpectral{Cones.VectorCSqr{T}, T}(h_fun, 2)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        val = 5 * Cones.h_val([2, 3] ./ T(5), h_fun)
        @test r.primal_obj ≈ val atol = tol rtol = tol
        @test r.s ≈ T[val, 5, 2, 3] atol = tol rtol = tol
        @test r.z[1] ≈ 1 atol = tol rtol = tol
        @test r.z[3:4] ≈ -Cones.h_der1(zeros(T, 2), [2, 3] ./ T(5), h_fun) atol = tol rtol =
            tol
        @test r.z[2] ≈ Cones.h_conj(r.z[3:4], h_fun) atol = tol rtol = tol
    end
end

function epipersepspectral_vector4(T; options...)
    tol = test_tol(T)
    c = T[1]
    A = zeros(T, 0, 1)
    b = zeros(T, 0)
    G = zeros(T, 4, 1)
    G[2, 1] = -1

    for h_fun in sep_spectral_funs
        w = T[2, 3]
        if !Cones.h_conj_dom_pos(h_fun)
            w .*= -1
        end
        h = T[5, 0, w...]

        cones = Cone{T}[Cones.EpiPerSepSpectral{Cones.VectorCSqr{T}, T}(
            h_fun,
            2,
            use_dual = true,
        )]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        val = 5 * Cones.h_conj(w ./ T(5), h_fun)
        @test r.primal_obj ≈ val atol = tol rtol = tol
        @test r.s ≈ T[5, val, w...] atol = tol rtol = tol
        @test r.z[2] ≈ 1 atol = tol rtol = tol
        @test r.z[1] ≈ Cones.h_val(r.z[3:4], h_fun) atol = tol rtol = tol
    end
end

function epipersepspectral_matrix1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    rt2 = sqrt(T(2))
    for d in [1, 3], is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 2 + Cones.svec_length(R, d)
        W = rand(R, d, d)
        W = W * W' + I
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        G = zeros(T, dim, 1)
        G[1, 1] = -1
        h = zeros(T, dim)
        h[2] = 1
        @views Cones.smat_to_svec!(h[3:end], W, rt2)

        for h_fun in sep_spectral_funs
            cones = Cone{T}[Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, R}, T}(h_fun, d)]

            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ Cones.h_val(eigvals(Hermitian(W, :U)), h_fun) atol = tol rtol =
                tol
        end
    end
end

function epipersepspectral_matrix2(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    rt2 = sqrt(T(2))
    for d in [1, 3], is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 2 + Cones.svec_length(R, d)
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        G = zeros(T, dim, 1)
        G[2, 1] = -1
        h = zeros(T, dim)
        h[1] = 1

        for h_fun in sep_spectral_funs
            W = rand(R, d, d)
            if Cones.h_conj_dom_pos(h_fun)
                W = W * W' + I
            end
            @views Cones.smat_to_svec!(h[3:end], W, rt2)

            cones = Cone{T}[Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, R}, T}(
                h_fun,
                d,
                use_dual = true,
            )]

            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ Cones.h_conj(eigvals(Hermitian(W, :U)), h_fun) atol = tol rtol =
                tol
        end
    end
end

function epipersepspectral_matrix3(T; options...)
    tol = test_tol(T)
    for d in [2, 4], is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        dim = 2 + Cones.svec_length(R, d)
        c = zeros(T, dim)
        A = zeros(T, 1, dim)
        A[1, 2] = 1
        b = zeros(T, 1)
        G = Matrix{T}(-I, dim, dim)
        h = zeros(T, dim)

        for h_fun in sep_spectral_funs
            cones = Cone{T}[Cones.EpiPerSepSpectral{Cones.MatrixCSqr{T, R}, T}(h_fun, d)]

            r = build_solve_check(c, A, b, G, h, cones, tol; options...)
            @test r.status == Solvers.Optimal
            @test r.primal_obj ≈ 0 atol = tol rtol = tol
            @test r.x[2] ≈ 0 atol = tol rtol = tol
        end
    end
end

# TODO add use_dual = true tests
function epirelentropy1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    for w_dim in [1, 2, 3]
        dim = 1 + 2 * w_dim
        c = T[1]
        A = zeros(T, 0, 1)
        b = zeros(T, 0)
        G = zeros(T, dim, 1)
        G[1, 1] = -1
        h = zeros(T, dim)
        h[2:(1 + w_dim)] .= 1
        w = rand(T, w_dim) .+ 1
        h[(2 + w_dim):end] .= w
        cones = Cone{T}[Cones.EpiRelEntropy{T}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ sum(wi * log(wi) for wi in w) atol = tol rtol = tol
    end
end

function epirelentropy2(T; options...)
    tol = test_tol(T)
    for w_dim in [1, 2, 4]
        dim = 1 + 2 * w_dim
        c = fill(-one(T), w_dim)
        A = zeros(T, 0, w_dim)
        b = zeros(T, 0)
        G = zeros(T, dim, w_dim)
        for i in 1:w_dim
            G[1 + w_dim + i, i] = -1
        end
        h = zeros(T, dim)
        h[1 .+ (1:w_dim)] .= 1
        cones = Cone{T}[Cones.EpiRelEntropy{T}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ -w_dim atol = tol rtol = tol
        @test r.x ≈ fill(1, w_dim) atol = tol rtol = tol
    end
end

function epirelentropy3(T; options...)
    tol = test_tol(T)
    for w_dim in [2, 4]
        dim = 1 + 2 * w_dim
        c = fill(-one(T), w_dim)
        A = ones(T, 1, w_dim)
        b = T[dim]
        G = zeros(T, dim, w_dim)
        for i in 1:w_dim
            G[1 + i, i] = -1
        end
        h = zeros(T, dim)
        h[(2 + w_dim):end] .= 1
        cones = Cone{T}[Cones.EpiRelEntropy{T}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ -dim atol = tol rtol = tol
        @test r.x ≈ fill(dim / w_dim, w_dim) atol = tol rtol = tol
    end
end

function epirelentropy4(T; options...)
    tol = test_tol(T)
    c = T[1]
    A = zeros(T, 0, 1)
    b = zeros(T, 0)
    G = Matrix{T}(-I, 5, 1)
    h = T[0, 1, 5, 2, 3]
    cones = Cone{T}[Cones.EpiRelEntropy{T}(5)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    entr = 2 * log(T(2)) + 3 * log(3 / T(5))
    @test r.primal_obj ≈ entr atol = tol rtol = tol
    @test r.s ≈ [entr, 1, 5, 2, 3] atol = tol rtol = tol
    @test r.z ≈ [1, 2, 3 / T(5), log(inv(T(2))) - 1, log(5 / T(3)) - 1] atol = tol rtol =
        tol
end

function epirelentropy5(T; options...)
    tol = test_tol(T)
    c = T[0, -1]
    A = zeros(T, 0, 2)
    b = zeros(T, 0)
    G = vcat(zeros(T, 4, 2), fill(-one(T), 3, 2), [-1, 0]')
    h = zeros(T, 8)
    h[2:4] .= 1
    cones = Cone{T}[Cones.EpiRelEntropy{T}(7), Cones.Nonnegative{T}(1)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    @test r.s ≈ [0, 1, 1, 1, 1, 1, 1, 0] atol = tol rtol = tol
    @test r.z ≈ inv(T(3)) * [1, 1, 1, 1, -1, -1, -1, 3] atol = tol rtol = tol
end

function epitrrelentropytri1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    rt2 = sqrt(T(2))
    side = 4
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        svec_dim = Cones.svec_length(R, side)
        dim = 2 * svec_dim + 1
        c = T[1]
        A = zeros(T, 0, 1)
        b = T[]
        W = randn(R, side, side)
        W = W * W'
        V = randn(R, side, side)
        V = V * V'
        h = vcat(
            zero(T),
            Cones.smat_to_svec!(zeros(T, svec_dim), V, rt2),
            Cones.smat_to_svec!(zeros(T, svec_dim), W, rt2),
        )
        G = zeros(T, dim, 1)
        G[1, 1] = -1
        cones = Cone{T}[Cones.EpiTrRelEntropyTri{T, R}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        @test r.primal_obj ≈ dot(W, log(W) - log(V)) atol = tol rtol = tol
    end
end

function epitrrelentropytri2(T; options...)
    tol = test_tol(T)
    rt2 = sqrt(T(2))
    side = 3
    for is_complex in (false, true)
        R = (is_complex ? Complex{T} : T)
        svec_dim = Cones.svec_length(R, side)
        dim = 2 * svec_dim + 1
        c = vcat(zeros(T, svec_dim), -ones(T, svec_dim))
        A = Matrix{T}(I, svec_dim, 2 * svec_dim)
        b = zeros(T, svec_dim)
        Cones.smat_to_svec!(b, Matrix{R}(I, side, side), rt2)
        h = vcat(T(5), zeros(T, 2 * svec_dim))
        G = vcat(zeros(T, 2 * svec_dim)', Diagonal(-ones(T, 2 * svec_dim)))
        cones = Cone{T}[Cones.EpiTrRelEntropyTri{T, R}(dim)]

        r = build_solve_check(c, A, b, G, h, cones, tol; options...)
        @test r.status == Solvers.Optimal
        W = Hermitian(
            Cones.svec_to_smat!(zeros(R, side, side), r.s[(svec_dim + 2):end], rt2),
            :U,
        )
        @test dot(W, log(W)) ≈ T(5) atol = tol rtol = tol
    end
end

function epitrrelentropytri3(T; options...)
    tol = test_tol(T)
    side = 3
    svec_dim = Cones.svec_length(side)
    dim = 2 * svec_dim + 1
    c = vcat(zeros(T, svec_dim + 1), ones(T, svec_dim))
    A = hcat(one(T), zeros(T, 1, 2 * svec_dim))
    b = [zero(T)]
    h = zeros(T, dim)
    G = Diagonal(-one(T) * I, dim)
    cones = Cone{T}[Cones.EpiTrRelEntropyTri{T, T}(dim)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ zero(T) atol = tol rtol = tol
    @test r.s[1] ≈ zero(T) atol = tol rtol = tol
    @test r.s[(svec_dim + 2):end] ≈ zeros(T, svec_dim) atol = tol rtol = tol
end

function epitrrelentropytri4(T; options...)
    tol = test_tol(T)
    side = 4
    svec_dim = Cones.svec_length(side)
    dim = 2 * svec_dim + 1
    c = vcat(zero(T), ones(T, svec_dim), zeros(T, svec_dim))
    A = hcat(one(T), zeros(T, 1, 2 * svec_dim))
    b = [zero(T)]
    h = zeros(T, dim)
    G = Diagonal(-one(T) * I, dim)
    cones = Cone{T}[Cones.EpiTrRelEntropyTri{T, T}(dim)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ zero(T) atol = tol rtol = tol
    @test r.s ≈ zeros(T, dim) atol = tol rtol = tol
end

function wsosinterpnonnegative1(T; options...)
    tol = test_tol(T)
    (U, pts, Ps) =
        PolyUtils.interpolate(PolyUtils.BoxDomain{T}(-zeros(T, 2), ones(T, 2)), 2)
    DynamicPolynomials.@polyvar x y
    fn = x^4 + x^2 * y^2 + 4 * y^2 + 4

    c = T[-1]
    A = zeros(T, 0, 1)
    b = T[]
    G = ones(T, U, 1)
    h = T[fn(pts[j, :]...) for j in 1:U]
    cones = Cone{T}[Cones.WSOSInterpNonnegative{T, T}(U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -T(4) atol = tol rtol = tol
    @test r.x[1] ≈ T(4) atol = tol rtol = tol

    # the initial point is not feasible for linearly dependent columns
    Ps[1] = hcat(Ps[1], zeros(T, U))
    cones = Cone{T}[Cones.WSOSInterpNonnegative{T, T}(U, Ps)]
    @test_throws "cone 1 (WSOSInterpNonnegative)" build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        options...,
    )
end

function wsosinterpnonnegative2(T; options...)
    tol = test_tol(T)
    (U, pts, Ps) =
        PolyUtils.interpolate(PolyUtils.BoxDomain{T}(zeros(T, 2), fill(T(3), 2)), 2)
    DynamicPolynomials.@polyvar x y
    fn = (x - 2)^2 + (x * y - 3)^2

    c = T[-1]
    A = zeros(T, 0, 1)
    b = T[]
    G = ones(T, U, 1)
    h = T[fn(pts[j, :]...) for j in 1:U]
    cones = Cone{T}[Cones.WSOSInterpNonnegative{T, T}(U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ zero(T) atol = tol rtol = tol
    @test r.x[1] ≈ zero(T) atol = tol rtol = tol
end

function wsosinterpnonnegative3(T; options...)
    tol = test_tol(T)
    (U, pts, Ps) =
        PolyUtils.interpolate(PolyUtils.BoxDomain{T}(zeros(T, 2), fill(T(3), 2)), 2)
    DynamicPolynomials.@polyvar x y
    fn = (x - 2)^2 + (x * y - 3)^2

    c = T[fn(pts[j, :]...) for j in 1:U]
    A = ones(T, 1, U)
    b = T[1]
    G = Diagonal(-one(T) * I, U)
    h = zeros(T, U)
    cones = Cone{T}[Cones.WSOSInterpNonnegative{T, T}(U, Ps, use_dual = true)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ zero(T) atol = tol rtol = tol
end

function wsosinterpnonnegative4(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    f = (z -> 1 + sum(abs2, z))
    gs = [z -> 1 - sum(abs2, z)]
    (points, Ps) = PolyUtils.interpolate(Complex{T}, 1, 2, gs, [1])
    U = length(points)

    c = T[-1]
    A = zeros(T, 0, 1)
    b = T[]
    G = ones(T, U, 1)
    h = f.(points)
    cones = Cone{T}[Cones.WSOSInterpNonnegative{T, Complex{T}}(U, Ps, use_dual = false)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
end

function wsosinterpnonnegative5(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    f = (z -> 1 + sum(abs2, z))
    gs = [z -> 1 - abs2(z[1]), z -> 1 - abs2(z[2])]
    (points, Ps) = PolyUtils.interpolate(Complex{T}, 2, 2, gs, [1, 1])
    U = length(points)

    c = f.(points)
    A = ones(T, 1, U)
    b = T[1]
    G = -one(T) * I
    h = zeros(T, U)
    cones = Cone{T}[Cones.WSOSInterpNonnegative{T, Complex{T}}(U, Ps, use_dual = true)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 1 atol = tol rtol = tol
end

function wsosinterppossemideftri1(T; options...)
    # convexity parameter for (x + 1) ^ 2 * (x - 1) ^ 2
    tol = test_tol(T)
    (U, pts, Ps) = PolyUtils.interpolate(PolyUtils.BoxDomain{T}([-one(T)], [one(T)]), 1)
    DynamicPolynomials.@polyvar x
    fn = (x + 1)^2 * (x - 1)^2
    H = DynamicPolynomials.differentiate(fn, x, 2)

    c = T[-1]
    A = zeros(T, 0, 1)
    b = T[]
    G = ones(T, U, 1)
    h = T[H(pts[u, :]...) for u in 1:U]
    cones = Cone{T}[Cones.WSOSInterpPosSemidefTri{T}(1, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ T(4) atol = tol rtol = tol
    @test r.x[1] ≈ -T(4) atol = tol rtol = tol
end

function wsosinterppossemideftri2(T; options...)
    # convexity parameter for x[1] ^ 4 - 3 * x[2] ^ 2
    tol = test_tol(T)
    Random.seed!(1)
    (U, pts, Ps) = PolyUtils.interpolate(PolyUtils.FreeDomain{T}(2), 1)
    DynamicPolynomials.@polyvar x[1:2]
    fn = x[1]^4 - 3 * x[2]^2
    H = DynamicPolynomials.differentiate(fn, x, 2)

    c = T[-1]
    A = zeros(T, 0, 1)
    b = T[]
    G = vcat(ones(T, U, 1), zeros(T, U, 1), ones(T, U, 1))
    h = T[H[i, j](pts[u, :]...) for i in 1:2 for j in 1:i for u in 1:U]
    Cones.scale_svec_incr!(h, sqrt(T(2)), U)
    cones = Cone{T}[Cones.WSOSInterpPosSemidefTri{T}(2, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ T(6) atol = tol rtol = tol
    @test r.x[1] ≈ -T(6) atol = tol rtol = tol
end

function wsosinterppossemideftri3(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (U, pts, Ps) = PolyUtils.interpolate(PolyUtils.FreeDomain{T}(1), 3)
    DynamicPolynomials.@polyvar x
    M = [
        (x+2x^3) 1
        (-x^2+2) (3x^2 - x+1)
    ]
    M = M' * M / 10

    c = T[]
    A = zeros(T, 0, 0)
    b = T[]
    h = T[M[i, j](pts[u, :]...) for i in 1:2 for j in 1:i for u in 1:U]
    G = zeros(T, length(h), 0)
    Cones.scale_svec_incr!(h, sqrt(T(2)), U)
    cones = Cone{T}[Cones.WSOSInterpPosSemidefTri{T}(2, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
end

function wsosinterpepinormone1(T; options...)
    # min t(x) : t(x) >= abs(x ^ 2) on [-1, 1] where t(x) a constant
    tol = test_tol(T)
    (U, pts, Ps) = PolyUtils.interpolate(PolyUtils.BoxDomain{T}([-one(T)], [one(T)]), 1)
    @assert U == 3
    DynamicPolynomials.@polyvar x
    fn = x^2

    c = ones(T, U)
    A = T[1 -1 0; 1 0 -1]
    b = zeros(T, 2)
    G = vcat(-Matrix{T}(I, U, U), zeros(T, U, U))
    h = vcat(zeros(T, U), T[fn(pts[u, :]...) for u in 1:U])
    cones = Cone{T}[Cones.WSOSInterpEpiNormOne{T}(2, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ T(U) atol = tol rtol = tol
    @test r.x ≈ ones(T, U) atol = tol rtol = tol
end

function wsosinterpepinormone2(T; options...)
    # min t(x) : t(x) >= abs(x ^ 2) + abs(x - 1) on [-1, 1] where t(x) a constant
    tol = test_tol(T)
    (U, pts, Ps) = PolyUtils.interpolate(PolyUtils.BoxDomain{T}([-one(T)], [one(T)]), 1)
    DynamicPolynomials.@polyvar x
    fn1 = x^2
    fn2 = (x - 1)

    c = ones(T, U)
    A = T[1 -1 0; 1 0 -1]
    b = zeros(T, 2)
    G = vcat(-Matrix{T}(I, U, U), zeros(T, U, U), zeros(T, U, U))
    h = vcat(
        zeros(T, U),
        T[fn1(pts[u, :]...) for u in 1:U],
        T[fn2(pts[u, :]...) for u in 1:U],
    )
    cones = Cone{T}[Cones.WSOSInterpEpiNormOne{T}(3, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ T(3) * U atol = tol rtol = tol
    @test r.x ≈ fill(T(3), U) atol = tol rtol = tol
end

function wsosinterpepinormone3(T; options...)
    (T <: BlasReal) || return # get_quadr only works with BlasReal
    # max: w'f: 5x^2 >= abs(f(x)) + abs(3x^2) on [-1, 1], soln is +/- 2x^2
    tol = test_tol(T)
    (U, pts, Ps, _, w) = PolyUtils.interpolate(
        PolyUtils.BoxDomain{T}([-one(T)], [one(T)]),
        1,
        get_quadr = true,
    )
    DynamicPolynomials.@polyvar x
    fn1 = 5x^2
    fn2 = 3x^2

    c = -T.(w)
    A = zeros(T, 0, U)
    b = T[]
    G = vcat(spzeros(T, U, U), Diagonal(-one(T) * I, U), spzeros(T, U, U))
    h = vcat(
        T[fn1(pts[u, :]...) for u in 1:U],
        zeros(T, U),
        T[fn2(pts[u, :]...) for u in 1:U],
    )
    cones = Cone{T}[Cones.WSOSInterpEpiNormOne{T}(3, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -4 / 3 atol = tol rtol = tol
    fn_sol = 2x^2
    @test abs.(r.x) ≈ abs.([fn_sol(pts[u, :]...) for u in 1:U]) atol = tol rtol = tol
end

function wsosinterpepinormeucl1(T; options...)
    # min t(x) : t(x) ^ 2 >= x ^ 4 on [-1, 1] where t(x) a constant
    tol = test_tol(T)
    (U, pts, Ps) = PolyUtils.interpolate(PolyUtils.BoxDomain{T}([-one(T)], [one(T)]), 1)
    @assert U == 3
    DynamicPolynomials.@polyvar x
    fn = x^2

    c = ones(T, U)
    A = T[1 -1 0; 1 0 -1]
    b = zeros(T, 2)
    G = vcat(-Matrix{T}(I, U, U), zeros(T, U, U))
    h = vcat(zeros(T, U), T[fn(pts[u, :]...) for u in 1:U])
    cones = Cone{T}[Cones.WSOSInterpEpiNormEucl{T}(2, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ T(U) atol = tol rtol = tol
    @test r.x ≈ ones(T, U) atol = tol rtol = tol
end

function wsosinterpepinormeucl2(T; options...)
    # min t(x) : t(x) ^ 2 >= x ^ 4 + (x - 1) ^ 2 on [-1, 1] where t(x) a constant
    tol = test_tol(T)
    (U, pts, Ps) = PolyUtils.interpolate(PolyUtils.BoxDomain{T}([-one(T)], [one(T)]), 1)
    DynamicPolynomials.@polyvar x
    fn1 = x^2
    fn2 = (x - 1)

    c = ones(T, U)
    A = T[1 -1 0; 1 0 -1]
    b = zeros(T, 2)
    G = vcat(-Matrix{T}(I, U, U), zeros(T, U, U), zeros(T, U, U))
    h = vcat(
        zeros(T, U),
        T[fn1(pts[u, :]...) for u in 1:U],
        T[fn2(pts[u, :]...) for u in 1:U],
    )
    cones = Cone{T}[Cones.WSOSInterpEpiNormEucl{T}(3, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ sqrt(T(5)) * U atol = tol rtol = tol
    @test r.x ≈ fill(sqrt(T(5)), U) atol = tol rtol = tol
end

function wsosinterpepinormeucl3(T; options...)
    (T <: BlasReal) || return # get_quadr only works with BlasReal
    # max: w'f: 25x^4 >= f(x)^2 + 9x^4 on [-1, 1], soln is +/- 4x^2
    tol = test_tol(T)
    (U, pts, Ps, _, w) = PolyUtils.interpolate(
        PolyUtils.BoxDomain{T}([-one(T)], [one(T)]),
        1,
        get_quadr = true,
    )
    DynamicPolynomials.@polyvar x
    fn1 = 5x^2
    fn2 = 3x^2

    c = -T.(w)
    A = zeros(T, 0, U)
    b = T[]
    G = vcat(spzeros(T, U, U), Diagonal(-one(T) * I, U), spzeros(T, U, U))
    h = vcat(
        T[fn1(pts[u, :]...) for u in 1:U],
        zeros(T, U),
        T[fn2(pts[u, :]...) for u in 1:U],
    )
    cones = Cone{T}[Cones.WSOSInterpEpiNormEucl{T}(3, U, Ps)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -8 / 3 atol = tol rtol = tol
    fn_sol = 4x^2
    @test abs2.(r.x) ≈ abs2.([fn_sol(pts[u, :]...) for u in 1:U]) atol = tol rtol = tol
end

function indirect1(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    (n, p) = (3, 2)
    c = rand(T(0):T(9), n)
    A = rand(T(-9):T(9), p, n)
    b = vec(sum(A, dims = 2))
    G = LinearMaps.LinearMap(SparseMatrixCSC(-one(T) * I, n, n), isposdef = false)
    h = zeros(T, n)
    cones = Cone{T}[Cones.Nonnegative{T}(n)]

    r = build_solve_check(c, A, b, G, h, cones, tol; obj_offset = one(T), options...)
    @test r.status == Solvers.Optimal
end

function indirect2(T; options...)
    tol = test_tol(T)
    c = T[0, 0, -1, -1]
    A = LinearMaps.LinearMap(T[1 0 0 0; 0 1 0 0])
    b = T[0.5, 1]
    G = LinearMaps.LinearMap(-I, 4)
    h = zeros(T, 4)
    cones = Cone{T}[Cones.EpiPerSquare{T}(4)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -sqrt(T(2)) atol = tol rtol = tol
    @test r.x[3:4] ≈ [1, 1] / sqrt(T(2)) atol = tol rtol = tol
end

function indirect3(T; options...)
    tol = test_tol(T)
    Random.seed!(1)
    c = T[1, 0, 0, 0, 0, 0]
    A_mat = rand(T(-9):T(9), 6, 6)
    b = vec(sum(A_mat, dims = 2))
    A = LinearMaps.LinearMap(A_mat)
    G = rand(T, 6, 6)
    h = vec(sum(G, dims = 2))
    cones = Cone{T}[Cones.EpiNormInf{T, T}(6, use_dual = true)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 1 atol = tol rtol = tol
end

function indirect4(T; options...)
    tol = test_tol(T)
    c = zeros(T, 3)
    A = LinearMaps.LinearMap(-I, 3)
    b = [one(T), one(T), T(3)]
    G = -one(T) * I
    h = zeros(T, 3)
    cones = Cone{T}[Cones.HypoPerLog{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.PrimalInfeasible
end

function indirect5(T; options...)
    tol = test_tol(T)
    c = zeros(T, 3)
    A = LinearMaps.LinearMap(-I, 3)
    b = [one(T), one(T), T(3)]
    G = LinearMaps.LinearMap(-I, 3)
    h = zeros(T, 3)
    cones = Cone{T}[Cones.HypoPerLog{T}(3)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.PrimalInfeasible
end

function modify1(T; options...)
    tol = test_tol(T)
    c = T[1, 0]
    A = T[1 1]
    b = [-T(2)]
    G = SparseMatrixCSC(-one(T) * I, 2, 2)
    h = zeros(T, 2)
    cones = Cone{T}[Cones.Nonnegative{T}(2)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.PrimalInfeasible
    solver = r.solver

    b = [-T(1)]
    Solvers.modify_b(solver, b)
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.PrimalInfeasible
    @test iszero(solver.time_rescale)
    @test iszero(solver.time_loadsys)

    c = T[2, 1]
    b = [T(2)]
    obj_offset = T(1)
    Solvers.modify_c(solver, c)
    Solvers.modify_b(solver, b)
    Solvers.modify_obj_offset(solver, obj_offset)
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        obj_offset = obj_offset,
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 3 atol = tol rtol = tol
    @test r.x ≈ [0, 2] atol = tol rtol = tol
    @test iszero(solver.time_rescale)
    @test iszero(solver.time_loadsys)

    c = T[3, 1]
    h = T[1, -2]
    obj_offset = T(-1)
    Solvers.modify_c(solver, c)
    Solvers.modify_h(solver, h)
    Solvers.modify_obj_offset(solver, obj_offset)
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        obj_offset = obj_offset,
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -1 atol = tol rtol = tol
    @test r.x ≈ [-1, 3] atol = tol rtol = tol
    @test iszero(solver.time_rescale)
    @test iszero(solver.time_loadsys)

    # modify a newly loaded model before solving it
    A = Matrix{T}(I, 2, 2)
    Solvers.load(solver, Hypatia.Models.Model{T}(c, A, T[1, 1], G, h, cones))
    b = T[2, 3]
    Solvers.modify_b(solver, b)
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.Optimal
    @test r.x ≈ b atol = tol rtol = tol
end

function modify2(T; options...)
    tol = test_tol(T)
    c = T[-1, -1, 0]
    A = zeros(T, 0, 3)
    b = T[]
    G = repeat(SparseMatrixCSC(-one(T) * I, 3, 3), 2, 1)
    h = zeros(T, 6)
    cones = Cone{T}[Cones.EpiNormInf{T, T}(3), Cones.EpiNormInf{T, T}(3, use_dual = true)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.DualInfeasible
    solver = r.solver

    c = zeros(T, 3)
    Solvers.modify_c(solver, c)
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 0 atol = tol rtol = tol
    @test r.dual_obj ≈ 0 atol = tol rtol = tol
    @test norm(r.z) ≈ 0 atol = tol rtol = tol
    @test iszero(solver.time_rescale)
    @test iszero(solver.time_loadsys)
end

function modify3(T; options...)
    # sparse QR of A' permutes the rows of A', so the variables are permuted;
    # the known optimal value is -dot(b, y_opt)
    tol = test_tol(T)
    A = T[
        0 1 0 1 1 0
        1 0 1 0 0 1
        0 1 1 0 1 0
    ]
    x_opt = T[1, 1, 1, 0, 0, 0]
    y_opt = T[1, -2, 1]
    z_opt = T[0, 0, 0, 1, 2, 3]
    b = A * x_opt
    c = z_opt - A' * y_opt
    G = Matrix{T}(-I, 6, 6)
    h = zeros(T, 6)
    if T <: BlasReal
        A = sparse(A)
        G = sparse(G)
    end
    cones = Cone{T}[Cones.Nonnegative{T}(6)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -dot(b, y_opt) atol = tol rtol = tol
    solver = r.solver

    # doubling c doubles the optimal value
    c = 2 * c
    Solvers.modify_c(solver, c)
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ -2 * dot(b, y_opt) atol = tol rtol = tol
    @test iszero(solver.time_rescale)
    @test iszero(solver.time_loadsys)
end

function modify4(T; options...)
    # the second equality is dependent, and consistent only if b[1] == b[2]
    tol = test_tol(T)
    c = T[0, 1]
    A = T[1 0; 1 0]
    b = T[1, 1]
    G = SparseMatrixCSC(-one(T) * I, 2, 2)
    h = zeros(T, 2)
    cones = Cone{T}[Cones.Nonnegative{T}(2)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.x ≈ [1, 0] atol = tol rtol = tol
    solver = r.solver

    b = T[1, 2]
    Solvers.modify_b(solver, [2], [b[2]])
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.PrimalInfeasible

    b = T[2, 2]
    Solvers.modify_b(solver, b)
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.Optimal
    @test r.x ≈ [2, 0] atol = tol rtol = tol
end

function modify5(T; options...)
    # the third column duplicates the first, so the problem is bounded only if c[1] == c[3]
    tol = test_tol(T)
    c = T[1, 2, 1]
    A = T[1 1 1]
    b = T[1]
    G = SparseMatrixCSC(T[-1 0 -1; 0 -1 0])
    h = zeros(T, 2)
    cones = Cone{T}[Cones.Nonnegative{T}(2)]

    r = build_solve_check(c, A, b, G, h, cones, tol; options...)
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 1 atol = tol rtol = tol
    solver = r.solver

    c = T[1, 2, 2]
    Solvers.modify_c(solver, [3], [c[3]])
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.DualInfeasible

    c = T[2, 1, 2]
    Solvers.modify_c(solver, c)
    @test Solvers.get_status(solver) == Solvers.Modified
    r = build_solve_check(
        c,
        A,
        b,
        G,
        h,
        cones,
        tol;
        solver = solver,
        already_loaded = true,
        options...,
    )
    @test r.status == Solvers.Optimal
    @test r.primal_obj ≈ 1 atol = tol rtol = tol
end
