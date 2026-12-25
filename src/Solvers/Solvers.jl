#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
Interior point algorithms for conic models.
"""
module Solvers

using DocStringExtensions
using Printf
using LinearAlgebra
using SparseArrays
import LinearMaps
import IterativeSolvers
import Base.convert
import Hypatia.Cones
import Hypatia.Models
import Hypatia.SparseNonSymCache
import Hypatia.USE_GPL_LIBS
import Hypatia.SparseSymCache
import Hypatia.diag_min
import Hypatia.update_fact
import Hypatia.inv_prod
import Hypatia.free_memory
import Hypatia.int_type
import Hypatia.nonsymm_fact_copy!
import Hypatia.symm_fact_copy!
import Hypatia.posdef_fact_copy!
import Hypatia.outer_prod!
import Hypatia.HYPATIA_VERSION

const RealOrNothing = Union{Real, Nothing}
const BoolOrNothing = Union{Bool, Nothing}

include("point.jl")

# solver termination status codes
@enum Status begin
    NotLoaded
    Loaded
    Modified
    SolveCalled
    PrimalInconsistent
    DualInconsistent
    Optimal
    PrimalInfeasible
    DualInfeasible
    IllPosed
    NearOptimal
    NearPrimalInfeasible
    NearDualInfeasible
    NearIllPosed
    SlowProgress
    IterationLimit
    TimeLimit
    NumericalFailure
    UnknownStatus
end

const infeas_statuses =
    (PrimalInfeasible, DualInfeasible, NearPrimalInfeasible, NearDualInfeasible)

# statuses for which near-convergence should be checked
const check_near_statuses = (SlowProgress, IterationLimit, TimeLimit, NumericalFailure)

convert(::Type{String}, status::Status) = string(status)

abstract type Stepper{T <: Real} end

abstract type SystemSolver{T <: Real} end

# data for eliminating the primal equalities A x = b, where A' = Q [R; 0] after removing
# dependent equalities: x = Q [R' \ b; x2], where x2 are the variables of the reduced model
struct Reduction{T <: Real}
    GQ1::Matrix{T} # first columns of G Q
    cQ1::Vector{T} # first entries of Q' c
    Rpib0::Vector{T} # R' \ b
end

"""
$(TYPEDEF)

Hypatia's interior point solver type.

# Options

The options are keyword arguments of the constructor `Solver{T}(; options...)`.
Except for `default_tol_power` and `default_tol_relax`, each option is also a
field of the solver that can be changed after construction; load the model again
after changing an option that affects the setup, such as `syssolver`. With JuMP
or MathOptInterface, options are passed to `Hypatia.Optimizer` as keyword
arguments or, except for these two, set as raw optimizer attributes, and no reload is
needed.

For `reduce` and `use_dense_model`, `nothing` means that the value is chosen
automatically when the model is set up, and kept when a modified model reuses the
setup. The choice therefore follows a change of `syssolver`, whereas a given value
does not change. The values used are printed above the iteration log.

  - `verbose::Bool = true`: print the iteration log and status messages.
  - `iter_limit::Int = 1000`: maximum number of iterations.
  - `time_limit::Real = Inf`: time limit in seconds.
  - `tol_rel_opt`: relative optimality gap tolerance; default `eps(T)^p`.
  - `tol_abs_opt`: absolute optimality gap tolerance; default `eps(T)^(1.5 p)`.
  - `tol_feas`: primal and dual feasibility tolerance, and the largest change of the scaled
    entries in one row or column of `A` and `G` that may be needed to make an
    infeasibility certificate exact; default `eps(T)^p`.
  - `tol_infeas`: tolerance on the residual of an infeasibility certificate relative
    to its objective value; default `eps(T)^(1.5 p)`.
  - `tol_tau_infeas`: infeasibility is only detected when the homogenizing
    variable `tau` is at most this value (times `near_factor` when checking for
    near convergence); default `1e-2`.
  - `tol_illposed`: tolerance for detecting ill-posedness; default
    `eps(T)^(1.5 p)`.
  - `default_tol_power`: the power `p` in the default tolerances above; default
    `0.5` if `T` is `Float32` or `Float64`, and `0.4` otherwise.
  - `default_tol_relax`: if given, a factor multiplying the default tolerances
    that depend on `p`.
  - `tol_slow::Real = 1e-3`: an iteration is slow if the largest relative
    improvement in the residuals and the complementarity gap `mu` of the homogeneous
    embedding is below this value; consecutive slow iterations stop the solve.
  - `near_factor::Real = 1000`: factor, at least 1, by which the tolerances are
    relaxed to check for near convergence (statuses such as `NearOptimal`) when
    the solve stops early because of slow progress, a limit, or a numerical
    failure.
  - `preprocess::Bool = true`: remove dependent primal and dual equality
    constraints and detect inconsistent ones before solving.
  - `reduce::Union{Bool, Nothing} = nothing`: eliminate the primal equality
    constraints from the model during preprocessing, which makes `G` dense;
    requires `preprocess`; when `nothing`, this is done if `syssolver` is a
    `QRChol` system solver.
  - `rescale::Bool = true`: rescale the rows and columns of the model data. A solve
    after modifying `c`, `b` or `h` can keep the scaling of the loaded model, so to
    change them by many orders of magnitude, load the changed model instead.
  - `init_use_indirect::Bool = false`: use iterative methods instead of QR
    factorizations to find the initial point; requires `preprocess = false`.
  - `init_tol_qr::Real = 1000 * eps(T)`: tolerance for estimating the ranks of
    the QR factorizations used in preprocessing and finding the initial point.
  - `tol_inconsistent::Real = init_tol_qr`: tolerance for detecting inconsistent
    equality constraints, on the residual of each dependent one relative to the
    magnitude of its entry of `b` or `c` if that exceeds 1.
  - `stepper::Stepper{T} = CombinedStepper{T}()`: stepping procedure, either
    `CombinedStepper` or `PredOrCentStepper`.
  - `syssolver::SystemSolver{T} = QRCholDenseSystemSolver{T}()`: linear system
    solver for the search directions; the `QRChol` system solvers require
    `preprocess`.
  - `use_dense_model::Union{Bool, Nothing} = nothing`: convert the constraint
    matrices or linear operators `A` and `G` to dense matrices before
    preprocessing; when `nothing`, this is done if `syssolver` is a
    `QRCholDenseSystemSolver`; if `false`, `G` can still become dense because of
    `reduce`, and linear operators require a `SymIndefIndirectSystemSolver`, without
    `reduce` and, for an operator `A`, with `init_use_indirect`.
"""
mutable struct Solver{T <: Real}
    # options (all fields before `status`), set by the constructor keyword arguments
    verbose::Bool
    iter_limit::Int
    time_limit::Float64
    tol_rel_opt::T
    tol_abs_opt::T
    tol_feas::T
    tol_infeas::T
    tol_tau_infeas::T
    tol_illposed::T
    tol_slow::T
    near_factor::T
    preprocess::Bool
    reduce::BoolOrNothing
    rescale::Bool
    init_use_indirect::Bool
    init_tol_qr::T
    tol_inconsistent::T
    stepper::Stepper{T}
    syssolver::SystemSolver{T}
    use_dense_model::BoolOrNothing

    # current status of the solver object and info
    status::Status
    solve_time::Float64
    num_iters::Int

    # helpful performance metrics for major subprocedures
    time_rescale::Float64 # rescale affine data
    time_initx::Float64 # preprocess dual equalities and finding initial x point
    time_inity::Float64 # preprocess primal equalities and finding initial y point
    time_loadsys::Float64 # initialize/load system solver
    time_upsys::Float64 # update LHS and factorization etc for directions solving
    time_upfact::Float64 # update inner factorization for directions solving only
    time_uprhs::Float64 # update RHSs for directions
    time_getdir::Float64 # solve for directions
    time_search::Float64 # searches for alpha parameters

    # loaded model, read during setup, which shares its cones with `model`
    orig_model::Models.Model{T}

    # model to solve, after rescaling and preprocessing, and its preprocessing data
    model::Models.Model{T}
    # values used for the options that can be `nothing`, kept until the next full setup
    config::@NamedTuple{reduce::Bool, use_dense_model::Bool}
    reuse_setup::Bool # setup is still valid after modifying b, c, or h
    x_keep_idxs::AbstractVector{Int} # independent dual equalities
    y_keep_idxs::AbstractVector{Int} # independent primal equalities
    Ap_fact::Union{Nothing, Factorization{T}} # QR of A', if needed
    AG_fact::Union{Nothing, Factorization{T}} # QR of [A; G], if needed
    reduction::Union{Nothing, Reduction{T}} # only if equalities were eliminated

    # current iterate
    point::Point{T}
    mu::T

    # result (solution) point of the model before rescaling and preprocessing
    result::Point{T}
    has_result::Bool # last solve finished with a solution or certificate in result

    # residuals
    x_residual::Vector{T}
    y_residual::Vector{T}
    z_residual::Vector{T}
    tau_residual::T
    x_norm_res_t::T
    y_norm_res_t::T
    z_norm_res_t::T
    x_norm_res::T
    y_norm_res::T
    z_norm_res::T

    # direction solving helpers
    res_norm_cutoff::T # desired worst-case residual norm (inf) on direction
    max_ref_steps::Int # maximum number of steps in each cycle of iterative refinement

    # convergence parameters
    primal_obj_t::T
    dual_obj_t::T
    primal_obj::T
    dual_obj::T
    gap::T
    x_feas::T
    y_feas::T
    z_feas::T
    tau_feas::T
    prev_mu::T

    # termination condition helpers
    x_conv_tol::T
    y_conv_tol::T
    z_conv_tol::T
    # TODO count how many slow with counter field and use option for max slow count
    prev_is_slow::Bool
    prev2_is_slow::Bool
    worst_dir_res::T

    # data scaling
    used_rescaling::Bool
    b_scale::Vector{T}
    c_scale::Vector{T}
    h_scale::Vector{T}

    function Solver{T}(;
        verbose::Bool = true,
        iter_limit::Int = 1000,
        time_limit::Real = Inf,
        tol_rel_opt::RealOrNothing = nothing,
        tol_abs_opt::RealOrNothing = nothing,
        tol_feas::RealOrNothing = nothing,
        tol_infeas::RealOrNothing = nothing,
        tol_tau_infeas::RealOrNothing = nothing,
        tol_illposed::RealOrNothing = nothing,
        default_tol_power::RealOrNothing = nothing,
        default_tol_relax::RealOrNothing = nothing,
        tol_slow::Real = 1e-3,
        near_factor::Real = 1000,
        preprocess::Bool = true,
        rescale::Bool = true,
        init_use_indirect::Bool = false,
        init_tol_qr::Real = 1000 * eps(T),
        tol_inconsistent::Real = init_tol_qr,
        stepper::Stepper{T} = CombinedStepper{T}(),
        syssolver::SystemSolver{T} = QRCholDenseSystemSolver{T}(),
        reduce::BoolOrNothing = nothing,
        use_dense_model::BoolOrNothing = nothing,
    ) where {T <: Real}
        if isnothing(default_tol_power)
            default_tol_power = (T <: LinearAlgebra.BlasReal ? 0.5 : 0.4)
        end
        default_tol_power = T(default_tol_power)
        default_tol_loose = eps(T)^default_tol_power
        default_tol_tight = eps(T)^(T(1.5) * default_tol_power)
        if !isnothing(default_tol_relax)
            default_tol_loose *= T(default_tol_relax)
            default_tol_tight *= T(default_tol_relax)
        end
        if isnothing(tol_rel_opt)
            tol_rel_opt = default_tol_loose
        end
        if isnothing(tol_abs_opt)
            tol_abs_opt = default_tol_tight
        end
        if isnothing(tol_feas)
            tol_feas = default_tol_loose
        end
        if isnothing(tol_infeas)
            tol_infeas = default_tol_tight
        end
        if isnothing(tol_tau_infeas)
            tol_tau_infeas = T(1e-2)
        end
        if isnothing(tol_illposed)
            tol_illposed = default_tol_tight
        end
        solver = new{T}()

        solver.verbose = verbose
        solver.iter_limit = iter_limit
        solver.time_limit = time_limit
        solver.tol_rel_opt = tol_rel_opt
        solver.tol_abs_opt = tol_abs_opt
        solver.tol_feas = tol_feas
        solver.tol_infeas = tol_infeas
        solver.tol_tau_infeas = tol_tau_infeas
        solver.tol_illposed = tol_illposed
        solver.tol_slow = tol_slow
        solver.near_factor = near_factor
        solver.preprocess = preprocess
        solver.reduce = reduce
        solver.rescale = rescale
        solver.init_use_indirect = init_use_indirect
        solver.init_tol_qr = init_tol_qr
        solver.tol_inconsistent = tol_inconsistent
        solver.stepper = stepper
        solver.syssolver = syssolver
        solver.use_dense_model = use_dense_model
        solver.status = NotLoaded
        solver.has_result = false
        check_options(solver)

        return solver
    end
end

# check that the options are consistent; they can be changed after construction
function check_options(solver::Solver{T}) where {T <: Real}
    is_qrchol = solver.syssolver isa QRCholSystemSolver{T}

    if solver.init_use_indirect && (solver.preprocess || is_qrchol)
        throw(
            ArgumentError(
                "`init_use_indirect = true` requires `preprocess = false` and a " *
                "`syssolver` other than the `QRChol` ones, such as " *
                "`Hypatia.Solvers.SymIndefIndirectSystemSolver{$T}()`",
            ),
        )
    end
    if is_qrchol && !solver.preprocess # TODO only need primal eq preprocessing or reduction
        throw(
            ArgumentError(
                "the default `syssolver` and the other `QRChol` system solvers require " *
                "`preprocess = true`; otherwise use another `syssolver`, such as " *
                "`Hypatia.Solvers.SymIndefDenseSystemSolver{$T}()`",
            ),
        )
    end
    if solver.reduce === true && !solver.preprocess # TODO only need primal eq preprocessing
        throw(
            ArgumentError(
                "`reduce = true` requires `preprocess = true`; otherwise set " *
                "`reduce = false`",
            ),
        )
    end

    if !(solver.near_factor >= 1)
        throw(
            ArgumentError("`near_factor` is $(solver.near_factor) but must be at least 1"),
        )
    end
    for name in (
        :tol_rel_opt,
        :tol_abs_opt,
        :tol_feas,
        :tol_infeas,
        :tol_tau_infeas,
        :tol_illposed,
        :tol_slow,
        :init_tol_qr,
        :tol_inconsistent,
    )
        tol = getfield(solver, name)
        tol >= 0 || throw(ArgumentError("`$name` is $tol but must be nonnegative"))
    end
    return
end

# choose the options that are `nothing` from the system solver, and check that linear
# operators in the data can be used with the options
function resolve_options(solver::Solver{T}) where {T <: Real}
    syssolver = solver.syssolver
    reduce = something(solver.reduce, syssolver isa QRCholSystemSolver{T})
    use_dense_model =
        something(solver.use_dense_model, syssolver isa QRCholDenseSystemSolver{T})

    is_operator(M) = !isa(M, Union{AbstractMatrix, UniformScaling})
    (A_op, G_op) = (is_operator(solver.orig_model.A), is_operator(solver.orig_model.G))
    can_use_operators =
        syssolver isa SymIndefIndirectSystemSolver{T} &&
        !reduce &&
        (solver.init_use_indirect || !A_op)
    if (A_op || G_op) && !use_dense_model && !can_use_operators
        throw(
            ArgumentError(
                "a linear operator `A` or `G` requires `use_dense_model = true`, or a " *
                "`SymIndefIndirectSystemSolver` with `reduce = false` and, for an " *
                "operator `A`, `init_use_indirect = true` and `preprocess = false`",
            ),
        )
    end
    return (; reduce, use_dense_model)
end

# names of the options of `Solver`, which are its fields before `status`
const option_names = fieldnames(Solver)[1:(findfirst(==(:status), fieldnames(Solver)) - 1)]

function load(solver::Solver{T}, model::Models.Model{T}) where {T <: Real}
    # copy the data that can be modified, so that modifying it only changes the solver
    solver.orig_model = Models.Model{T}(
        copy(model.c),
        model.A,
        copy(model.b),
        model.G,
        copy(model.h),
        model.cones,
        obj_offset = model.obj_offset,
    )
    solver.reuse_setup = false
    solver.status = Loaded
    return
end

function modify_obj_offset(solver::Solver{T}, offset_new::T) where {T <: Real}
    solver.orig_model.obj_offset = offset_new
    solver.status = Modified
    return
end

function modify_c(solver::Solver{T}, c_new::AbstractVector{T}) where {T <: Real}
    @assert length(c_new) == solver.orig_model.n
    copyto!(solver.orig_model.c, c_new)
    solver.status = Modified
    return
end

function modify_c(
    solver::Solver{T},
    idxs::AbstractVector{Int},
    c_new::Vector{T},
) where {T <: Real}
    @assert length(c_new) == length(idxs) <= solver.orig_model.n
    solver.orig_model.c[idxs] .= c_new
    solver.status = Modified
    return
end

function modify_b(solver::Solver{T}, b_new::AbstractVector{T}) where {T <: Real}
    @assert length(b_new) == solver.orig_model.p
    copyto!(solver.orig_model.b, b_new)
    solver.status = Modified
    return
end

function modify_b(
    solver::Solver{T},
    idxs::AbstractVector{Int},
    b_new::Vector{T},
) where {T <: Real}
    @assert length(b_new) == length(idxs) <= solver.orig_model.p
    solver.orig_model.b[idxs] .= b_new
    solver.status = Modified
    return
end

function modify_h(solver::Solver{T}, h_new::AbstractVector{T}) where {T <: Real}
    @assert length(h_new) == solver.orig_model.q
    copyto!(solver.orig_model.h, h_new)
    solver.status = Modified
    return
end

function modify_h(
    solver::Solver{T},
    idxs::AbstractVector{Int},
    h_new::Vector{T},
) where {T <: Real}
    @assert length(h_new) == length(idxs) <= solver.orig_model.q
    solver.orig_model.h[idxs] .= h_new
    solver.status = Modified
    return
end

function solve(solver::Solver{T}) where {T <: Real}
    init_status = solver.status
    if !in(init_status, (Loaded, Modified))
        @warn("solve called when solver status is $init_status")
        return
    end
    check_options(solver)
    reuse_setup = (init_status == Modified && solver.reuse_setup)
    if !reuse_setup
        solver.config = resolve_options(solver)
    end

    setup_solver(solver)
    if reuse_setup
        setup_modified(solver)
    else
        setup_loaded(solver)
    end

    if !in(solver.status, (PrimalInconsistent, DualInconsistent))
        initialize_point(solver)
        setup_stepping(solver)
        solver.verbose && print_header(solver.stepper, solver)

        while true
            step_and_check(solver) && break
        end

        if solver.status in check_near_statuses
            check_converged(solver, true)
        end

        postprocess(solver)
    end

    solver.solve_time = time() - solver.solve_time
    if solver.verbose
        println(
            "\nstatus is $(solver.status) after $(Models.counted(solver.num_iters, "iteration")) " *
            "and $(trunc(solver.solve_time, digits=3)) seconds\n",
        )
    end

    free_memory(solver.syssolver)
    flush(stdout)
    return
end

function setup_loaded(solver::Solver{T}) where {T <: Real}
    solver.reuse_setup = false # until the setup finishes

    # copy original model to solver.model, which may be modified
    orig_model = solver.orig_model
    model =
        solver.model = Models.Model{T}(
            orig_model.c,
            orig_model.A,
            orig_model.b,
            orig_model.G,
            orig_model.h,
            orig_model.cones,
            obj_offset = orig_model.obj_offset,
        )
    solver.result = Point(model)
    use_dense_model = solver.config.use_dense_model
    Models.convert_operators!(model, use_dense_model) # only matrices are rescaled
    solver.time_rescale = @elapsed solver.used_rescaling = rescale_data(solver)
    Models.convert_matrices!(model, use_dense_model)

    # do not keep data from an earlier setup
    solver.Ap_fact = solver.AG_fact = solver.reduction = nothing
    setup_point(solver, true)
    if solver.status != SolveCalled
        return
    end

    solver.time_loadsys = @elapsed load(solver.syssolver, solver)

    solver.x_residual = zero(model.c)
    solver.y_residual = zero(model.b)
    solver.z_residual = zero(model.h)
    solver.tau_residual = 0

    # setup_modified only updates these system solvers, which just need set_point_sub_rhs
    # TODO support the others
    can_update = solver.syssolver isa Union{QRCholSystemSolver{T}, SymIndefSystemSolver{T}}
    # nor does it check removed equalities again, whose consistency depends on b or c
    (n, p) = (length(solver.result.x), length(solver.result.y))
    solver.config.reduce && (n -= p)
    kept_all = (length(solver.x_keep_idxs) == n && length(solver.y_keep_idxs) == p)
    solver.reuse_setup = can_update && kept_all
    return
end

function setup_modified(solver::Solver{T}) where {T <: Real}
    orig_model = solver.orig_model
    model = solver.model

    model.obj_offset = orig_model.obj_offset
    model.c = copy(orig_model.c)
    model.b = copy(orig_model.b)
    model.h = copy(orig_model.h)
    if solver.used_rescaling
        # rescale using scalings computed during first load
        model.c ./= solver.c_scale
        model.b ./= solver.b_scale
        model.h ./= solver.h_scale
    end

    setup_point(solver, false)

    set_point_sub_rhs(solver.syssolver, solver.model)
    return
end

# find the initial point, first preprocessing the equalities if the setup is not reused
function setup_point(solver::Solver{T}, is_loaded::Bool) where {T <: Real}
    (init_z, init_s) = initialize_cone_point(solver.model)

    # the primal equalities go first if they are eliminated, which changes [A; G], and if G is
    # an operator, for which the initial x is found from the preprocessed A and b
    if solver.config.reduce || !isa(solver.model.G, AbstractMatrix)
        is_loaded && (solver.time_inity = @elapsed handle_primal_eq(solver))
        solver.status == PrimalInconsistent && return
        init_y = update_primal_eq(solver, init_z)

        is_loaded && (solver.time_initx = @elapsed handle_dual_eq(solver))
        solver.status == DualInconsistent && return
        init_x = update_dual_eq(solver, init_s)
    else
        is_loaded && (solver.time_initx = @elapsed handle_dual_eq(solver))
        solver.status == DualInconsistent && return
        init_x = update_dual_eq(solver, init_s)

        is_loaded && (solver.time_inity = @elapsed handle_primal_eq(solver))
        solver.status == PrimalInconsistent && return
        init_y = update_primal_eq(solver, init_z)
    end

    point = solver.point = Point(solver.model)
    point.x .= init_x
    point.y .= init_y
    point.z .= init_z
    point.s .= init_s
    return
end

function initialize_point(solver::Solver{T}) where {T <: Real}
    point = solver.point
    point.tau[] = one(T)
    point.kap[] = one(T)

    calc_mu(solver)
    if isnan(solver.mu) || abs(one(T) - solver.mu) > sqrt(eps(T))
        @warn(
            "initial mu is $(solver.mu) but should be 1 (this could " *
            "indicate a problem with cone barrier oracles)"
        )
    end

    model = solver.model
    Cones.load_point.(model.cones, point.primal_views)
    Cones.load_dual_point.(model.cones, point.dual_views)
    return
end

function setup_stepping(solver::Solver{T}) where {T <: Real}
    model = solver.model
    solver.x_conv_tol = inv(1 + norm(model.c, Inf))
    solver.y_conv_tol = inv(1 + norm(model.b, Inf))
    solver.z_conv_tol = inv(1 + norm(model.h, Inf))
    solver.prev_is_slow = false
    solver.prev2_is_slow = false
    solver.worst_dir_res = 0
    solver.max_ref_steps = 5
    load(solver.stepper, solver)
    return
end

function setup_solver(solver::Solver{T}) where {T <: Real}
    solver.status = SolveCalled
    solver.has_result = false
    solver.num_iters = 0
    solver.solve_time = time()

    solver.time_rescale = 0
    solver.time_initx = 0
    solver.time_inity = 0
    solver.time_loadsys = 0
    solver.time_upsys = 0
    solver.time_upfact = 0
    solver.time_uprhs = 0
    solver.time_getdir = 0
    solver.time_search = 0

    solver.res_norm_cutoff = 0

    solver.x_norm_res_t = NaN
    solver.y_norm_res_t = NaN
    solver.z_norm_res_t = NaN
    solver.x_norm_res = NaN
    solver.y_norm_res = NaN
    solver.z_norm_res = NaN

    solver.primal_obj_t = NaN
    solver.dual_obj_t = NaN
    solver.primal_obj = NaN
    solver.dual_obj = NaN
    solver.gap = NaN
    solver.x_feas = NaN
    solver.y_feas = NaN
    solver.z_feas = NaN
    solver.tau_feas = NaN
    solver.prev_mu = NaN
    return
end

function step_and_check(solver::Solver{T}) where {T <: Real}
    stepper = solver.stepper
    improv = calc_convergence_params(solver)

    if solver.verbose
        print_iteration(stepper, solver)
    end

    check_converged(solver) && return true

    if solver.num_iters == solver.iter_limit
        solver.verbose && println("iteration limit reached; terminating")
        solver.status = IterationLimit
        return true
    end

    if time() - solver.solve_time >= solver.time_limit
        solver.verbose && println("time limit reached; terminating")
        solver.status = TimeLimit
        return true
    end

    if expect_improvement(stepper)
        if improv < solver.tol_slow
            if solver.prev_is_slow && solver.prev2_is_slow
                if solver.verbose
                    println("slow progress in consecutive " * "iterations; terminating")
                end
                solver.status = SlowProgress
                return true
            else
                solver.prev2_is_slow = solver.prev_is_slow
                solver.prev_is_slow = true
            end
        else
            solver.prev2_is_slow = solver.prev_is_slow
            solver.prev_is_slow = false
        end
    end

    # the direction is added to the point, so undo the division of the residuals by tau
    worst_norm_res = max(solver.x_norm_res, solver.y_norm_res, solver.z_norm_res)
    solver.res_norm_cutoff =
        T(1e-4) * max(solver.point.tau[] * worst_norm_res, solver.tau_feas)
    solver.worst_dir_res = 0

    step(stepper, solver) || return true
    calc_mu(solver)

    if min(solver.point.tau[], solver.point.kap[], solver.mu) <= 0
        @warn("tau, kappa, or mu is nonpositive; terminating")
        solver.status = NumericalFailure
        return true
    end

    flush(stdout)
    solver.num_iters += 1
    return false
end

function calc_mu(solver::Solver{T}) where {T <: Real}
    point = solver.point
    solver.mu = (dot(point.z, point.s) + point.tau[] * point.kap[]) / (solver.model.nu + 1)
    return solver.mu
end

function calc_convergence_params(solver::Solver{T}) where {T <: Real}
    model = solver.model
    point = solver.point
    tau = point.tau[]

    # x_residual = -A'*y - G'*z - c*tau
    x_residual = solver.x_residual
    mul!(x_residual, model.G', point.z)
    mul!(x_residual, model.A', point.y, true, true)
    solver.x_norm_res_t = norm(x_residual, Inf)
    @. x_residual += model.c * tau
    solver.x_norm_res = norm(x_residual, Inf) / tau
    @. x_residual *= -1
    x_feas = solver.x_norm_res * solver.x_conv_tol

    # y_residual = A*x - b*tau
    y_residual = solver.y_residual
    mul!(y_residual, model.A, point.x)
    solver.y_norm_res_t = norm(y_residual, Inf)
    @. y_residual -= model.b * tau
    solver.y_norm_res = norm(y_residual, Inf) / tau
    y_feas = solver.y_norm_res * solver.y_conv_tol

    # z_residual = s + G*x - h*tau
    z_residual = solver.z_residual
    mul!(z_residual, model.G, point.x)
    @. z_residual += point.s
    solver.z_norm_res_t = norm(z_residual, Inf)
    @. z_residual -= model.h * tau
    solver.z_norm_res = norm(z_residual, Inf) / tau
    z_feas = solver.z_norm_res * solver.z_conv_tol

    # tau_residual = c'*x + b'*y + h'*z + kap
    solver.primal_obj_t = dot(model.c, point.x)
    solver.dual_obj_t = -dot(model.b, point.y) - dot(model.h, point.z)
    solver.tau_residual = solver.primal_obj_t - solver.dual_obj_t + point.kap[]
    tau_feas = abs(solver.tau_residual)

    # check improvement, including in mu since the residuals can be zero or proportional
    # to tau at every iterate of an infeasible or unbounded model
    improv = zero(T)
    for (curr, prev) in (
        (x_feas, solver.x_feas),
        (y_feas, solver.y_feas),
        (z_feas, solver.z_feas),
        (tau_feas, solver.tau_feas),
        (solver.mu, solver.prev_mu),
    )
        if isnan(prev) || isnan(curr)
            continue
        end
        improv = max(improv, (prev - curr) / (abs(prev) + eps(T)))
    end
    solver.x_feas = x_feas
    solver.y_feas = y_feas
    solver.z_feas = z_feas
    solver.tau_feas = tau_feas
    solver.prev_mu = solver.mu

    # gap
    solver.primal_obj = solver.primal_obj_t / tau + model.obj_offset
    solver.dual_obj = solver.dual_obj_t / tau + model.obj_offset
    solver.gap = dot(point.z, point.s) / tau / tau

    return improv
end

# check convergence criteria, with relaxed tolerances if check_near
function check_converged(solver::Solver{T}, check_near::Bool = false) where {T <: Real}
    near_factor = (check_near ? solver.near_factor : one(T))
    near = (check_near ? "near " : "")
    tau = solver.point.tau[]
    primal_obj_t = solver.primal_obj_t
    dual_obj_t = solver.dual_obj_t

    # check optimality
    worst_feas = max(solver.x_feas, solver.y_feas, solver.z_feas)
    is_feas = (worst_feas <= near_factor * solver.tol_feas)
    if is_feas
        is_abs_opt = (solver.gap <= near_factor * solver.tol_abs_opt)
        worst_gap = min(solver.gap * tau, abs(primal_obj_t - dual_obj_t))
        max_tau_obj = max(tau, min(abs(primal_obj_t), abs(dual_obj_t)))
        is_rel_opt = (worst_gap <= near_factor * solver.tol_rel_opt * max_tau_obj)
        if is_abs_opt || is_rel_opt
            solver.verbose && println(near, "optimal solution found; terminating")
            solver.status = (check_near ? NearOptimal : Optimal)
            return true
        end
    end

    # check primal or dual infeasibility
    if tau <= near_factor * solver.tol_tau_infeas
        # any feasible point is large, and the certificate is exact for a nearby model
        tol = near_factor * solver.tol_infeas
        max_change = near_factor * solver.tol_feas

        if (dual_obj_t > eps(T)) &&
           (solver.x_norm_res_t <= tol * dual_obj_t) &&
           (certificate_change(solver, true) <= max_change)
            solver.verbose && println(near, "primal infeasibility detected; terminating")
            solver.status = (check_near ? NearPrimalInfeasible : PrimalInfeasible)
            solver.primal_obj = primal_obj_t
            solver.dual_obj = dual_obj_t
            return true
        end

        yz_res = max(solver.y_norm_res_t, solver.z_norm_res_t)
        if (primal_obj_t < -eps(T)) &&
           (yz_res <= tol * -primal_obj_t) &&
           (certificate_change(solver, false) <= max_change)
            solver.verbose && println(near, "dual infeasibility detected; terminating")
            solver.status = (check_near ? NearDualInfeasible : DualInfeasible)
            solver.primal_obj = primal_obj_t
            solver.dual_obj = dual_obj_t
            return true
        end
    end

    # check ill-posedness
    if max(tau, solver.point.kap[]) <= near_factor * solver.tol_illposed
        solver.verbose && println(near, "ill-posedness detected; terminating")
        solver.status = (check_near ? NearIllPosed : IllPosed)
        return true
    end

    return false
end

function initialize_cone_point(model::Models.Model{T}) where {T <: Real}
    init_z = zeros(T, model.q)
    init_s = zeros(T, model.q)

    for (k, (cone, idxs)) in enumerate(zip(model.cones, model.cone_idxs))
        Cones.setup_data!(cone)
        primal_k = view(Cones.use_dual_barrier(cone) ? init_z : init_s, idxs)
        dual_k = view(Cones.use_dual_barrier(cone) ? init_s : init_z, idxs)
        Cones.set_initial_point!(primal_k, cone)
        Cones.load_point(cone, primal_k)
        if !Cones.is_feas(cone)
            error(
                "initial point is not feasible for cone $k ($(nameof(typeof(cone)))); " *
                "its data may be ill-conditioned",
            )
        end
        g = Cones.grad(cone)
        @. dual_k = -g
        Cones.load_dual_point(cone, dual_k)
        @assert Cones.is_dual_feas(cone)
    end

    return (init_z, init_s)
end

get_model(solver::Solver) = solver.orig_model

get_status(solver::Solver) = solver.status
get_solve_time(solver::Solver) = solver.solve_time
get_num_iters(solver::Solver) = solver.num_iters

get_primal_obj(solver::Solver) = solver.primal_obj
get_dual_obj(solver::Solver) = solver.dual_obj

get_s(solver::Solver) = copy(solver.result.s)
get_z(solver::Solver) = copy(solver.result.z)
get_x(solver::Solver) = copy(solver.result.x)
get_y(solver::Solver) = copy(solver.result.y)

get_tau(solver::Solver) = solver.point.tau[]
get_kappa(solver::Solver) = solver.point.kap[]
get_mu(solver::Solver) = solver.mu

include("process.jl")

include("search.jl")

include("refinement.jl")

include("steppers/common.jl")

include("systemsolvers/common.jl")

# release memory used by sparse system solvers
free_memory(::SystemSolver) = nothing
function free_memory(
    syssolver::Union{
        NaiveSparseSystemSolver,
        NaiveElimSparseSystemSolver,
        SymIndefSparseSystemSolver,
    },
)
    return free_memory(syssolver.fact_cache)
end

function Base.show(io::IO, solver::Solver)
    print(io, typeof(solver), ": ", solver.status)
    if solver.status != NotLoaded
        print(io, "; ", Models.describe_size(solver.orig_model))
    end
    return
end

# verbose helpers
function print_header(stepper::Stepper, solver::Solver{T}) where {T}
    println()
    println("Hypatia v" * HYPATIA_VERSION)
    println()
    (model, config) = (solver.model, solver.config)
    @printf "Floating-point type: %s." string(T)
    println()
    @printf "System solver: %s, with reduce = %s and use_dense_model = %s." nameof(
        typeof(solver.syssolver),
    ) config.reduce config.use_dense_model
    println()
    orig_model = solver.orig_model
    println("Problem with ", Models.describe_size(orig_model), ":")
    lines = [
        "$(length(idxs))-dimensional $(Cones.pretty_name(cone)) cone" for
        (cone, idxs) in zip(orig_model.cones, orig_model.cone_idxs)
    ]
    counts = Dict{String, Int}()
    for line in lines
        counts[line] = get(counts, line, 0) + 1
    end
    for line in unique(lines)
        println(line, counts[line] == 1 ? "." : " ($(counts[line]) times).")
    end
    if (model.n, model.p) != (orig_model.n, orig_model.p)
        println(
            "Solving with $(Models.counted(model.n, "variable")) and " *
            "$(Models.counted(model.p, "equality constraint")) after preprocessing.",
        )
    end
    println()
    @printf("%5s %12s %12s |%9s ", "iter", "p_obj", "d_obj", "abs_gap")
    if iszero(solver.model.p)
        @printf("%9s %9s ", "x_feas", "z_feas")
    else
        @printf("%9s %9s %9s ", "x_feas", "y_feas", "z_feas")
    end
    @printf("|%9s %9s %9s |%8s %8s ", "tau", "kap", "mu", "dir_res", "prox")

    print_header_more(stepper, solver)
    println()
    flush(stdout)
    return
end
print_header_more(stepper::Stepper, solver::Solver) = nothing

function print_iteration(stepper::Stepper, solver::Solver)
    @printf(
        "%5d %12.4e %12.4e |%9.2e ",
        solver.num_iters,
        solver.primal_obj,
        solver.dual_obj,
        solver.gap
    )
    if iszero(solver.model.p)
        @printf("%9.2e %9.2e ", solver.x_feas, solver.z_feas)
    else
        @printf("%9.2e %9.2e %9.2e ", solver.x_feas, solver.y_feas, solver.z_feas)
    end
    @printf("|%9.2e %9.2e %9.2e |", solver.point.tau[], solver.point.kap[], solver.mu)

    if !iszero(solver.num_iters)
        @printf("%8.1e %8.1e ", solver.worst_dir_res, stepper.searcher.prox)
        print_iteration_more(stepper, solver)
    end
    println()
    flush(stdout)
    return
end
print_iteration_more(stepper::Stepper, solver::Solver) = nothing

end
