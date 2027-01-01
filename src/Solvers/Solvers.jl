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
import Hypatia.USE_GPL_LIBS
import Hypatia.SparseSymCache
import Hypatia.fact_ops
import Hypatia.diag_min
import Hypatia.update_fact
import Hypatia.inv_prod
import Hypatia.free_memory
import Hypatia.can_pivot
import Hypatia.int_type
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
    NonfiniteData
    Optimal
    PrimalInfeasible
    DualInfeasible
    PrimalIllPosed
    DualIllPosed
    NearOptimal
    NearPrimalInfeasible
    NearDualInfeasible
    NearPrimalIllPosed
    NearDualIllPosed
    SlowProgress
    IterationLimit
    TimeLimit
    NumericalFailure
    UnknownStatus
end

# statuses for which the result is a certificate and not a solution
const certificate_statuses = (
    PrimalInfeasible,
    DualInfeasible,
    NearPrimalInfeasible,
    NearDualInfeasible,
    PrimalIllPosed,
    DualIllPosed,
    NearPrimalIllPosed,
    NearDualIllPosed,
)

# statuses for which near-convergence should be checked
const check_near_statuses = (SlowProgress, IterationLimit, TimeLimit, NumericalFailure)

# iterations in a row without progress that stop a solve, which right solves very rarely have
const max_stalled_iters = 10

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

# scalars of an iterate, for the convergence tests and the log
@kwdef struct Measures{T <: Real}
    # of the point of the homogeneous embedding
    primal_obj_t::T # objectives without the offset
    dual_obj_t::T
    gap_t::T # largest difference of these and of the objectives of the nearby model
    x_norm_res_t::T # residuals as a certificate, without c, b and h
    y_norm_res_t::T
    z_norm_res_t::T
    tau_feas::T

    # of the solution, which is the point divided by tau
    primal_obj::T
    dual_obj::T
    x_feas::T # residuals relative to the magnitudes of c, b and h
    y_feas::T
    z_feas::T
end

"""
$(TYPEDEF)

Hypatia's interior point solver type.

A solve stops with the status `SlowProgress` if $max_stalled_iters iterations in a row bring no
other status closer. Optimality and each certificate of infeasibility or ill-posedness is
measured by the largest ratio of a tested value of the iterate to its tolerance, and is
closer if this is smaller than at all earlier iterates, except the initial point. Optimality
is also closer if the ratio of the gap is larger than those of the residuals and the absolute
gap is smaller than at all earlier such iterates, since the gap relative to objective values that converge to zero can
stay as large. `SlowProgress` proves nothing about the model. Centering steps of a
`PredOrCentStepper` are not counted.

# Options

The options are keyword arguments of the constructor `Solver{T}(; options...)`.
Except for `default_tol_power` and `default_tol_relax`, each option is also a
field of the solver that can be changed after construction; load the model again
after changing an option that affects the setup, such as `syssolver`. With JuMP
or MathOptInterface, options are passed to `Hypatia.Optimizer` as keyword
arguments or, except for these two, set as raw optimizer attributes, and no reload is
needed.

For `syssolver`, `reduce` and `use_dense_model`, `nothing` means that the value is
chosen automatically when the model is set up, and kept when a modified model reuses
the setup. The last two choices follow the system solver, whereas a given value does not
change. The values used are printed above the iteration log.

  - `verbose::Bool = true`: print the iteration log and status messages.
  - `iter_limit::Int = 1000`: maximum number of iterations.
  - `time_limit::Real = Inf`: time limit in seconds.
  - `tol_rel_opt`: tolerance for the largest difference between the primal and dual
    objective values `p` and `d` of the solution, without the offset, and its values for a
    nearby model, relative to `max(1, min(|p|, |d|))`; default `eps(T)^p`. The nearby model
    is the rescaled model with `c`, `b` and `h` changed by the residuals, so that the
    solution is feasible. `Optimal` requires this tolerance or `tol_abs_opt`, and then `p`
    and `d` are as close to the optimal value of the nearby model.
  - `tol_abs_opt`: absolute tolerance for this difference; default `eps(T)^(1.5 p)`. In the
    iteration log, `abs_gap` is the difference for the model without the constraints that are
    removed or eliminated.
  - `tol_feas`: primal and dual feasibility tolerance; default `eps(T)^p`.
  - `tol_infeas`: tolerance for the residuals of a certificate of primal or dual
    infeasibility relative to the absolute value of its objective value; default
    `eps(T)^(1.5 p)`. Up to rounding errors, the certificate must also be exact for a model
    close to the rescaled one, in which each entry of `A` and `G` changes by at most
    `tol_feas` times the smaller of the largest absolute values in its row and in its
    column of `[A; G]`. If one of these is zero, only the other one counts, and if both are,
    the largest absolute value in `A` and `G`. This second condition is not tested if the
    solver keeps `A` or `G` as a linear operator.
  - `tol_tau_infeas`: infeasibility is only detected when the homogenizing
    variable `tau` is at most this value (times `near_factor` when checking for
    near convergence); default `1e-2`.
  - `tol_illposed`: with `PrimalIllPosed`, the result proves that a model close to the
    rescaled one has no strictly feasible point; with `DualIllPosed`, that the dual of such
    a model has none. Up to rounding errors in the data, each entry of `G`
    changes by at most this value times the largest absolute value in its row, so a zero row
    stays zero, and `h` by at most this value times the larger of that and its own absolute
    value. For `DualIllPosed`, the same holds for the columns of `A` and `G`, and `c`. The
    near statuses allow `near_factor` times as much. This is not tested if the solver keeps
    `A` or `G` as a linear operator; default `eps(T)^(1.5 p)`.
  - `default_tol_power`: the power `p` in the default tolerances above; default
    `0.5` if `T` is `Float32` or `Float64`, and `0.4` otherwise.
  - `default_tol_relax`: if given, a factor multiplying the default tolerances
    that depend on `p`.
  - `near_factor::Real = 1000`: factor, at least 1, by which the tolerances are
    relaxed to check for near convergence (statuses such as `NearOptimal`) when
    the solve stops early because of slow progress, a limit, or a numerical
    failure.
  - `preprocess::Bool = true`: remove dependent primal and dual equality
    constraints before solving. Every solution or certificate must still pass the
    tests for all constraints of the rescaled model, also for the removed ones and
    those that `reduce` eliminates.
  - `reduce::Union{Bool, Nothing} = nothing`: eliminate the primal equality
    constraints from the model during preprocessing, which makes `G` dense;
    requires `preprocess`; when `nothing`, this is done if `syssolver` is a
    `QRChol` system solver.
  - `rescale::Bool = true`: rescale the rows and columns of the model data, and `c`, `b`
    and `h` by a common factor, from estimates of the sizes of the variables. A solve
    after modifying `c`, `b` or `h` can keep the scaling of the loaded model, so to
    change them by many orders of magnitude, load the changed model instead.
  - `init_use_indirect::Bool = false`: use iterative methods instead of QR
    factorizations to find the initial point; requires `preprocess = false`.
  - `init_tol_qr::Real = 1000 * eps(T)`: in the QR factorizations used in preprocessing and
    finding the initial point, pivots at most this times the largest norm of an equality
    count as zero. These norms are those of the rows of `A` for the primal equalities, and
    of the columns of `[A; G]` for the dual ones, or of `G` after `reduce`, in the rescaled
    model. A larger value also removes equalities that are only nearly dependent, which can
    change the solution.
  - `stepper::Stepper{T} = CombinedStepper{T}()`: stepping procedure, either
    `CombinedStepper` or `PredOrCentStepper`.
  - `syssolver::Union{Nothing, SystemSolver{T}} = nothing`: linear system solver for
    the search directions; the `QRChol` system solvers require `preprocess`. When
    `nothing`, this is `SymIndefSparseSystemSolver{T}()` if its factorizations are
    expected to be much faster than dense ones, and neither `reduce` nor
    `use_dense_model` is `true`. Otherwise it is `QRCholDenseSystemSolver{T}()`, or
    `SymIndefDenseSystemSolver{T}()` if `preprocess = false`.
    `QRCholDenseSystemSolver` factorizes the smaller of two matrices, for the
    primal or the dual form of the linear system, unless its keyword argument
    `use_dual_form` is `true` or `false`. It always uses the primal form for a model
    with equality constraints and `reduce = false`.
    `SymIndefIndirectSystemSolver` is iterative and uses only products with `A` and `G`,
    for models where these are fast.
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
    near_factor::T
    preprocess::Bool
    reduce::BoolOrNothing
    rescale::Bool
    init_use_indirect::Bool
    init_tol_qr::T
    stepper::Stepper{T}
    syssolver::Union{Nothing, SystemSolver{T}}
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

    # rescaled model with all constraints, for which the result is tested
    full_model::Models.Model{T}
    # model to solve, after rescaling and preprocessing, and its preprocessing data
    model::Models.Model{T}
    # sizes of the columns and rows of [A; G] in these two models, if they are matrices
    full_sizes::Union{Nothing, NTuple{2, Vector{T}}}
    sizes::Union{Nothing, NTuple{2, Vector{T}}}
    # values used for the options that can be `nothing`, kept until the next full setup
    config::@NamedTuple{syssolver::SystemSolver{T}, reduce::Bool, use_dense_model::Bool}
    reuse_setup::Bool # setup is still valid after modifying b, c, or h
    x_keep_idxs::AbstractVector{Int} # independent dual equalities
    y_keep_idxs::AbstractVector{Int} # independent primal equalities
    Ap_fact::Union{Nothing, Factorization{T}} # QR of A', if needed
    AG_fact::Union{Nothing, Factorization{T}} # QR of [A; G], if needed
    reduction::Union{Nothing, Reduction{T}} # only if equalities were eliminated

    # current iterate
    point::Point{T}
    mu::T
    measures::Union{Nothing, Measures{T}} # nothing if the solve stopped in the setup
    claim_ratios::NTuple{5, T} # of the tested values to their tolerances

    # result point, of `full_model` when it is tested and then of the loaded model
    result::Point{T}
    has_result::Bool # result is a solution or certificate for the current model
    primal_obj::T
    dual_obj::T

    # residuals of the linear equations of the homogeneous embedding
    x_residual::Vector{T}
    y_residual::Vector{T}
    z_residual::Vector{T}
    tau_residual::T

    # direction solving helpers
    max_res::Point{T} # largest sizes of the residuals of a direction that need no refinement
    max_ref_steps::Int # maximum number of steps in each cycle of iterative refinement
    worst_dir_res::T # largest residual of the directions of the last step relative to max_res

    # data scaling
    used_rescaling::Bool
    b_scale::Vector{T}
    c_scale::Vector{T}
    h_scale::Vector{T}
    data_scale::T # factor of c, b and h, so the objective has its square as a factor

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
        near_factor::Real = 1000,
        preprocess::Bool = true,
        rescale::Bool = true,
        init_use_indirect::Bool = false,
        init_tol_qr::Real = 1000 * eps(T),
        stepper::Stepper{T} = CombinedStepper{T}(),
        syssolver::Union{Nothing, SystemSolver{T}} = nothing,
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
        solver.near_factor = near_factor
        solver.preprocess = preprocess
        solver.reduce = reduce
        solver.rescale = rescale
        solver.init_use_indirect = init_use_indirect
        solver.init_tol_qr = init_tol_qr
        solver.stepper = stepper
        solver.syssolver = syssolver
        solver.use_dense_model = use_dense_model
        reset_status(solver, NotLoaded)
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
                "the `QRChol` system solvers require `preprocess = true`; otherwise use " *
                "another `syssolver`, such as " *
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
        :init_tol_qr,
    )
        tol = getfield(solver, name)
        tol >= 0 || throw(ArgumentError("`$name` is $tol but must be nonnegative"))
    end
    return
end

# choose the options that are `nothing` from the system solver
function resolve_options(solver::Solver{T}, syssolver::SystemSolver{T}) where {T <: Real}
    reduce = something(solver.reduce, syssolver isa QRCholSystemSolver{T})
    use_dense_model =
        something(solver.use_dense_model, syssolver isa QRCholDenseSystemSolver{T})
    return (; syssolver, reduce, use_dense_model)
end

# check that linear operators in the data can be used with the options
function check_operators(solver::Solver{T}) where {T <: Real}
    (; syssolver, reduce, use_dense_model) = solver.config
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
    return
end

# names of the options of `Solver`, which are its fields before `status`
const option_names = fieldnames(Solver)[1:(findfirst(==(:status), fieldnames(Solver)) - 1)]

# set a status for which there is no result
function reset_status(solver::Solver, status::Status)
    solver.status = status
    solver.has_result = false
    solver.primal_obj = NaN
    solver.dual_obj = NaN
    solver.num_iters = 0
    solver.solve_time = 0
    return
end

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
    reset_status(solver, Loaded)
    return
end

function modify_obj_offset(solver::Solver, offset_new::Real)
    solver.orig_model.obj_offset = offset_new
    reset_status(solver, Modified)
    return
end

# modify the entries of c, b or h at the given indices, or all entries
function modify_c(solver::Solver, idxs::AbstractVector{Int}, c_new::AbstractVector{<:Real})
    return modify_vector(solver, solver.orig_model.c, idxs, c_new)
end
function modify_b(solver::Solver, idxs::AbstractVector{Int}, b_new::AbstractVector{<:Real})
    return modify_vector(solver, solver.orig_model.b, idxs, b_new)
end
function modify_h(solver::Solver, idxs::AbstractVector{Int}, h_new::AbstractVector{<:Real})
    return modify_vector(solver, solver.orig_model.h, idxs, h_new)
end
function modify_c(solver::Solver, c_new::AbstractVector{<:Real})
    return modify_c(solver, eachindex(solver.orig_model.c), c_new)
end
function modify_b(solver::Solver, b_new::AbstractVector{<:Real})
    return modify_b(solver, eachindex(solver.orig_model.b), b_new)
end
function modify_h(solver::Solver, h_new::AbstractVector{<:Real})
    return modify_h(solver, eachindex(solver.orig_model.h), h_new)
end

function modify_vector(solver::Solver, vec::Vector, idxs::AbstractVector{Int}, vec_new)
    (num_idxs, num_new) = (length(idxs), length(vec_new))
    if num_idxs != num_new
        throw(DimensionMismatch("$num_new new values for $num_idxs entries"))
    end
    # convert first, by position since the indices of vec_new may not start at 1; a broadcast
    # checks idxs before it modifies an entry
    values = copyto!(similar(vec, num_new), vec_new)
    vec[idxs] .= values
    reset_status(solver, Modified)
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
        # if the sparse system solver is better, setup_loaded changes this
        syssolver = @something(solver.syssolver, dense_syssolver(solver))
        solver.config = resolve_options(solver, syssolver)
        check_operators(solver)
    end

    setup_solver(solver)
    if reuse_setup
        setup_modified(solver)
    else
        setup_loaded(solver)
    end

    stop_status = solver.status
    if stop_status == SolveCalled
        initialize_point(solver)
        setup_stepping(solver)
        solver.verbose && print_header(solver.stepper, solver)

        stop_status = run_iterations(solver)
        near_status = nothing
        if stop_status in check_near_statuses
            near_status = convergence_status(solver, near = true)
        end
        solver.status = something(near_status, stop_status)

        postprocess(solver)
    end

    solver.solve_time = time() - solver.solve_time
    if solver.verbose
        reason = (stop_status == solver.status ? "" : " (stopped by $stop_status)")
        println(
            "\nstatus is $(solver.status) after $(Models.counted(solver.num_iters, "iteration")) " *
            "and $(trunc(solver.solve_time, digits=3)) seconds$reason\n",
        )
    end

    free_memory(solver.config.syssolver)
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
    Models.convert_matrices!(model, solver.config.use_dense_model) # only matrices are rescaled
    solver.data_scale = 1
    solver.time_rescale = @elapsed solver.used_rescaling = rescale_data(solver)
    Models.convert_entries!(model)
    check_finite(solver) || return
    if isnothing(solver.syssolver) && is_sparse_better(solver)
        solver.config = resolve_options(solver, SymIndefSparseSystemSolver{T}())
    end
    if solver.config.use_dense_model
        (model.A, model.G) = convert.(Matrix{T}, (model.A, model.G))
    end

    # the preprocessing replaces the data of `model` but does not change these arrays
    (; c, A, b, G, h, cones, obj_offset) = model
    solver.full_model = Models.Model{T}(c, A, b, G, h, cones; obj_offset)
    solver.full_sizes = data_sizes(solver.full_model)

    # do not keep data from an earlier setup
    solver.Ap_fact = solver.AG_fact = solver.reduction = nothing
    setup_point(solver, true)
    if solver.status != SolveCalled
        return
    end
    solver.sizes = data_sizes(model)

    solver.time_loadsys = @elapsed load(solver.config.syssolver, solver)

    solver.x_residual = zero(model.c)
    solver.y_residual = zero(model.b)
    solver.z_residual = zero(model.h)

    # setup_modified only updates our system solvers, which just need set_point_sub_rhs
    (; syssolver, reduce) = solver.config
    can_update = syssolver isa Union{QRCholSystemSolver{T}, SymIndefSystemSolver{T}}
    # nor does it look for a contradiction in the removed equalities, which depends on b or c
    (n, p) = (length(solver.result.x), length(solver.result.y))
    reduce && (n -= p)
    kept_all = (length(solver.x_keep_idxs) == n && length(solver.y_keep_idxs) == p)
    solver.reuse_setup = can_update && kept_all
    return
end

function setup_modified(solver::Solver{T}) where {T <: Real}
    (; orig_model, full_model, model) = solver

    full_model.obj_offset = orig_model.obj_offset
    full_model.c = copy(orig_model.c)
    full_model.b = copy(orig_model.b)
    full_model.h = copy(orig_model.h)
    if solver.used_rescaling
        # rescale using scalings computed during first load
        full_model.c .= full_model.c ./ solver.c_scale .* solver.data_scale
        full_model.b .= full_model.b ./ solver.b_scale .* solver.data_scale
        full_model.h .= full_model.h ./ solver.h_scale .* solver.data_scale
    end
    model.obj_offset = full_model.obj_offset
    (model.c, model.b, model.h) = (full_model.c, full_model.b, full_model.h)
    check_finite(solver) || return

    setup_point(solver, false)

    set_point_sub_rhs(solver.config.syssolver, solver.model)
    return
end

# set the status and return false if any data are NaN or infinite
function check_finite(solver::Solver)
    names = Models.nonfinite_data(solver.model)
    isempty(names) && return true
    solver.verbose && println("NaN or infinite entries in ", join(names, ", "))
    solver.status = NonfiniteData
    return false
end

# find the initial point, first preprocessing the equalities if the setup is not reused
function setup_point(solver::Solver{T}, is_loaded::Bool) where {T <: Real}
    (init_z, init_s) = initialize_cone_point(solver.model)

    # the primal equalities go first if they are eliminated, which changes [A; G], and if G is
    # an operator, for which the initial x is found from the preprocessed A and b
    if solver.config.reduce || !isa(solver.model.G, AbstractMatrix)
        is_loaded && (solver.time_inity = @elapsed handle_primal_eq(solver))
        solver.status == SolveCalled || return
        init_y = update_primal_eq(solver, init_z)

        is_loaded && (solver.time_initx = @elapsed handle_dual_eq(solver))
        solver.status == SolveCalled || return
        init_x = update_dual_eq(solver, init_s)
    else
        is_loaded && (solver.time_initx = @elapsed handle_dual_eq(solver))
        solver.status == SolveCalled || return
        init_x = update_dual_eq(solver, init_s)

        is_loaded && (solver.time_inity = @elapsed handle_primal_eq(solver))
        solver.status == SolveCalled || return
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
    solver.max_res = Point(solver.model)
    solver.worst_dir_res = 0
    solver.max_ref_steps = 5
    load(solver.stepper, solver)
    return
end

function setup_solver(solver::Solver{T}) where {T <: Real}
    reset_status(solver, SolveCalled)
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

    solver.measures = nothing
    return
end

# step until the iterate converges, a limit is reached, progress is slow or a step fails, and
# return the status
function run_iterations(solver::Solver{T}) where {T <: Real}
    (; model, stepper, point) = solver
    feas_scales = get_feas_scales(model)
    best_ratios = ntuple(_ -> T(Inf), 6)
    num_stalled = 0

    while true
        calc_measures(solver, feas_scales)
        solver.verbose && print_iteration(stepper, solver)

        status = convergence_status(solver)
        isnothing(status) || return status
        solver.num_iters == solver.iter_limit && return IterationLimit
        time() - solver.solve_time >= solver.time_limit && return TimeLimit

        # mu decreases, and with it usually the residuals, kap or tau, so usually one of the ratios
        # does too, until rounding errors prevent it. The initial point is not compared: x and y
        # solve least squares problems there, and a residual can be zero by chance
        if solver.num_iters > 0
            # the gap relative to objective values that converge to zero can stay as large. So if
            # the gap is what optimality needs most, a smaller absolute gap is progress too. feas
            # is NaN if the residuals and their tolerance are zero
            m = solver.measures
            feas = max(m.x_feas, m.y_feas, m.z_feas) / abs(solver.tol_feas)
            abs_gap = (feas >= solver.claim_ratios[1] ? T(Inf) : m.gap_t / point.tau[])
            ratios = (solver.claim_ratios..., abs_gap)
            is_closer = (ratios .< best_ratios)
            best_ratios = ifelse.(is_closer, ratios, best_ratios)
            num_stalled = (any(is_closer) ? 0 : num_stalled + expect_improvement(stepper))
            num_stalled == max_stalled_iters && return SlowProgress
        end

        update_max_res(solver, feas_scales)
        solver.worst_dir_res = 0

        step(stepper, solver) || return NumericalFailure
        calc_mu(solver)

        if min(point.tau[], point.kap[], solver.mu) <= 0
            solver.verbose && println("tau, kappa, or mu is nonpositive")
            return NumericalFailure
        end

        flush(stdout)
        solver.num_iters += 1
    end
end

function calc_mu(solver::Solver{T}) where {T <: Real}
    point = solver.point
    solver.mu = (dot(point.z, point.s) + point.tau[] * point.kap[]) / (solver.model.nu + 1)
    return solver.mu
end

# the residuals are relative to the magnitudes of c, b and h
function get_feas_scales(model::Models.Model)
    return map(v -> inv(1 + norm(v, Inf)), (model.c, model.b, model.h))
end

# update the residuals and measures of the current iterate
function calc_measures(solver::Solver{T}, feas_scales::NTuple{3, T}) where {T <: Real}
    (; model, point, x_residual, y_residual, z_residual) = solver
    residuals = (x_residual, y_residual, z_residual)
    measures = calc_measures(model, point, residuals, feas_scales, solver.data_scale)
    # tau_residual = c'*x + b'*y + h'*z + kap
    solver.tau_residual = measures.primal_obj_t - measures.dual_obj_t + point.kap[]
    solver.measures = measures
    solver.claim_ratios = claim_ratios(solver, model, point, measures, solver.sizes)
    return measures
end

# measures of a point of a model, also setting the residuals. Only primal_obj and dual_obj have the
# units of the original data
function calc_measures(
    model::Models.Model{T},
    point::Point{T},
    (x_residual, y_residual, z_residual)::NTuple{3, Vector{T}},
    (x_scale, y_scale, z_scale)::NTuple{3, T},
    data_scale::T,
) where {T <: Real}
    tau = point.tau[]

    # x_residual = -A'*y - G'*z - c*tau
    mul!(x_residual, model.G', point.z)
    mul!(x_residual, model.A', point.y, true, true)
    x_norm_res_t = norm(x_residual, Inf)
    @. x_residual += model.c * tau
    x_norm_res = norm(x_residual, Inf) / tau
    @. x_residual *= -1

    # y_residual = A*x - b*tau
    mul!(y_residual, model.A, point.x)
    y_norm_res_t = norm(y_residual, Inf)
    @. y_residual -= model.b * tau
    y_norm_res = norm(y_residual, Inf) / tau

    # z_residual = s + G*x - h*tau
    mul!(z_residual, model.G, point.x)
    @. z_residual += point.s
    z_norm_res_t = norm(z_residual, Inf)
    @. z_residual -= model.h * tau
    z_norm_res = norm(z_residual, Inf) / tau

    primal_obj_t = dot(model.c, point.x)
    dual_obj_t = -dot(model.b, point.y) - dot(model.h, point.z)

    # the solution is feasible for the nearby model with c + x_residual / tau,
    # b + y_residual / tau and h + z_residual / tau, and its objectives there differ by
    # s'z / tau^2, so the optimal value of the nearby model is between them
    nearby_primal_obj_t = primal_obj_t + dot(point.x, x_residual) / tau
    nearby_dual_obj_t =
        dual_obj_t - (dot(point.y, y_residual) + dot(point.z, z_residual)) / tau
    (min_obj_t, max_obj_t) =
        extrema((primal_obj_t, dual_obj_t, nearby_primal_obj_t, nearby_dual_obj_t))

    return Measures{T}(;
        primal_obj_t,
        dual_obj_t,
        gap_t = max_obj_t - min_obj_t,
        x_norm_res_t,
        y_norm_res_t,
        z_norm_res_t,
        tau_feas = abs(primal_obj_t - dual_obj_t + point.kap[]),
        primal_obj = primal_obj_t / tau / data_scale^2 + model.obj_offset,
        dual_obj = dual_obj_t / tau / data_scale^2 + model.obj_offset,
        x_feas = x_norm_res * x_scale,
        y_feas = y_norm_res * y_scale,
        z_feas = z_norm_res * z_scale,
    )
end

# largest gap_t that meets the convergence criteria, which are for the original objective. So its
# unit is tau * data_scale^2
function max_gap_t(solver::Solver, measures::Measures, tau::Real)
    (; primal_obj_t, dual_obj_t) = measures
    obj_unit = tau * solver.data_scale^2
    max_obj_t = max(obj_unit, min(abs(primal_obj_t), abs(dual_obj_t)))
    return max(solver.tol_abs_opt * obj_unit, solver.tol_rel_opt * max_obj_t)
end

# status that is proved by the result set from the current iterate if the iterate meets the
# convergence criteria, with relaxed tolerances if near. Otherwise nothing
function convergence_status(solver::Solver; near::Bool = false)
    (; model, point, claim_ratios, sizes) = solver
    status = point_status(solver, model, point, claim_ratios, sizes, near)
    isnothing(status) && return nothing
    is_certificate = (status in certificate_statuses)
    undo_preprocessing(solver, !is_certificate)
    status = result_status(solver, near)
    # a solution that fails must not be taken for a certificate
    return ((status in certificate_statuses) == is_certificate ? status : nothing)
end

# status of the result for the rescaled model with all constraints, or nothing
function result_status(solver::Solver{T}, near::Bool) where {T <: Real}
    (; full_model, result, full_sizes) = solver
    residuals = zero.((full_model.c, full_model.b, full_model.h))
    feas_scales = get_feas_scales(full_model)
    measures = calc_measures(full_model, result, residuals, feas_scales, solver.data_scale)
    ratios = claim_ratios(solver, full_model, result, measures, full_sizes)
    return point_status(solver, full_model, result, ratios, full_sizes, near)
end

# for each of the claims Optimal, PrimalInfeasible, DualInfeasible, PrimalIllPosed and DualIllPosed,
# the largest ratio of a tested value of the point to its tolerance, or NaN if a test is impossible.
# The claim holds if this is at most 1, or near_factor for the near status; infeasibility has a
# second test in point_status
function claim_ratios(
    solver::Solver{T},
    model::Models.Model{T},
    point::Point{T},
    m::Measures{T},
    sizes::Union{Nothing, NTuple{2, Vector{T}}},
) where {T <: Real}
    (; primal_obj_t, dual_obj_t) = m
    (tau, kap) = (point.tau[], point.kap[])
    yz_res = max(m.y_norm_res_t, m.z_norm_res_t)

    # tolerances can be 0.0 or -0.0. A value relative to a size of 0 or Inf proves nothing
    ratio(val, tol) = (iszero(val) ? val : val / abs(tol))
    rel_ratio(val, size, tol) = (0 < size < Inf ? ratio(val / size, tol) : T(NaN))

    # both objectives are within gap_t / tau of the optimal value of the nearby model; this is
    # tested without dividing by tau, which could overflow, and only for finite values
    is_finite = all(isfinite, (m.primal_obj, m.dual_obj, m.gap_t))
    feas = ratio(max(m.x_feas, m.y_feas, m.z_feas), solver.tol_feas)
    gap = (is_finite ? ratio(m.gap_t, max_gap_t(solver, m, tau)) : T(NaN))

    # a certificate of primal or dual infeasibility has small residuals relative to its objective
    # value, which must be larger than rounding errors
    infeas_tau = ratio(tau, solver.tol_tau_infeas)
    dual_val = (dual_obj_t > eps(T) ? dual_obj_t : zero(T))
    primal_val = (primal_obj_t < -eps(T) ? -primal_obj_t : zero(T))
    primal_infeas = max(infeas_tau, rel_ratio(m.x_norm_res_t, dual_val, solver.tol_infeas))
    dual_infeas = max(infeas_tau, rel_ratio(yz_res, primal_val, solver.tol_infeas))

    primal_illposed = dual_illposed = T(NaN)
    if !isnothing(sizes)
        # tau and kappa must both be small, since otherwise the point can still become a solution
        # or a certificate of infeasibility
        tol = solver.tol_illposed
        max_tau_kap = ratio(max(tau, kap), tol)
        (x_sizes, z_sizes) = (sizes[1], @view(sizes[2][(model.p + 1):end]))
        (abs_x, abs_z) = (abs.(point.x), abs.(point.z))
        # apart from underflow, the computed products below are exact after a relative change of
        # the entries of the data by rounding errors

        # if A'y + G'z = 0 and b'y + h'z = 0, every feasible s has s'z = 0, so it is not in the
        # interior of the cone. Both become exact after a change of each entry of G relative to
        # the size of its row, and of h relative to the larger of that and |h|, by at most the
        # residual divided by the sum of these sizes * |z|. A zero row of G does not change
        primal_illposed = max(
            max_tau_kap,
            rel_ratio(m.x_norm_res_t, dot(z_sizes, abs_z), tol),
            rel_ratio(abs(dual_obj_t), dot(max.(z_sizes, abs.(model.h)), abs_z), tol),
        )

        # if Ax = 0, -Gx = s and c'x = 0, every dual feasible z has s'z = 0. These become exact
        # in the same way, by changes of A and G relative to the sizes of the columns of [A; G],
        # and of c relative to the larger of these and |c|. The size of s excludes s = 0 and makes
        # the computed -Gx close to s
        dual_illposed = max(
            max_tau_kap,
            rel_ratio(yz_res, min(dot(x_sizes, abs_x), norm(point.s, Inf)), tol),
            rel_ratio(abs(primal_obj_t), dot(max.(x_sizes, abs.(model.c)), abs_x), tol),
        )
    end

    return (max(feas, gap), primal_infeas, dual_infeas, primal_illposed, dual_illposed)
end

# status of a point of a model if it meets the convergence criteria, or nothing
function point_status(
    solver::Solver{T},
    model::Models.Model{T},
    point::Point{T},
    ratios::NTuple{5, T},
    sizes::Union{Nothing, NTuple{2, Vector{T}}},
    near::Bool,
) where {T <: Real}
    near_factor = (near ? solver.near_factor : one(T))
    (is_optimal, is_primal_infeas, is_dual_infeas, is_primal_illposed, is_dual_illposed) =
        (ratios .<= near_factor)
    is_optimal && return (near ? NearOptimal : Optimal)

    # small residuals of a certificate of infeasibility only prove that every feasible x, or
    # (y, z), is large, which is also true for some solvable models with large c, b or h. So the
    # residuals must also become zero after a small change of A and G, and then the changed model
    # or its dual is infeasible. A product with `*` can return its input, or a scalar if G has one
    # row, so the residuals have own storage
    (; c, A, G) = model
    (; x, y, z, s) = point
    tol_feas = near_factor * solver.tol_feas
    if is_primal_infeas
        if !isnothing(sizes)
            res = mul!(similar(c), G', z)
            mul!(res, A', y, true, true)
            is_primal_infeas = is_zero_nearby(res, sizes..., vcat(y, z), tol_feas)
        end
        is_primal_infeas && return (near ? NearPrimalInfeasible : PrimalInfeasible)
    end
    if is_dual_infeas
        if !isnothing(sizes)
            res = vcat(mul!(similar(y), A, x), mul!(copy(s), G, x, true, true))
            is_dual_infeas = is_zero_nearby(res, reverse(sizes)..., x, tol_feas)
        end
        is_dual_infeas && return (near ? NearDualInfeasible : DualInfeasible)
    end

    is_primal_illposed && return (near ? NearPrimalIllPosed : PrimalIllPosed)
    is_dual_illposed && return (near ? NearDualIllPosed : DualIllPosed)
    return nothing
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

# whether there is a solution or certificate for the current model
has_result(solver::Solver) = solver.has_result

# NaN if there is no result
get_primal_obj(solver::Solver) = solver.primal_obj
get_dual_obj(solver::Solver) = solver.dual_obj

get_s(solver::Solver) = copy(get_result(solver).s)
get_z(solver::Solver) = copy(get_result(solver).z)
get_x(solver::Solver) = copy(get_result(solver).x)
get_y(solver::Solver) = copy(get_result(solver).y)

function get_result(solver::Solver)
    has_result(solver) ||
        error("there is no result for the current model (status $(solver.status))")
    return solver.result
end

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

solver_name(syssolver::SystemSolver) = string(nameof(typeof(syssolver)))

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
    @printf "System solver: %s, with reduce = %s and use_dense_model = %s." solver_name(
        config.syssolver,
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
    (point, m) = (solver.point, solver.measures)
    @printf("%5d %12.4e %12.4e |", solver.num_iters, m.primal_obj, m.dual_obj)
    @printf("%9.2e ", m.gap_t / point.tau[] / solver.data_scale^2)
    if iszero(solver.model.p)
        @printf("%9.2e %9.2e ", m.x_feas, m.z_feas)
    else
        @printf("%9.2e %9.2e %9.2e ", m.x_feas, m.y_feas, m.z_feas)
    end
    @printf("|%9.2e %9.2e %9.2e |", point.tau[], point.kap[], solver.mu)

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
