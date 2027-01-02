#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
MathOptInterface wrapper of Hypatia solver
=#

"""
$(TYPEDEF)

A MathOptInterface optimizer type for Hypatia.
The keyword arguments are the options of [`Solvers.Solver`](@ref).
"""
mutable struct Optimizer{T <: Real} <: MOI.AbstractOptimizer
    solver::Solvers.Solver{T} # Hypatia solver object
    silent::Bool # takes precedence over the solver's verbose option

    # data for transforming certificates
    obj_sense::MOI.OptimizationSense
    zeros_idxs::Vector{UnitRange{Int}}
    moi_cones::Vector{MOI.AbstractVectorSet}
    moi_cone_idxs::Vector{UnitRange{Int}}

    function Optimizer{T}(; options...) where {T <: Real}
        opt = new{T}()
        opt.solver = Solvers.Solver{T}(; options...)
        opt.silent = false
        return opt
    end
end

Optimizer(; options...) = Optimizer{Float64}(; options...) # default to Float64

MOI.is_empty(opt::Optimizer) = (opt.solver.status == Solvers.NotLoaded)

MOI.empty!(opt::Optimizer) = Solvers.reset_status(opt.solver, Solvers.NotLoaded)

MOI.get(::Optimizer, ::MOI.SolverName) = "Hypatia"

MOI.get(::Optimizer, ::MOI.SolverVersion) = "v" * HYPATIA_VERSION

function MOI.get(
    ::Optimizer{T},
    ::MOI.Bridges.ListOfNonstandardBridges{T},
) where {T <: Real}
    return Type[PermuteBridge{T}]
end

MOI.get(opt::Optimizer, ::MOI.RawSolver) = opt.solver

MOI.supports(::Optimizer, ::MOI.Silent) = true

function MOI.set(opt::Optimizer, ::MOI.Silent, value::Bool)
    opt.silent = value
    return
end

MOI.get(opt::Optimizer, ::MOI.Silent) = opt.silent

MOI.supports(::Optimizer, ::MOI.TimeLimitSec) = true

function MOI.set(opt::Optimizer, ::MOI.TimeLimitSec, value::Union{Real, Nothing})
    opt.solver.time_limit = something(value, Inf)
    return
end

function MOI.get(opt::Optimizer, ::MOI.TimeLimitSec)
    if isfinite(opt.solver.time_limit)
        return opt.solver.time_limit
    end
    return
end

function MOI.get(opt::Optimizer, ::MOI.SolveTimeSec)
    if opt.solver.status == Solvers.NotLoaded
        error("solve has not been called")
    end
    return opt.solver.solve_time
end

MOI.get(opt::Optimizer, ::MOI.RawStatusString) = string(opt.solver.status)

MOI.get(opt::Optimizer, ::MOI.BarrierIterations) = opt.solver.num_iters

function MOI.supports(::Optimizer, param::MOI.RawOptimizerAttribute)
    return Symbol(param.name) in Solvers.option_names
end

function unsupported_option(param::MOI.RawOptimizerAttribute)
    return MOI.UnsupportedAttribute(
        param,
        "The options are $(join(Solvers.option_names, ", ")).",
    )
end

function MOI.set(opt::Optimizer, param::MOI.RawOptimizerAttribute, value)
    if !MOI.supports(opt, param)
        throw(unsupported_option(param))
    end
    setproperty!(opt.solver, Symbol(param.name), value)
    opt.solver.reuse_setup = false # the setup may depend on the option
    return
end

function MOI.get(opt::Optimizer, param::MOI.RawOptimizerAttribute)
    if !MOI.supports(opt, param)
        throw(unsupported_option(param))
    end
    return getproperty(opt.solver, Symbol(param.name))
end

function MOI.supports(
    ::Optimizer{T},
    ::Union{MOI.ObjectiveSense, MOI.ObjectiveFunction{<:Union{VI, SAF{T}}}},
) where {T <: Real}
    return true
end

function MOI.supports_constraint(
    ::Optimizer{T},
    ::Type{VAF{T}},
    ::Type{<:Union{MOI.Zeros, SupportedCone{T}}},
) where {T <: Real}
    return true
end

function MOI.copy_to(opt::Optimizer{T}, src::MOI.ModelLike) where {T <: Real}
    MOI.empty!(opt)
    idx_map = MOI.Utilities.IndexMap()

    # variables
    n = MOI.get(src, MOI.NumberOfVariables()) # columns of A
    j = 0
    for vj in MOI.get(src, MOI.ListOfVariableIndices())
        j += 1
        idx_map[vj] = VI(j)
    end
    @assert j == n
    for attr in MOI.get(src, MOI.ListOfVariableAttributesSet())
        if attr == MOI.VariableName() || attr == MOI.VariablePrimalStart()
            continue
        end
        throw(MOI.UnsupportedAttribute(attr))
    end

    # objective
    opt.obj_sense = MOI.get(src, MOI.ObjectiveSense())
    model_c = zeros(T, n)
    obj_offset = zero(T)
    for attr in MOI.get(src, MOI.ListOfModelAttributesSet())
        if attr == MOI.Name() || attr == MOI.ObjectiveSense()
            continue
        elseif attr isa MOI.ObjectiveFunction
            MOI.supports(opt, attr) || throw(MOI.UnsupportedAttribute(attr))
            opt.obj_sense == MOI.FEASIBILITY_SENSE && continue # no objective
            obj = convert(SAF{T}, MOI.get(src, attr))
            for t in obj.terms
                model_c[idx_map[t.variable].value] += t.coefficient
            end
            obj_offset = obj.constant
        else
            throw(MOI.UnsupportedAttribute(attr))
        end
    end
    model_c .*= _sense_val(opt.obj_sense)
    obj_offset *= _sense_val(opt.obj_sense)

    # constraints
    get_src_cons(F, S) = MOI.get(src, MOI.ListOfConstraintIndices{F, S}())
    get_con_fun(con_idx) = MOI.get(src, MOI.ConstraintFunction(), con_idx)
    get_con_set(con_idx) = MOI.get(src, MOI.ConstraintSet(), con_idx)

    # equality constraints
    (IA, JA, VA) = (Int[], Int[], T[])
    model_b = T[]
    opt.zeros_idxs = zeros_idxs = Vector{UnitRange{Int}}()
    for ci in get_src_cons(VAF{T}, MOI.Zeros)
        fi = get_con_fun(ci)
        _con_IJV(IA, JA, VA, model_b, zeros_idxs, fi, idx_map)
        idx_map[ci] = MOI.ConstraintIndex{VAF{T}, MOI.Zeros}(length(zeros_idxs))
    end
    model_A = dropzeros!(sparse(IA, JA, VA, length(model_b), n))

    # conic constraints
    (IG, JG, VG) = (Int[], Int[], T[])
    model_h = T[]
    moi_cones = MOI.AbstractVectorSet[]
    moi_cone_idxs = Vector{UnitRange{Int}}()
    cones = Cones.Cone{T}[]

    # build up one nonnegative cone
    for ci in get_src_cons(VAF{T}, MOI.Nonnegatives)
        fi = get_con_fun(ci)
        si = get_con_set(ci)
        _con_IJV(IG, JG, VG, model_h, moi_cone_idxs, fi, idx_map)
        push!(moi_cones, si)
        idx_map[ci] = MOI.ConstraintIndex{VAF{T}, MOI.Nonnegatives}(length(moi_cones))
    end
    if !isempty(model_h)
        push!(cones, cone_from_moi(T, MOI.Nonnegatives(length(model_h))))
    end

    # other conic constraints
    for (F, S) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
        if !MOI.supports_constraint(opt, F, S)
            throw(MOI.UnsupportedConstraint{F, S}())
        end
        for attr in MOI.get(src, MOI.ListOfConstraintAttributesSet{F, S}())
            if attr == MOI.ConstraintName() ||
               attr == MOI.ConstraintPrimalStart() ||
               attr == MOI.ConstraintDualStart()
                continue
            end
            throw(MOI.UnsupportedAttribute(attr))
        end
        if S == MOI.Zeros || S == MOI.Nonnegatives
            continue # already copied these constraints
        end

        for ci in get_src_cons(F, S)
            fi = get_con_fun(ci)
            si = get_con_set(ci)
            _con_IJV(IG, JG, VG, model_h, moi_cone_idxs, fi, idx_map)
            # a set of dimension zero has no rows, so it needs no cone
            iszero(MOI.dimension(si)) || push!(cones, cone_from_moi(T, si))
            push!(moi_cones, si)
            idx_map[ci] = MOI.ConstraintIndex{F, S}(length(moi_cones))
        end
    end

    model_G = dropzeros!(sparse(IG, JG, VG, length(model_h), n))
    opt.moi_cone_idxs = moi_cone_idxs
    opt.moi_cones = moi_cones

    # finalize model and load into solver
    model = Models.Model{T}(
        model_c,
        model_A,
        model_b,
        model_G,
        model_h,
        cones;
        obj_offset = obj_offset,
    )
    Solvers.load(opt.solver, model)

    return idx_map
end

# statuses before a solve of the current model
const _unsolved_statuses = (Solvers.NotLoaded, Solvers.Loaded, Solvers.Modified)

function MOI.optimize!(opt::Optimizer)
    solver = opt.solver
    if !in(solver.status, _unsolved_statuses)
        # solve again from the original model, for example after an option changed
        Solvers.load(solver, solver.orig_model)
    end
    verbose = solver.verbose
    solver.verbose = verbose && !opt.silent
    try
        Solvers.solve(solver)
    finally
        solver.verbose = verbose
    end
    return
end

function MOI.modify(
    opt::Optimizer{T},
    ::MOI.ObjectiveFunction{SAF{T}},
    chg::MOI.ScalarConstantChange{T},
) where {T}
    obj_offset = _obj_factor(opt.obj_sense) * chg.new_constant
    Solvers.modify_obj_offset(opt.solver, obj_offset)
    return
end

function MOI.modify(
    opt::Optimizer{T},
    ::MOI.ObjectiveFunction{SAF{T}},
    chg::MOI.ScalarCoefficientChange{T},
) where {T}
    new_c = _obj_factor(opt.obj_sense) * chg.new_coefficient
    Solvers.modify_c(opt.solver, [chg.variable.value], [new_c])
    return
end

function MOI.modify(
    opt::Optimizer{T},
    ci::MOI.ConstraintIndex{VAF{T}, MOI.Zeros},
    chg::MOI.VectorConstantChange{T},
) where {T}
    idxs = opt.zeros_idxs[ci.value]
    Solvers.modify_b(opt.solver, idxs, chg.new_constant)
    return
end

function MOI.modify(
    opt::Optimizer{T},
    ci::MOI.ConstraintIndex{VAF{T}, <:SupportedCone{T}},
    chg::MOI.VectorConstantChange{T},
) where {T}
    idxs = opt.moi_cone_idxs[ci.value]
    Solvers.modify_h(opt.solver, idxs, chg.new_constant)
    return
end

function MOI.get(opt::Optimizer, ::MOI.TerminationStatus)
    status = opt.solver.status
    if status in _unsolved_statuses
        return MOI.OPTIMIZE_NOT_CALLED
    elseif status == Solvers.NonfiniteData
        return MOI.INVALID_MODEL
    elseif status == Solvers.Optimal
        return MOI.OPTIMAL
    elseif status == Solvers.NearOptimal
        return MOI.ALMOST_OPTIMAL
    elseif status == Solvers.PrimalInfeasible
        return MOI.INFEASIBLE
    elseif status == Solvers.NearPrimalInfeasible
        return MOI.ALMOST_INFEASIBLE
    elseif status == Solvers.DualInfeasible
        return MOI.DUAL_INFEASIBLE
    elseif status == Solvers.NearDualInfeasible
        return MOI.ALMOST_DUAL_INFEASIBLE
    elseif status == Solvers.SlowProgress
        return MOI.SLOW_PROGRESS
    elseif status == Solvers.IterationLimit
        return MOI.ITERATION_LIMIT
    elseif status == Solvers.TimeLimit
        return MOI.TIME_LIMIT
    elseif status == Solvers.NumericalFailure
        return MOI.NUMERICAL_ERROR
    elseif status in (
        Solvers.PrimalIllPosed,
        Solvers.DualIllPosed,
        Solvers.NearPrimalIllPosed,
        Solvers.NearDualIllPosed,
    )
        return MOI.OTHER_LIMIT
    else
        @warn("Hypatia status $(opt.solver.status) not handled")
        return MOI.OTHER_ERROR
    end
end

function MOI.get(opt::Optimizer, attr::MOI.PrimalStatus)
    if !(1 <= attr.result_index <= MOI.get(opt, MOI.ResultCount()))
        return MOI.NO_SOLUTION
    end
    status = opt.solver.status
    if status == Solvers.Optimal
        return MOI.FEASIBLE_POINT
    elseif status == Solvers.NearOptimal
        return MOI.NEARLY_FEASIBLE_POINT
    elseif status == Solvers.PrimalInfeasible
        return MOI.INFEASIBLE_POINT
    elseif status == Solvers.DualInfeasible
        return MOI.INFEASIBILITY_CERTIFICATE
    elseif status == Solvers.NearDualInfeasible
        return MOI.NEARLY_INFEASIBILITY_CERTIFICATE
    elseif status == Solvers.DualIllPosed
        return MOI.REDUCTION_CERTIFICATE
    elseif status == Solvers.NearDualIllPosed
        return MOI.NEARLY_REDUCTION_CERTIFICATE
    else
        return MOI.UNKNOWN_RESULT_STATUS
    end
end

function MOI.get(opt::Optimizer, attr::MOI.DualStatus)
    if !(1 <= attr.result_index <= MOI.get(opt, MOI.ResultCount()))
        return MOI.NO_SOLUTION
    end
    status = opt.solver.status
    if status == Solvers.Optimal
        return MOI.FEASIBLE_POINT
    elseif status == Solvers.NearOptimal
        return MOI.NEARLY_FEASIBLE_POINT
    elseif status == Solvers.PrimalInfeasible
        return MOI.INFEASIBILITY_CERTIFICATE
    elseif status == Solvers.NearPrimalInfeasible
        return MOI.NEARLY_INFEASIBILITY_CERTIFICATE
    elseif status == Solvers.DualInfeasible
        return MOI.INFEASIBLE_POINT
    elseif status == Solvers.PrimalIllPosed
        return MOI.REDUCTION_CERTIFICATE
    elseif status == Solvers.NearPrimalIllPosed
        return MOI.NEARLY_REDUCTION_CERTIFICATE
    else
        return MOI.UNKNOWN_RESULT_STATUS
    end
end

_sense_val(sense::MOI.OptimizationSense) = (sense == MOI.MAX_SENSE ? -1 : 1)

# factor from the objective function to Hypatia's minimization objective; if the sense says
# that there is no objective, `false`, for which the product is zero even with NaN or Inf
function _obj_factor(sense::MOI.OptimizationSense)
    return (sense == MOI.FEASIBILITY_SENSE ? false : _sense_val(sense))
end

function MOI.get(opt::Optimizer, attr::MOI.ObjectiveValue)
    MOI.check_result_index_bounds(opt, attr)
    return _sense_val(opt.obj_sense) * opt.solver.primal_obj
end

function MOI.get(opt::Optimizer, attr::MOI.DualObjectiveValue)
    MOI.check_result_index_bounds(opt, attr)
    return _sense_val(opt.obj_sense) * opt.solver.dual_obj
end

MOI.get(opt::Optimizer, ::MOI.ResultCount) = (Solvers.has_result(opt.solver) ? 1 : 0)

function MOI.get(opt::Optimizer, attr::MOI.VariablePrimal, vi::VI)
    MOI.check_result_index_bounds(opt, attr)
    return opt.solver.result.x[vi.value]
end

function MOI.get(
    opt::Optimizer{T},
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{VAF{T}, MOI.Zeros},
) where {T}
    MOI.check_result_index_bounds(opt, attr)
    return opt.solver.result.y[opt.zeros_idxs[ci.value]]
end

function MOI.get(
    opt::Optimizer{T},
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{VAF{T}, <:SupportedCone{T}},
) where {T}
    MOI.check_result_index_bounds(opt, attr)
    return opt.solver.result.z[opt.moi_cone_idxs[ci.value]]
end

function MOI.get(
    opt::Optimizer{T},
    attr::MOI.ConstraintPrimal,
    ci::MOI.ConstraintIndex{VAF{T}, <:SupportedCone{T}},
) where {T}
    MOI.check_result_index_bounds(opt, attr)
    return opt.solver.result.s[opt.moi_cone_idxs[ci.value]]
end

function _con_IJV(
    IM::Vector{Int},
    JM::Vector{Int},
    VM::Vector{T},
    vect::Vector{T},
    idxs_vect::Vector{UnitRange{Int}},
    func::VAF{T},
    idx_map::MOI.IndexMap,
) where {T <: Real}
    dim = MOI.output_dimension(func)
    start = length(vect)
    idxs = start .+ (1:dim)
    push!(idxs_vect, idxs)
    append!(JM, idx_map[vt.scalar_term.variable].value for vt in func.terms)
    append!(VM, -vt.scalar_term.coefficient for vt in func.terms)
    append!(vect, func.constants)
    append!(IM, start + vt.output_index for vt in func.terms)
    return
end
