#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
A Julia package for generic conic optimization with interior point algorithms.
"""
module Hypatia

using DocStringExtensions
const RealOrComplex{T <: Real} = Union{T, Complex{T}}

function _get_version()
    project = joinpath(@__DIR__, "../Project.toml")
    versionline = ""
    for line in eachline(project)
        if startswith(line, "version")
            versionline *= line
            break
        end
    end
    return strip(split(versionline, "=")[2], (' ', '\"'))
end

const HYPATIA_VERSION = _get_version()

# UMFPACK, CHOLMOD, and SPQR are GPL and absent from Julia builds with USE_GPL_LIBS=0
const USE_GPL_LIBS = Base.USE_GPL_LIBS

# linear algebra helpers
using LinearAlgebra
using GenericLinearAlgebra
include("linearalgebra/dense.jl")
include("linearalgebra/sparse.jl")

# submodules
include("PolyUtils/PolyUtils.jl")
include("Cones/Cones.jl")
include("Models/Models.jl")
include("Solvers/Solvers.jl")

# MathOptInterface helpers
using SparseArrays
import MathOptInterface
const MOI = MathOptInterface
const VI = MOI.VariableIndex
const SAF = MOI.ScalarAffineFunction
const VV = MOI.VectorOfVariables
const VAF = MOI.VectorAffineFunction
include("MathOptInterface/cones.jl")
include("MathOptInterface/bridges.jl")
include("MathOptInterface/wrapper.jl")

# compile the MOI and solver methods a typical first solve uses
import PrecompileTools
PrecompileTools.@compile_workload begin
    model = MOI.Bridges.full_bridge_optimizer(
        MOI.Utilities.CachingOptimizer(
            MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()),
            Optimizer{Float64}(verbose = false),
        ),
        Float64,
    )
    x = MOI.add_variables(model, 3)
    MOI.add_constraint.(model, x, MOI.GreaterThan(0.0))
    sum_x = MOI.ScalarAffineFunction(MOI.ScalarAffineTerm.(1.0, x), 0.0)
    MOI.add_constraint(model, sum_x, MOI.EqualTo(3.0))
    vx = MOI.Utilities.vectorize(1.0 .* x)
    vtx = MOI.Utilities.vectorize([2.0, 1.0 * x[1], 1.0 * x[2], 1.0 * x[3]])
    soc = MOI.add_constraint(model, vtx, MOI.SecondOrderCone(4))
    MOI.add_constraint(model, vx, MOI.ExponentialCone())
    MOI.add_constraint(model, vx, MOI.PositiveSemidefiniteConeTriangle(2))
    obj = MOI.ScalarAffineFunction(MOI.ScalarAffineTerm.([-1.0, 1.0, 1.0], x), 0.0)
    MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.set(model, MOI.ObjectiveFunction{typeof(obj)}(), obj)
    MOI.optimize!(model)
    MOI.get(model, MOI.TerminationStatus())
    MOI.get(model, MOI.ObjectiveValue())
    MOI.get(model, MOI.VariablePrimal(), x)
    MOI.get(model, MOI.PrimalStatus())
    MOI.get(model, MOI.DualStatus())
    MOI.get(model, MOI.ConstraintPrimal(), soc)
    MOI.get(model, MOI.ConstraintDual(), soc)
end

end
