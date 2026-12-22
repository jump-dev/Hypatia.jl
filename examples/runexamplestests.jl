#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run examples tests from the examples folder
=#

using Test
import DataFrames
include(joinpath(@__DIR__, "Examples.jl"))
import Hypatia
import Hypatia.Solvers

# script verbosity
script_verbose = false

# default options to solvers
default_options = (
    verbose = false,
    # verbose = true,
    # stepper = Solvers.CombinedStepper{Float64}(),
    # stepper = Solvers.PredOrCentStepper{Float64}(),
    iter_limit = 250,
)

# instance sets ("minimal", "fast", "various") and real types to run
inst_sets = [("minimal", Float64)]

perf = Examples.setup_benchmark_dataframe()

@testset "examples tests" begin
    test_insts = Examples.get_test_instances()

    @testset "$mod, $ex" for (mod, mod_insts) in test_insts,
        (ex, (ex_type, ex_insts)) in mod_insts

        @testset "$inst_set, $T" for (inst_set, T) in inst_sets
            haskey(ex_insts, inst_set) || continue
            inst_subset = ex_insts[inst_set]
            isempty(inst_subset) && continue

            info_perf = (; inst_set, :real_T => T, :example => ex, :model_type => mod)
            ex_type_T = ex_type{T}

            str = "$mod $ex $T $inst_set"
            println("\nstarting $str tests")
            @testset "$str" begin
                Examples.run_instance_set(
                    inst_subset,
                    ex_type_T,
                    info_perf,
                    default_options,
                    script_verbose,
                    perf,
                )
            end
        end
    end

    # println("\n")
    # DataFrames.show(perf, allrows = true, allcols = true)
    # println("\n")
end;

@testset "duality tests" begin
    cones = Examples.cone_types(Float64)
    for cone in cones
        Examples.run_duality_test(cone)
    end
end;
