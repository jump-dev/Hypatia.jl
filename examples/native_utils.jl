#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
common code for native examples
=#

abstract type ExampleInstanceNative{T <: Real} <: ExampleInstance{T} end

# check optimality conditions
function test_optimal(solve_stats::NamedTuple, T::Type{<:Real})
    @test solve_stats.status == Solvers.Optimal
    tol = sqrt(sqrt(eps(T)))
    @test max(solve_stats.x_viol, solve_stats.y_viol, solve_stats.z_viol) < tol
    @test abs(solve_stats.rel_obj_diff) < tol
    # less accurate than the objective gap if the solution is large
    @test abs(solve_stats.compl) < sqrt(tol) * (1 + abs(solve_stats.primal_obj))
end

# fallback: no checks specific to the example
test_extra(::ExampleInstanceNative, ::NamedTuple, ::NamedTuple) = nothing

function run_instance(
    ex_type::Type{<:ExampleInstanceNative{T}}, # an instance of a native example
    inst_data::Tuple,
    inst_options::NamedTuple = NamedTuple();
    default_options::NamedTuple = NamedTuple(),
    test::Bool = true,
    rseed::Int = 1,
    verbose::Bool = true,
) where {T <: Real}
    verbose && println("setup model")
    setup_time = @elapsed begin
        Random.seed!(rseed)
        inst = ex_type(inst_data...)
        model = build(inst)
        model_stats = get_model_stats(model)
        solver = Solvers.Solver{T}(; default_options..., inst_options...)
    end
    flush(stdout)
    flush(stderr)

    verbose && println("solve and check")
    check_time = @elapsed begin
        Solvers.load(solver, model)
        Solvers.solve(solver)
        flush(stdout)
        flush(stderr)

        (solve_stats, solution) = process_result(model, solver)

        if test
            test_optimal(solve_stats, T)
            test_extra(inst, solve_stats, solution)
        end
    end
    flush(stdout)
    flush(stderr)

    return (;
        model_stats...,
        solve_stats...,
        setup_time,
        check_time,
        :script_status => "Success",
    )
end
