#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
run tests using Pardiso sparse linear system solver caches
requires that Pardiso.jl be installed and built successfully;
=#

using Test
import Pardiso
import Hypatia.Solvers

const PardisoSymCache = Base.get_extension(Hypatia, :PardisoExt).PardisoSymCache
const PardisoNonSymCache = Base.get_extension(Hypatia, :PardisoExt).PardisoNonSymCache

include(joinpath(@__DIR__, "nativeinstances.jl"))
include(joinpath(@__DIR__, "nativesets.jl"))

options = (verbose = true,)

@testset "Pardiso cache tests" begin
    @testset "cache setup: $cache_type" for cache_type in
                                            [PardisoNonSymCache, PardisoSymCache]
        cache = cache_type()
        @test !cache.analyzed
        @test_throws Exception cache_type{Float32}()
    end

    T = Float64
    @testset "NaiveSparse tests: $inst_name" for inst_name in inst_cones_many
        inst_function = eval(Symbol(inst_name))
        inst_function(
            T,
            solver = Solvers.Solver{T}(
                syssolver = Solvers.NaiveSparseSystemSolver{T}(
                    fact_cache = PardisoNonSymCache(),
                );
                options...,
            ),
        )
    end
    @testset "NaiveElimSparse tests: $inst_name" for inst_name in inst_cones_many
        inst_function = eval(Symbol(inst_name))
        inst_function(
            T,
            solver = Solvers.Solver{T}(
                syssolver = Solvers.NaiveElimSparseSystemSolver{T}(
                    fact_cache = PardisoNonSymCache(),
                );
                options...,
            ),
        )
    end
    @testset "SymIndefSparse tests: $inst_name" for inst_name in inst_cones_many
        inst_function = eval(Symbol(inst_name))
        inst_function(
            T,
            solver = Solvers.Solver{T}(
                syssolver = Solvers.SymIndefSparseSystemSolver{T}(
                    fact_cache = PardisoSymCache(),
                );
                options...,
            ),
        )
    end
    # solve again, in most cases with the same setup, after releasing the memory
    @testset "model modification tests: $inst_name" for inst_name in inst_modify
        inst_function = eval(Symbol(inst_name))
        cache = PardisoSymCache()
        syssolver = Solvers.SymIndefSparseSystemSolver{T}(fact_cache = cache)
        inst_function(T, solver = Solvers.Solver{T}(; syssolver, options...))
        @test !cache.analyzed
    end
end;
