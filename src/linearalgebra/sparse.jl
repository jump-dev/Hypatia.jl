#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
helpers for sparse factorizations and linear solves
=#

import SparseArrays
import SparseArrays.SparseMatrixCSC
const SparseArraysInt = typeof(Sys.WORD_SIZE)

abstract type SparseSymCache{T <: Real} end

# helper for factorizations that need nonzero diagonal
diag_min(::SparseSymCache{T}) where {T} = zero(T)

# CHOLMOD needs nonzero diagonal
diag_min(::SparseSymCache{Float64}) = sqrt(eps())

# sparse cache interface, also implemented by the HSL and Pardiso extensions
function int_type end
function update_fact end # returns whether the factorization succeeded
function fact_ops end # only for the default cache
function inv_prod end
function free_memory end

# a factorization that cannot pivot needs shifts that depend on the data, also for the cones
can_pivot(::SparseSymCache) = true

@static if USE_GPL_LIBS
    #=
    CHOLMOD cannot pivot, so each diagonal of x, y and z has a shift, sqrt(eps) times the absolute sum of
    the entries of A and G in its row (times 1 for an empty row). Eliminating row i changes the diagonal
    of row j by a^2 / d_i in size, where a is their entry of A or G, and the shift d_i can be all of the
    pivot. Computing these terms has errors of about eps * a^2 / d_i, which add up to at most d_j for
    every order of elimination. This leaves out the errors of adding up the terms and the fill-in, so it
    explains the size and the scaling of the shifts, but is not a bound for the factorization
    =#

    # only works with Float64
    mutable struct CHOLMODSymCache{Float64} <: SparseSymCache{Float64}
        analyzed::Bool
        cholmod::SparseArrays.CHOLMOD.Factor
        function CHOLMODSymCache{Float64}()
            cache = new{Float64}()
            cache.analyzed = false
            return cache
        end
    end
    int_type(::CHOLMODSymCache) = SparseArraysInt
    can_pivot(::CHOLMODSymCache) = false

    function update_fact(
        cache::CHOLMODSymCache{Float64},
        A::SparseMatrixCSC{Float64, SparseArraysInt},
    )
        A_symm = Symmetric(A, :L)
        if !cache.analyzed
            cache.cholmod = SparseArrays.CHOLMOD.ldlt(A_symm, check = false)
            cache.analyzed = true
        else
            ldlt!(cache.cholmod, A_symm, check = false)
        end
        return issuccess(cache.cholmod)
    end

    function inv_prod(
        cache::CHOLMODSymCache{Float64},
        x::Vector{Float64},
        A::SparseMatrixCSC{Float64, SparseArraysInt},
        b::Vector{Float64},
    )
        x .= cache.cholmod \ b # TODO try to make this in-place
        return x
    end

    # number of operations of the factorization, which a symbolic analysis finds without doing it
    function fact_ops(
        ::CHOLMODSymCache{Float64},
        A::SparseMatrixCSC{Float64, SparseArraysInt},
    )
        SparseArrays.CHOLMOD.symbolic(SparseArrays.CHOLMOD.Sparse(Symmetric(A, :L)))
        # sum of the squared numbers of nonzeros in the columns of the factor
        return SparseArrays.CHOLMOD.getcommon(SparseArraysInt)[].fl
    end

    # default to CHOLMOD
    SparseSymCache{Float64}() = CHOLMODSymCache{Float64}()

    free_memory(::CHOLMODSymCache) = nothing

    # a factorization has pointers to memory that is freed with it, so a copy of the cache gets its own
    # factorization when it needs one
    function Base.deepcopy_internal(cache::CHOLMODSymCache, copies::IdDict)
        return get!(() -> typeof(cache)(), copies, cache)
    end
end # @static if USE_GPL_LIBS
