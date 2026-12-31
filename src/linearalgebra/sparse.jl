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

#=
nonsymmetric
=#

abstract type SparseNonSymCache{T <: Real} end

abstract type SparseSymCache{T <: Real} end

# helper for symmetric solvers that need nonzero diagonal
diag_min(::SparseSymCache{T}) where {T} = zero(T)

# CHOLMOD needs nonzero diagonal
diag_min(::SparseSymCache{Float64}) = sqrt(eps())

# sparse cache interface, also implemented by the HSL and Pardiso extensions
function int_type end
function update_fact end # returns whether the factorization succeeded
function fact_ops end # only for the default symmetric cache
function inv_prod end
function free_memory end

# only CHOLMOD, which does not pivot, uses the rows x and y with shifted diagonals and the rows u
# with diagonal 1, and can change the diagonals during a solve. reset_shift is called before each
# solve
update_fact(cache::SparseSymCache, A, x, y, u) = update_fact(cache, A)
reset_shift(::SparseSymCache) = nothing

@static if USE_GPL_LIBS
    # only works with Float64
    mutable struct UMFPACKNonSymCache{Float64} <: SparseNonSymCache{Float64}
        analyzed::Bool
        umfpack::SparseArrays.UMFPACK.UmfpackLU
        function UMFPACKNonSymCache{Float64}()
            cache = new{Float64}()
            cache.analyzed = false
            return cache
        end
    end

    int_type(::UMFPACKNonSymCache) = SparseArraysInt

    function update_fact(
        cache::UMFPACKNonSymCache{Float64},
        A::SparseMatrixCSC{Float64, SparseArraysInt},
    )
        if !cache.analyzed
            cache.umfpack = lu(A, check = false) # symbolic and numeric factorization
            cache.analyzed = true
        else
            lu!(cache.umfpack, A, check = false)
        end

        if !issuccess(cache.umfpack)
            # shift the diagonal, which can add entries, so the next A is analyzed again
            cache.umfpack = lu(A + sqrt(eps()) * I, check = false)
            cache.analyzed = false
        end
        return issuccess(cache.umfpack)
    end

    function inv_prod(
        cache::UMFPACKNonSymCache{Float64},
        x::Vector{Float64},
        A::SparseMatrixCSC{Float64, SparseArraysInt},
        b::Vector{Float64},
    )
        ldiv!(x, cache.umfpack, b) # does not repeat symbolic or numeric factorization
        return x
    end

    # default to UMFPACK
    SparseNonSymCache{Float64}() = UMFPACKNonSymCache{Float64}()

    #=
symmetric
=#

    #=
    CHOLMOD does not pivot, which is safe for a quasidefinite matrix. Here its positive definite
    block has the shift of x and the diagonal 1 of the rows u, and its negative definite block has
    minus the shift of y and the other rows, which are those of the cones. In exact arithmetic, for
    every order of elimination, each pivot has the sign of its block, and those of x, y and u are at
    least as large as their diagonals. If a computed pivot is not like this, it consists of rounding
    errors, even if CHOLMOD reports success, so the matrix is factorized again. The first wrong pivot
    can make later ones wrong, so it decides what changes. If it is
    - in a row of a cone: the diagonals of these rows get larger by a few rounding errors, because
      rounding can make the Hessian at a point near the boundary of a cone indefinite. A larger
      shift of x and y cannot repair that.
    - in x or y, or if the first change was not enough: the shift gets larger. Eliminating a row
      whose pivot is as small as the shift causes rounding errors of the size eps / shift in other
      pivots, which can also be as small as the shift. The first shift sqrt(eps) is at the limit.
      The second is about cbrt(eps), where the relative errors of the pivots, eps / shift^2, are as
      small as the shift. Iterative refinement solves the equations without the shift. It must be
      below 1, which is about the size of the data after rescaling, so there are at most 5
      factorizations.
    The changes are kept for the rest of the solve, because a pivot that consists of rounding errors
    can have the right sign by chance.
    =#

    # only works with Float64
    mutable struct CHOLMODSymCache{Float64} <: SparseSymCache{Float64}
        analyzed::Bool
        shift::Float64
        is_changed::Bool # whether the diagonals of A are changed before the factorization
        cholmod::SparseArrays.CHOLMOD.Factor
        function CHOLMODSymCache{Float64}()
            cache = new{Float64}()
            cache.analyzed = false
            reset_shift(cache)
            return cache
        end
    end
    int_type(::CHOLMODSymCache) = SparseArraysInt

    function reset_shift(cache::CHOLMODSymCache)
        cache.shift = diag_min(cache)
        cache.is_changed = false
        return
    end

    function update_fact(
        cache::CHOLMODSymCache{Float64},
        A::SparseMatrixCSC{Float64, SparseArraysInt},
        x::UnitRange{Int},
        y::UnitRange{Int},
        u::UnitRange{Int},
    )
        while cache.shift < 1
            A_new = (cache.is_changed ? change_diag(A, x, y, cache.shift) : A)
            A_symm = Symmetric(A_new, :L)
            if !cache.analyzed
                cache.cholmod = SparseArrays.CHOLMOD.ldlt(A_symm, check = false)
                cache.analyzed = true
            else
                ldlt!(cache.cholmod, A_symm, check = false)
            end

            # after a failure the pivots are zero
            fact = cache.cholmod
            j = first_wrong_row(diag(fact), fact.p, x, y, u, cache.shift)
            isnothing(j) && return issuccess(fact)
            if j in x || j in y || cache.is_changed
                cache.shift *= 400
            end
            cache.is_changed = true
        end
        return false
    end

    function change_diag(A::SparseMatrixCSC, x::UnitRange, y::UnitRange, shift::Float64)
        A = copy(A)
        for j in axes(A, 2)
            k = A.colptr[j] # the diagonal is first, since A is a lower triangle
            A.nzval[k] = (j in x ? shift : j in y ? -shift : A.nzval[k] * (1 + 10 * eps()))
        end
        return A
    end

    # the row of the first wrong pivot in the order of elimination, or nothing. Half of the smallest
    # size leaves room for rounding errors
    function first_wrong_row(
        pivots::Vector{Float64},
        perm::Vector,
        x::UnitRange,
        y::UnitRange,
        u::UnitRange,
        shift::Float64,
    )
        for (pivot, j) in zip(pivots, perm)
            is_right = if j in x
                pivot >= shift / 2
            elseif j in y
                pivot <= -shift / 2
            else
                j in u ? pivot >= 0.5 : pivot < 0
            end
            is_right || return j
        end
        return nothing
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

    #=
helpers
=#

    const SuiteSparseCache = Union{UMFPACKNonSymCache{Float64}, CHOLMODSymCache{Float64}}

    free_memory(::SuiteSparseCache) = nothing

    # a factorization has pointers to memory that is freed with it, so a copy of the cache gets its own
    # factorization when it needs one
    function Base.deepcopy_internal(cache::SuiteSparseCache, copies::IdDict)
        return get!(() -> typeof(cache)(), copies, cache)
    end
end # @static if USE_GPL_LIBS
