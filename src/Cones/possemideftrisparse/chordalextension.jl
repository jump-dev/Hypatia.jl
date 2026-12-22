#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
chordal extension of a sparsity pattern, implemented in the CliqueTrees extension
=#

"""
    chordal_extension(side, row_idxs, col_idxs; alg = CliqueTrees.MF())

Extend a sparsity pattern to a chordal one, as [`PSDSparseChordal`](@ref) requires, using
the elimination ordering algorithm `alg` of
[CliqueTrees.jl](https://github.com/AlgebraicJulia/CliqueTrees.jl), which must be loaded.
The pattern is given by the row and column indices of the lower triangle, as for
[`PosSemidefTriSparse`](@ref).

Returns the row and column indices of the extended pattern: the given elements first, in
the given order, then the added elements. With the default minimum fill algorithm, a
chordal pattern gains no elements.

At the added elements, use zeros for the cone of sparse PSD matrices, and new variables for
its dual cone (`use_dual = true`), the PSD-completable matrices. An added element takes two
entries of a complex cone.
"""
function chordal_extension end

function __init__()
    Base.Experimental.register_error_hint(MethodError) do io, exc, _, _
        if exc.f === chordal_extension && isempty(methods(chordal_extension))
            print(io, "\nLoad CliqueTrees.jl, e.g. with `import CliqueTrees`.")
        end
    end
    return
end
