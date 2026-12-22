#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
chordal extension of a sparsity pattern, from a clique tree computed by CliqueTrees
=#

module CliqueTreesExt

import Hypatia.Cones
import CliqueTrees
using SparseArrays

function Cones.chordal_extension(
    side::Int,
    row_idxs::Vector{Int},
    col_idxs::Vector{Int};
    alg = CliqueTrees.MF(),
)
    Cones.check_pattern(side, row_idxs, col_idxs)
    pattern = sparse(row_idxs, col_idxs, true, side, side)
    (label, tree) = CliqueTrees.cliquetree(pattern .| pattern'; alg)
    present = Set(zip(row_idxs, col_idxs))
    (new_rows, new_cols) = (copy(row_idxs), copy(col_idxs))
    # each element is in the clique where one of its vertices is new
    for clique in tree, a in CliqueTrees.residual(clique), b in clique
        (j, i) = minmax(label[a], label[b])
        if i != j && !((i, j) in present)
            push!(present, (i, j))
            push!(new_rows, i)
            push!(new_cols, j)
        end
    end
    return (new_rows, new_cols)
end

end
