#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [
    ((2, false, true, true, Cones.PSDSparseChordal),),
    ((2, false, false, true, Cones.PSDSparseCholmod),),
    ((2, true, true, true, Cones.PSDSparseChordal),),
    ((2, true, false, true, Cones.PSDSparseCholmod),),
    ((2, false, false, true, Cones.PSDSparseDense),),
    ((2, true, false, true, Cones.PSDSparseDense),),
    ((2, false, false, false, Cones.PSDSparseDense),),
    ((2, true, false, false, Cones.PSDSparseDense),),
]
insts["fast"] = [
    ((5, false, true, true, Cones.PSDSparseChordal),),
    ((5, false, false, true, Cones.PSDSparseDense),),
    ((5, true, true, true, Cones.PSDSparseChordal),),
    ((5, true, false, true, Cones.PSDSparseCholmod),),
    ((5, false, true, false, Cones.PSDSparseChordal),),
    ((5, false, false, false, Cones.PSDSparseDense),),
    ((5, true, true, false, Cones.PSDSparseChordal),),
    ((5, true, false, false, Cones.PSDSparseDense),),
    ((20, false, true, true, Cones.PSDSparseChordal),),
    ((20, false, false, true, Cones.PSDSparseCholmod),),
    ((20, true, true, true, Cones.PSDSparseChordal),),
    ((20, true, false, true, Cones.PSDSparseDense),),
    ((20, false, true, false, Cones.PSDSparseChordal),),
    ((20, false, false, false, Cones.PSDSparseDense),),
    ((20, true, true, false, Cones.PSDSparseChordal),),
    ((20, true, false, false, Cones.PSDSparseDense),),
    ((100, false, true, false, Cones.PSDSparseChordal),),
    ((100, false, false, false, Cones.PSDSparseDense),),
]
insts["various"] = [
    ((50, false, true, true, Cones.PSDSparseChordal),),
    ((50, false, false, true, Cones.PSDSparseCholmod),),
    ((50, true, true, true, Cones.PSDSparseChordal),),
    ((50, true, false, true, Cones.PSDSparseDense),),
    ((50, false, true, false, Cones.PSDSparseChordal),),
    ((50, false, false, false, Cones.PSDSparseDense),),
    ((50, true, true, false, Cones.PSDSparseChordal),),
    ((50, true, false, false, Cones.PSDSparseDense),),
    ((100, false, true, true, Cones.PSDSparseChordal),),
    ((100, false, false, true, Cones.PSDSparseDense),),
    ((100, true, true, true, Cones.PSDSparseChordal),),
    ((100, true, false, true, Cones.PSDSparseCholmod),),
    ((100, false, true, false, Cones.PSDSparseChordal),),
    ((100, false, false, false, Cones.PSDSparseDense),),
    ((100, true, true, false, Cones.PSDSparseChordal),),
    ((100, true, false, false, Cones.PSDSparseDense),),
    ((200, false, true, false, Cones.PSDSparseChordal),),
    ((200, false, false, false, Cones.PSDSparseDense),),
    ((200, false, true, true, Cones.PSDSparseChordal),),
    ((200, false, false, true, Cones.PSDSparseDense),),
    ((200, true, true, true, Cones.PSDSparseChordal),),
    ((200, true, false, true, Cones.PSDSparseCholmod),),
    ((400, false, true, false, Cones.PSDSparseChordal),),
    ((400, false, false, false, Cones.PSDSparseDense),),
    ((400, false, true, true, Cones.PSDSparseChordal),),
    ((400, false, false, true, Cones.PSDSparseCholmod),),
    ((400, true, true, true, Cones.PSDSparseChordal),),
    ((400, true, false, true, Cones.PSDSparseDense),),
]
return (NearestPSDJuMP, insts)
