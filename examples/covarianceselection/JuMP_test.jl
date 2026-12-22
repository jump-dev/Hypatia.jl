#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [((3, 1, true),), ((3, 1, false),), ((3, 1, false), :ExpPSD)]
insts["fast"] = [((30, 3, true),), ((30, 3, false),), ((30, 3, false), :ExpPSD)]
insts["various"] = [
    ((100, 3, true),),
    ((100, 3, false),),
    ((100, 10, true),),
    ((100, 10, false),),
    ((200, 3, true),),
]
return (CovarianceSelectionJuMP, insts)
