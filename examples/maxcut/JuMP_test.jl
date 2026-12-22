#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] =
    [((2, true, true),), ((2, false, true),), ((2, true, false),), ((2, false, false),)]
insts["fast"] =
    [((5, true, true),), ((5, false, true),), ((5, true, false),), ((5, false, false),)]
insts["various"] = [
    ((10, true, true),),
    ((10, false, true),),
    ((10, false, false),),
    ((14, true, true),),
    ((14, false, true),),
    ((14, false, false),),
]
return (MaxCutJuMP, insts)
