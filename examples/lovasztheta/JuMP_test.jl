#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] =
    [((5, true, true),), ((5, false, true),), ((5, true, false),), ((5, false, false),)]
insts["fast"] =
    [((25, true, true),), ((25, false, true),), ((25, true, false),), ((25, false, false),)]
insts["various"] = [
    ((101, true, true),),
    ((101, false, true),),
    ((101, false, false),),
    ((301, true, true),),
    ((301, false, true),),
]
return (LovaszThetaJuMP, insts)
