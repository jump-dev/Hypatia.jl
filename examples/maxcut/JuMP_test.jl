#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [
    ((3, true, true),),
    ((3, false, true),),
    ((3, true, false),),
    ((3, false, false),),
    (("can_292", false, true),),
]
insts["fast"] = [
    ((5, true, true),),
    ((5, false, true),),
    ((5, true, false),),
    ((5, false, false),),
    (("can_292", true, true),),
    (("can_292", false, false),),
]
insts["various"] = [
    ((11, true, true),),
    ((11, false, true),),
    ((11, false, false),),
    ((15, true, true),),
    ((15, false, true),),
    ((15, false, false),),
]
return (MaxCutJuMP, insts)
