#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [((4, true),), ((4, false), :SOCExpPSD)]
insts["fast"] = [
    ((5, true),),
    ((5, false), :SOCExpPSD),
    ((6, true),),
    ((6, false), :SOCExpPSD),
    ((8, true),),
]
insts["various"] = vcat(
    insts["fast"],
    [
        ((8, false), :SOCExpPSD),
        ((10, true), nothing, (default_tol_relax = 1000,)),
        ((10, false), :SOCExpPSD),
    ],
)
return (RegionOfAttrJuMP, insts)
