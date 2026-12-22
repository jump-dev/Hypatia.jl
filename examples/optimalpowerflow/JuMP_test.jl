#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [(("pglib_case5_pjm", true),), (("pglib_case5_pjm", false),)]
insts["fast"] = [(("pglib_case14_ieee", true),), (("pglib_case14_ieee", false),)]
insts["various"] = vcat(insts["minimal"], insts["fast"])
return (OptimalPowerFlowJuMP, insts)
