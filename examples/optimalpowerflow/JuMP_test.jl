#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [
    (("pglib_opf_case5_pjm", true),),
    (("pglib_opf_case5_pjm", false),),
    (("case5_pjm_modified", true),),
    (("case5_pjm_modified", false),),
]
insts["fast"] = [
    (("pglib_opf_case14_ieee", true),),
    (("pglib_opf_case14_ieee", false),),
    (("pglib_opf_case39_epri", true),),
    (("pglib_opf_case39_epri", false),),
    (("pglib_opf_case57_ieee", true),),
    (("pglib_opf_case118_ieee", true),),
]
insts["various"] = vcat(
    insts["minimal"],
    [(("pglib_opf_case14_ieee", true),), (("pglib_opf_case14_ieee", false),)],
)
return (OptimalPowerFlowJuMP, insts)
