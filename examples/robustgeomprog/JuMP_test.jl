#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

relaxed_tols = (default_tol_relax = 100,)
insts = OrderedDict()
insts["minimal"] = [((2, 3),), ((2, 3), :SOCExpPSD)]
insts["fast"] = [
    ((5, 10),),
    ((5, 10), :SOCExpPSD),
    ((10, 20),),
    ((10, 20), :SOCExpPSD),
    ((20, 40),),
    ((20, 40), :SOCExpPSD),
    ((40, 80),),
    ((40, 80), :SOCExpPSD),
    ((100, 150),),
    ((100, 150), :SOCExpPSD),
]
insts["various"] = [
    ((20, 40), nothing, relaxed_tols),
    ((20, 40), :SOCExpPSD, relaxed_tols),
    ((40, 80), nothing, relaxed_tols),
    ((40, 80), :SOCExpPSD, relaxed_tols),
    ((100, 300), nothing, relaxed_tols),
    ((100, 300), :SOCExpPSD, relaxed_tols),
]
return (RobustGeomProgJuMP, insts)
