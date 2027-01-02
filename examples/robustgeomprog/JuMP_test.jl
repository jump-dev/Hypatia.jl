#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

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
    ((20, 40),),
    ((20, 40), :SOCExpPSD),
    ((40, 80),),
    ((40, 80), :SOCExpPSD),
    ((100, 300),),
    ((100, 300), :SOCExpPSD),
]
return (RobustGeomProgJuMP, insts)
