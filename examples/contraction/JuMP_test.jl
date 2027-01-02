#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [
    # no strictly feasible point: x[2]^6 has coefficient zero in the matrix that must be SOS. So the
    # gap does not reach the default tolerance
    ((0.7, 4, 1e-3, true, true), nothing, (tol = 1e-4,)),
    ((0.7, 4, 1e-3, false, true), :SOCExpPSD),
    ((2.0, 4, 1e-3, true, false),),
    ((2.0, 4, 1e-3, false, false), :SOCExpPSD),
    ((1.0, 2, 1e-3, true, false),),
]
insts["fast"] = [
    ((1.0, 2, 1e-3, false, false), :SOCExpPSD),
    ((4.0, 2, 1e-3, true, false),),
    ((4.0, 2, 1e-3, false, false), :SOCExpPSD),
]
insts["various"] = vcat(insts["minimal"], insts["fast"])
return (ContractionJuMP, insts)
