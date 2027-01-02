#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [((2, 2),)]
insts["various"] = [((2, 2),), ((1, 4),), ((4, 1),)]
return (EntanglementAssisted, insts)
