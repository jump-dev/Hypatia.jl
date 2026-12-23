#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [
    ((3, 2, :psd),),
    ((3, 2, :linmatrixineq),),
    ((3, 2, :cholmod),),
    ((3, 3, :psd),),
    ((3, 3, :chordal),),
]
insts["fast"] = [
    ((10, 3, :psd),),
    ((10, 3, :linmatrixineq),),
    ((10, 3, :cholmod),),
    ((10, 3, :chordal),),
    ((20, 5, :chordal),),
]
return (TrussDesignJuMP, insts)
