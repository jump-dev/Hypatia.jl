#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

insts = OrderedDict()
insts["minimal"] = [((2, 2),), ((2, 2), :SOCExpPSD), ((:motzkin3,),)]
insts["fast"] = [
    ((:motzkin2,),),
    ((:motzkin2,), :SOCExpPSD),
    ((:motzkin3,),),
    ((:CS16ex8_13,),),
    ((:CS16ex8_14,),),
    ((:CS16ex18,),),
    ((:CS16ex12,),),
    ((:CS16ex13,),),
    ((:MCW19ex1_mod,),),
    ((:MCW19ex8,),),
    ((:MCW19ex8,), :SOCExpPSD),
    ((3, 2),),
    ((3, 2), :SOCExpPSD),
    ((6, 6),),
    ((20, 3),),
    ((20, 3), :SOCExpPSD),
]
insts["various"] = [
    ((:motzkin2,),),
    ((:motzkin3,),),
    ((:CS16ex8_13,),),
    ((:CS16ex8_14,),),
    ((:CS16ex18,),),
    ((:CS16ex12,),),
    ((:CS16ex13,),),
    ((:MCW19ex1_mod,),),
    ((:MCW19ex8,),),
    ((6, 3),),
    ((6, 3), :SOCExpPSD),
    ((20, 3),),
    ((20, 3), :SOCExpPSD),
]
return (SignomialMinJuMP, insts)
