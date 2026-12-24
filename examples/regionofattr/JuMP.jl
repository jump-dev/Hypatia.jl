#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
univariate cubic dynamical system
example taken from Section 9.1 of
"Convex computation of the region of attraction of polynomial control systems"
by D. Henrion and M. Korda
=#

import DynamicPolynomials
const DP = DynamicPolynomials
import SemialgebraicSets
const SAS = SemialgebraicSets
import SumOfSquares
import PolyJuMP

struct RegionOfAttrJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    deg::Int
    use_wsos::Bool # use wsosinterpnonnegative cone, else PSD formulation
end

function build(inst::RegionOfAttrJuMP{T}) where {T <: Float64}
    deg = inst.deg
    DP.@polyvar x
    DP.@polyvar t
    f = x * (x - 0.5) * (x + 0.5) * 100

    model = JuMP.Model()
    JuMP.@variables(model, begin
        v, PolyJuMP.Poly(DP.monomials(vcat(x, t), 0:deg))
        w, PolyJuMP.Poly(DP.monomials(x, 0:deg))
    end)
    dvdt = DP.differentiate(v, t) + DP.differentiate(v, x) * f
    diffwv = w - DP.subs(v, t => 0.0) - 1.0
    vT = DP.subs(v, t => 1.0)
    halfdeg = div(deg + 1, 2)
    halfdeg_dvdt = halfdeg + 1 # f is cubic, so the degree of dvdt is deg + 2

    if inst.use_wsos
        dom1 = PolyUtils.BoxDomain{T}([-1.0], [1.0]) # just state
        dom2 = PolyUtils.BoxDomain{T}([-1.0, 0.0], [1.0, 1.0]) # state and time
        dom3 = PolyUtils.BoxDomain{T}([-0.01], [0.01]) # state at the end
        interp1 = PolyUtils.interpolate(dom1, halfdeg, get_quadr = true)
        interp2 = PolyUtils.interpolate(dom2, halfdeg_dvdt)
        interp3 = PolyUtils.interpolate(dom3, halfdeg)
        cone1 = Hypatia.WSOSInterpNonnegativeCone{T, T}(interp1.U, interp1.Ps)
        cone2 = Hypatia.WSOSInterpNonnegativeCone{T, T}(interp2.U, interp2.Ps)
        cone3 = Hypatia.WSOSInterpNonnegativeCone{T, T}(interp3.U, interp3.Ps)

        JuMP.@objective(model, Min, dot(interp1.w, w.(eachrow(interp1.pts))))
        JuMP.@constraints(model, begin
            -dvdt.(eachrow(interp2.pts)) in cone2
            diffwv.(eachrow(interp1.pts)) in cone1
            vT.(eachrow(interp3.pts)) in cone3
            w.(eachrow(interp1.pts)) in cone1
        end)
    else
        function int_box_mon(mon)
            return prod(1 / (p + 1) - (-1)^(p + 1) / (p + 1) for p in DP.exponents(mon))
        end
        int_box(pol) = sum(DP.coefficient(t) * int_box_mon(t) for t in DP.terms(pol))

        # use the weights and degrees of the interpolation, for the same relaxation
        PolyJuMP.setpolymodule!(model, SumOfSquares)
        JuMP.@objective(model, Min, int_box(w))

        JuMP.@constraint(
            model,
            -dvdt >= 0,
            domain = (SAS.@set 1 - x^2 >= 0 && t * (1 - t) >= 0),
            maxdegree = 2 * halfdeg_dvdt
        )
        JuMP.@constraint(
            model,
            diffwv >= 0,
            domain = (SAS.@set 1 - x^2 >= 0),
            maxdegree = 2 * halfdeg
        )
        JuMP.@constraint(
            model,
            vT >= 0,
            domain = (SAS.@set 0.01^2 - x^2 >= 0),
            maxdegree = 2 * halfdeg
        )
        JuMP.@constraint(
            model,
            w >= 0,
            domain = (SAS.@set 1 - x^2 >= 0),
            maxdegree = 2 * halfdeg
        )
    end

    return model
end

function test_extra(inst::RegionOfAttrJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    # the set where w >= 1 contains the region of attraction, the interval (-0.5, 0.5)
    @test JuMP.objective_value(model) >= 1
    return
end
