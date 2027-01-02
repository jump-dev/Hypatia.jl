#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
D-optimal experiment design maximizes the determinant of the information matrix
adapted from Boyd and Vandenberghe, "Convex Optimization", section 7.5
maximize    F(V × Diagonal(x) × V')
subject to  sum(np) == n
            0 .<= np .<= n_max
where np is a vector of variables representing the number of experiment to run,
and the columns of V are the vectors representing each experiment

if logdet_obj or rootdet_obj is true, F is the logdet or rootdet function
if geomean_obj is true, we use a formulation with second order cones,
maximize    geomean(diag(L))
subject to  L = V × W is lower triangular
            ∑ₖ ‖Wₖ‖² / npₖ <= q, where Wₖ is the kth row of W and is
            zero if npₖ is zero
whose optimal value is the square root of the optimal value for rootdet, since
det(L)² <= det(V × Diagonal(np) × V') × det(∑ₖ Wₖ' × Wₖ / npₖ), where the last
factor is at most 1, and both are equalities if L is the Cholesky factor of
V × Diagonal(np) × V' and W = Diagonal(np) × V' × inv(L')
=#

struct DOptimalDesignJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    q::Int
    p::Int
    n::Int
    n_max::Int
    logdet_obj::Bool # use formulation with logdet objective
    rootdet_obj::Bool # use formulation with rootdet objective
    geomean_obj::Bool # use formulation with geomean objective
end

function build(inst::DOptimalDesignJuMP{T}) where {T <: Float64}
    (q, p, n, n_max) = (inst.q, inst.p, inst.n, inst.n_max)
    @assert (p > q) && (n > q) && (n_max <= n)
    @assert +(inst.logdet_obj, inst.geomean_obj, inst.rootdet_obj) == 1
    V = randn(q, p)

    model = JuMP.Model()
    JuMP.@variable(model, np[1:p])
    JuMP.@constraint(model, sum(np) == n)
    mid = n_max / 2
    JuMP.@constraint(model, vcat(mid, np .- mid) in MOI.NormInfinityCone(p + 1))
    JuMP.@variable(model, hypo)
    JuMP.@objective(model, Max, hypo)

    if inst.logdet_obj || inst.rootdet_obj
        # information matrix lower triangle
        v1 = [
            JuMP.@expression(model, sum(V[i, k] * np[k] * V[j, k] for k in 1:p)) for
            i in 1:q for j in 1:i
        ]
        if inst.logdet_obj
            JuMP.@constraint(model, vcat(hypo, 1, v1) in MOI.LogDetConeTriangle(q))
        else
            JuMP.@constraint(model, vcat(hypo, v1) in MOI.RootDetConeTriangle(q))
        end
    else
        # hypogeomean + epipersquare formulation
        JuMP.@variable(model, W[1:p, 1:q])
        JuMP.@variable(model, u[1:p]) # u[k] >= ‖Wₖ‖² / npₖ
        JuMP.@constraint(model, sum(u) <= q)
        L = V * W
        JuMP.@constraints(
            model,
            begin
                [i in 1:q, j in (i + 1):q], L[i, j] == 0
                vcat(hypo, [L[i, i] for i in 1:q]) in MOI.GeometricMeanCone(1 + q)
                [k in 1:p], vcat(np[k] / 2, u[k], W[k, :]) in JuMP.RotatedSecondOrderCone()
            end
        )
    end

    # save for use in tests
    model.ext[:V] = V
    model.ext[:np_var] = np

    return model
end

function test_extra(inst::DOptimalDesignJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    # check objective
    tol = cbrt(eps(T))
    V = model.ext[:V]
    np_opt = JuMP.value.(model.ext[:np_var])
    logdet_val = logdet(Symmetric(V * Diagonal(np_opt) * V'))
    if inst.logdet_obj
        obj_result = logdet_val
    else
        obj_result = exp(logdet_val / inst.q / (inst.geomean_obj ? 2 : 1))
    end
    @test JuMP.objective_value(model) ≈ obj_result atol = tol rtol = tol
    return
end
