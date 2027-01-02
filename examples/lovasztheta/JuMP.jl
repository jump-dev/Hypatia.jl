#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
Lovasz theta function of a graph (Lovasz 1979), in a bordered form whose matrices keep the
sparsity of the graph, unlike the form with the all-ones matrix:
(1) max_x,X sum(x) :
    X_ii = x_i, X_ij = 0 for each edge (i, j)
    [1 x'; x X] in proj_E(S_+^(n+1))
(2) its dual, min_t,l,U t :
    [t -l'/2; -l/2 Diagonal(l .- 1) + U] in intersect(S_+^(n+1), S^(n+1)(E))
    U is supported on the edges
where E is a chordal extension of the sparsity pattern of the graph with the border

the graph is a cycle of odd length n, for which the theta function is
n cos(pi / n) / (1 + cos(pi / n))
=#

using SparseArrays

struct LovaszThetaJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    n::Int # number of vertices of the cycle
    use_completable::Bool # solve problem (1) above, else solve problem (2)
    use_sparsepsd::Bool # use sparse PSD cone formulation, else dense PSD cone
end

function build(inst::LovaszThetaJuMP{T}) where {T <: Float64}
    n = inst.n
    @assert n >= 3 && isodd(n)
    N = n + 1

    # pattern of the bordered matrix: diagonal, border, then edges of the cycle
    row_idxs = vcat(1:N, 2:N, 3:N, N)
    col_idxs = vcat(1:N, ones(Int, n), 2:n, 2)
    edge_idxs = (N + n + 1):length(row_idxs)

    model = JuMP.Model()

    if inst.use_sparsepsd
        (ext_rows, ext_cols) = Cones.chordal_extension(N, row_idxs, col_idxs)
        num_new = length(ext_rows) - length(row_idxs)
        rt2 = sqrt(2)
        scal = [i == j ? 1.0 : rt2 for (i, j) in zip(ext_rows, ext_cols)]
        impl = Cones.PSDSparseChordal
        cone = Hypatia.PosSemidefTriSparseCone{impl, T, T}
    end

    if inst.use_completable
        JuMP.@variable(model, x[1:n])
        JuMP.@objective(model, Max, sum(x))
        if inst.use_sparsepsd
            # edge entries are zero, and the added entries are free
            JuMP.@variable(model, w[1:num_new])
            X_vec = vcat(1, x, x, zeros(length(edge_idxs)), w)
            JuMP.@constraint(model, X_vec .* scal in cone(N, ext_rows, ext_cols, true))
        else
            JuMP.@variable(model, X[1:N, 1:N], PSD)
            JuMP.@constraint(model, X[1, 1] == 1)
            JuMP.@constraint(model, X[2:N, 1] .== x)
            JuMP.@constraint(model, diag(X)[2:N] .== x)
            JuMP.@constraint(model, [k in edge_idxs], X[row_idxs[k], col_idxs[k]] == 0)
        end
    else
        JuMP.@variable(model, t)
        JuMP.@variable(model, l[1:n])
        JuMP.@variable(model, u[1:length(edge_idxs)])
        JuMP.@objective(model, Min, t)
        S_vec = vcat(t, l .- 1, -l / 2, u)
        if inst.use_sparsepsd
            # the added entries are zero
            S_vec = vcat(S_vec, zeros(num_new))
            JuMP.@constraint(model, S_vec .* scal in cone(N, ext_rows, ext_cols))
        else
            S = sparse(row_idxs, col_idxs, S_vec, N, N)
            JuMP.@constraint(model, Symmetric(Matrix(S), :L) in JuMP.PSDCone())
        end
    end

    return model
end

function test_extra(inst::LovaszThetaJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    tol = cbrt(eps(T))
    c = cospi(inv(T(inst.n)))
    theta = inst.n * c / (1 + c)
    @test JuMP.objective_value(model) ≈ theta atol = tol rtol = tol
    return
end
