#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
semidefinite relaxation of the maximum cut problem on a graph with weighted Laplacian L
(Goemans & Williamson 1995), exploiting the sparsity of the graph:
(1) max_X tr(L, X) / 4 :
    diag(X) = 1
    X in proj_E(S_+^n)
(2) its dual, min_y sum(y) :
    Diagonal(y) - L / 4 in intersect(S_+^n, S^n(E))
where E is a chordal extension of the sparsity pattern of L

the graph is a square grid with random nonnegative weights, which is bipartite, so the
relaxation is exact and the optimal value is the total weight
=#

using SparseArrays

struct MaxCutJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    side::Int # number of vertices along each side of the grid
    use_completable::Bool # solve problem (1) above, else solve problem (2)
    use_sparsepsd::Bool # use sparse PSD cone formulation, else dense PSD cone
end

function build(inst::MaxCutJuMP{T}) where {T <: Float64}
    side = inst.side
    @assert side >= 2
    n = side^2

    # lower triangle of the weighted adjacency matrix of the grid
    path = spdiagm(side, side, -1 => ones(side - 1))
    Id = sparse(1.0I, side, side)
    (edge_rows, edge_cols, _) = findnz(kron(Id, path) + kron(path, Id))
    weights = rand(length(edge_rows))
    W = sparse(edge_rows, edge_cols, weights, n, n)
    W += W'
    L = Diagonal(vec(sum(W, dims = 2))) - W

    model = JuMP.Model()

    if inst.use_sparsepsd
        (row_idxs, col_idxs, _) = findnz(tril(L))
        (row_idxs, col_idxs) = Cones.chordal_extension(n, row_idxs, col_idxs)
        rt2 = sqrt(2)
        scal = [i == j ? 1.0 : rt2 for (i, j) in zip(row_idxs, col_idxs)]
        impl = Cones.PSDSparseChordal
        cone = Hypatia.PosSemidefTriSparseCone{impl, T, T}
    end

    if inst.use_completable
        if inst.use_sparsepsd
            # the entries of X on the extended pattern
            JuMP.@variable(model, X[1:length(row_idxs)])
            JuMP.@objective(
                model,
                Max,
                sum(
                    L[i, j] * X[k] * (i == j ? 1 : 2) for
                    (k, (i, j)) in enumerate(zip(row_idxs, col_idxs))
                ) / 4
            )
            JuMP.@constraint(model, X[row_idxs .== col_idxs] .== 1)
            JuMP.@constraint(model, X .* scal in cone(n, row_idxs, col_idxs, true))
        else
            JuMP.@variable(model, X[1:n, 1:n], PSD)
            JuMP.@objective(model, Max, dot(L, X) / 4)
            JuMP.@constraint(model, diag(X) .== 1)
        end
    else
        JuMP.@variable(model, y[1:n])
        JuMP.@objective(model, Min, sum(y))
        S = Diagonal(y) - L / 4
        if inst.use_sparsepsd
            S_vec = [S[i, j] for (i, j) in zip(row_idxs, col_idxs)]
            JuMP.@constraint(model, S_vec .* scal in cone(n, row_idxs, col_idxs))
        else
            JuMP.@constraint(model, Symmetric(Matrix(S)) in JuMP.PSDCone())
        end
    end

    # save for use in tests
    model.ext[:total_weight] = sum(weights)

    return model
end

function test_extra(inst::MaxCutJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    tol = eps(T)^0.2
    total = model.ext[:total_weight]
    @test JuMP.objective_value(model) ≈ total atol = tol rtol = tol
    return
end
