#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
semidefinite relaxation of the maximum cut problem on a graph with Laplacian L
(Goemans & Williamson 1995), exploiting the sparsity of the graph:
(1) max_X tr(L, X) / 4 :
    diag(X) = 1
    X in proj_E(S_+^n)
(2) its dual, min_y sum(y) :
    Diagonal(y) - L / 4 in intersect(S_+^n, S^n(E))
where E is a chordal extension of the sparsity pattern of L

the graph has unit weights, and is one of:
- a square grid on a torus, with odd side; it is vertex-transitive, so a multiple of the
all-ones vector is optimal for y, and the optimal value is n / 4 times the largest eigenvalue
of L, which is 4 (1 + cos(pi / side))
- a graph from the SuiteSparse Matrix Collection (https://sparse.tamu.edu), under the Creative
Commons Attribution 4.0 license, in the Matrix Market format; can_292 is a structural mesh
=#

import DelimitedFiles
using SparseArrays

struct MaxCutJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    graph::Union{Int, String} # side of the torus grid, or name of the graph file
    use_completable::Bool # solve problem (1) above, else solve problem (2)
    use_sparsepsd::Bool # use sparse PSD cone formulation, else dense PSD cone
end

# lower triangle of the adjacency matrix of a square grid on a torus
function lower_adjacency(side::Int)
    @assert side >= 3 && isodd(side)
    cycle = spdiagm(side, side, -1 => ones(side - 1), 1 - side => ones(1))
    Id = sparse(1.0I, side, side)
    return kron(Id, cycle) + kron(cycle, Id)
end

# lower triangle of the adjacency matrix of a graph file without weights, which lists only
# the lower triangle and may include diagonal entries
function lower_adjacency(name::String)
    file = joinpath(@__DIR__, "data", name * ".mtx")
    @assert startswith(readline(file), "%%MatrixMarket matrix coordinate pattern symmetric")
    entries = DelimitedFiles.readdlm(file, comments = true, comment_char = '%')
    n = entries[1, 1] # the first row has the dimensions
    (row_idxs, col_idxs) = (Int.(entries[2:end, k]) for k in 1:2)
    return tril(sparse(row_idxs, col_idxs, 1.0, n, n), -1)
end

function build(inst::MaxCutJuMP{T}) where {T <: Float64}
    A = lower_adjacency(inst.graph)
    n = size(A, 1)
    L = Diagonal(vec(sum(A, dims = 1)) + vec(sum(A, dims = 2))) - A - A'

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

    return model
end

function test_extra(inst::MaxCutJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    tol = eps(T)^0.2
    obj = if inst.graph isa Int
        inst.graph^2 * (1 + cospi(inv(T(inst.graph))))
    else
        # optimal values of the relaxation, from bounds given by feasible points
        Dict("can_292" => 853.8529)[inst.graph]
    end
    @test JuMP.objective_value(model) ≈ obj atol = tol rtol = tol
    return
end
