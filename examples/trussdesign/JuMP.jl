#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
design of a truss bridge with the largest fundamental frequency:
    max_t,x t :
    sum(x) = 1, x ≥ 0
    sum(x_i K_i, i) - t I in S_+^n
where x_i is the share of the total volume in bar i, and K_i is the stiffness matrix of the
truss if all of the volume were in bar i

at the optimum, t is the smallest eigenvalue of the stiffness matrix, which is the square of
the fundamental angular frequency for unit masses at the free nodes and bars without mass,
in units where equal volumes give t = 1

K_i is nonzero only for the displacements of the two ends of bar i, so the matrix has the
sparsity of the truss

for a related problem, see "Semi-definite programming for topology optimization of trusses
under multiple eigenvalue constraints" (1999) by Ohsaki, Fujisawa, Katoh & Kanno
=#

using SparseArrays

struct TrussDesignJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    num_x::Int # number of columns of free nodes, between a column of supports at each end
    num_y::Int # number of nodes in each column
    # PSD cone (:psd), LMI cone (:linmatrixineq), or sparse PSD cone with the CHOLMOD or
    # chordal implementation (:cholmod, :chordal)
    formulation::Symbol
end

# stiffness matrices of bars between neighboring nodes of the unit grid, including diagonals
function truss_stiffness(num_x::Int, num_y::Int)
    @assert num_x >= 1 && num_y >= 2 # one row of nodes has no vertical stiffness
    side = 2 * num_x * num_y # horizontal and vertical displacements of the free nodes
    dofs(i, j) = 2 * ((i - 1) * num_y + j) .+ (-1:0)
    Ks = SparseMatrixCSC{Float64, Int}[]
    for i in 0:num_x, j in 1:num_y, (di, dj) in ((1, 0), (0, 1), (1, 1), (1, -1))
        (i + di >= 1 && 1 <= j + dj <= num_y) || continue
        # strain of the bar for unit displacements
        b = spzeros(side)
        i >= 1 && (b[dofs(i, j)] = -[di, dj] / (di^2 + dj^2))
        i + di <= num_x && (b[dofs(i + di, j + dj)] = [di, dj] / (di^2 + dj^2))
        push!(Ks, b * b')
    end
    return Ks * (length(Ks) / eigmin(Symmetric(Matrix(sum(Ks)))))
end

function build(inst::TrussDesignJuMP{T}) where {T <: Float64}
    @assert inst.formulation in (:psd, :linmatrixineq, :cholmod, :chordal)
    Ks = truss_stiffness(inst.num_x, inst.num_y)
    (num_bars, side) = (length(Ks), size(Ks[1], 1))
    Id = sparse(one(T) * I, side, side)

    model = JuMP.Model()
    JuMP.@variable(model, t)
    JuMP.@variable(model, x[1:num_bars] >= 0)
    JuMP.@objective(model, Max, t)
    JuMP.@constraint(model, sum(x) == 1)

    if inst.formulation == :linmatrixineq
        cone = Hypatia.LinMatrixIneqCone{T, T}([Id, Ks...])
        JuMP.@constraint(model, vcat(-t, x) in cone)
    else
        S = JuMP.@expression(model, sum(x[i] * Ks[i] for i in 1:num_bars) - t * Id)
        if inst.formulation == :psd
            JuMP.@constraint(model, Symmetric(Matrix(S)) in JuMP.PSDCone())
        else
            (row_idxs, col_idxs, S_vec) = findnz(sparse(LowerTriangular(S)))
            if inst.formulation == :chordal
                impl = Cones.PSDSparseChordal
                (row_idxs, col_idxs) = Cones.chordal_extension(side, row_idxs, col_idxs)
                # the added entries are zero
                S_vec = vcat(S_vec, zeros(length(row_idxs) - length(S_vec)))
            else
                impl = Cones.PSDSparseCholmod
            end
            rt2 = sqrt(2)
            scal = [i == j ? 1.0 : rt2 for (i, j) in zip(row_idxs, col_idxs)]
            cone = Hypatia.PosSemidefTriSparseCone{impl, T, T}
            JuMP.@constraint(model, S_vec .* scal in cone(side, row_idxs, col_idxs))
        end
    end

    # save for use in tests
    model.ext[:Ks] = Ks

    return model
end

function test_extra(inst::TrussDesignJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    # the optimal value is the smallest eigenvalue, and equal volumes are feasible
    tol = cbrt(eps(T))
    t = JuMP.objective_value(model)
    K = sum(JuMP.value.(model[:x]) .* model.ext[:Ks])
    @test t ≈ eigmin(Symmetric(Matrix(K))) atol = tol rtol = tol
    @test t >= 1 - tol
    return
end
