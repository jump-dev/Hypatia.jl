#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
maximum likelihood estimate of a sparse inverse covariance matrix (Dempster 1972):
    max_T logdet(T) - tr(S, T) :
    T in S^n(E)
where S is a sample covariance matrix and E is the pattern of a banded matrix, as for an
autoregressive model

since E is chordal and elimination in the natural order adds no fill, the logdet term has
a sparse formulation, with Z lower triangular on the pattern E:
    max_T,Z,d sum(log, d) - tr(S, T) :
    diag(Z) = d
    [T Z; Z' Diagonal(d)] in intersect(S_+^(2n), S^(2n)(F))
whose pattern F is also chordal

the optimal value has a closed form in terms of the cliques and separators of E; see e.g.
"Covariance selection for nonchordal graphs via chordal embedding" (2008) by
Dahl, Vandenberghe & Roychowdhury
=#

using SparseArrays

struct CovarianceSelectionJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    side::Int
    bandwidth::Int # number of nonzero subdiagonals of T
    use_sparsepsd::Bool # use sparse PSD cone formulation, else logdet cone
end

function build(inst::CovarianceSelectionJuMP{T}) where {T <: Float64}
    (n, w) = (inst.side, inst.bandwidth)
    @assert 1 <= w < n

    # sample covariance of 2n observations
    Y = randn(n, 2n)
    S = Symmetric(Y * Y' / (2n))

    # lower triangle pattern of T, with the diagonal first
    band = [(i, j) for j in 1:n for i in (j + 1):min(j + w, n)]
    row_idxs = vcat(1:n, first.(band))
    col_idxs = vcat(1:n, last.(band))

    model = JuMP.Model()
    JuMP.@variable(model, t[1:length(row_idxs)])
    trST = JuMP.@expression(
        model,
        sum(
            S[i, j] * t[k] * (i == j ? 1 : 2) for
            (k, (i, j)) in enumerate(zip(row_idxs, col_idxs))
        )
    )

    if inst.use_sparsepsd
        JuMP.@variable(model, d[1:n])
        JuMP.@variable(model, z[1:length(band)]) # strict lower triangle of Z
        JuMP.@variable(model, l[1:n])
        JuMP.@objective(model, Max, sum(l) - trST)
        JuMP.@constraint(model, [i in 1:n], [l[i], 1, d[i]] in MOI.ExponentialCone())

        # lower triangle of the block matrix: T, diag(Z), Diagonal(d), then rest of Z'
        M_rows = vcat(row_idxs, (n + 1):(2n), (n + 1):(2n), n .+ last.(band))
        M_cols = vcat(col_idxs, 1:n, (n + 1):(2n), first.(band))
        rt2 = sqrt(2)
        M_vec = vcat(t, d, d, z)
        scal = [i == j ? 1.0 : rt2 for (i, j) in zip(M_rows, M_cols)]
        impl = Cones.PSDSparseChordal
        cone = Hypatia.PosSemidefTriSparseCone{impl, T, T}
        JuMP.@constraint(model, M_vec .* scal in cone(2n, M_rows, M_cols))
    else
        JuMP.@variable(model, u)
        JuMP.@objective(model, Max, u - trST)
        T_mat = sparse(row_idxs, col_idxs, t, n, n)
        T_vec = JuMP.AffExpr[T_mat[i, j] for i in 1:n for j in 1:i]
        JuMP.@constraint(model, vcat(u, 1, T_vec) in MOI.LogDetConeTriangle(n))
    end

    # save for use in tests
    model.ext[:S] = S

    return model
end

function test_extra(inst::CovarianceSelectionJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    # the cliques of a banded pattern are consecutive vertices
    tol = cbrt(eps(T))
    (n, w) = (inst.side, inst.bandwidth)
    S = model.ext[:S]
    obj =
        -n - sum(logdet(S[i:(i + w), i:(i + w)]) for i in 1:(n - w)) +
        sum(logdet(S[i:(i + w - 1), i:(i + w - 1)]) for i in 2:(n - w); init = zero(T))
    @test JuMP.objective_value(model) ≈ obj atol = tol rtol = tol
    return
end
