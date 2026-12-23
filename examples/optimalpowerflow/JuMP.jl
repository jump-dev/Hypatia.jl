#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
semidefinite relaxation of the AC optimal power flow problem (Bai et al. 2008, Lavaei &
Low 2012), in the Hermitian matrix W = V V' of the complex bus voltages V, keeping only
the entries of W on the sparsity pattern of the network:
    min cost of generation :
    power balance at each bus
    voltage magnitude, generation, branch flow and angle difference limits
    W in proj_E(S_+^n)

the sparse formulation only has variables for the entries of a chordal extension of the
pattern, as in "Reduced-complexity semidefinite relaxations of optimal power flow
problems" (2014) by Andersen, Hansson & Vandenberghe

the case files are in the MATPOWER format, from version 23.07 of the Power Grid Library
(https://github.com/power-grid-lib/pglib-opf), under the Creative Commons Attribution 4.0
license given in their headers; case5_pjm_modified is a modification for testing

only cases with all equipment in service, linear costs, different lower and upper voltage
limits at every bus, and a flow limit and angle difference limits on every branch are
supported
=#

import DelimitedFiles
using SparseArrays

struct OptimalPowerFlowJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    case::String # name of the case file
    use_sparsepsd::Bool # use sparse PSD cone formulation, else dense PSD cone
end

# read the matrix assigned to a field of a MATPOWER case, with one row on each line
function read_matpower(text::String, field::String)
    block = match(Regex("mpc\\.$field\\s*=\\s*\\[(.*?)\\];", "s"), text).captures[1]
    rows = IOBuffer(replace(block, ';' => ""))
    return DelimitedFiles.readdlm(rows, Float64, comments = true, comment_char = '%')
end

function build(inst::OptimalPowerFlowJuMP{T}) where {T <: Float64}
    text = read(joinpath(@__DIR__, "data", inst.case * ".m"), String)
    base = parse(Float64, match(r"mpc\.baseMVA\s*=\s*([\d.]+)", text).captures[1])
    (bus, gen, branch, gencost) = read_matpower.(text, ("bus", "gen", "branch", "gencost"))
    (n, ng) = (size(bus, 1), size(gen, 1))
    # all in service
    @assert all(bus[:, 2] .!= 4) && all(gen[:, 8] .== 1) && all(branch[:, 11] .== 1)
    @assert all(bus[:, 13] .< bus[:, 12]) # voltage limits
    # a linear cost for each generator, as a polynomial with three coefficients
    @assert size(gencost, 1) == ng && all(gencost[:, 1] .== 2) && all(gencost[:, 4] .== 3)
    @assert all(iszero, gencost[:, [5, 7]]) && any(!iszero, gencost[:, 6])
    # a rate of zero would mean no limit, and the constraints on the angles below need
    # limits between -90 and 90 degrees
    @assert all(branch[:, 6] .> 0)
    @assert all(-90 .< branch[:, 12] .< branch[:, 13] .< 90)
    bus_idx = Dict(bus[i, 1] => i for i in 1:n)
    ends = [(bus_idx[br[1]], bus_idx[br[2]]) for br in eachrow(branch)]

    # lower triangle pattern of the network: diagonal, then connected pairs of buses
    pairs = unique(minmax(f, t) for (f, t) in ends)
    row_idxs = vcat(1:n, last.(pairs))
    col_idxs = vcat(1:n, first.(pairs))

    model = JuMP.Model()
    if inst.use_sparsepsd
        (row_idxs, col_idxs) = Cones.chordal_extension(n, row_idxs, col_idxs)
        # the diagonal of W, then the other entries on the extended pattern
        JuMP.@variable(model, w[1:n])
        JuMP.@variable(model, z[1:(length(row_idxs) - n)] in JuMP.ComplexPlane())
        W = Hermitian(sparse(row_idxs, col_idxs, vcat(w, z)), :L)
        W_vec = vcat(w, [sqrt(2) * part(z_k) for z_k in z for part in (real, imag)])
        impl = Cones.PSDSparseChordal
        cone = Hypatia.PosSemidefTriSparseCone{impl, T, Complex{T}}
        JuMP.@constraint(model, W_vec in cone(n, row_idxs, col_idxs, true))
    else
        JuMP.@variable(model, W[1:n, 1:n] in JuMP.HermitianPSDCone())
    end

    JuMP.@variable(model, gen[g, 10] / base <= pg[g in 1:ng] <= gen[g, 9] / base)
    JuMP.@variable(model, gen[g, 5] / base <= qg[g in 1:ng] <= gen[g, 4] / base)
    # fix variables with equal bounds, since opposite inequalities have no strict interior
    for v in filter(v -> JuMP.lower_bound(v) == JuMP.upper_bound(v), vcat(pg, qg))
        JuMP.fix(v, JuMP.lower_bound(v), force = true)
    end
    # costs relative to the largest one, which keeps the objective well scaled
    max_cost = maximum(abs, gencost[:, 6])
    JuMP.@objective(model, Min, dot(gencost[:, 6] / max_cost, pg))
    JuMP.@constraint(model, [i in 1:n], bus[i, 13]^2 <= real(W[i, i]) <= bus[i, 12]^2)

    # power injected at each bus, less generation and plus load and shunt consumption
    mismatch = [
        JuMP.@expression(
            model,
            complex(bus[i, 3], bus[i, 4]) / base +
            complex(bus[i, 5], -bus[i, 6]) / base * real(W[i, i])
        ) for i in 1:n
    ]
    for g in 1:ng
        i = bus_idx[gen[g, 1]]
        JuMP.add_to_expression!(mismatch[i], -1, pg[g])
        JuMP.add_to_expression!(mismatch[i], -im, qg[g])
    end

    for ((f, t), br) in zip(ends, eachrow(branch))
        (r, x, charge, rate, ratio, shift, angmin, angmax) = br[[3, 4, 5, 6, 9, 10, 12, 13]]
        # admittance matrix of the branch, with an ideal transformer at the from end
        y = inv(complex(r, x))
        tap = (iszero(ratio) ? 1.0 : ratio) * cis(deg2rad(shift))
        ytt = y + im * charge / 2
        yff = ytt / abs2(tap)
        yft = -y / conj(tap)
        ytf = -y / tap
        # complex power flowing into the branch at each end
        S_from = conj(yff) * real(W[f, f]) + conj(yft) * W[f, t]
        S_to = conj(ytt) * real(W[t, t]) + conj(ytf) * W[t, f]
        JuMP.add_to_expression!(mismatch[f], S_from)
        JuMP.add_to_expression!(mismatch[t], S_to)
        for S in (S_from, S_to)
            JuMP.@constraint(
                model,
                [rate / base, real(S), imag(S)] in JuMP.SecondOrderCone()
            )
        end
        JuMP.@constraint(model, tand(angmin) * real(W[f, t]) <= imag(W[f, t]))
        JuMP.@constraint(model, imag(W[f, t]) <= tand(angmax) * real(W[f, t]))
    end
    JuMP.@constraint(model, mismatch .== 0)

    model.ext[:cost_unit] = base * max_cost # save for use in tests

    return model
end

function test_extra(inst::OptimalPowerFlowJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    # in dollars per hour
    obj = model.ext[:cost_unit] * JuMP.objective_value(model)
    # optimal values of the relaxation, from separate models
    opt_vals = Dict(
        "pglib_opf_case5_pjm" => 16635.78,
        "pglib_opf_case14_ieee" => 2178.08,
        "case5_pjm_modified" => 21332.33,
    )
    if haskey(opt_vals, inst.case)
        @test obj ≈ opt_vals[inst.case] rtol = 1e-5
    end
    # costs of solutions of the AC problem from the library's BASELINE.md, to five digits; the
    # relaxation bounds them from below, and is close for these cases
    ac_costs = Dict(
        "pglib_opf_case39_epri" => 1.3842e5,
        "pglib_opf_case57_ieee" => 3.7589e4,
        "pglib_opf_case118_ieee" => 9.7214e4,
    )
    if haskey(ac_costs, inst.case)
        @test 0.999 < obj / ac_costs[inst.case] < 1.0001
    end
    return
end
