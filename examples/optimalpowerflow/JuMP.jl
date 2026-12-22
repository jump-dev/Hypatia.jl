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
(https://github.com/power-grid-lib/pglib-opf), unmodified, under the Creative Commons
Attribution 4.0 license given in their headers
=#

struct OptimalPowerFlowJuMP{T <: Real} <: ExampleInstanceJuMP{T}
    case::String # name of the case file
    use_sparsepsd::Bool # use sparse PSD cone formulation, else dense PSD cone
end

# read the matrix assigned to a field of a MATPOWER case
function read_matpower(text::String, field::String)
    block = match(Regex("mpc\\.$field\\s*=\\s*\\[(.*?)\\];", "s"), text).captures[1]
    rows = [split(first(split(line, ('%', ';')))) for line in split(block, '\n')]
    return reduce(vcat, permutedims(parse.(Float64, r)) for r in rows if !isempty(r))
end

function build(inst::OptimalPowerFlowJuMP{T}) where {T <: Float64}
    text = read(joinpath(@__DIR__, "data", inst.case * ".m"), String)
    base = parse(Float64, match(r"mpc\.baseMVA\s*=\s*([\d.]+)", text).captures[1])
    (bus, gen, branch, gencost) = read_matpower.(text, ("bus", "gen", "branch", "gencost"))
    @assert all(gen[:, 8] .== 1) && all(branch[:, 11] .== 1) # all in service
    @assert all(iszero, gencost[:, [5, 7]]) # linear costs
    n = size(bus, 1)
    bus_idx = Dict(bus[i, 1] => i for i in 1:n)
    ends = [(bus_idx[br[1]], bus_idx[br[2]]) for br in eachrow(branch)]

    # lower triangle pattern of the network: diagonal, then connected pairs of buses
    pairs = unique(minmax(f, t) for (f, t) in ends)
    row_idxs = vcat(1:n, last.(pairs))
    col_idxs = vcat(1:n, first.(pairs))

    model = JuMP.Model()
    rt2 = sqrt(2)
    if inst.use_sparsepsd
        (row_idxs, col_idxs) = Cones.chordal_extension(n, row_idxs, col_idxs)
        # the entries of W on the extended pattern
        JuMP.@variable(model, w[1:n])
        JuMP.@variable(model, z[(n + 1):length(row_idxs)] in JuMP.ComplexPlane())
        W = Dict{Tuple{Int, Int}, Any}((i, i) => w[i] for i in 1:n)
        W_vec = JuMP.AffExpr[]
        for (k, (i, j)) in enumerate(zip(row_idxs, col_idxs))
            if i == j
                push!(W_vec, w[i])
            else
                (W[i, j], W[j, i]) = (z[k], conj(z[k]))
                push!(W_vec, rt2 * real(z[k]), rt2 * imag(z[k]))
            end
        end
        impl = Cones.PSDSparseChordal
        cone = Hypatia.PosSemidefTriSparseCone{impl, T, Complex{T}}
        JuMP.@constraint(model, W_vec in cone(n, row_idxs, col_idxs, true))
    else
        JuMP.@variable(model, W[1:n, 1:n], Hermitian)
        # svec of the upper triangle
        W_vec = JuMP.AffExpr[]
        for j in 1:n, i in 1:j
            if i == j
                push!(W_vec, real(W[i, i]))
            else
                push!(W_vec, rt2 * real(W[i, j]), rt2 * imag(W[i, j]))
            end
        end
        JuMP.@constraint(model, W_vec in Hypatia.PosSemidefTriCone{T, Complex{T}}(n^2))
    end

    ng = size(gen, 1)
    JuMP.@variable(model, gen[g, 10] / base <= pg[g in 1:ng] <= gen[g, 9] / base)
    JuMP.@variable(model, gen[g, 5] / base <= qg[g in 1:ng] <= gen[g, 4] / base)
    # the cost divided by the power base, which keeps the objective well scaled
    JuMP.@objective(model, Min, dot(gencost[:, 6], pg))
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
        mismatch[i] -= pg[g] + im * qg[g]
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
        mismatch[f] += S_from
        mismatch[t] += S_to

        for S in (S_from, S_to)
            JuMP.@constraint(
                model,
                [rate / base, real(S), imag(S)] in JuMP.SecondOrderCone()
            )
        end
        JuMP.@constraint(model, tand(angmin) * real(W[f, t]) <= imag(W[f, t]))
        JuMP.@constraint(model, imag(W[f, t]) <= tand(angmax) * real(W[f, t]))
    end
    JuMP.@constraint(model, real.(mismatch) .== 0)
    JuMP.@constraint(model, imag.(mismatch) .== 0)

    return model
end

function test_extra(inst::OptimalPowerFlowJuMP{T}, model::JuMP.Model) where {T}
    stat = JuMP.termination_status(model)
    @test stat == MOI.OPTIMAL
    (stat == MOI.OPTIMAL) || return

    # AC optimal values from the library's baseline results, which the relaxation
    # attains for the 14 bus case and bounds within 5.22% for the 5 bus case
    (ac_obj, expected) =
        Dict("pglib_case5_pjm" => (17552.0, 0.0522), "pglib_case14_ieee" => (2178.1, 0.0))[inst.case]
    base = 100.0 # baseMVA of these cases
    gap = 1 - base * JuMP.objective_value(model) / ac_obj
    @test gap ≈ expected atol = 1e-4
    return
end
