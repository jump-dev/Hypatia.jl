#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
Conic models and utilities.
"""
module Models

using DocStringExtensions
using LinearAlgebra
import Hypatia.Cones

"""
$(TYPEDEF)

Conic model corresponding to Hypatia's primal general conic form.

    $(FUNCTIONNAME){T}(c, A, b, G, h, cones; obj_offset = zero(T))

`c`, `b` and `h` can be any real vectors. `A` and `G` can be matrices, `UniformScaling`s
such as `-I`, or linear operators such as those from LinearMaps.jl. The default system
solver converts both to dense matrices.
"""
mutable struct Model{T <: Real}
    n::Int
    p::Int
    q::Int
    obj_offset::T
    c::Vector{T}
    A::Any
    b::Vector{T}
    G::Any
    h::Vector{T}
    cones::Vector{Cones.Cone{T}}
    cone_idxs::Vector{UnitRange{Int}}
    nu::T

    function Model{T}(
        c::AbstractVector{<:Real},
        A,
        b::AbstractVector{<:Real},
        G,
        h::AbstractVector{<:Real},
        cones::Vector{<:Cones.Cone{T}};
        obj_offset::Real = zero(T),
    ) where {T <: Real}
        model = new{T}()

        model.n = length(c)
        model.p = length(b)
        model.q = length(h)
        model.obj_offset = obj_offset
        model.c = c
        model.A = A
        model.b = b
        model.G = G
        model.h = h
        model.cones = copy_repeated(cones)
        model.cone_idxs = build_cone_idxs(model.q, model.cones)
        model.nu = isempty(cones) ? zero(T) : sum(Cones.get_nu, cones)

        return model
    end
end

# cones store the state of their oracles, so each block needs its own cone object
function copy_repeated(cones::Vector{<:Cones.Cone{T}}) where {T <: Real}
    seen = Base.IdSet{Cones.Cone{T}}()
    return Cones.Cone{T}[k in seen ? deepcopy(k) : (push!(seen, k); k) for k in cones]
end

function build_cone_idxs(q::Int, cones::Vector{Cones.Cone{T}}) where {T <: Real}
    cone_idxs = Vector{UnitRange{Int}}(undef, length(cones))
    prev_idx = 0
    for (k, cone) in enumerate(cones)
        dim = Cones.dimension(cone)
        cone_idxs[k] = (prev_idx + 1):(prev_idx + dim)
        prev_idx += dim
    end
    @assert q == prev_idx
    return cone_idxs
end

get_cone_idxs(model::Model) = model.cone_idxs

counted(n::Integer, noun::String) = "$n $noun$(n == 1 ? "" : "s")"

function describe_size(model::Model)
    num_cones = length(model.cones)
    return "$(counted(model.n, "variable")), " *
           "$(counted(model.p, "equality constraint")) and $(counted(num_cones, "cone"))"
end

function Base.show(io::IO, model::Model)
    return print(io, typeof(model), " with ", describe_size(model))
end

# convert UniformScaling A and G to diagonal matrices, which have a size, and other linear
# operators to dense matrices if use_dense
function convert_operators!(model::Model{T}, use_dense::Bool) where {T <: Real}
    function to_matrix(M::UniformScaling{S}, num_rows::Int) where {S}
        @assert num_rows == model.n
        # keep a wider type than T, since rescaling may make the entries representable
        return Diagonal(fill(promote_type(T, S)(M.λ), num_rows))
    end
    to_matrix(M::AbstractMatrix, ::Int) = M
    to_matrix(M, ::Int) = (use_dense ? Matrix(M) : M)
    model.A = to_matrix(model.A, model.p)
    model.G = to_matrix(model.G, model.q)
    return model
end

# convert the entries of A and G matrices to type T, and the matrices to dense if use_dense
function convert_matrices!(model::Model{T}, use_dense::Bool) where {T <: Real}
    matrix_type = (use_dense ? Matrix{T} : AbstractMatrix{T})
    convert_matrix(M::AbstractMatrix) = convert(matrix_type, M)
    convert_matrix(M) = M
    model.A = convert_matrix(model.A)
    model.G = convert_matrix(model.G)
    return model
end

end
