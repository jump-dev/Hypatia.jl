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
import SparseArrays: SparseMatrixCSC, dropzeros, sparse
import Hypatia.Cones

"""
$(TYPEDEF)

Conic model corresponding to Hypatia's primal general conic form.

    $(FUNCTIONNAME){T}(c, A, b, G, h, cones; obj_offset = zero(T))

`c`, `b` and `h` can be any real vectors. `A` and `G` can be matrices, `UniformScaling`s
such as `-I`, or linear operators such as those from LinearMaps.jl, which must have a `size`
method. By default, linear operators are converted to dense matrices.

Sizes that do not match throw a `DimensionMismatch`. NaN or infinite entries make a solve
stop with the status `NonfiniteData`, except in linear operators that are not converted.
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
        check_size(A, "A", model.p, "b", model.n)
        check_size(G, "G", model.q, "h", model.n)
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

# check that A (or G) has a row for each entry of b (or h) and a column for each entry of c
function check_size(M, M_name::String, num_rows::Int, rhs_name::String, num_cols::Int)
    M_size = (M isa UniformScaling ? (num_cols, num_cols) : size(M))
    if M_size != (num_rows, num_cols)
        throw(
            DimensionMismatch(
                "`$M_name` has size $M_size but `$rhs_name` has length $num_rows and `c` " *
                "has length $num_cols",
            ),
        )
    end
    return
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
    if q != prev_idx
        throw(
            DimensionMismatch(
                "the dimensions of the cones sum to $prev_idx but `h` has length $q",
            ),
        )
    end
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

# convert each of A and G to a Matrix if all of its entries are stored, or else to a
# SparseMatrixCSC, and a linear operator to a Matrix if use_dense. This keeps the entry types,
# since rescaling may make entries representable that T cannot represent
function convert_matrices!(model::Model, use_dense::Bool)
    to_matrix(M::UniformScaling, num_rows::Int) = sparse(M, num_rows, num_rows)
    to_matrix(M::AbstractMatrix, ::Int) = (is_dense(M) ? convert(Matrix, M) : sparse(M))
    to_matrix(M, ::Int) = (use_dense ? Matrix(M) : M)
    model.A = to_matrix(model.A, model.p)
    model.G = to_matrix(model.G, model.q)
    return model
end

# whether M is a dense matrix, or a wrapper of one such as its adjoint or a view
is_dense(M::AbstractArray) = M isa DenseArray || (parent(M) !== M && is_dense(parent(M)))
is_dense(::AbstractVector) = false # M is made from a vector, such as Diagonal

# after convert_matrices!, convert the entries of A and G to type T. A SparseMatrixCSC then stores
# no zeros, also if small entries become zero
function convert_entries!(model::Model{T}) where {T <: Real}
    convert_entries(M::Matrix) = convert(Matrix{T}, M)
    convert_entries(M::SparseMatrixCSC) = dropzeros(convert(SparseMatrixCSC{T, Int}, M))
    convert_entries(M) = M
    model.A = convert_entries(model.A)
    model.G = convert_entries(model.G)
    return model
end

# names of the data with NaN or infinite entries
function nonfinite_data(model::Model)
    names = (:c, :A, :b, :G, :h, :obj_offset)
    return filter(name -> !all_finite(getfield(model, name)), names)
end

all_finite(x::Union{Real, AbstractArray}) = all(isfinite, x)
all_finite(M) = true # the entries of a linear operator are not known

end
