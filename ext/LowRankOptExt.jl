#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
rank-one positive semidefinite constraints from LowRankOpt, solved as
interpolant-basis nonnegativity cones
=#

module LowRankOptExt

using LinearAlgebra
import Hypatia
import Hypatia: MOI, VAF
import LowRankOpt as LRO

const _PrimalRankOnePSD{T <: Real, F <: AbstractVector{T}} = LRO.SetDotProducts{
    LRO.WITHOUT_SET,
    MOI.PositiveSemidefiniteConeTriangle,
    LRO.TriangleVectorization{T, LRO.Factorization{T, F, LRO.One{T}}},
}

const _DualRankOnePSD{T <: Real, F <: AbstractVector{T}} = LRO.LinearCombinationInSet{
    LRO.WITHOUT_SET,
    MOI.PositiveSemidefiniteConeTriangle,
    LRO.TriangleVectorization{T, LRO.Factorization{T, F, LRO.One{T}}},
}

# the matrix with the vectors of the set as rows; if there are fewer vectors than the side
# dimension, P' * Diagonal(y) * P is always singular, so use the coordinates of the rows in an
# orthonormal basis of their span, which define the same set
function _factor_matrix(vectors::Vector, ::Type{T}) where {T <: Real}
    P = Matrix{T}(reduce(vcat, [v.matrix.factor' for v in vectors]))
    return size(P, 1) < size(P, 2) ? Matrix(qr!(Matrix(P')).R') : P
end

function Hypatia.cone_from_moi(
    ::Type{T},
    cone::Union{_PrimalRankOnePSD, _DualRankOnePSD},
) where {T <: Real}
    return Hypatia.cone_from_moi(
        T,
        Hypatia.WSOSInterpNonnegativeCone{T, T}(
            length(cone.vectors),
            [_factor_matrix(cone.vectors, T)],
            cone isa _DualRankOnePSD,
        ),
    )
end

const _RankOnePSD{T} = Union{_PrimalRankOnePSD{T}, _DualRankOnePSD{T}}

# as for the cones in Hypatia.SupportedCone
function MOI.supports_constraint(
    ::Hypatia.Optimizer{T},
    ::Type{VAF{T}},
    ::Type{<:_RankOnePSD{T}},
) where {T <: Real}
    return true
end

function MOI.modify(
    opt::Hypatia.Optimizer{T},
    ci::MOI.ConstraintIndex{VAF{T}, <:_RankOnePSD{T}},
    chg::MOI.VectorConstantChange{T},
) where {T}
    Hypatia.Solvers.modify_h(opt.solver, opt.moi_cone_idxs[ci.value], chg.new_constant)
    return
end

function MOI.get(
    opt::Hypatia.Optimizer{T},
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{VAF{T}, <:_RankOnePSD{T}},
) where {T}
    MOI.check_result_index_bounds(opt, attr)
    return opt.solver.result.z[opt.moi_cone_idxs[ci.value]]
end

function MOI.get(
    opt::Hypatia.Optimizer{T},
    attr::MOI.ConstraintPrimal,
    ci::MOI.ConstraintIndex{VAF{T}, <:_RankOnePSD{T}},
) where {T}
    MOI.check_result_index_bounds(opt, attr)
    return opt.solver.result.s[opt.moi_cone_idxs[ci.value]]
end

end
