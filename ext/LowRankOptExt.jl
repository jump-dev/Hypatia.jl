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

# the coordinates of the rows of P in an orthonormal basis of their span, which replace P in
# P' * Diagonal(y) * P ⪰ 0, since that matrix is always singular if P has dependent columns
function _row_coordinates(P::Matrix{T}) where {T <: Real}
    F = qr(P', ColumnNorm())
    R_diag = abs.(diag(F.R))
    r = count(>(maximum(size(P)) * eps(T) * R_diag[1]), R_diag)
    return Matrix(F.R[1:r, invperm(F.p)]')
end

function Hypatia.cone_from_moi(
    ::Type{T},
    cone::Union{_PrimalRankOnePSD, _DualRankOnePSD},
) where {T <: Real}
    return Hypatia.cone_from_moi(
        T,
        Hypatia.WSOSInterpNonnegativeCone{T, T}(
            length(cone.vectors),
            [_row_coordinates(reduce(vcat, [v.matrix.factor' for v in cone.vectors]))],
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
