#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Real symmetric doubly nonnegative cone (intersection of nonnegative and positive
semidefinite cones) of dimension `dim` in svec format.

    $(FUNCTIONNAME){T}(dim::Int; use_dual::Bool = false)
"""
mutable struct DoublyNonnegativeTri{T <: Real} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int
    side::Int
    rt2::T

    point::Vector{T}
    dual_point::Vector{T}
    grad::Vector{T}
    dder3::Vector{T}
    vec1::Vector{T}
    vec2::Vector{T}
    feas_updated::Bool
    grad_updated::Bool
    hess_updated::Bool
    inv_hess_updated::Bool
    hess_fact_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    hess_fact::Factorization{T}

    mat::Matrix{T}
    mat2::Matrix{T} # TODO rename to imply mutates fact_mat
    mat3::Matrix{T}
    mat4::Matrix{T} # TODO could remove if we factorize mat instead of mat2, currently mat is not used in any other oracles
    offdiag_idxs::Vector{Int}
    inv_mat::Matrix{T}
    inv_vec::Vector{T}
    fact_mat::Cholesky{T, Matrix{T}}

    function DoublyNonnegativeTri{T}(dim::Int; use_dual::Bool = false) where {T <: Real}
        @assert dim >= 1
        cone = new{T}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        cone.rt2 = sqrt(T(2))
        cone.side = side = svec_side(dim)
        cone.offdiag_idxs = vcat([svec_length(i - 1) .+ (1:(i - 1)) for i in 2:side]...)
        return cone
    end
end

function reset_data(cone::DoublyNonnegativeTri)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated = cone.inv_hess_updated = cone.hess_fact_updated = false
    )
end

function setup_extra_data!(cone::DoublyNonnegativeTri{T}) where {T <: Real}
    cone.mat = zeros(T, cone.side, cone.side)
    cone.mat2 = zero(cone.mat)
    cone.mat3 = zero(cone.mat)
    cone.mat4 = zero(cone.mat)
    cone.inv_mat = zero(cone.mat)
    cone.inv_vec = zeros(T, length(cone.offdiag_idxs))
    return
end

get_nu(cone::DoublyNonnegativeTri) = cone.dim

function set_initial_point!(arr::AbstractVector{T}, cone::DoublyNonnegativeTri{T}) where {T}
    side = cone.side

    if side == 1
        on_diag = off_diag = one(T)
    else
        # By symmetry the center s = -grad(s) is the matrix b((1 + t)I + 11') for scalars
        # b, t > 0, whose inverse is explicit. Eliminating b from the two equations leaves
        # f(t) = t^3 + (side + 4)t^2 + (3side + 1)t - 2 = 0, with off_diag = sqrt(2) b =
        # sqrt(1 - 2 / ((1 + t)(side + 1 + t))) and on_diag = (2 + t)b. The function f is
        # increasing and convex for t > 0 and positive at 2 / (3side + 1), so Newton's
        # method decreases monotonically from there to its unique positive root. Stop
        # at the first iterate that does not decrease (reached in rounding error).
        n = T(side)
        a = n + 4
        d = 3n + 1
        t = 2 / d
        while true
            next = (2 + t^2 * (a + 2t)) / (d + t * (2a + 3t))
            next < t || break
            t = next
        end
        off_diag = sqrt(1 - 2 / ((1 + t) * (n + 1 + t)))
        on_diag = (2 + t) * off_diag / cone.rt2
    end

    arr .= off_diag
    k = 1
    @inbounds for i in 1:(cone.side)
        arr[k] = on_diag
        k += i + 1
    end

    return arr
end

function update_feas(cone::DoublyNonnegativeTri{T}) where {T}
    @assert !cone.feas_updated

    if all(>(eps(T)), cone.point)
        svec_to_smat!(cone.mat, cone.point, cone.rt2)
        copyto!(cone.mat2, cone.mat)
        cone.fact_mat = cholesky!(Symmetric(cone.mat2, :U), check = false)
        cone.is_feas = isposdef(cone.fact_mat)
    else
        cone.is_feas = false
    end

    cone.feas_updated = true
    return cone.is_feas
end

function update_grad(cone::DoublyNonnegativeTri)
    @assert cone.is_feas

    inv_fact!(cone.inv_mat, cone.fact_mat)
    smat_to_svec!(cone.grad, cone.inv_mat, cone.rt2)
    cone.grad .*= -1
    @. @views cone.inv_vec = inv(cone.point[cone.offdiag_idxs])
    @. cone.grad[cone.offdiag_idxs] -= cone.inv_vec

    cone.grad_updated = true
    return cone.grad
end

function update_hess(cone::DoublyNonnegativeTri)
    @assert cone.grad_updated
    isdefined(cone, :hess) || alloc_hess!(cone)
    H = cone.hess.data

    copytri!(cone.inv_mat, 'U')
    symm_kron!(H, cone.inv_mat, cone.rt2)
    for (inv_od, idx) in zip(cone.inv_vec, cone.offdiag_idxs)
        H[idx, idx] += abs2(inv_od)
    end

    cone.hess_updated = true
    return cone.hess
end

function hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::DoublyNonnegativeTri,
)
    @assert is_feas(cone)

    @inbounds for i in 1:size(arr, 2)
        svec_to_smat!(cone.mat3, view(arr, :, i), cone.rt2)
        copytri!(cone.mat3, 'U')
        rdiv!(cone.mat3, cone.fact_mat)
        ldiv!(cone.fact_mat, cone.mat3)
        # reading only one triangle turns the skew part of the rounding error into an
        # error up to cond(X) times larger in the local norm
        hermitianpart!(cone.mat3)
        smat_to_svec!(view(prod, :, i), cone.mat3, cone.rt2)
    end
    offdiags = cone.offdiag_idxs
    @views s_off = cone.point[offdiags]
    @. @views prod[offdiags, :] += arr[offdiags, :] / s_off / s_off

    return prod
end

function dder3(cone::DoublyNonnegativeTri, dir::AbstractVector)
    @assert cone.grad_updated

    S = copytri!(svec_to_smat!(cone.mat4, dir, cone.rt2), 'U')
    ldiv!(cone.fact_mat, S)
    rdiv!(S, cone.fact_mat.U)
    mul!(cone.mat3, S, S') # TODO use outer prod function
    smat_to_svec!(cone.dder3, cone.mat3, cone.rt2)
    offdiags = cone.offdiag_idxs
    @views s_off = cone.point[offdiags]
    @. @views cone.dder3[offdiags] += abs2(dir[offdiags] / s_off) / s_off

    return cone.dder3
end

function pretty_name(cone::DoublyNonnegativeTri)
    return (use_dual_barrier(cone) ? "dual " : "") * "doubly nonnegative"
end
