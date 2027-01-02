#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

"""
$(TYPEDEF)

Epigraph of matrix relative entropy cone of dimension `dim` in svec format.

    $(FUNCTIONNAME){T, R}(dim::Int; use_dual::Bool = false)
"""
mutable struct EpiTrRelEntropyTri{T <: Real, R <: RealOrComplex{T}} <: Cone{T}
    use_dual_barrier::Bool
    dim::Int
    d::Int
    is_complex::Bool

    point::Vector{T}
    dual_point::Vector{T}
    grad::Vector{T}
    dder3::Vector{T}
    vec1::Vector{T}
    vec2::Vector{T}
    feas_updated::Bool
    grad_updated::Bool
    hess_updated::Bool
    hess_aux_updated::Bool
    inv_hess_updated::Bool
    hess_fact_updated::Bool
    dder3_aux_updated::Bool
    is_feas::Bool
    hess::Symmetric{T, Matrix{T}}
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    hess_fact::Factorization{T}

    rt2::T
    vw_dim::Int
    V_idxs::UnitRange{Int}
    W_idxs::UnitRange{Int}
    V::Matrix{R}
    W::Matrix{R}
    V_fact::Eigen{R, T, Matrix{R}, Vector{T}}
    W_fact::Eigen{R, T, Matrix{R}, Vector{T}}
    Vi::Matrix{R}
    Wi::Matrix{R}
    W_sim::Matrix{R}
    V_λ_log::Vector{T}
    W_λ_log::Vector{T}
    V_log::Matrix{R}
    W_log::Matrix{R}
    WV_log::Matrix{R}
    z::T
    Δ2_V::Matrix{T}
    Δ2_W::Matrix{T}
    Δ3_V::Array{T, 3}
    Δ3_W::Array{T, 3}
    dzdV::Vector{T}
    dzdW::Vector{T}
    d2zdV2::Matrix{T}
    d2zdW2::Matrix{T}
    d2zdVW::Matrix{T}
    tempvec::Vector{T}
    mat::Matrix{R}
    mat2::Matrix{R}
    mat3::Matrix{R}
    mat4::Matrix{R}
    Wsim_Δ3::Array{R, 3}
    V_dir_sim::Matrix{R}
    W_dir_sim::Matrix{R}
    VW_dir_sim::Matrix{R}
    diff_dot_V_VV::Matrix{R}
    diff_dot_V_VW::Matrix{R}
    diff_dot_W_WW::Matrix{R}
    Vvd::Vector{T}
    Wwd::Vector{T}
    VWwd::Vector{T}
    VWvd::Vector{T}
    rtD::Vector{T}
    K::Matrix{T}
    fact_dzdV::Vector{T}
    fact_dzdW::Vector{T}

    function EpiTrRelEntropyTri{T, R}(
        dim::Int;
        use_dual::Bool = false,
    ) where {T <: Real, R <: RealOrComplex{T}}
        @assert dim > 2
        @assert isodd(dim)
        cone = new{T, R}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        cone.is_complex = (R <: Complex)
        cone.vw_dim = div(dim - 1, 2)
        cone.d = svec_side(R, cone.vw_dim)
        return cone
    end
end

function reset_data(cone::EpiTrRelEntropyTri)
    return (
        cone.feas_updated =
            cone.grad_updated =
                cone.hess_updated =
                    cone.hess_aux_updated =
                        cone.inv_hess_updated =
                            cone.hess_fact_updated = cone.dder3_aux_updated = false
    )
end

function setup_extra_data!(
    cone::EpiTrRelEntropyTri{T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    vw_dim = cone.vw_dim
    d = cone.d
    cone.rt2 = sqrt(T(2))
    cone.V_idxs = 2:(vw_dim + 1)
    cone.W_idxs = (vw_dim + 2):(cone.dim)
    cone.V = zeros(R, d, d)
    cone.W = zeros(R, d, d)
    cone.Vi = zeros(R, d, d)
    cone.Wi = zeros(R, d, d)
    cone.W_sim = zeros(R, d, d)
    cone.V_λ_log = zeros(T, d)
    cone.W_λ_log = zeros(T, d)
    cone.V_log = zeros(R, d, d)
    cone.W_log = zeros(R, d, d)
    cone.WV_log = zeros(R, d, d)
    cone.Δ2_V = zeros(T, d, d)
    cone.Δ2_W = zeros(T, d, d)
    cone.Δ3_V = zeros(T, d, d, d)
    cone.Δ3_W = zeros(T, d, d, d)
    cone.dzdV = zeros(T, vw_dim)
    cone.dzdW = zeros(T, vw_dim)
    cone.d2zdV2 = zeros(T, vw_dim, vw_dim)
    cone.d2zdW2 = zeros(T, vw_dim, vw_dim)
    cone.d2zdVW = zeros(T, vw_dim, vw_dim)
    cone.tempvec = zeros(T, vw_dim)
    cone.mat = zeros(R, d, d)
    cone.mat2 = zeros(R, d, d)
    cone.mat3 = zeros(R, d, d)
    cone.mat4 = zeros(R, d, d)
    cone.Wsim_Δ3 = zeros(R, d, d, d)
    cone.V_dir_sim = zeros(R, d, d)
    cone.W_dir_sim = zeros(R, d, d)
    cone.VW_dir_sim = zeros(R, d, d)
    cone.diff_dot_V_VV = zeros(R, d, d)
    cone.diff_dot_V_VW = zeros(R, d, d)
    cone.diff_dot_W_WW = zeros(R, d, d)
    cone.Vvd = zeros(T, vw_dim)
    cone.Wwd = zeros(T, vw_dim)
    cone.VWwd = zeros(T, vw_dim)
    cone.VWvd = zeros(T, vw_dim)
    return
end

get_nu(cone::EpiTrRelEntropyTri) = 2 * cone.d + 1

function set_initial_point!(
    arr::AbstractVector{T},
    cone::EpiTrRelEntropyTri{T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    incr = (cone.is_complex ? 2 : 1)
    arr .= 0
    # at the initial point V and W are diagonal, equivalent to epirelentropy
    (arr[1], v, w) = get_central_ray_epirelentropy(T(cone.d))
    k = 1
    for i in 1:(cone.d)
        arr[1 + k] = v
        arr[cone.vw_dim + 1 + k] = w
        k += incr * i + 1
    end
    return arr
end

function update_feas(
    cone::EpiTrRelEntropyTri{T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    @assert !cone.feas_updated
    point = cone.point

    cone.is_feas = false
    for (X, idxs) in zip((cone.V, cone.W), (cone.V_idxs, cone.W_idxs))
        @views svec_to_smat!(X, point[idxs], cone.rt2)
    end

    VH = Hermitian(cone.V, :U)
    WH = Hermitian(cone.W, :U)
    if isposdef(VH) && isposdef(WH)
        V_fact = cone.V_fact = eigen(VH)
        W_fact = cone.W_fact = eigen(WH)
        if isposdef(V_fact) && isposdef(W_fact)
            for (fact, λ_log, X_log) in zip(
                (V_fact, W_fact),
                (cone.V_λ_log, cone.W_λ_log),
                (cone.V_log, cone.W_log),
            )
                (λ, vecs) = fact
                @. λ_log = log(λ)
                spectral_outer!(X_log, vecs, λ_log, cone.mat)
            end
            @. cone.WV_log = cone.W_log - cone.V_log
            cone.z = point[1] - dot(WH, Hermitian(cone.WV_log, :U))
            cone.is_feas = (cone.z > 0)
        end
    end

    cone.feas_updated = true
    return cone.is_feas
end

function update_grad(
    cone::EpiTrRelEntropyTri{T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    @assert cone.is_feas
    rt2 = cone.rt2
    zi = inv(cone.z)
    (V_λ, V_vecs) = cone.V_fact
    (W_λ, W_vecs) = cone.W_fact
    Vi = cone.Vi
    Wi = cone.Wi
    W_sim = cone.W_sim
    Δ2_V = cone.Δ2_V
    dzdW = cone.dzdW
    mat = cone.mat
    mat2 = cone.mat2
    mat3 = cone.mat3
    g = cone.grad

    @views tempvec = cone.tempvec[1:(cone.d)]
    @. tempvec = inv(V_λ)
    spectral_outer!(Vi, V_vecs, tempvec, cone.mat)
    @. tempvec = inv(W_λ)
    spectral_outer!(Wi, W_vecs, tempvec, cone.mat)

    g[1] = -zi

    @views g_W = g[cone.W_idxs]
    smat_to_svec!(g_W, Wi, rt2)
    copyto!(mat, -zi * I)
    @. mat -= zi * cone.WV_log
    smat_to_svec!(dzdW, mat, rt2)
    axpby!(-1, dzdW, -1, g_W)

    Δ2!(Δ2_V, V_λ)

    spectral_outer!(W_sim, V_vecs', Hermitian(cone.W, :U), mat)
    @. mat = W_sim * Δ2_V
    spectral_outer!(mat2, V_vecs, Hermitian(mat, :U), mat3)
    @. mat2 *= zi
    @views smat_to_svec!(cone.dzdV, mat2, rt2)

    axpby!(-1, Vi, -1, mat2)
    @views smat_to_svec!(g[cone.V_idxs], mat2, rt2)

    cone.grad_updated = true
    return cone.grad
end

function update_hess_aux(cone::EpiTrRelEntropyTri)
    @assert cone.grad_updated
    Δ2!(cone.Δ2_W, cone.W_fact.values)
    Δ3!(cone.Δ3_V, cone.Δ2_V, cone.V_fact.values)
    @inbounds for k in 1:(cone.d)
        @. @views cone.Wsim_Δ3[:, :, k] = cone.W_sim * cone.Δ3_V[:, :, k]
    end

    cone.hess_aux_updated = true
    return cone.hess_aux_updated
end

function update_hess(cone::EpiTrRelEntropyTri)
    cone.hess_aux_updated || update_hess_aux(cone)
    isdefined(cone, :hess) || alloc_hess!(cone)
    rt2 = cone.rt2
    V_idxs = cone.V_idxs
    W_idxs = cone.W_idxs
    zi = inv(cone.z)
    V_vecs = cone.V_fact.vectors
    W_vecs = cone.W_fact.vectors
    Δ2_V = cone.Δ2_V
    Δ2_W = cone.Δ2_W
    dzdV = cone.dzdV
    dzdW = cone.dzdW
    d2zdV2 = cone.d2zdV2
    d2zdW2 = cone.d2zdW2
    d2zdVW = cone.d2zdVW
    mat = cone.mat
    mat2 = cone.mat2
    mat3 = cone.mat3
    H = cone.hess.data

    # u
    H[1, 1] = abs2(zi)
    @. H[1, V_idxs] = zi * dzdV
    @. H[1, W_idxs] = zi * dzdW

    # vv
    d2zdV2!(d2zdV2, V_vecs, cone.Wsim_Δ3, mat, mat2, mat3, rt2)

    @. d2zdV2 *= -1
    @views Hvv = H[V_idxs, V_idxs]
    symm_kron!(Hvv, cone.Vi, rt2)
    mul!(Hvv, dzdV, dzdV', true, true)
    @. Hvv += zi * d2zdV2

    # vw
    eig_dot_kron!(d2zdVW, Δ2_V, V_vecs, mat, mat2, mat3, rt2)
    @views Hvw = H[V_idxs, W_idxs]
    @. Hvw = -zi * d2zdVW
    mul!(Hvw, dzdV, dzdW', true, true)

    # ww
    eig_dot_kron!(d2zdW2, Δ2_W, W_vecs, mat, mat2, mat3, rt2)
    @views Hww = H[W_idxs, W_idxs]
    symm_kron!(Hww, cone.Wi, rt2)
    mul!(Hww, dzdW, dzdW', true, true)
    @. Hww += zi * d2zdW2

    cone.hess_updated = true
    return cone.hess
end

function hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::EpiTrRelEntropyTri)
    cone.hess_aux_updated || update_hess_aux(cone)
    rt2 = cone.rt2
    V_idxs = cone.V_idxs
    W_idxs = cone.W_idxs
    dzdW = cone.dzdW
    dzdV = cone.dzdV
    z = cone.z
    tempvec = cone.tempvec
    temp = cone.mat
    temp2 = cone.mat2
    Varr_simV = cone.mat3
    arr_W_mat = cone.mat4
    (V_λ, V_vecs) = cone.V_fact
    (W_λ, W_vecs) = cone.W_fact

    @inbounds for i in 1:size(arr, 2)
        @views V_arr = arr[V_idxs, i]
        @views W_arr = arr[W_idxs, i]

        const1 = arr[1, i] / z + dot(dzdV, V_arr) + dot(dzdW, W_arr)
        prod[1, i] = const1 / z

        @views @. prod[W_idxs, i] = dzdW * const1
        # Hwv * a_v
        arr_V_mat = svec_to_smat!(temp, V_arr, rt2)
        spectral_outer!(Varr_simV, V_vecs', Hermitian(arr_V_mat, :U), temp2)
        @. temp = Varr_simV * cone.Δ2_V
        spectral_outer!(temp, V_vecs, Hermitian(temp, :U), temp2)
        @. temp /= -z
        @views prod[W_idxs, i] .+= smat_to_svec!(tempvec, temp, rt2)
        # Hww * a_w
        svec_to_smat!(arr_W_mat, W_arr, rt2)
        Warr_simW = spectral_outer!(temp2, W_vecs', Hermitian(arr_W_mat, :U), temp)
        @. temp = Warr_simW * cone.Δ2_W / z
        @. Warr_simW /= W_λ'
        ldiv!(Diagonal(W_λ), Warr_simW)
        @. temp += Warr_simW
        spectral_outer!(temp, W_vecs, Hermitian(temp, :U), temp2)
        @views prod[W_idxs, i] .+= smat_to_svec!(tempvec, temp, rt2)

        @views @. prod[V_idxs, i] = dzdV * const1
        # Hvv * a_v
        for k in 1:(cone.d)
            @views mul!(temp2[:, k], cone.Wsim_Δ3[:, :, k], Varr_simV[:, k])
        end
        @. temp = temp2 + temp2'
        # overwrites arr_W_mat
        Warr_simV = spectral_outer!(arr_W_mat, V_vecs', Hermitian(arr_W_mat, :U), temp2)
        @. temp += Warr_simV * cone.Δ2_V
        @. temp /= -z
        @. Varr_simV /= V_λ'
        ldiv!(Diagonal(V_λ), Varr_simV)
        @. temp += Varr_simV
        spectral_outer!(temp, V_vecs, Hermitian(temp, :U), temp2)
        @views prod[V_idxs, i] .+= smat_to_svec!(tempvec, temp, rt2)
    end

    return prod
end

# The Hessian is a a' + [0 0; 0 M] with a = (1/z, dzdV, dzdW) and M positive definite.
# In the eigenbases of V and W, the W block of M is a positive diagonal D and the
# cross block is -Λ Q / z, where Λ scales entrywise by Δ2_V and Q conjugates by
# V_vecs' * W_vecs. With K = Λ Q D^(-1/2) / z, the Hessian is U' U with
# U = [1/z dzdV' dzdW'; 0 R T_V 0; 0 -K' T_V D^(1/2) T_W],
# where T_V and T_W rotate into the eigenbases and R' R = S = M_vv - K K'
# is the Schur complement in the eigenbasis of V, of order vw_dim = svec_length(R, d).
# The factorization keeps the point data it uses, so it stays valid after the cone
# loads another point, until the next factorization.
struct EpiTrRelEntropyTriHessFact{
    T <: Real,
    R <: RealOrComplex{T},
    F <: Factorization{T},
} <: Factorization{T}
    z::T
    dzdV::Vector{T}
    dzdW::Vector{T}
    V_vecs::Matrix{R}
    W_vecs::Matrix{R}
    rtD::Vector{T}
    K::Matrix{T}
    S_fact::F
    cone::EpiTrRelEntropyTri{T, R}
end

LinearAlgebra.issuccess(F::EpiTrRelEntropyTriHessFact) = issuccess(F.S_fact)

Base.size(F::EpiTrRelEntropyTriHessFact) = (F.cone.dim, F.cone.dim)

Base.size(F::EpiTrRelEntropyTriHessFact, i::Integer) = (i <= 2 ? F.cone.dim : 1)

function alloc_hess_fact!(cone::EpiTrRelEntropyTri{T}) where {T <: Real}
    vw_dim = cone.vw_dim
    cone.rtD = zeros(T, vw_dim)
    cone.K = zeros(T, vw_dim, vw_dim)
    cone.hess_fact_mat = Symmetric(zeros(T, vw_dim, vw_dim), :U)
    cone.fact_dzdV = zeros(T, vw_dim)
    cone.fact_dzdW = zeros(T, vw_dim)
    return
end

function update_hess_fact(
    cone::EpiTrRelEntropyTri{T, R},
) where {T <: Real, R <: RealOrComplex{T}}
    cone.hess_fact_updated && return issuccess(cone.hess_fact)
    cone.hess_aux_updated || update_hess_aux(cone)
    isdefined(cone, :K) || alloc_hess_fact!(cone)
    d = cone.d
    rt2 = cone.rt2
    zi = inv(cone.z)
    V_λ = cone.V_fact.values
    W_λ = cone.W_fact.values
    P = mul!(cone.mat4, cone.V_fact.vectors', cone.W_fact.vectors)
    Λ = cone.tempvec
    rtD = cone.rtD
    K = cone.K
    # update_hess overwrites d2zdV2 before reading it
    S = cone.d2zdV2
    mat = cone.mat
    mat2 = cone.mat2
    Wsim_Δ3 = cone.Wsim_Δ3
    scals = (R <: Complex{T} ? (inv(rt2), -im * inv(rt2)) : (inv(rt2),))

    col = 1
    @inbounds for j in 1:d
        for i in 1:j
            for s in (i == j ? (one(T),) : scals)
                Λ[col] = cone.Δ2_V[i, j]
                rtD[col] = sqrt(inv(W_λ[i]) * inv(W_λ[j]) + zi * cone.Δ2_W[i, j])
                # Q applied to the basis matrix s e_j e_i' + conj(s) e_i e_j'
                @views mul!(mat, P[:, j], P[:, i]', s, false)
                @. mat2 = mat + mat'
                i == j && (mat2 ./= 2)
                @views smat_to_svec!(K[:, col], mat2, rt2)
                # V block of M applied to the same basis matrix in the eigenbasis of V
                fill!(mat, 0)
                @views @. mat[:, i] += s * Wsim_Δ3[:, j, i]
                @views @. mat[:, j] += conj(s) * Wsim_Δ3[:, i, j]
                i == j && (mat ./= 2)
                @. mat2 = mat + mat'
                @views smat_to_svec!(S[:, col], mat2, rt2)
                @views S[:, col] .*= -zi
                S[col, col] += inv(V_λ[i]) * inv(V_λ[j])
                col += 1
            end
        end
    end

    @. K *= zi * Λ / rtD'
    mul!(S, K, K', -1, true)
    S_fact = posdef_fact_copy!(cone.hess_fact_mat, Symmetric(S, :U), false)
    cone.hess_fact = EpiTrRelEntropyTriHessFact(
        cone.z,
        copyto!(cone.fact_dzdV, cone.dzdV),
        copyto!(cone.fact_dzdW, cone.dzdW),
        cone.V_fact.vectors,
        cone.W_fact.vectors,
        rtD,
        K,
        S_fact,
        cone,
    )
    cone.hess_fact_updated = true
    return issuccess(S_fact)
end

function use_sqrt_hess_oracles(arr_dim::Int, cone::EpiTrRelEntropyTri)
    if !cone.hess_fact_updated
        (arr_dim < dimension(cone)) && return false # array is small
        update_hess_fact(cone)
    end
    # S_fact is a Cholesky factorization only if it succeeded
    return (cone.hess_fact.S_fact isa Cholesky)
end

function inv_fact!(mat::Matrix{T}, F::EpiTrRelEntropyTriHessFact{T}) where {T <: Real}
    copyto!(mat, I)
    return ldiv!(F, mat)
end

function LinearAlgebra.ldiv!(F::EpiTrRelEntropyTriHessFact, arr::AbstractVecOrMat)
    size(arr, 1) == size(F, 1) || throw(DimensionMismatch())
    cone = F.cone
    arr_V = selectdim(arr, 1, cone.V_idxs)
    arr_W = selectdim(arr, 1, cone.W_idxs)

    eliminate_U_rows!(arr, arr, F)
    ldiv!(F.S_fact, arr_V)
    mul!(arr_W, F.K', arr_V, true, true)
    arr_W ./= F.rtD
    @inbounds for col in 1:size(arr, 2)
        @views eig_rotate!(arr_V[:, col], arr_V[:, col], F.V_vecs, cone)
        @views eig_rotate!(arr_W[:, col], arr_W[:, col], F.W_vecs, cone)
        @views arr[1, col] =
            F.z * (arr[1, col] - dot(F.dzdV, arr_V[:, col]) - dot(F.dzdW, arr_W[:, col]))
    end
    return arr
end

# solve U' prod = arr in all but the R' rows, which are left to solve
function eliminate_U_rows!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    F::EpiTrRelEntropyTriHessFact,
)
    cone = F.cone
    x = cone.tempvec
    prod_V = selectdim(prod, 1, cone.V_idxs)
    prod_W = selectdim(prod, 1, cone.W_idxs)

    @inbounds for col in 1:size(arr, 2)
        p = prod[1, col] = F.z * arr[1, col]
        @views @. x = arr[cone.V_idxs, col] - p * F.dzdV
        @views eig_rotate!(prod_V[:, col], x, F.V_vecs', cone)
        @views @. x = arr[cone.W_idxs, col] - p * F.dzdW
        @views eig_rotate!(prod_W[:, col], x, F.W_vecs', cone)
    end
    prod_W ./= F.rtD
    mul!(prod_V, F.K, prod_W, true, true)
    return prod
end

function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiTrRelEntropyTri,
)
    @assert cone.hess_fact_updated
    return sqrt_hess_prod!(prod, arr, cone.hess_fact)
end

function sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    F::EpiTrRelEntropyTriHessFact,
)
    size(prod) == size(arr) && size(arr, 1) == size(F, 1) || throw(DimensionMismatch())
    cone = F.cone
    prod_V = selectdim(prod, 1, cone.V_idxs)
    prod_W = selectdim(prod, 1, cone.W_idxs)

    @inbounds for col in 1:size(arr, 2)
        @views arr_V = arr[cone.V_idxs, col]
        @views arr_W = arr[cone.W_idxs, col]
        prod[1, col] = arr[1, col] / F.z + dot(F.dzdV, arr_V) + dot(F.dzdW, arr_W)
        @views eig_rotate!(prod_V[:, col], arr_V, F.V_vecs', cone)
        @views eig_rotate!(prod_W[:, col], arr_W, F.W_vecs', cone)
    end
    prod_W .*= F.rtD
    mul!(prod_W, F.K', prod_V, -1, true)
    lmul!(F.S_fact.U, prod_V)
    return prod
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    cone::EpiTrRelEntropyTri,
)
    @assert cone.hess_fact_updated
    return inv_sqrt_hess_prod!(prod, arr, cone.hess_fact)
end

function inv_sqrt_hess_prod!(
    prod::AbstractVecOrMat,
    arr::AbstractVecOrMat,
    F::EpiTrRelEntropyTriHessFact,
)
    size(prod) == size(arr) && size(arr, 1) == size(F, 1) || throw(DimensionMismatch())
    eliminate_U_rows!(prod, arr, F)
    ldiv!(F.S_fact.U', selectdim(prod, 1, F.cone.V_idxs))
    return prod
end

# svec of vecs * smat(x) * vecs'
function eig_rotate!(
    prod::AbstractVector,
    x::AbstractVector,
    vecs::AbstractMatrix,
    cone::EpiTrRelEntropyTri,
)
    svec_to_smat!(cone.mat, x, cone.rt2)
    spectral_outer!(cone.mat2, vecs, Hermitian(cone.mat, :U), cone.mat3)
    smat_to_svec!(prod, cone.mat2, cone.rt2)
    return prod
end

function update_dder3_aux(cone::EpiTrRelEntropyTri)
    @assert !cone.dder3_aux_updated
    cone.hess_aux_updated || update_hess_aux(cone)
    Δ3!(cone.Δ3_W, cone.Δ2_W, cone.W_fact.values)
    cone.dder3_aux_updated = true
    return
end

# the third derivative has sums over four indices, and the Hessian product only over three
function hess_quad(cone::EpiTrRelEntropyTri, dir::AbstractVector)
    return dot(dir, hess_prod!(cone.dder3, dir, cone))
end

function dder3(
    cone::EpiTrRelEntropyTri{T, R},
    dir::AbstractVector{T},
) where {T <: Real, R <: RealOrComplex{T}}
    cone.dder3_aux_updated || update_dder3_aux(cone)
    dder3 = cone.dder3
    rt2 = cone.rt2
    V_idxs = cone.V_idxs
    W_idxs = cone.W_idxs
    zi = inv(cone.z)
    (V_λ, V_vecs) = cone.V_fact
    (W_λ, W_vecs) = cone.W_fact
    Δ3_V = cone.Δ3_V
    Δ3_W = cone.Δ3_W
    dzdV = cone.dzdV
    dzdW = cone.dzdW
    mat = cone.mat
    mat2 = cone.mat2
    V_dir_sim = cone.V_dir_sim
    W_dir_sim = cone.W_dir_sim
    VW_dir_sim = cone.VW_dir_sim
    diff_dot_V_VV = cone.diff_dot_V_VV
    diff_dot_V_VW = cone.diff_dot_V_VW
    diff_dot_W_WW = cone.diff_dot_W_WW
    Vvd = cone.Vvd
    Wwd = cone.Wwd
    VWwd = cone.VWwd
    VWvd = cone.VWvd

    u_dir = dir[1]
    @views v_dir = dir[V_idxs]
    @views w_dir = dir[W_idxs]

    # v, w
    V_dir = svec_to_smat!(mat, v_dir, rt2)
    spectral_outer!(V_dir_sim, V_vecs', Hermitian(V_dir, :U), mat2)

    W_dir = svec_to_smat!(mat, w_dir, rt2)
    spectral_outer!(W_dir_sim, W_vecs', Hermitian(W_dir, :U), mat2)
    spectral_outer!(VW_dir_sim, V_vecs', Hermitian(W_dir, :U), mat2)

    for k in 1:(cone.d)
        @views mul!(mat2[:, k], cone.Wsim_Δ3[:, :, k], V_dir_sim[:, k])
    end

    @. mat = mat2 + mat2'
    spectral_outer!(mat, V_vecs, Hermitian(mat, :U), mat2)
    smat_to_svec!(Vvd, mat, rt2)

    @. mat = W_dir_sim * cone.Δ2_W
    spectral_outer!(mat, W_vecs, Hermitian(mat, :U), mat2)
    smat_to_svec!(Wwd, mat, rt2)

    @. mat = VW_dir_sim * cone.Δ2_V
    spectral_outer!(mat, V_vecs, Hermitian(mat, :U), mat2)
    smat_to_svec!(VWwd, mat, rt2)

    @. mat = V_dir_sim * cone.Δ2_V
    spectral_outer!(mat, V_vecs, Hermitian(mat, :U), mat2)
    smat_to_svec!(VWvd, mat, rt2)

    const0 = zi * u_dir + dot(v_dir, dzdV) + dot(w_dir, dzdW)
    const1 =
        abs2(const0) + zi * (-dot(v_dir, VWwd) + (-dot(v_dir, Vvd) + dot(w_dir, Wwd)) / 2)

    Vvd .+= VWwd
    V_part_1a = Vvd .*= -const0
    W_part_1a = Wwd .-= VWvd

    # u
    dder3[1] = zi * const1

    @inbounds @views for j in 1:(cone.d)
        Vds_j = V_dir_sim[:, j]
        Wds_j = W_dir_sim[:, j]
        for i in 1:j
            Vds_i = V_dir_sim[:, i]
            Wds_i = W_dir_sim[:, i]
            DΔ3_V_ij = Diagonal(Δ3_V[:, i, j])
            DΔ3_W_ij = Diagonal(Δ3_W[:, i, j])
            diff_dot_V_VV[i, j] = dot(Vds_i, DΔ3_V_ij, Vds_j)
            diff_dot_W_WW[i, j] = dot(Wds_i, DΔ3_W_ij, Wds_j)
        end
        for i in 1:(cone.d)
            VWds_i = VW_dir_sim[:, i]
            DΔ3_V_ij = Diagonal(Δ3_V[:, i, j])
            diff_dot_V_VW[i, j] = dot(VWds_i, DΔ3_V_ij, Vds_j)
        end
    end

    # v
    d3WlogVdV = d3WlogVdV!(mat2, Δ3_V, V_λ, V_dir_sim, cone.W_sim, mat)
    V_part_1 = svec_to_smat!(cone.mat3, V_part_1a, rt2)
    @views tempvec = cone.tempvec[1:(cone.d)]
    tempvec .= sqrt.(V_λ)
    @. V_dir_sim /= tempvec'
    ldiv!(Diagonal(V_λ), V_dir_sim)
    V_part_2 = d3WlogVdV
    @. V_part_2 += diff_dot_V_VW + diff_dot_V_VW'
    mul!(V_part_2, V_dir_sim, V_dir_sim', true, zi)
    mul!(mat, V_vecs, Hermitian(V_part_2, :U))
    mul!(V_part_1, mat, V_vecs', true, zi)
    @views dder3_V = dder3[V_idxs]
    smat_to_svec!(dder3_V, V_part_1, rt2)
    @. dder3_V += const1 * dzdV

    # w
    W_part_1 = svec_to_smat!(V_part_1, W_part_1a, rt2)
    spectral_outer!(mat2, V_vecs, Hermitian(diff_dot_V_VV, :U), mat)
    axpby!(true, mat2, const0, W_part_1)
    @views tempvec = cone.tempvec[1:(cone.d)]
    tempvec .= sqrt.(W_λ)
    @. W_dir_sim /= tempvec'
    ldiv!(Diagonal(W_λ), W_dir_sim)
    W_part_2 = diff_dot_W_WW
    mul!(W_part_2, W_dir_sim, W_dir_sim', true, -zi)
    mul!(mat, W_vecs, Hermitian(W_part_2, :U))
    mul!(W_part_1, mat, W_vecs', true, zi)
    @views dder3_W = dder3[W_idxs]
    smat_to_svec!(dder3_W, W_part_1, rt2)
    @. dder3_W += const1 * dzdW

    return dder3
end

function Δ2!(Δ2::Matrix{T}, λ::Vector{T}) where {T <: Real}
    d = length(λ)

    @inbounds for j in 1:d
        λ_j = λ[j]
        for i in 1:(j - 1)
            # (log(hi) - log(lo)) / δ without cancellation, unless hi / lo overflows
            lo, hi = λ[i], λ_j
            δ = hi - lo
            r = δ / lo
            Δ2[i, j] = if iszero(δ)
                inv(lo)
            elseif isfinite(r)
                log1p(r) / δ
            else
                (log(hi) - log(lo)) / δ
            end
        end
        Δ2[j, j] = inv(λ_j)
    end

    # make symmetric
    copytri!(Δ2, 'U')
    return Δ2
end

# second divided differences of log at the sorted eigenvalues λ; the divided difference over
# the widest gap loses a factor of about 4m / spread to cancellation for points of mean m, so
# points of spread below m / 4 use the series about their mean instead
function Δ3!(Δ3::Array{T, 3}, Δ2::Matrix{T}, λ::Vector{T}) where {T <: Real}
    @assert issymmetric(Δ2) # must be symmetric (wrapper is less efficient)
    d = length(λ)

    @inbounds for k in 1:d, j in 1:k, i in 1:j
        λ_i = λ[i]
        λ_j = λ[j]
        λ_k = λ[k]
        t = if 4 * (λ_k - λ_i) < λ_i / 3 + λ_j / 3 + λ_k / 3
            log_dd_series((λ_i, λ_j, λ_k))
        else
            (Δ2[i, j] - Δ2[j, k]) / (λ_i - λ_k)
        end

        Δ3[i, j, k] =
            Δ3[i, k, j] = Δ3[j, i, k] = Δ3[j, k, i] = Δ3[k, i, j] = Δ3[k, j, i] = t
    end

    return Δ3
end

# divided difference of log at the N = n + 1 points x (N is 3 or 4) of mean m and spread below
# m / 4, by the series (-1)^(n - 1) m^-n Σₖ (-1)ᵏ hₖ(e) / (k + n) for e = x / m - 1;
# as Σe = 0, the complete homogeneous symmetric polynomials hₖ(e) satisfy
# hₖ = -e₂ hₖ₋₂ + e₃ hₖ₋₃ - e₄ hₖ₋₄ for the elementary ones e₂ = -Σe² / 2, e₃ = Σe³ / 3 and e₄,
# and as |e| < 3/16, once four consecutive hₖ are below eps(T) / 8 the rest are negligible
function log_dd_series(x::NTuple{N, T}) where {N, T <: Real}
    n = N - 1
    m = sum(x_i -> x_i / N, x)
    e = map(x_i -> (x_i - m) / m, x)
    e2 = -sum(abs2, e) / 2
    e3 = sum(e_i -> e_i^3, e) / 3
    e4 = (N == 4 ? prod(e) : zero(T))
    tol = eps(T) / 8

    # hₖ₋₄, hₖ₋₃, hₖ₋₂, hₖ₋₁ for k = 1
    h4 = h3 = h2 = zero(T)
    h1 = one(T)
    s = one(T) / n
    k = 0
    while max(abs(h1), abs(h2), abs(h3), abs(h4)) > tol
        k += 1
        h = -e2 * h2 + e3 * h3 - e4 * h4
        s += (isodd(k) ? -h : h) / (k + n)
        h4, h3, h2, h1 = h3, h2, h1, h
    end

    # m^n can overflow or underflow where the divided difference does not
    for _ in 1:n
        s /= m
    end
    return (isodd(n) ? s : -s)
end

# TODO consider refactor with eig_dot_kron!
function d2zdV2!(
    d2zdV2::Matrix{T},
    vecs::Matrix{R},
    Wsim_Δ3::Array{R, 3},
    mat::Matrix{R}, # temp
    mat2::Matrix{R}, # temp
    mat3::Matrix{R}, # temp
    rt2::T,
) where {T <: Real, R <: RealOrComplex{T}}
    d = size(vecs, 1)
    V = copyto!(mat, vecs')
    rt2i = inv(rt2)
    scals = (R <: Complex{T} ? [rt2i, -rt2i * im] : [rt2i])

    col_idx = 1
    @inbounds for j in 1:d
        @views V_j = V[:, j]
        for i in 1:(j - 1), scal in scals
            @views V_i = V[:, i]
            mul!(mat3, V_j, V_i', scal, false)
            @. mat2 = mat3 + mat3'
            for k in 1:d
                @views mul!(mat3[:, k], Wsim_Δ3[:, :, k], mat2[:, k])
            end
            # mat2 = vecs * (mat3 + mat3) * vecs'
            @. mat2 = mat3 + mat3'
            spectral_outer!(mat2, vecs, Hermitian(mat2, :U), mat3)
            @views smat_to_svec!(d2zdV2[:, col_idx], mat2, rt2)
            col_idx += 1
        end

        mul!(mat2, V_j, V_j')
        for k in 1:d
            @views mul!(mat3[:, k], Wsim_Δ3[:, :, k], mat2[:, k])
        end
        @. mat2 = mat3 + mat3'
        spectral_outer!(mat2, vecs, Hermitian(mat2, :U), mat3)
        @views smat_to_svec!(d2zdV2[:, col_idx], mat2, rt2)
        col_idx += 1
    end
    return d2zdV2
end

function VdWs_element(
    i::Int,
    j::Int,
    k::Int,
    l::Int,
    Vds::Matrix{R},
    Ws::Matrix{R},
) where {T <: Real, R <: RealOrComplex{T}}
    @inbounds begin
        a = Ws[i, k] * Vds[k, l] + Vds[i, k] * Ws[k, l]
        b = Vds[i, k] * Vds[k, l] * Ws[l, j]
        c = Vds[l, j] * a + b
    end
    return c
end

function d3WlogVdV!(
    d3WlogVdV::Matrix{R},
    Δ3::Array{T, 3},
    λ::Vector{T},
    Vds::Matrix{R},
    Ws::Matrix{R},
    Δ4_ij::Matrix{R},
) where {T <: Real, R <: RealOrComplex{T}}
    d = length(λ)

    @inbounds for j in 1:d, i in 1:j
        Δ4_ij!(Δ4_ij, i, j, Δ3, λ)
        t = zero(R)
        for l in 1:d
            for k in 1:(l - 1)
                t +=
                    Δ4_ij[k, l] *
                    (VdWs_element(i, j, k, l, Vds, Ws) + VdWs_element(i, j, l, k, Vds, Ws))
            end
            t += Δ4_ij[l, l] * VdWs_element(i, j, l, l, Vds, Ws)
        end
        d3WlogVdV[i, j] = t
    end

    copytri!(d3WlogVdV, 'U', true)
    return d3WlogVdV
end

# third divided differences of log at λ[i], λ[j], λ[k], λ[l] for i ≤ j and k ≤ l, as for Δ3!
function Δ4_ij!(
    Δ4_ij::Matrix,
    i::Int,
    j::Int,
    Δ3::Array{T, 3},
    λ::Vector{T},
) where {T <: Real}
    d = length(λ)

    @inbounds for l in 1:d, k in 1:l
        # λ is sorted, so a and c are the indices of the extreme points
        a = min(i, k)
        c = max(j, l)
        b1 = max(i, k)
        b2 = min(j, l)
        t = if 4 * (λ[c] - λ[a]) < λ[i] / 4 + λ[j] / 4 + λ[k] / 4 + λ[l] / 4
            log_dd_series((λ[i], λ[j], λ[k], λ[l]))
        else
            (Δ3[a, b1, b2] - Δ3[b1, b2, c]) / (λ[a] - λ[c])
        end

        Δ4_ij[k, l] = t
    end

    return Δ4_ij
end

function pretty_name(cone::EpiTrRelEntropyTri)
    realorcomplex = cone.is_complex ? "complex " : "real "
    dualorprimal = use_dual_barrier(cone) ? "dual " : ""
    return realorcomplex * dualorprimal * "matrix relative entropy"
end
