#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
symmetric indefinite linear system solvers

each eliminates s and kap from the 6x6 system in common.jl, negates the rows of y and z, and
eliminates tau, by solving for the right-hand side (-c, b, h) once for each point, which gives a
3x3 symmetric indefinite system in (x, y, z)
A'*y + G'*z = xrhs
A*x = -yrhs
(pr bar) G_k*x - (mu*H_k)\z_k = -zrhs_k - (mu*H_k)\srhs_k
(du bar) G_k*x - mu*H_k*z_k = -zrhs_k - srhs_k
see S7.4 of http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf
TODO inverse Hessians could be avoided with w_k = (mu*H_k)\z_k in place of z_k, and the rows of
z_k multiplied by mu*H_k

SymIndefDense, SymIndefSparse and SymIndefIndirect differ in how they store and solve this system
=#

# the block of z_k is -B_k, where B_k is the inverse Hessian, or the Hessian for a dual barrier
function get_block(cone::Cones.Cone)
    return (Cones.use_dual_barrier(cone) ? Cones.hess : Cones.inv_hess)(cone)
end

# row indices of nonzero elements in column j of the lower triangle of B_k
function block_nz_idxs(cone::Cones.Cone, j::Int)
    use_hess = Cones.use_dual_barrier(cone)
    nz_idxs = (use_hess ? Cones.hess_nz_idxs_col_tril : Cones.inv_hess_nz_idxs_col_tril)
    return nz_idxs(cone, j)
end

function num_block_nz(cone::Cones.Cone)
    return sum(j -> length(block_nz_idxs(cone, j)), 1:Cones.dimension(cone); init = 0)
end

#=
ways to store and solve the system, with methods for
- load: allocate and set the blocks of A and G
- update: set the blocks of the cones, which change at each point
- factorize_lhs: return whether that succeeded
- solve_blocks: solve for a right-hand side
- free_memory, if a factorization has memory that is not managed by Julia
=#

abstract type BlockSolver{T <: Real} end

# Bunch-Kaufman, or LU if that is not available for T
mutable struct Dense{T <: Real} <: BlockSolver{T}
    lhs::Symmetric{T, Matrix{T}}
    lhs_fact::Symmetric{T, Matrix{T}}
    fact::Factorization{T}
    Dense{T}() where {T <: Real} = new{T}()
end

function load(solver::Dense{T}, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G) = model
    dim = n + p + q
    lhs = zeros(T, dim, dim)
    @views copyto!(lhs[n .+ (1:p), 1:n], A)
    @views copyto!(lhs[(n + p) .+ (1:q), 1:n], G)
    solver.lhs = Symmetric(lhs, :L)
    solver.lhs_fact = zero(solver.lhs)
    return
end

function update(solver::Dense{T}, model::Models.Model{T}) where {T <: Real}
    for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
        z_k = (model.n + model.p) .+ idxs_k
        lhs_k = view(solver.lhs.data, z_k, z_k)
        copyto!(lhs_k, get_block(cone_k))
        rmul!(lhs_k, -1)
    end
    return
end

function factorize_lhs(solver::Dense, ::Models.Model)
    solver.fact = symm_fact_copy!(solver.lhs_fact, solver.lhs)
    return issuccess(solver.fact)
end

function solve_blocks(solver::Dense, sol::Vector, rhs::Vector)
    ldiv!(sol, solver.fact, rhs)
    return
end

#=
a cache for a sparse factorization, and the lower triangle of the matrix

a block -B with B = Diagonal(E) + u * u' - v * v' can be stored as
[-Diagonal(E) u v; u' 1 0; v' 0 -1], since eliminating the last two rows gives -B. The added rows
are after those of the system, first the rows u of all of these cones and then the rows v. The
matrix stays quasidefinite because Diagonal(E) - v * v' is positive definite
=#
mutable struct Sparse{T <: Real} <: BlockSolver{T}
    fact_cache::SparseSymCache{T}
    lhs::SparseMatrixCSC{T}
    shifts::Vector{T} # sizes of the shifts of the diagonals of x, y and z
    rhs::Vector{T}
    sol::Vector{T}
    function Sparse{T}(;
        fact_cache::SparseSymCache{T} = SparseSymCache{T}(),
    ) where {T <: Real}
        solver = new{T}()
        solver.fact_cache = fact_cache
        return solver
    end
end

# whether the block of a cone takes fewer entries with the two added rows
function is_split(cone::Cones.Cone)
    return Cones.has_hess_terms(cone) && 3 * Cones.dimension(cone) + 2 < num_block_nz(cone)
end

function load(solver::Sparse{T}, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G, cones) = model
    (; fact_cache) = solver
    fact_cache.analyzed = false
    # integer type supported by the sparse factorization
    Ti = int_type(fact_cache)
    triplets = (Ti[], Ti[], T[])
    for (offset, mat) in ((n, A), (n + p, G))
        (I_b, J_b, V_b) = findnz(sparse(mat))
        append!.(triplets, (offset .+ I_b, J_b, V_b))
    end
    # the diagonals of x and y are zero, which not every factorization allows
    weights = if can_pivot(fact_cache)
        [ones(T, n + p); zeros(T, q)]
    else
        abs_row_sums(triplets, n + p + q)
    end
    solver.shifts = diag_min(fact_cache) .* weights
    for (idxs, sgn) in ((1:n, 1), (n .+ (1:p), -1))
        append!.(triplets, (idxs, idxs, sgn .* solver.shifts[idxs]))
    end

    num_split = count(is_split, cones)
    u = n + p + q
    for (cone_k, idxs_k) in zip(cones, model.cone_idxs)
        z_k = (n + p) .+ idxs_k
        if !is_split(cone_k)
            add_pattern!(triplets, z_k, cone_k)
            continue
        end
        u += 1
        vals = ones(T, length(z_k))
        append!.(triplets, (z_k, z_k, vals))
        for (row, sgn) in ((u, 1), (u + num_split, -1))
            append!.(triplets, (fill(row, length(z_k)), z_k, vals))
            push!.(triplets, (row, row, T(sgn)))
        end
    end
    dim = n + p + q + 2 * num_split
    solver.lhs = sparse(triplets..., dim, dim)

    # without added rows, the solves use the vectors of the system
    work_dim = (num_split == 0 ? 0 : dim)
    solver.rhs = zeros(T, work_dim)
    solver.sol = zeros(T, work_dim)
    return
end

# of the symmetric matrix with these entries below the diagonal, or 1 for an empty row
function abs_row_sums((Is, Js, Vs)::Tuple, dim::Int)
    sums = zeros(eltype(Vs), dim)
    for (i, j, v) in zip(Is, Js, Vs)
        sums[i] += abs(v)
        sums[j] += abs(v)
    end
    return replace!(sums, 0 => 1)
end

# separate so that the cone has a concrete type
function add_pattern!(
    (Is, Js, Vs)::Tuple,
    z_k::UnitRange{Int},
    cone_k::Cones.Cone{T},
) where {T <: Real}
    for (j, col) in enumerate(z_k)
        rows = view(z_k, block_nz_idxs(cone_k, j))
        append!(Is, rows)
        append!(Js, Iterators.repeated(col, length(rows)))
        append!(Vs, Iterators.repeated(one(T), length(rows)))
    end
    return
end

function update(solver::Sparse{T}, model::Models.Model{T}) where {T <: Real}
    for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
        z_k = (model.n + model.p) .+ idxs_k
        if is_split(cone_k)
            set_split_block!(solver.lhs, z_k, cone_k)
        else
            set_block!(solver.lhs, z_k, get_block(cone_k))
        end
        can_pivot(solver.fact_cache) || shift_block!(solver.lhs, z_k, solver.shifts)
    end
    return
end

# in the lower triangle, the entries of A and G are in the columns before those of z_k, which have
# only the entries of -B_k
function set_block!(lhs::SparseMatrixCSC, z_k::UnitRange{Int}, B_k::AbstractMatrix)
    (rows, vals) = (rowvals(lhs), nonzeros(lhs))
    offset = first(z_k) - 1
    for j in axes(B_k, 2), idx in nzrange(lhs, offset + j)
        vals[idx] = -B_k[rows[idx] - offset, j]
    end
    return
end

# or each of these columns has 3 entries, of -Diagonal(E), u and v
function set_split_block!(lhs::SparseMatrixCSC, z_k::UnitRange{Int}, cone_k::Cones.Cone)
    idxs = lhs.colptr[first(z_k)]:(lhs.colptr[last(z_k) + 1] - 1)
    @views entries = reshape(lhs.nzval[idxs], 3, :)
    @views (E, u, v) = (entries[1, :], entries[2, :], entries[3, :])
    Cones.split_hess!(E, u, v, cone_k, !Cones.use_dual_barrier(cone_k))
    E .*= -1
    return
end

# rounding can make -B_k indefinite, so its diagonals also change by eps of their size
function shift_block!(
    lhs::SparseMatrixCSC{T},
    z_k::UnitRange{Int},
    shifts::Vector{T},
) where {T <: Real}
    vals = nonzeros(lhs)
    for j in z_k
        idx = first(nzrange(lhs, j)) # the diagonal
        vals[idx] -= shifts[j] + eps(T) * abs(vals[idx])
    end
    return
end

function factorize_lhs(solver::Sparse, ::Models.Model)
    return update_fact(solver.fact_cache, solver.lhs)
end

function solve_blocks(solver::Sparse, sol::Vector, rhs::Vector)
    if isempty(solver.rhs)
        inv_prod(solver.fact_cache, sol, solver.lhs, rhs)
        return
    end
    # the right-hand side is zero in the added rows
    copyto!(solver.rhs, rhs)
    inv_prod(solver.fact_cache, solver.sol, solver.lhs, solver.rhs)
    copyto!(sol, view(solver.sol, eachindex(sol)))
    return
end

free_memory(::BlockSolver) = nothing
free_memory(solver::Sparse) = free_memory(solver.fact_cache)

# MINRES, using only products with the blocks, where A and G can be linear operators
# TODO precondition, tune tolerances, start from a good guess
mutable struct Indirect{T <: Real} <: BlockSolver{T}
    lhs::LinearMaps.LinearMap{T}
    Indirect{T}() where {T <: Real} = new{T}()
end

function load(solver::Indirect{T}, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G) = model
    (x, y, z) = (1:n, n .+ (1:p), (n + p) .+ (1:q))
    @views function mul_lhs!(b::AbstractVector, a::AbstractVector)
        for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
            z_k = z[idxs_k]
            if Cones.use_dual_barrier(cone_k)
                Cones.hess_prod!(b[z_k], a[z_k], cone_k)
            else
                Cones.inv_hess_prod!(b[z_k], a[z_k], cone_k)
            end
        end
        mul!(b[z], G, a[x], true, -1)
        mul!(b[y], A, a[x])
        mul!(b[x], A', a[y])
        mul!(b[x], G', a[z], true, true)
        return b
    end
    solver.lhs =
        LinearMaps.LinearMap{T}(mul_lhs!, n + p + q; ismutating = true, issymmetric = true)
    return
end

# the products use the cones at the current point, and there is no factorization
update(::Indirect{T}, ::Models.Model{T}) where {T <: Real} = nothing
factorize_lhs(::Indirect, ::Models.Model) = true

function solve_blocks(solver::Indirect, sol::Vector, rhs::Vector)
    fill!(sol, 0)
    IterativeSolvers.minres!(sol, solver.lhs, rhs; initially_zero = true)
    return
end

#=
the system solvers
=#

mutable struct SymIndefSystemSolver{T <: Real, S <: BlockSolver{T}} <: SystemSolver{T}
    const block_solver::S
    rhs_sub::Point{T}
    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}
    function SymIndefSystemSolver{T, S}(; options...) where {T <: Real, S <: BlockSolver{T}}
        return new{T, S}(S(; options...))
    end
end

const SymIndefDenseSystemSolver{T} = SymIndefSystemSolver{T, Dense{T}}
const SymIndefSparseSystemSolver{T} = SymIndefSystemSolver{T, Sparse{T}}
const SymIndefIndirectSystemSolver{T} = SymIndefSystemSolver{T, Indirect{T}}

function solver_name(::SymIndefSystemSolver{T, S}) where {T, S}
    return "SymIndef$(nameof(S))SystemSolver"
end

free_memory(syssolver::SymIndefSystemSolver) = free_memory(syssolver.block_solver)
function shifts_cones(syssolver::SymIndefSparseSystemSolver)
    return !can_pivot(syssolver.block_solver.fact_cache)
end

function load(syssolver::SymIndefSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    load(syssolver.block_solver, solver.model)
    setup_point_sub(syssolver, solver.model)
    return syssolver
end

function update_lhs(syssolver::SymIndefSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    (; block_solver) = syssolver
    update(block_solver, solver.model)
    solver.time_upfact += @elapsed is_factorized = factorize_lhs(block_solver, solver.model)
    if is_factorized
        solve_subsystem3(syssolver, solver, syssolver.sol_const, syssolver.rhs_const)
    end
    return is_factorized
end

# per-cone part of the subsystem 3 right-hand side, separate so the cone has a concrete type
function setup_rhs3_k(
    ::SymIndefSystemSolver{T},
    cone_k::Cones.Cone{T},
    k::Int,
    rhs::Point{T},
    ::Point{T},
    rhs_sub::Point{T},
) where {T <: Real}
    (sub_k, z_k, s_k) = (rhs_sub.z_views[k], rhs.z_views[k], rhs.s_views[k])
    if Cones.use_dual_barrier(cone_k)
        @. sub_k = -z_k - s_k
    else
        Cones.inv_hess_prod!(sub_k, s_k, cone_k)
        @. sub_k = -z_k - sub_k
    end
    return
end

# per-cone part of s from the equation of the cone. It uses rhs_sub as work space
function lift_s_k(
    syssolver::SymIndefSystemSolver{T},
    cone_k::Cones.Cone{T},
    k::Int,
    rhs::Point{T},
    sol::Point{T},
) where {T <: Real}
    (s_k, z_k, rhs_k) = (sol.s_views[k], sol.z_views[k], rhs.s_views[k])
    if Cones.use_dual_barrier(cone_k)
        Cones.hess_prod_slow!(s_k, z_k, cone_k)
        @. s_k = rhs_k - s_k
    else
        work_k = syssolver.rhs_sub.z_views[k]
        @. work_k = rhs_k - z_k
        Cones.inv_hess_prod!(s_k, work_k, cone_k)
    end
    return
end

function solve_subsystem3(syssolver::SymIndefSystemSolver, ::Solver, sol::Point, rhs::Point)
    solve_blocks(syssolver.block_solver, sol.vec, rhs.vec)
    return sol
end
