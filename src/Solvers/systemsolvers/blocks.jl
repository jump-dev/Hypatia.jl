#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
system solvers that combine two choices, which name them, for example NaiveElimSparseSystemSolver
- which unknowns of the 6x6 system in common.jl are eliminated: Naive, NaiveElim, or SymIndef
- how the remaining system of blocks is stored and solved: Dense, Sparse, or Indirect

Naive eliminates nothing

NaiveElim eliminates s and kap, which gives a 4x4 nonsymmetric system in (x, y, z, tau)
A'*y + G'*z + c*tau = xrhs
-A*x + b*tau = yrhs
(pr bar) -G_k*x + (mu*H_k)\z_k + h_k*tau = zrhs_k + (mu*H_k)\srhs_k
(du bar) -G_k*x + mu*H_k*z_k + h_k*tau = zrhs_k + srhs_k
-c'*x - b'*y - h'*z + mu/(taubar^2)*tau = taurhs + kaprhs
or without inverse Hessians, by multiplying by mu*H_k
(pr bar) -mu*H_k*G_k*x + z_k + mu*H_k*h_k*tau = mu*H_k*zrhs_k + srhs_k

SymIndef also negates the rows of y and z and eliminates tau, by solving for the right-hand side
(-c, b, h) once for each point, which gives a 3x3 symmetric indefinite system in (x, y, z)
see S7.4 of http://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf
TODO inverse Hessians could be avoided with w_k = (mu*H_k)\z_k in place of z_k, and the rows of
z_k multiplied by mu*H_k
=#

# a type of elimination has methods for is_symmetric and block_system, and for the solves below and
# in common.jl, which set up the right-hand side and recover the eliminated unknowns
abstract type Elimination end

struct Naive <: Elimination end

struct NaiveElim <: Elimination
    use_inv_hess::Bool
end

struct SymIndef <: Elimination end

is_symmetric(::Type{<:Elimination}) = false
is_symmetric(::Type{SymIndef}) = true

# sgn * mat, where mat is model data
struct DataBlock
    rows::UnitRange{Int}
    cols::UnitRange{Int}
    sgn::Int
    mat::Any
    # the transpose of a matrix with one row can be a vector
    function DataBlock(rows, cols, sgn, mat)
        return new(rows, cols, sgn, mat isa AbstractVector ? col(mat) : mat)
    end
end

# sgn * H * mat, where H is the Hessian or inverse Hessian of a cone, which changes at each point
struct ConeBlock{T <: Real}
    rows::UnitRange{Int}
    cols::UnitRange{Int}
    sgn::Int
    cone::Cones.Cone{T}
    use_inv::Bool
    mat::Union{UniformScaling{Bool}, AbstractMatrix{T}}
end

# the blocks do not overlap, and a symmetric system has only those of the lower triangle, where
# the diagonal blocks are zero or cone blocks
struct BlockSystem{T <: Real}
    dim::Int
    is_symmetric::Bool
    data_blocks::Vector{DataBlock}
    cone_blocks::Vector{ConeBlock{T}}
    # row and column of mu/(taubar^2), or nothing if tau is eliminated
    tau_entry::Union{Nothing, Tuple{Int, Int}}
    # signs of the zero diagonals of a symmetric system, for factorizations that shift them
    diag_signs::Vector{Pair{UnitRange{Int}, Int}}
end

# matrix with one column, which shares the memory of a vector of the model
col(v::AbstractVector) = reshape(v, :, 1)

function block_system(::Naive, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G, b, c, h) = model
    (x, y, z) = (1:n, n .+ (1:p), (n + p) .+ (1:q))
    tau = (n + p + q) .+ (1:1)
    s = last(tau) .+ (1:q)
    kap = last(s) .+ (1:1)
    data_blocks = [
        DataBlock(x, y, 1, A'),
        DataBlock(x, z, 1, G'),
        DataBlock(x, tau, 1, col(c)),
        DataBlock(y, x, -1, A),
        DataBlock(y, tau, 1, col(b)),
        DataBlock(z, x, -1, G),
        DataBlock(z, tau, 1, col(h)),
        DataBlock(z, s, -1, I),
        DataBlock(tau, x, -1, col(c)'),
        DataBlock(tau, y, -1, col(b)'),
        DataBlock(tau, z, -1, col(h)'),
        DataBlock(tau, kap, -1, I),
        DataBlock(kap, kap, 1, I),
    ]
    cone_blocks = ConeBlock{T}[]
    for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
        (z_k, s_k) = (z[idxs_k], s[idxs_k])
        (primal_k, dual_k) = Cones.use_dual_barrier(cone_k) ? (z_k, s_k) : (s_k, z_k)
        push!(data_blocks, DataBlock(s_k, dual_k, 1, I))
        push!(cone_blocks, ConeBlock{T}(s_k, primal_k, 1, cone_k, false, I))
    end
    tau_entry = (last(kap), last(tau))
    return BlockSystem{T}(last(kap), false, data_blocks, cone_blocks, tau_entry, [])
end

function block_system(elim::NaiveElim, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G, b, c, h) = model
    (x, y, z) = (1:n, n .+ (1:p), (n + p) .+ (1:q))
    tau = (n + p + q) .+ (1:1)
    data_blocks = [
        DataBlock(x, y, 1, A'),
        DataBlock(x, z, 1, G'),
        DataBlock(x, tau, 1, col(c)),
        DataBlock(y, x, -1, A),
        DataBlock(y, tau, 1, col(b)),
        DataBlock(tau, x, -1, col(c)'),
        DataBlock(tau, y, -1, col(b)'),
        DataBlock(tau, z, -1, col(h)'),
    ]
    cone_blocks = ConeBlock{T}[]
    if elim.use_inv_hess
        push!(data_blocks, DataBlock(z, x, -1, G), DataBlock(z, tau, 1, col(h)))
        for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
            use_inv = !Cones.use_dual_barrier(cone_k)
            push!(cone_blocks, ConeBlock{T}(z[idxs_k], z[idxs_k], 1, cone_k, use_inv, I))
        end
    else
        G = convert(Matrix{T}, G) # for dense products with the Hessians
        for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
            z_k = z[idxs_k]
            @views (G_k, h_k) = (G[idxs_k, :], col(h[idxs_k]))
            if Cones.use_dual_barrier(cone_k)
                push!(data_blocks, DataBlock(z_k, x, -1, G_k), DataBlock(z_k, tau, 1, h_k))
                push!(cone_blocks, ConeBlock{T}(z_k, z_k, 1, cone_k, false, I))
            else
                push!(data_blocks, DataBlock(z_k, z_k, 1, I))
                push!(cone_blocks, ConeBlock{T}(z_k, x, -1, cone_k, false, G_k))
                push!(cone_blocks, ConeBlock{T}(z_k, tau, 1, cone_k, false, h_k))
            end
        end
    end
    tau_entry = (last(tau), last(tau))
    return BlockSystem{T}(last(tau), false, data_blocks, cone_blocks, tau_entry, [])
end

function block_system(::SymIndef, model::Models.Model{T}) where {T <: Real}
    (; n, p, q, A, G) = model
    (x, y, z) = (1:n, n .+ (1:p), (n + p) .+ (1:q))
    data_blocks = [DataBlock(y, x, 1, A), DataBlock(z, x, 1, G)]
    cone_blocks = ConeBlock{T}[]
    for (cone_k, idxs_k) in zip(model.cones, model.cone_idxs)
        use_inv = !Cones.use_dual_barrier(cone_k)
        push!(cone_blocks, ConeBlock{T}(z[idxs_k], z[idxs_k], -1, cone_k, use_inv, I))
    end
    diag_signs = [x => 1, y => -1]
    return BlockSystem{T}(n + p + q, true, data_blocks, cone_blocks, nothing, diag_signs)
end

#=
ways to store and solve a system of blocks, with methods for
- the constructor, given whether the system is symmetric
- load: allocate and set the blocks of the model data
- update: set the blocks that change at each point
- factorize_lhs: return whether that succeeded
- solve_blocks: solve for a right-hand side
- free_memory, if a factorization has memory that is not managed by Julia
=#

abstract type BlockSolver{T <: Real} end

# LU, or Bunch-Kaufman if symmetric and available for T
mutable struct Dense{T <: Real} <: BlockSolver{T}
    lhs::Matrix{T}
    lhs_fact::Matrix{T}
    fact::Factorization{T}
    Dense{T}(::Bool) where {T <: Real} = new{T}()
end

function load(solver::Dense{T}, system::BlockSystem{T}) where {T <: Real}
    lhs = solver.lhs = zeros(T, system.dim, system.dim)
    for (; rows, cols, sgn, mat) in system.data_blocks
        lhs_b = view(lhs, rows, cols)
        copyto!(lhs_b, mat)
        sgn < 0 && rmul!(lhs_b, sgn)
    end
    solver.lhs_fact = zero(lhs)
    return
end

function update(solver::Dense{T}, system::BlockSystem{T}, tau_val::T) where {T <: Real}
    for block in system.cone_blocks
        set_block!(solver.lhs, block, block.cone)
    end
    isnothing(system.tau_entry) || (solver.lhs[system.tau_entry...] = tau_val)
    return
end

# separate so that the cone has a concrete type
function set_block!(lhs::Matrix, block::ConeBlock, cone::Cones.Cone)
    lhs_k = view(lhs, block.rows, block.cols)
    if block.mat isa UniformScaling
        copyto!(lhs_k, (block.use_inv ? Cones.inv_hess : Cones.hess)(cone))
    else
        (block.use_inv ? Cones.inv_hess_prod! : Cones.hess_prod!)(lhs_k, block.mat, cone)
    end
    block.sgn < 0 && rmul!(lhs_k, block.sgn)
    return
end

function factorize_lhs(solver::Dense, system::BlockSystem)
    solver.fact = if system.is_symmetric
        symm_fact_copy!(Symmetric(solver.lhs_fact, :L), Symmetric(solver.lhs, :L))
    else
        nonsymm_fact_copy!(solver.lhs_fact, solver.lhs)
    end
    return issuccess(solver.fact)
end

function solve_blocks(solver::Dense, sol::Vector, rhs::Vector)
    ldiv!(sol, solver.fact, rhs)
    return
end

#=
a cache for a sparse factorization

in a symmetric system, a cone block -B with B = Diagonal(E) + u * u' - v * v' can be stored as
[-Diagonal(E) u v; u' 1 0; v' 0 -1], since eliminating the last two rows gives -B. The added rows
are after those of the system, first the rows u of all of these cones and then the rows v. The
matrix stays quasidefinite because Diagonal(E) - v * v' is positive definite
=#
mutable struct Sparse{T <: Real} <: BlockSolver{T}
    fact_cache::Union{SparseNonSymCache{T}, SparseSymCache{T}}
    lhs::SparseMatrixCSC{T}
    tau_idx::Int
    full_blocks::Vector{ConeBlock{T}}
    split_blocks::Vector{ConeBlock{T}}
    rhs::Vector{T}
    sol::Vector{T}
    function Sparse{T}(
        is_symmetric::Bool;
        fact_cache = (is_symmetric ? SparseSymCache{T}() : SparseNonSymCache{T}()),
    ) where {T <: Real}
        cache_type = (is_symmetric ? SparseSymCache{T} : SparseNonSymCache{T})
        fact_cache isa cache_type ||
            throw(ArgumentError("`fact_cache` must be a `$cache_type` for this system"))
        solver = new{T}()
        solver.fact_cache = fact_cache
        return solver
    end
end

# whether the block of a cone takes fewer entries with the two added rows
function is_split(cone::Cones.Cone)
    dim = Cones.dimension(cone)
    return Cones.has_hess_terms(cone) && 3 * dim + 2 < div(dim * (dim + 1), 2)
end

function load(solver::Sparse{T}, system::BlockSystem{T}) where {T <: Real}
    solver.fact_cache.analyzed = false
    # integer type supported by the sparse factorization
    Ti = int_type(solver.fact_cache)
    triplets = (Ti[], Ti[], T[])
    for (; rows, cols, sgn, mat) in system.data_blocks
        if mat isa UniformScaling
            append!.(triplets, (rows, cols, fill(sgn * T(mat.λ), length(rows))))
        else
            (I_b, J_b, V_b) = findnz(sparse(mat))
            I_b .+= first(rows) - 1
            J_b .+= first(cols) - 1
            V_b .*= sgn
            append!.(triplets, (I_b, J_b, V_b))
        end
    end
    @assert all(block -> block.mat isa UniformScaling, system.cone_blocks)
    is_split_block(block) = system.is_symmetric && is_split(block.cone)
    split_blocks = solver.split_blocks = filter(is_split_block, system.cone_blocks)
    full_blocks = solver.full_blocks = filter(!is_split_block, system.cone_blocks)
    for block in full_blocks
        add_pattern!(triplets, block, block.cone, system.is_symmetric)
    end
    num_split = length(split_blocks)
    dim = system.dim + 2 * num_split
    for (i, (; rows, cols)) in enumerate(split_blocks)
        u = system.dim + i
        for (row, sgn) in ((u, 1), (u + num_split, -1))
            append!.(triplets, (fill(row, length(cols)), cols, ones(T, length(cols))))
            push!.(triplets, (row, row, T(sgn)))
        end
        append!.(triplets, (rows, cols, ones(T, length(cols))))
    end
    for (idxs, sgn) in system.diag_signs
        vals = fill(sgn * T(diag_min(solver.fact_cache)), length(idxs))
        append!.(triplets, (idxs, idxs, vals))
    end
    if !isnothing(system.tau_entry)
        push!.(triplets, (system.tau_entry..., one(T)))
    end
    lhs = solver.lhs = sparse(triplets..., dim, dim)
    # without added rows, the solves use the vectors of the system
    work_dim = (num_split == 0 ? 0 : dim)
    solver.rhs = zeros(T, work_dim)
    solver.sol = zeros(T, work_dim)

    if !isnothing(system.tau_entry)
        (row, col) = system.tau_entry
        idxs = nzrange(lhs, col)
        solver.tau_idx = idxs[findfirst(i -> lhs.rowval[i] == row, idxs)]
    end
    return
end

# separate so that the cone has a concrete type
function add_pattern!(
    (Is, Js, Vs)::Tuple,
    block::ConeBlock{T},
    cone::Cones.Cone{T},
    is_symmetric::Bool,
) where {T <: Real}
    nz_idxs = if block.use_inv
        is_symmetric ? Cones.inv_hess_nz_idxs_col_tril : Cones.inv_hess_nz_idxs_col
    else
        is_symmetric ? Cones.hess_nz_idxs_col_tril : Cones.hess_nz_idxs_col
    end
    for (j, col) in enumerate(block.cols)
        rows = view(block.rows, nz_idxs(cone, j))
        append!(Is, rows)
        append!(Js, Iterators.repeated(col, length(rows)))
        append!(Vs, Iterators.repeated(one(T), length(rows)))
    end
    return
end

function update(solver::Sparse{T}, system::BlockSystem{T}, tau_val::T) where {T <: Real}
    for block in solver.full_blocks
        set_block!(solver.lhs, block, block.cone)
    end
    for block in solver.split_blocks
        set_split_block!(solver.lhs, block, block.cone)
    end
    isnothing(system.tau_entry) || (solver.lhs.nzval[solver.tau_idx] = tau_val)
    return
end

function set_block!(lhs::SparseMatrixCSC, block::ConeBlock, cone::Cones.Cone)
    H_k = (block.use_inv ? Cones.inv_hess : Cones.hess)(cone)
    op = (block.sgn < 0 ? (-) : identity)
    set_hess_block!(op, lhs, first(block.rows) - 1, first(block.cols) - 1, H_k)
    return
end

# in the lower triangle, the columns of the cone have no entries of the data, which is in the columns
# before them. So each has 3 entries, of -Diagonal(E), u and v
function set_split_block!(lhs::SparseMatrixCSC, block::ConeBlock, cone::Cones.Cone)
    (; cols, use_inv) = block
    idxs = lhs.colptr[first(cols)]:(lhs.colptr[last(cols) + 1] - 1)
    @views entries = reshape(lhs.nzval[idxs], 3, :)
    @views (E, u, v) = (entries[1, :], entries[2, :], entries[3, :])
    Cones.split_hess!(E, u, v, cone, use_inv)
    E .*= -1
    return
end

function factorize_lhs(solver::Sparse, system::BlockSystem)
    system.is_symmetric || return update_fact(solver.fact_cache, solver.lhs)
    (x, y) = first.(system.diag_signs)
    u = system.dim .+ eachindex(solver.split_blocks)
    return update_fact(solver.fact_cache, solver.lhs, x, y, u)
end

function solve_blocks(solver::Sparse, sol::Vector, rhs::Vector)
    if isempty(solver.split_blocks)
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

# MINRES for a symmetric system, using only products with the blocks, which can be linear operators
# TODO precondition, tune tolerances, start from a good guess
mutable struct Indirect{T <: Real} <: BlockSolver{T}
    lhs::LinearMaps.LinearMap{T}
    function Indirect{T}(is_symmetric::Bool) where {T <: Real}
        is_symmetric || throw(ArgumentError("`Indirect` needs a symmetric system"))
        return new{T}()
    end
end

function load(solver::Indirect{T}, system::BlockSystem{T}) where {T <: Real}
    @assert all(block -> block.mat isa UniformScaling, system.cone_blocks)
    function mul_blocks!(b::AbstractVector, a::AbstractVector)
        fill!(b, 0)
        # each row has at most one cone block
        for (; rows, cols, sgn, cone, use_inv) in system.cone_blocks
            b_k = view(b, rows)
            (use_inv ? Cones.inv_hess_prod! : Cones.hess_prod!)(b_k, view(a, cols), cone)
            sgn < 0 && rmul!(b_k, sgn)
        end
        @views for (; rows, cols, sgn, mat) in system.data_blocks
            mul!(b[rows], mat, a[cols], sgn, true)
            mul!(b[cols], mat', a[rows], sgn, true)
        end
        return b
    end
    solver.lhs = LinearMaps.LinearMap{T}(
        mul_blocks!,
        system.dim;
        ismutating = true,
        issymmetric = true,
    )
    return
end

# the products use the cones at the current point, and there is no factorization
update(::Indirect{T}, ::BlockSystem{T}, ::T) where {T <: Real} = nothing
factorize_lhs(::Indirect, ::BlockSystem) = true

function solve_blocks(solver::Indirect, sol::Vector, rhs::Vector)
    fill!(sol, 0)
    IterativeSolvers.minres!(sol, solver.lhs, rhs; initially_zero = true)
    return
end

#=
the system solvers
=#

mutable struct BlockSystemSolver{T <: Real, E <: Elimination, S <: BlockSolver{T}} <:
               SystemSolver{T}
    const elim::E
    const block_solver::S
    system::BlockSystem{T}
    rhs_sub::Point{T}
    sol_sub::Point{T}
    sol_const::Point{T}
    rhs_const::Point{T}
    function BlockSystemSolver{T, E, S}(elim::E; options...) where {T <: Real, E, S}
        block_solver = S(is_symmetric(E); options...)
        if elim isa NaiveElim && !elim.use_inv_hess && S !== Dense{T}
            @warn(
                "NaiveElim$(nameof(S))SystemSolver is not implemented with " *
                "`use_inv_hess` set to `false`, using `true` instead."
            )
            elim = NaiveElim(true)
        end
        return new{T, E, S}(elim, block_solver)
    end
end

function BlockSystemSolver{T, E, S}(; options...) where {T <: Real, E, S}
    return BlockSystemSolver{T, E, S}(E(); options...)
end

function BlockSystemSolver{T, NaiveElim, S}(;
    use_inv_hess::Bool = true,
    options...,
) where {T <: Real, S}
    return BlockSystemSolver{T, NaiveElim, S}(NaiveElim(use_inv_hess); options...)
end

const NaiveSystemSolver{T} = BlockSystemSolver{T, Naive}
const NaiveDenseSystemSolver{T} = BlockSystemSolver{T, Naive, Dense{T}}
const NaiveSparseSystemSolver{T} = BlockSystemSolver{T, Naive, Sparse{T}}
const NaiveElimSystemSolver{T} = BlockSystemSolver{T, NaiveElim}
const NaiveElimDenseSystemSolver{T} = BlockSystemSolver{T, NaiveElim, Dense{T}}
const NaiveElimSparseSystemSolver{T} = BlockSystemSolver{T, NaiveElim, Sparse{T}}
const SymIndefSystemSolver{T} = BlockSystemSolver{T, SymIndef}
const SymIndefDenseSystemSolver{T} = BlockSystemSolver{T, SymIndef, Dense{T}}
const SymIndefSparseSystemSolver{T} = BlockSystemSolver{T, SymIndef, Sparse{T}}
const SymIndefIndirectSystemSolver{T} = BlockSystemSolver{T, SymIndef, Indirect{T}}

function solver_name(::BlockSystemSolver{T, E, S}) where {T, E, S}
    return "$(nameof(E))$(nameof(S))SystemSolver"
end

free_memory(syssolver::BlockSystemSolver) = free_memory(syssolver.block_solver)
function reset_shift(syssolver::SymIndefSparseSystemSolver)
    return reset_shift(syssolver.block_solver.fact_cache)
end

function load(syssolver::BlockSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    system = syssolver.system = block_system(syssolver.elim, solver.model)
    load(syssolver.block_solver, system)
    syssolver.elim isa Naive || setup_point_sub(syssolver, solver.model)
    return syssolver
end

function update_lhs(syssolver::BlockSystemSolver{T}, solver::Solver{T}) where {T <: Real}
    tau = solver.point.tau[]
    update(syssolver.block_solver, syssolver.system, solver.mu / tau / tau)
    solver.time_upfact +=
        @elapsed is_factorized = factorize_lhs(syssolver.block_solver, syssolver.system)
    if is_factorized && isnothing(syssolver.system.tau_entry)
        solve_subsystem3(syssolver, solver, syssolver.sol_const, syssolver.rhs_const)
    end
    return is_factorized
end

function solve_system(
    syssolver::NaiveSystemSolver{T},
    ::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    solve_blocks(syssolver.block_solver, sol.vec, rhs.vec)
    return sol
end

function solve_subsystem4(
    syssolver::NaiveElimSystemSolver{T},
    solver::Solver{T},
    sol::Point{T},
    rhs::Point{T},
) where {T <: Real}
    (; rhs_sub, sol_sub) = syssolver
    dim4 = length(rhs_sub.vec)
    @views copyto!(rhs_sub.vec, rhs.vec[1:dim4])
    for (k, cone_k) in enumerate(solver.model.cones)
        setup_rhs_z_k(rhs_sub, rhs, k, cone_k, syssolver.elim.use_inv_hess)
    end
    rhs_sub.vec[end] += rhs.kap[]
    solve_blocks(syssolver.block_solver, sol_sub.vec, rhs_sub.vec)
    @views copyto!(sol.vec[1:dim4], sol_sub.vec)
    return sol
end

# right-hand side of the rows of z_k after eliminating s_k, a separate method so that the cone
# has a concrete type
function setup_rhs_z_k(
    rhs_sub::Point{T},
    rhs::Point{T},
    k::Int,
    cone_k::Cones.Cone{T},
    use_inv_hess::Bool,
) where {T <: Real}
    (sub_k, z_k, s_k) = (rhs_sub.z_views[k], rhs.z_views[k], rhs.s_views[k])
    if Cones.use_dual_barrier(cone_k)
        @. sub_k = z_k + s_k
    elseif use_inv_hess
        Cones.inv_hess_prod!(sub_k, s_k, cone_k)
        @. sub_k += z_k
    else
        Cones.hess_prod!(sub_k, z_k, cone_k)
        @. sub_k += s_k
    end
    return
end

function setup_rhs3_k(
    ::SymIndefSystemSolver{T},
    cone_k::Cones.Cone{T},
    k::Int,
    rhs::Point{T},
    ::Point{T},
    rhs_sub::Point{T},
) where {T <: Real}
    setup_rhs_z_k(rhs_sub, rhs, k, cone_k, true)
    rhs_sub.z_views[k] .*= -1
    return
end

function solve_subsystem3(syssolver::SymIndefSystemSolver, ::Solver, sol::Point, rhs::Point)
    solve_blocks(syssolver.block_solver, sol.vec, rhs.vec)
    return sol
end
