#=
Copyright (c) 2018-2022 Chris Coey, Lea Kapelevich, and contributors

This Julia package Hypatia.jl is released under the MIT license; see LICENSE
file in the root directory or at https://github.com/jump-dev/Hypatia.jl
=#

#=
automatic choice of the system solver, from the numbers of operations of the factorizations

an operation of a sparse factorization takes longer than one of a dense factorization, so we use
SymIndefSparse only if it needs fewer operations by a factor of sparse_op_cost, over
typical_num_iters iterations. These two constants are from experiments, and the results do not
depend much on them. The numbers of operations depend only on the dimensions, the cones, and the
nonzeros of A and G, so the choice is reproducible
=#

const sparse_op_cost = 30
const typical_num_iters = 20

# the system solver to use if the sparse one is not better. QRCholDense needs the preprocessing
function dense_syssolver(solver::Solver{T}) where {T <: Real}
    return solver.preprocess ? QRCholDenseSystemSolver{T}() : SymIndefDenseSystemSolver{T}()
end

# whether to use SymIndefSparse instead of the dense system solver in solver.config
function is_sparse_better(solver::Solver{T}) where {T <: Real}
    # the sparse solver is only available for Float64
    can_be_sparse = USE_GPL_LIBS && T <: Float64
    (can_be_sparse && solver.reduce !== true && solver.use_dense_model !== true) ||
        return false

    model = solver.model
    max_ops = num_ops(solver.config.syssolver, solver) / sparse_op_cost
    # often this shows that the dense solver is better, and there is no need to set up the matrix
    min_factor_ops(model) < max_ops || return false

    block_solver = SymIndefSparseSystemSolver{T}().block_solver
    load(block_solver, block_system(SymIndef(), model))
    return fact_ops(block_solver.fact_cache, block_solver.lhs) < max_ops
end

# numbers of operations at each iteration, for matrices A and G without dependent equalities

function num_ops(::SymIndefDenseSystemSolver, solver::Solver)
    (; n, p, q) = solver.model
    return float(n + p + q)^3 / 3
end

function num_ops(::QRCholDenseSystemSolver, solver::Solver)
    (; n, p, q) = solver.model
    (; reduce, use_dense_model) = solver.config
    m = n - p # dimension of the matrix of the primal form
    if reduce || iszero(p)
        m = min(m, q - m) # the dual form is also possible
    end
    m = float(max(m, 0))
    # the QR factorization of the setup is only needed once, and it is dense unless G stays sparse.
    # The elimination of equalities makes G dense
    is_dense = use_dense_model || (reduce && !iszero(p))
    setup_ops = (is_dense ? 2 * float(n)^2 * (p + q) : 0.0)
    return q * m^2 + m^3 / 3 + setup_ops / typical_num_iters
end

# lower bound of Σⱼ lⱼ² for the matrix of SymIndef, if column j of the factor has lⱼ entries. This is
# the number of operations of SymIndefSparse. Each entry (i, j) of the lower triangle of the matrix is
# also in the factor, in column i or j. So if N entries have their rows and columns among d indices,
# then the sum over these columns is at least N² / d. We use this for the whole matrix, and for the
# block of each cone, with its added rows if it is split. If the block is full, the sum is at least
# 1² + 2² + ... + d²
function min_factor_ops(model::Models.Model)
    (; n, p, q, A, G, cones) = model
    cone_dims = map(cone -> Cones.dimension(cone) + 2 * is_split(cone), cones)
    num_cone_nz = map(cones) do cone
        is_split(cone) && return 3.0 * Cones.dimension(cone) + 2
        use_hess = Cones.use_dual_barrier(cone)
        nz_idxs =
            (use_hess ? Cones.hess_nz_idxs_col_tril : Cones.inv_hess_nz_idxs_col_tril)
        return sum(j -> length(nz_idxs(cone, j)), 1:Cones.dimension(cone); init = 0.0)
    end
    num_all_nz =
        n + p + count(!iszero, A) + count(!iszero, G) + sum(num_cone_nz; init = 0.0)
    min_ops(N, d) = (2N == d * (d + 1) ? N * (2d + 1) / 3 : N^2 / d)
    cones_ops = sum(min_ops.(num_cone_nz, cone_dims); init = 0.0)
    return max(num_all_nz^2 / (n + p + sum(cone_dims; init = 0)), cones_ops)
end
