# Solving conic models

Hypatia can be accessed through a low-level native Julia interface or through open-source modeling tools such as [JuMP](https://github.com/jump-dev/JuMP.jl) and [Convex.jl](https://github.com/jump-dev/Convex.jl).
The native interface is more expressive, allowing the model data to be structured matrices or linear operators, for example.
However, it is typically sufficient and more convenient to use JuMP.

## Native interface

```@meta
CurrentModule = Hypatia.Solvers
```

Hypatia's [`Solvers`](@ref) module provides a [`Solver`](@ref) type with low-level functions for solving models and querying solve information and conic certificates; see [Solvers module](@ref).

The example below computes the spectral norm of a 3 by 4 matrix.
The equality constraints fix `x[2:end]` to `b`, and the cone constraint makes `x[1]` an upper bound on the spectral norm of the matrix with entries `b + h[2:end]`.

```@example native
using LinearAlgebra
import Hypatia
import Hypatia.Cones
import Hypatia.Solvers
import Random
Random.seed!(1)

T = BigFloat
(Xn, Xm) = (3, 4)
dim = Xn * Xm
c = vcat(one(T), zeros(T, dim))
A = hcat(zeros(T, dim, 1), Matrix{T}(I, dim, dim))
b = rand(T, dim)
G = -one(T) * I
h = vcat(zero(T), rand(T, dim))
cones = [Cones.EpiNormSpectral{T, T}(Xn, Xm)]
model = Hypatia.Models.Model{T}(c, A, b, G, h, cones);
nothing # hide
```

Now we load the model, solve it and query the solution.
The log gives the size of the loaded model and, since the equality constraints are eliminated here, the size that is solved:

```@repl native
solver = Solvers.Solver{T}(verbose = true);
Solvers.load(solver, model);
Solvers.solve(solver);
Solvers.get_status(solver)
Solvers.get_primal_obj(solver)
Solvers.get_dual_obj(solver)
Solvers.get_x(solver)
```

### Termination statuses

After a solve, `Solvers.get_status(solver)` says how it ended.
With JuMP, `raw_status(model)` returns this name, and `termination_status(model)` returns the corresponding MathOptInterface status, which is `OTHER_LIMIT` for `IllPosed`.
The tests below are for the primal ``\min c'x : Ax = b, Gx + s = h, s \in \mathcal{K}`` and dual ``\max -b'y - h'z : A'y + G'z + c = 0, z \in \mathcal{K}^*``, and the tolerances are options of [`Solver`](@ref).
`s` and `z` are always in the cones, so only equalities and objective values need tests.
Unless stated otherwise, the tests are for the model after preprocessing and rescaling, without the constant of the objective, and the size of a vector is its largest absolute entry.

`Optimal`: `x, y, z, s` is nearly a solution of the primal and the dual.
The sizes of the residuals of the three equalities are at most `tol_feas`, relative to one plus the size of `b`, `h` or `c`.
The gap is small: `s'z` is at most `tol_abs_opt`, or the smaller of `s'z` and the distance between the two objective values is at most `tol_rel_opt`, relative to the smaller absolute objective value, or to one if that is larger.

`PrimalInfeasible`: `y, z` is nearly a proof that no feasible point exists, that is, `A'y + G'z` is nearly zero and `-b'y - h'z` is positive.
It is only considered if `-b'y - h'z` is more than `eps(T)`, where `T` is the number type, and `tau`, the homogenizing variable of the embedding, is at most `tol_tau_infeas`.
Then two tests decide whether it is good enough:

 1. *How large would a feasible point have to be?* The size of `A'y + G'z` is at most `tol_infeas` times `-b'y - h'z`. Then the absolute entries of any feasible `x` sum to at least `1 / tol_infeas`.
 2. *Is it an exact proof for nearby data?* Changing one row of `A` or `G` slightly must make it exact. This test uses the model before preprocessing and rescaling, and divides each row of `A` and `G`, and then each column of the two together, by its largest absolute entry. The rows of a cone share one divisor, except for the nonnegative cone, and a divisor of zero is replaced by one. With the same divisors for both models, no entry may change by more than `tol_feas`, and `-b'y - h'z` must be positive for this model too. So `1e-12 x ≥ 0` counts as much as `x ≥ 0`, which is the same constraint. This test is skipped if `A` or `G` was given as a linear operator.

`DualInfeasible`: `x` is nearly a direction in which the primal objective improves forever, that is, `Ax` and `Gx + s` are nearly zero and `c'x` is negative.
If such a direction is exact and the primal has a feasible point, the primal is unbounded.
The same conditions and tests are applied to `Ax`, `Gx + s` and `-c'x`: the first excludes dual feasible points that are not large, and the second changes one column.

A model with only very large solutions, or one that is within the tolerance of an infeasible model, can still be reported as infeasible.
An unbounded model with bounds of very different sizes can end with a near status or `SlowProgress`.

`PrimalInconsistent` and `DualInconsistent`: preprocessing found that the equalities `Ax = b` or `A'y + G'z + c = 0` have no solution, even without the cones. The tolerances are `init_tol_qr`, for finding dependent equalities, and `tol_inconsistent`, for the residuals of those.
There is no point to return.

`IllPosed`: the solver detected none of the above, and the variables `tau` and `kappa` of the homogeneous embedding are both at most `tol_illposed`.
This can happen if the primal or the dual has no strictly feasible point, for example if the optimal values of the primal and the dual differ, or if the data have entries of very different sizes.
The returned point should not be used.

`NearOptimal`, `NearPrimalInfeasible`, `NearDualInfeasible` and `NearIllPosed`: the solver stopped for one of the reasons below, and its last convergence check passes if the tolerances are multiplied by `near_factor`, which is 1000 by default.

`SlowProgress`, `IterationLimit`, `TimeLimit` and `NumericalFailure`: the reason why the solver stopped.
The last convergence check did not pass, even with the larger tolerances.

## MathOptInterface and JuMP

```@meta
CurrentModule = Hypatia
```

Hypatia provides a MathOptInterface optimizer (see [`Optimizer`](@ref)) and exports sets for its predefined cones (see [MathOptInterface cones](@ref)).

Below is a simple example from D-optimal experiment design:

```@example jump
using LinearAlgebra
using JuMP
using Hypatia
import Random
Random.seed!(1)

model = Model(() -> Hypatia.Optimizer(verbose = false))
@variable(model, x[1:3] >= 0)
@constraint(model, sum(x) == 5)
@variable(model, hypo)
@objective(model, Max, hypo)
V = rand(2, 3)
Q = V * diagm(x) * V'
aff = vcat(hypo, [Q[i, j] for i in 1:2 for j in 1:i]...)
@constraint(model, aff in MOI.RootDetConeTriangle(2))
nothing # hide
```

The model is now:

```@repl jump
model
```

Now we call optimize and query the solution:

```@repl jump
optimize!(model)
termination_status(model)
objective_value(model)
value.(x)
```

### Options

The options of the solver, such as its tolerances and limits, are listed under [`Solvers.Solver`](@ref).
They are keyword arguments of `Hypatia.Optimizer`, like `verbose` above, and all except `default_tol_power` and `default_tol_relax` can also be set on a JuMP model, for the next solve:

```@example jump
set_attribute(model, "tol_feas", 1e-9)
set_attribute(model, "iter_limit", 200)
nothing # hide
```

The solver-independent functions `set_silent` and `set_time_limit_sec` also work.

### Floating point types

JuMP models use `Float64` by default.
For another floating point type, such as `BigFloat`, give the type to both the model and the optimizer:

```@example jump
model = GenericModel{BigFloat}(Hypatia.Optimizer{BigFloat})
set_silent(model)
@variable(model, t)
@objective(model, Min, t)
@constraint(model, [1, 1, t] in MOI.ExponentialCone())
optimize!(model)
value(t)
```

A set that has the floating point type as a parameter must use the same type, for example `MOI.PowerCone(BigFloat(0.5))`.
