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

`Solvers.has_result(solver)` is `true` if there is a solution or certificate for the current model, which may be inaccurate, depending on the status.
Otherwise, for example after modifying the model, the objective values are `NaN`, and `get_x`, `get_y`, `get_z` and `get_s` throw an error.

Every solution or certificate passes the tests for its status on the rescaled model with all constraints, including the dependent ones that the preprocessing removes and those that `QRCholDenseSystemSolver` eliminates.
The preprocessing can already find a certificate from contradictory equality constraints, after 0 iterations.
The iterations do not correct rounding errors in the eliminated constraints, which can be large if equality constraints are nearly dependent.
If the solver then stops early or with a near status, a larger value of the option `init_tol_qr` can help, for example `sqrt(eps(T))`, so that such constraints count as dependent and are removed.
But this can also remove a constraint that matters. The solution still meets it within the tolerance, but the result can be wrong, in the worst case `Optimal` for an infeasible model.
The option also applies to the equality constraints of the dual.

The meaning of each status below is for the rescaled model.
It holds up to the rounding errors of the computed residuals and objective values, and if `s` and `z` are in their cones, which the solver can only test in the number type that it uses.

The option `tol`, which is `sqrt(eps(T))` by default and so `1.5e-8` for `Float64`, is the accuracy of a solution. It must be between 0 and 1.
The status `Optimal` means that the solution is feasible for a close model, and that both objective values are close to the optimal value of that model:

- Each entry of `c`, `b` and `h` changes by at most `tol` times the sum of one and the largest absolute value in that vector.
- The difference between the objective values and the optimal value is at most `tol` times the smaller absolute value of the two objective values, or `tol` if that is less than one. These are the objective values of the given model, not of the rescaled one, but without the constant term of the objective. So if the constant nearly cancels the rest of the objective, the objective value can be much less accurate relative to its own size.

If the absolute values of the objective are smaller than one, `tol` is an absolute accuracy.
For example, if `2^-30 x` is minimized subject to `x >= 1`, the solution `x = 2` is accurate enough with the default `tol` for `Float64`.
To make the accuracy relative, multiply the objective by a factor that makes its absolute values about one. Once they are above one, a larger factor does not tighten the relative gap that is allowed.

`NearOptimal` means the same with `sqrt(tol)` instead of `tol`, which is half of the digits.
The solver only tests whether `NearOptimal` or another near status holds if it stops because of slow progress, a limit, or a numerical failure.

The status `PrimalInfeasible` means that `z` and `y` prove two statements:

- The rescaled model has no solution `x` for which the sum of the absolute values is less than about `eps(T)^(-3/4)`, which is `5.5e11` for `Float64`. So it may have larger solutions, and then the status is still `PrimalInfeasible`.
- A close model is infeasible. Each entry of `A` and `G` changes by at most `tol` times the smaller of the largest absolute values in its row and in its column of `[A; G]`. A row or column of zeros does not count, so only the other one limits its entries, and if both are zero, the largest absolute value in `A` and `G` does.

`DualInfeasible` means that `x` and `s` prove the same for the dual solutions `y` and `z`, so the close model itself is infeasible or unbounded.
The size does not depend on `tol`.
It is chosen because for larger solutions, the rounding errors of the constraints can exceed even what `NearOptimal` allows with the default `tol`.
For the near statuses `NearPrimalInfeasible` and `NearDualInfeasible`, the size is only about `eps(T)^(-1/2)`, or `6.7e7` for `Float64`.
A model has such large solutions, for example, if a small coefficient matters because `b` or `h` is very large. Then choose other units, or a number type with more digits.
Because of rounding, both statements are only proved for a model whose entries differ from those of the rescaled model by at most about `k * eps(T) / 2` times their absolute values, where `k` is the largest number of nonzeros in a row or column of `[A; G]`, in `[b; h]` or in `c`, if no product underflows.
So a model that has a solution can be called infeasible if such a change removes the solution. This is more likely with a tight `tol` or `rescale = false`.
If the solver keeps `A` or `G` as a linear operator, this bound of the rounding errors does not apply, and the second statement is not tested.

The status `PrimalIllPosed` means that `z` and `y` prove that a model close to the rescaled one has no strictly feasible point.
Up to rounding errors in the data, each entry of `G` changes by at most `eps(T)^(3/4)`, or `1.8e-12` for `Float64`, times the largest absolute value in its row, so zero rows stay zero, and each entry of `h` by at most this value times the larger of that and its own absolute value.
`DualIllPosed` means the same for the dual of a close model, with the proof `x` and `s`: `A` and `G` change relative to the largest absolute values in the columns of `[A; G]`, and each entry of `c` relative to the larger of that and its own absolute value.
For the near statuses `NearPrimalIllPosed` and `NearDualIllPosed`, this value is `sqrt(eps(T))`.
The close model may have no optimal solution, or different primal and dual optimal values, although the given model may have a solution.
The result is this proof, with the rescaling and preprocessing undone, and not a solution, as for an infeasible model.
If the data are near the limits of the number type, undoing the rescaling can round entries of the proof, even all of them, to zero.
These statuses are not used if the solver keeps `A` or `G` as a linear operator.
In MathOptInterface, the termination status is `OTHER_LIMIT`, and the dual or the primal status is `REDUCTION_CERTIFICATE`, or `NEARLY_REDUCTION_CERTIFICATE` for a near status.
There, with `DualIllPosed` or `NearDualIllPosed`, the value of a constraint can include its constant, so check the proof with the values of the variables.

The status `NonfiniteData`, which is `INVALID_MODEL` in MathOptInterface, means that the data have entries that are `NaN`, infinite, or too large for the number type of the solver.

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

The options of the solver, such as its tolerance and limits, are listed under [`Solvers.Solver`](@ref).
They are keyword arguments of `Hypatia.Optimizer`, like `verbose` above, and can also be set on a JuMP model, for the next solve:

```@example jump
set_attribute(model, "tol", 1e-9)
set_attribute(model, "iter_limit", 200)
nothing # hide
```

The solver-independent functions `set_silent` and `set_time_limit_sec` also work.

### System solvers

By default, Hypatia chooses one of two system solvers for each model, and the log shows which one.
`QRCholDenseSystemSolver` works with dense matrices and eliminates the equality constraints from the model, which the other system solvers keep.
`SymIndefSparseSystemSolver` is used if its factorizations are expected to be much faster, which is often the case for large models with sparse data, unless they have large matrix, polynomial, separable spectral or log perspective cones.
It is only available for `Float64`, and if Julia was built with the GPL libraries, as the official binaries are.
It can be less accurate, and Hypatia does not solve again with the other one if it stops early.
In that case, try the dense one:

```@example jump
set_attribute(model, "syssolver", Hypatia.Solvers.QRCholDenseSystemSolver{Float64}())
nothing # hide
```

For some large models, factorizations take too much time or memory, but products with the constraint matrices are fast.
`SymIndefIndirectSystemSolver` uses only these products, in a conjugate gradient method, although some cones still factorize matrices of their own size.
So the matrices can be linear operators, such as a fast Fourier transform, that are never converted to matrices.
All other system solvers convert a linear operator to a dense matrix first, which can need much more memory.
`SymIndefIndirectSystemSolver` is never chosen automatically:

- It can be much faster if the products are fast and the method needs few steps, for example to recover a sparse signal from some entries of its transform, or to complete a matrix by minimizing its nuclear norm.
- It is usually much slower for models that `SymIndefSparseSystemSolver` solves fast, for dense matrices, and for semidefinite models with many constraints.
- The number of steps usually increases near the solution, so a solve can take very long or stop at the time limit. A looser `tol` such as `1e-4` can help.
- It does not remove dependent equality constraints, and does not always find a proof if they contradict each other.
- If `A` or `G` stays a linear operator, its entries are not known, so Hypatia does not rescale the model. Choose units in which the rows and columns of `A` and `G` and the vectors `c`, `b` and `h` have largest absolute values near one. Hypatia also cannot test whether a proof of infeasibility only holds because small entries count as zero, so a model with a large solution can be reported as infeasible.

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
