# Solving conic models

Hypatia can be accessed through a low-level native Julia interface or through open-source modeling tools such as [JuMP](https://github.com/jump-dev/JuMP.jl) and [Convex.jl](https://github.com/jump-dev/Convex.jl).
The native interface is more expressive, allowing Hypatia to solve conic models expressed with generic real floating point types and structured matrices or linear operators, for example.
However, it is typically sufficient and more convenient to use JuMP.

## Native interface

```@meta
CurrentModule = Hypatia.Solvers
```

Hypatia's [`Solvers`](@ref) module provides a [`Solver`](@ref) type with low-level functions for solving models and querying solve information and conic certificates; see [Solvers module](@ref).

Below is a simple example of a spectral norm optimization problem:

```julia
using LinearAlgebra
import Hypatia
import Hypatia.Cones
import Hypatia.Solvers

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
```

Now we call optimize and query the solution:

```julia
julia> solver = Solvers.Solver{T}(verbose = true);


julia> Solvers.load(solver, model);


julia> Solvers.solve(solver);

 iter        p_obj        d_obj |  abs_gap    x_feas    z_feas |      tau       kap        mu | dir_res     prox  step     alpha
    0   2.0000e+00   0.0000e+00 | 4.00e+00  5.00e-01  6.57e-01 | 1.00e+00  1.00e+00  1.00e+00 |
    1   3.8897e+00   4.1494e+00 | 4.93e-01  1.66e-01  2.18e-01 | 4.53e-01  5.68e-01  1.50e-01 | 6.9e-77  8.5e-01  co-a  8.50e-01
    2   4.4355e+00   4.4421e+00 | 1.47e-02  5.71e-03  7.51e-03 | 3.94e-01  1.61e-02  4.21e-03 | 8.6e-78  5.1e-01  co-a  9.70e-01
...
   17   4.4716e+00   4.4716e+00 | 3.03e-29  4.67e-29  6.13e-29 | 1.81e-01  3.41e-29  7.29e-30 | 1.4e-53  6.7e-01  co-a  9.90e-01
   18   4.4716e+00   4.4716e+00 | 2.63e-30  5.19e-30  6.82e-30 | 1.62e-01  3.97e-30  6.55e-31 | 2.3e-51  7.1e-02  co-a  9.00e-01
   19   4.4716e+00   4.4716e+00 | 2.61e-32  5.26e-32  6.91e-32 | 1.60e-01  3.89e-32  6.46e-33 | 1.2e-50  1.5e-01  co-a  9.90e-01
optimal solution found; terminating

status is Optimal after 19 iterations and 8.882 seconds

julia> Solvers.get_status(solver)
Optimal::Status = 6

julia> Solvers.get_primal_obj(solver)
4.471558650167078162117872316906101796081972695743086538582687202184863517594493

julia> Solvers.get_dual_obj(solver)
4.471558650167078162117872316906028938439877347781966372681335051180690995752272

julia> Solvers.get_x(solver)
13-element Vector{BigFloat}:
 4.471558650167078162117872316906101796081972695743086538582687202184863517594493
 0.6282647403425017462653765184128734494717354167785384573524570418525516320306831
 0.7805192636751863212619918367386526773797341002221987008492435934688046661687234
 0.4528085872833483475480052852928616827393207455087733301845521363742556838068964
 0.6159379234562881388343599273704131300236825134100045169899537260829925839670299
 ⋮
 0.7781487141858242521359579369584559702841674641596422122603911226949569097632925
 0.996701073768297388003237998693945438547058106183151999685463895984169461656344
 0.3957962734304712984027600906463641671741550347205775496403119031978868351828189
 0.9687723486428305944734134765672297717348220108061091370940718850178688186467544
```

## MathOptInterface and JuMP

```@meta
CurrentModule = Hypatia
```

[JuMP](https://github.com/jump-dev/JuMP.jl) is generally more user-friendly than Hypatia's native interface, though it may make sense to try the more-expressive native interface for large dense or structured models.
Hypatia exports MathOptInterface wrappers for Hypatia's solver (see [`Optimizer`](@ref)) and predefined cones (see [MathOptInterface cones](@ref)).

Below is a simple example from D-optimal experiment design:

```julia
using LinearAlgebra
using JuMP
using Hypatia

model = Model(() -> Hypatia.Optimizer(verbose = false))
@variable(model, x[1:3] >= 0)
@constraint(model, sum(x) == 5)
@variable(model, hypo)
@objective(model, Max, hypo)
V = rand(2, 3)
Q = V * diagm(x) * V'
aff = vcat(hypo, [Q[i, j] for i in 1:2 for j in 1:i]...)
@constraint(model, aff in MOI.RootDetConeTriangle(2))
```

The model is now:

```julia
julia> model
A JuMP Model
├ solver: Hypatia
├ objective_sense: MAX_SENSE
│ └ objective_function_type: VariableRef
├ num_variables: 4
├ num_constraints: 5
│ ├ AffExpr in MOI.EqualTo{Float64}: 1
│ ├ Vector{AffExpr} in MOI.RootDetConeTriangle: 1
│ └ VariableRef in MOI.GreaterThan{Float64}: 3
└ Names registered in the model
  └ :hypo, :x
```

Now we call optimize and query the solution:

```julia
julia> optimize!(model)


julia> termination_status(model)
OPTIMAL::TerminationStatusCode = 1

julia> objective_value(model)
1.0903625306405311

julia> value.(x)
3-element Vector{Float64}:
 6.479222189881284e-7
 2.49999992333998
 2.4999994287378002
```
