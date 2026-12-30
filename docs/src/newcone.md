# Defining a new cone

```@meta
CurrentModule = Hypatia.Cones
```

Hypatia can optimize over any proper cone for which you can evaluate the gradient and Hessian of a logarithmically homogeneous self-concordant barrier (LHSCB).
A new cone is a Julia type with a few methods, and needs no change to Hypatia.
This page defines one, checks it, and uses it from JuMP.

The example is an intersection of two cones that Hypatia already has.
In a model, such an intersection needs no new cone, and one constraint for each cone on the same variables is usually the better choice, here `vcat(t, x) in SecondOrderCone()` and `x in Nonnegatives()`.
A new cone is worth its code if the predefined cones cannot represent a set, or need many more variables and constraints to do so.

## The cone and its barrier

The example cone is the intersection of a second-order cone with nonnegativity of ``x``:

```math
\mathcal{K} = \{ (t, x) \in \mathbb{R} \times \mathbb{R}^n : \lVert x \rVert \leq t, \ x \geq 0 \}.
```

On the interior of the cone, the barrier function is

```math
F(t, x) = -\log(t^2 - \lVert x \rVert^2) - \sum_{i=1}^n \log(x_i).
```

This is an LHSCB because of a general rule: if ``F_1`` and ``F_2`` are LHSCBs for two cones, with parameters ``\nu_1`` and ``\nu_2``, then ``F_1 + F_2`` is an LHSCB for the intersection of the cones, with parameter ``\nu_1 + \nu_2``, if some point is in the interior of both cones.
The rule also holds if each barrier is applied to a linear function of the variables, such as ``x`` as a function of ``(t, x)``, if some point is mapped to the interior of both cones and the intersection contains no line.
Here the parameters are ``2`` for the second-order cone and ``n`` for the nonnegative orthant, so ``\nu = n + 2``.

If two cones in the same space have no common interior point, their intersection lies in a smaller subspace; use equality constraints for the subspace, and a cone in the coordinates of the subspace.

With ``s = (t, x)``, ``J = \mathrm{Diag}(1, -1, \ldots, -1)`` and ``d = s' J s = t^2 - \lVert x \rVert^2``, the derivatives of ``F`` are

```math
\begin{aligned}
\nabla F(s) &= -\tfrac{2}{d} J s - (0, 1 / x),
\\
\nabla^2 F(s) &= \tfrac{4}{d^2} J s s' J - \tfrac{2}{d} J + \mathrm{Diag}(0, 1 / x^2),
\\
-\tfrac{1}{2} \nabla^3 F(s)[v, v] &= \tfrac{1}{d^2} \left( \tfrac{8 a^2}{d} - 2 b \right) J s - \tfrac{4 a}{d^2} J v + (0, w^2 / x^3),
\end{aligned}
```

where ``v = (r, w)`` is a direction, ``a = s' J v``, ``b = v' J v``, and the operations on ``x`` and ``w`` are elementwise.

## The cone type

A cone is a mutable subtype of [`Cone`](@ref).
The default methods of the interface read and write the fields below by name, so a cone that uses these methods needs the fields.
Only `dder3`, for the optional oracle of that name, and `dist`, which is specific to this cone, can be left out.
The default methods also allocate the vectors and reset the flags before a solve, so the constructor only sets the first two fields.

```@example newcone
using LinearAlgebra
import Hypatia
import Hypatia.Cones

mutable struct NonnegBall{T <: Real} <: Cones.Cone{T}
    use_dual_barrier::Bool # whether the model uses the dual of this cone
    dim::Int

    # the current primal and dual points, and oracle values at the primal point
    point::Vector{T}
    dual_point::Vector{T}
    is_feas::Bool
    grad::Vector{T}
    hess::Symmetric{T, Matrix{T}} # stored in the upper triangle
    inv_hess::Symmetric{T, Matrix{T}}
    hess_fact_mat::Symmetric{T, Matrix{T}}
    hess_fact::Factorization{T}
    dder3::Vector{T}

    # whether the values above are for the current point
    feas_updated::Bool
    grad_updated::Bool
    hess_updated::Bool
    inv_hess_updated::Bool
    hess_fact_updated::Bool

    # workspace of the solver, which the oracles must not use
    vec1::Vector{T}
    vec2::Vector{T}

    # data of this cone only
    dist::T # t² - ‖x‖²

    function NonnegBall{T}(dim::Int; use_dual::Bool = false) where {T <: Real}
        cone = new{T}()
        cone.use_dual_barrier = use_dual
        cone.dim = dim
        return cone
    end
end
```

## The oracles

A cone must define:

  - [`get_nu`](@ref), the barrier parameter, unless the constructor sets it in a field `nu`,
  - [`set_initial_point!`](@ref), which sets a point in the interior of the cone,
  - [`update_feas`](@ref), which tests whether the current point is in the interior,
  - [`update_grad`](@ref) and [`update_hess`](@ref), which compute the gradient and Hessian of the barrier at the current point.

The solver uses [`is_feas`](@ref), [`grad`](@ref), and products and factorizations of [`hess`](@ref), which call an `update` function only if its flag is not set for the current point.
Each `update` function stores its result in a field, sets the flag for it, and returns the result.
The feasibility test comes first and the others are only used if it succeeds, so it can store values for them, such as `dist` here.

The feasibility test compares the computed slack, here `dist`, with zero, and needs no tolerance.
The solution of a model is often on the boundary of a cone, so a tolerance would keep the solver away from it.
Rounding errors in the slack should be about as small as those from rounding the entries of the point, relative to the size of the point.
The `dot` in this example is accurate enough for short vectors, but a cone for vectors with thousands of entries should use a compensated sum.

```@example newcone
flip(s) = vcat(s[1], -s[2:end]) # J s

Cones.get_nu(cone::NonnegBall) = cone.dim + 1

function Cones.set_initial_point!(arr::AbstractVector, cone::NonnegBall{T}) where {T}
    arr[1] = sqrt(T(cone.dim + 3) / 2)
    arr[2:end] .= sqrt(T(1) / 2)
    return arr
end

function Cones.update_feas(cone::NonnegBall)
    s = cone.point
    cone.dist = dot(s, flip(s))
    cone.is_feas = (all(>(0), s) && cone.dist > 0)
    cone.feas_updated = true
    return cone.is_feas
end

function Cones.update_grad(cone::NonnegBall)
    (s, d) = (cone.point, cone.dist)
    cone.grad .= -2 / d * flip(s) - vcat(0, inv.(s[2:end]))
    cone.grad_updated = true
    return cone.grad
end

function Cones.update_hess(cone::NonnegBall)
    (s, d) = (cone.point, cone.dist)
    Js = flip(s)
    D = Diagonal(vcat(-2 / d, 2 / d .+ inv.(s[2:end]) .^ 2))
    cone.hess = Symmetric(4 / d^2 * Js * Js' + D)
    cone.hess_updated = true
    return cone.hess
end
nothing # hide
```

Any interior point ``s`` works as the initial point, and the solver uses ``-\nabla F(s)`` as the initial dual point.

A cone must also either define the third-order oracle [`dder3`](@ref), which returns ``-\tfrac{1}{2} \nabla^3 F(s)[v, v]``, or state that it has none with `Cones.use_dder3(::NonnegBall) = false`, and then it needs no `dder3` field.
The solver uses this oracle mainly to correct its search directions for the curvature of the barrier, which usually reduces the number of iterations.
It may call the oracle before the Hessian at the current point is computed, so the oracle must not use values stored by `update_hess`.

```@example newcone
function Cones.dder3(cone::NonnegBall, v::AbstractVector)
    (s, d) = (cone.point, cone.dist)
    a = dot(flip(s), v)
    b = dot(flip(v), v)
    cone.dder3 .=
        (8 * a^2 / d - 2 * b) / d^2 * flip(s) - 4 * a / d^2 * flip(v) +
        vcat(0, v[2:end] .^ 2 ./ s[2:end] .^ 3)
    return cone.dder3
end
nothing # hide
```

## Checking the oracles

A mistake in an oracle may show up only as a slow or failed solve.
So compare the oracles with automatic differentiation of the barrier, at an interior point other than the initial point:

```@example newcone
import ForwardDiff

F(s) = -log(s[1]^2 - sum(abs2, s[2:end])) - sum(log, s[2:end])

s = [3.0, 0.5, 1.0, 2.0]
v = [1.0, -2.0, 0.5, 3.0]

cone = NonnegBall{Float64}(length(s))
Cones.setup_data!(cone)
Cones.load_point(cone, s)
@assert Cones.is_feas(cone)

third = ForwardDiff.derivative(e -> ForwardDiff.hessian(F, s + e * v) * v, 0.0)

@assert Cones.grad(cone) ≈ ForwardDiff.gradient(F, s)
@assert Cones.hess(cone) ≈ ForwardDiff.hessian(F, s)
@assert Cones.dder3(cone, v) ≈ -third / 2
@assert dot(s, Cones.grad(cone)) ≈ -Cones.get_nu(cone)
```

The last line holds for every logarithmically homogeneous barrier with parameter ``\nu``.
These checks do not show that a function is self-concordant, which needs a proof, such as the rule for sums above.
To check another point `s`, call `Cones.load_point(cone, s)`, then `Cones.reset_data(cone)`, which marks the stored values as out of date, and then `Cones.is_feas(cone)`, which updates `dist`.

In the native interface, a model takes the cone directly, for example `NonnegBall{Float64}(5)` in its vector of cones; see [Model interface](@ref).

## Custom cones in JuMP

```@meta
CurrentModule = Hypatia
```

To use a new cone through MathOptInterface or JuMP, define a set for it as a subtype of [`Hypatia.HypatiaCones`](@ref), with methods for `MOI.dimension` and [`Hypatia.cone_from_moi`](@ref).
`cone_from_moi` returns a new instance of the cone for each constraint, in the same coordinates as the set, which must use the standard inner product.
`Hypatia.Optimizer{T}` then accepts affine constraints in the set and returns their primal and dual values.

```@example newcone
using JuMP

struct NonnegBallSet{T <: Real} <: Hypatia.HypatiaCones{T}
    dim::Int
    use_dual::Bool
end

MOI.dimension(set::NonnegBallSet) = set.dim

function Hypatia.cone_from_moi(::Type{T}, set::NonnegBallSet{T}) where {T <: Real}
    return NonnegBall{T}(set.dim, use_dual = set.use_dual)
end
nothing # hide
```

As MathOptInterface requires, a set that is not a bits type, for example because it has array fields, must also define `Base.copy` and `==`.

This model maximizes ``c' x`` over the nonnegative vectors in the unit ball.
The optimal value is the norm of the positive part of ``c``, here ``\sqrt{13}``:

```@example newcone
c = [3.0, -1.0, 2.0, -0.5]

model = Model(Hypatia.Optimizer)
set_silent(model)
@variable(model, x[1:4])
@objective(model, Max, c' * x)
con = @constraint(model, vcat(1, x) in NonnegBallSet{Float64}(5, false))
optimize!(model)
assert_is_solved_and_feasible(model)
@assert isapprox(objective_value(model), sqrt(13), atol = 1e-6) # hide
value.(x)
```

## The dual cone

No oracle for the dual cone is needed.
With `use_dual = true`, which sets the field `use_dual_barrier`, the constraint is in ``\mathcal{K}^*``, and the solver evaluates the barrier of ``\mathcal{K}`` at the dual point.
In JuMP, this is a constraint in `NonnegBallSet{Float64}(5, true)`.
If a barrier is only known for the dual of the cone in a model, define the type for that dual cone and use it with `use_dual = true`.

The dual value of a constraint in ``\mathcal{K}`` is in the dual cone, which for this example is

```math
\mathcal{K}^* = \{ (u, z) \in \mathbb{R} \times \mathbb{R}^n : \lVert \max(-z, 0) \rVert \leq u \},
```

because the minimum of ``z' x`` over ``x \geq 0`` with ``\lVert x \rVert \leq 1`` is ``-\lVert \max(-z, 0) \rVert``.
Here the dual value is ``(\sqrt{13}, -c)``:

```@example newcone
@assert isapprox(dual(con), vcat(sqrt(13), -c), atol = 1e-6) # hide
dual(con)
```

## Optional oracles

By default, [`hess_prod!`](@ref Hypatia.Cones.hess_prod!) multiplies by the explicit Hessian, and [`inv_hess`](@ref Hypatia.Cones.inv_hess) (through `Cones.update_inv_hess`) and [`inv_hess_prod!`](@ref Hypatia.Cones.inv_hess_prod!) use a factorization of it.
If the factorization fails, both give `NaN`, and the solver rejects the point or stops; a method that uses its own factorization should do the same.
Methods that use the structure of the cone can be faster and more accurate.
If a cone has its own methods for both products, `Cones.use_sqrt_hess_oracles(::Int, ::NonnegBall) = false` makes the default system solver use them instead of a factorization of the explicit Hessian.
[`is_dual_feas`](@ref Hypatia.Cones.is_dual_feas) returns true by default; a test of the dual point, also without a tolerance, can reject it before the Hessian is computed.
Plain sums are accurate enough for it, because the solver then tests how close the primal and dual points are to the central path, and no point outside the dual cone passes that test.
A cone can allocate workspace for its oracles in a method of `Cones.setup_extra_data!`.
See the [cones folder](https://github.com/jump-dev/Hypatia.jl/tree/master/src/Cones) for examples, such as [`DoublyNonnegativeTri`](@ref Hypatia.Cones.DoublyNonnegativeTri), which is also an intersection of two cones.
