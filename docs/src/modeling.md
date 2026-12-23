# Conic models

## Conic form

Any convex optimization problem may be represented as a conic problem that minimizes a linear function over the intersection of an affine subspace with a Cartesian product of primitive proper cones (i.e. irreducible, closed, convex, pointed, and full-dimensional conic sets).
An advantage of using conic form is that a conic problem, if well-posed, has a very simple and easily checkable certificate of optimality, primal infeasibility, or dual infeasibility.

Hypatia's primal conic form over variable ``x \in \mathbb{R}^n`` is:

```math
\begin{aligned}
\min \quad c'x &:
\\
b - Ax &= 0
\\
h - Gx &\in \mathcal{K}
\end{aligned}
```

where ``\mathcal{K}`` is a proper cone.

The corresponding conic dual form over variables ``y \in \mathbb{R}^p`` and ``z \in \mathbb{R}^q`` is:

```math
\begin{aligned}
\max \quad -b'y - h'z &:
\\
c + A'y + G'z &= 0
\\
z &\in \mathcal{K}^*
\end{aligned}
```

where ``\mathcal{K}^*`` is the dual cone of ``\mathcal{K}``.

## Model interface

```@meta
CurrentModule = Hypatia.Models
```

Hypatia's [`Models`](@ref) module specifies a [`Model`](@ref) type corresponding to the primal conic form above:

  - ``\mathcal{K}`` is a vector of Hypatia cones,
  - ``c \in \mathbb{R}^n``, ``b \in \mathbb{R}^p``, ``h \in \mathbb{R}^q`` are vectors,
  - ``A \in \mathbb{R}^{p \times n}`` and ``G \in \mathbb{R}^{q \times n}`` are linear operators.

An objective offset can be specified using the keyword arg `obj_offset` (the default is 0).
See [Models module](@ref).

## Polynomial utilities

```@meta
CurrentModule = Hypatia.PolyUtils
```

The [`PolyUtils`](@ref) module provides tools for setting up polynomial interpolations for sum-of-squares models; see [PolyUtils module](@ref).
For example, to find a lower bound on a polynomial over a box:

```julia
using JuMP
import Hypatia
import Hypatia.PolyUtils

f(x) = x[1]^4 + x[1] * x[2] - x[2]^2
dom = PolyUtils.BoxDomain{Float64}([-1.0, 0.0], [1.0, 2.0])
(; U, pts, Ps) = PolyUtils.interpolate(dom, 2) # for polynomials of degree up to 4

model = Model(Hypatia.Optimizer)
@variable(model, a)
@objective(model, Max, a)
cone = Hypatia.WSOSInterpNonnegativeCone{Float64, Float64}(U, Ps)
@constraint(model, f.(eachrow(pts)) .- a in cone)
optimize!(model)
assert_is_solved_and_feasible(model)
objective_value(model)
```

The optimal value is a lower bound on `f` over the whole box and not only at the points, because `f - a` has degree at most 4, so its values at the points determine it, and the cone contains only the values of polynomials that are nonnegative on the box.

[SumOfSquares](https://github.com/jump-dev/SumOfSquares.jl) is the better choice for writing polynomial constraints symbolically, for general semialgebraic domains, or for reading back Gram matrices and moments.
[`PolyUtils`](@ref) is useful for the specialized weighted sum-of-squares cones on boxes, balls, and ellipsoids, for quadrature, and for native models.
