# Cone interface and predefined cones

```@meta
CurrentModule = Hypatia.Cones
```

## Generic cone interface

Hypatia's [`Cones`](@ref) module specifies a generic cone interface that allows defining new proper cones as subtypes of [`Cone`](@ref).
This requires implementing cone oracles as methods for the new cone type; see [Cone oracles](@ref).
The required oracles are:

  - an initial interior point inside the cone; see [`set_initial_point!`](@ref),
  - a feasibility test, which checks whether a given point is in the interior of the cone; see [`is_feas`](@ref),
  - gradient and Hessian evaluations for a logarithmically homogeneous self-concordant barrier (LHSCB) function for the cone; see [`grad`](@ref) and [`hess`](@ref).

Additional optional oracles can be specified to improve speed and numerical performance.
Defining a new cone automatically defines its dual cone (through the `use_dual` option) also.
See Hypatia's predefined cones in the [cones folder](https://github.com/jump-dev/Hypatia.jl/tree/master/src/Cones) for examples of how to implement a new cone type and efficient oracles.
The implementations of the [`HypoPowerMean`](@ref) cone (which uses a primal LHSCB) and the [`WSOSInterpNonnegative`](@ref) cone (which uses a dual LHSCB) are fairly typical.

## Custom cones in JuMP

```@meta
CurrentModule = Hypatia
```

To use a new cone through MathOptInterface or JuMP, define a set for it as a subtype of [`Hypatia.HypatiaCones`](@ref), with methods for `MOI.dimension` and [`Hypatia.cone_from_moi`](@ref).
`cone_from_moi` returns a new instance of the cone for each constraint, in the same coordinates as the set, which must use the standard inner product.
`Hypatia.Optimizer{T}` then accepts affine constraints in the set and returns their primal and dual values.
For example, for a cone type `MyCone{T}` constructed from its dimension:

```julia
import Hypatia
import MathOptInterface as MOI

struct MyConeSet{T <: Real} <: Hypatia.HypatiaCones{T}
    dim::Int
end

MOI.dimension(set::MyConeSet) = set.dim

Hypatia.cone_from_moi(::Type{T}, set::MyConeSet{T}) where {T <: Real} = MyCone{T}(set.dim)
```

A JuMP model can then use constraints such as `@constraint(model, x in MyConeSet{Float64}(length(x)))`.
As MathOptInterface requires, a set that is not a bits type, for example because it has array fields, must also define `Base.copy` and `==`.

## Predefined cones

```@meta
CurrentModule = Hypatia.Cones
```

Hypatia predefines many proper cones that are practically useful; see [Predefined cone types](@ref).
These cones are used in Hypatia's [Examples](@ref) and [native instances](https://github.com/jump-dev/Hypatia.jl/blob/master/test/nativeinstances.jl).
These cones are also wrapped as `MathOptInterface.AbstractVectorSet` types and exported from Hypatia; see [MathOptInterface cones](@ref).

The table gives the vectors in each cone, in order of their entries.
Each cone is the closure of the set given, with ``v > 0`` wherever it occurs, and with ``w > 0``, ``V \succ 0`` and ``W \succ 0`` for the mean, determinant, logarithm, separable spectral and relative entropy cones.
The powers ``\alpha_i`` are positive and are scaled to sum to 1.
Many of the cones also have a complex version, in which symmetric matrices are Hermitian and ``W'`` is the conjugate transpose.
The last column lists the JuMP and MathOptInterface sets that Hypatia handles with the cone, or with its dual cone.
For the dual of a cone that is not self-dual, use the keyword argument `use_dual = true` of the cone, or give `true` as the last argument of Hypatia's MathOptInterface set.

| cone | vectors | sets |
|:---|:---|:---|
| [`Nonnegative`](@ref) | ``w \geq 0`` | `MOI.Nonnegatives` |
| [`PosSemidefTri`](@ref) | ``W \succeq 0`` | `PSDCone()`, `HermitianPSDCone()` |
| [`DoublyNonnegativeTri`](@ref) | ``W \succeq 0`` with ``W_{ij} \geq 0`` | |
| [`PosSemidefTriSparse`](@ref) | ``W \succeq 0`` with zeros outside a given sparsity pattern | |
| [`LinMatrixIneq`](@ref) | ``w`` with ``\sum_i w_i A_i \succeq 0`` for given ``A_i``, with ``A_1 \succ 0`` | |
| [`EpiNormInf`](@ref) | ``(u, w)`` with ``u \geq \lVert w \rVert_\infty`` | `MOI.NormInfinityCone`; dual: `MOI.NormOneCone` |
| [`EpiNormEucl`](@ref) | ``(u, w)`` with ``u \geq \lVert w \rVert`` | `SecondOrderCone()` |
| [`EpiPerSquare`](@ref) | ``(u, v, w)`` with ``2 u v \geq \lVert w \rVert^2`` | `RotatedSecondOrderCone()` |
| [`EpiNormSpectralTri`](@ref) | ``(u, W)`` with ``u \geq \lVert W \rVert``, the spectral norm, for symmetric ``W`` | |
| [`EpiNormSpectral`](@ref) | ``(u, W)`` with ``u \geq \lVert W \rVert``, the spectral norm | `MOI.NormSpectralCone`; dual: `MOI.NormNuclearCone` |
| [`MatrixEpiPerSquare`](@ref) | ``(U, v, W)`` with ``2 v U \succeq W W'`` for symmetric ``U`` | |
| [`GeneralizedPower`](@ref) | ``(u, w)`` with ``\prod_i u_i^{\alpha_i} \geq \lVert w \rVert`` and ``u \geq 0`` | for two powers and scalar ``w``, `MOI.PowerCone`; dual: `MOI.DualPowerCone` |
| [`HypoPowerMean`](@ref) | ``(u, w)`` with ``u \leq \prod_i w_i^{\alpha_i}`` | |
| [`HypoGeoMean`](@ref) | ``(u, w)`` with ``u \leq \prod_i w_i^{1/d}`` for ``w \in \mathbb{R}^d`` | `MOI.GeometricMeanCone`; dual: `MOI.DualGeometricMeanCone` |
| [`HypoRootdetTri`](@ref) | ``(u, W)`` with ``u \leq \det(W)^{1/d}`` for side dimension ``d`` | `MOI.RootDetConeTriangle` |
| [`HypoPerLog`](@ref) | ``(u, v, w)`` with ``u \leq \sum_i v \log(w_i / v)`` | for scalar ``w``, `MOI.ExponentialCone`; dual: `MOI.DualExponentialCone` |
| [`HypoPerLogdetTri`](@ref) | ``(u, v, W)`` with ``u \leq v \log\det(W / v)`` | `MOI.LogDetConeTriangle` |
| [`EpiPerSepSpectral`](@ref) | ``(u, v, w)`` with ``u \geq v \sum_i h(w_i / v)``, or ``(u, v, W)`` with the eigenvalues of ``W`` for ``w``, for ``h`` in [EpiPerSepSpectral helpers](@ref) | |
| [`EpiRelEntropy`](@ref) | ``(u, v, w)`` with ``u \geq \sum_i w_i \log(w_i / v_i)`` | `MOI.RelativeEntropyCone`; dual: `MOI.DualRelativeEntropyCone` |
| [`EpiTrRelEntropyTri`](@ref) | ``(u, V, W)`` with ``u \geq \mathrm{tr}(W \log(W) - W \log(V))`` | |

Matrices that a cone requires to be symmetric or Hermitian are in svec format: the columns of the upper triangle are stacked, with the off-diagonal elements multiplied by ``\sqrt{2}``, so that inner products are preserved.
For [`PosSemidefTriSparse`](@ref), they are the elements of the lower triangle in the order of the given pattern instead, with the same scaling.
Other matrices, which are the ``W`` of [`EpiNormSpectral`](@ref) and [`MatrixEpiPerSquare`](@ref), are stacked by column and cannot have more rows than columns.
A complex number takes two consecutive entries, for its real and imaginary parts, but a diagonal element of a Hermitian matrix takes one.
Hypatia's MathOptInterface sets use the same format, but the sets in the last column keep their own, without this scaling.
See [Array utilities](@ref) for functions that convert to and from svec format.

The remaining predefined cones contain the values of polynomials at interpolation points; see [Polynomial utilities](@ref).
The polynomials satisfy a weighted sum-of-squares condition for nonnegativity ([`WSOSInterpNonnegative`](@ref)), or for pointwise membership in the cone of positive semidefinite matrices ([`WSOSInterpPosSemidefTri`](@ref)) or in the epigraph of the ``\ell_2`` norm ([`WSOSInterpEpiNormEucl`](@ref)) or ``\ell_1`` norm ([`WSOSInterpEpiNormOne`](@ref)).
The values of each polynomial at the points are consecutive, with the epigraph polynomial first, or with the polynomials of a matrix in svec format.

### Chordal extension of sparsity patterns

A sparse cone [`PosSemidefTriSparse`](@ref) has several implementations, compared in [Helpers for PosSemidefTriSparse](@ref).
[`PSDSparseChordal`](@ref) needs a chordal sparsity pattern.
A pattern that is not chordal can be extended to a chordal one with [`chordal_extension`](@ref), which requires loading [CliqueTrees.jl](https://github.com/AlgebraicJulia/CliqueTrees.jl).
The constraint on the extended pattern is equivalent to the original one if the added elements are:

  - zero, for the sparse PSD cone,
  - new variables, for the PSD-completable cone (`use_dual = true`).

Exchanging the two can give a wrong optimal value without any warning.

For example, a cycle of four vertices is not chordal, and its extension has one added element:

```julia
import CliqueTrees

row_idxs = [1, 2, 3, 4, 2, 3, 4, 4]
col_idxs = [1, 2, 3, 4, 1, 2, 3, 1]
(rows, cols) = Hypatia.Cones.chordal_extension(4, row_idxs, col_idxs)
num_new = length(rows) - length(row_idxs)

cone = Hypatia.PosSemidefTriSparseCone{Hypatia.Cones.PSDSparseChordal, Float64, Float64}
# x is in svec format on the original pattern

# for a sparse PSD matrix
@constraint(model, vcat(x, zeros(num_new)) in cone(4, rows, cols))

# or, for a PSD-completable matrix
@variable(model, w[1:num_new])
@constraint(model, vcat(x, w) in cone(4, rows, cols, true))
```

For a complex cone, each added element takes two entries, so it needs `2 * num_new` zeros or variables.

The `alg` keyword selects another elimination ordering of CliqueTrees.jl, which may add fewer elements to a large pattern.
