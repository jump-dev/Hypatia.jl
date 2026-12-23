# Cone interface and predefined cones

```@meta
CurrentModule = Hypatia.Cones
```

## Generic cone interface

Hypatia's [`Cones`](@ref) module specifies a generic cone interface that allows defining new proper cones as subtypes of [`Cone`](@ref).
This requires implementing cone oracles as methods for the new cone type; see [Cone oracles](@ref), and [Defining a new cone](@ref) for a complete example.
A barrier for either a cone or its dual cone is enough to optimize over the cone, through the `use_dual` option.
See Hypatia's predefined cones in the [cones folder](https://github.com/jump-dev/Hypatia.jl/tree/master/src/Cones) for more efficient oracles.
The implementations of the [`HypoPowerMean`](@ref) cone (which uses a barrier for the primal cone) and the [`WSOSInterpNonnegative`](@ref) cone (which uses a barrier for its dual cone) are fairly typical.

## Predefined cones

Hypatia predefines many proper cones that are practically useful; see [Predefined cone types](@ref).
These cones are used in Hypatia's [Examples](@ref) and [native instances](https://github.com/jump-dev/Hypatia.jl/blob/master/test/nativeinstances.jl).
These cones are also wrapped as `MathOptInterface.AbstractVectorSet` types and exported from Hypatia; see [MathOptInterface cones](@ref).

### Chordal extension of sparsity patterns

```@meta
CurrentModule = Hypatia.Cones
```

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
