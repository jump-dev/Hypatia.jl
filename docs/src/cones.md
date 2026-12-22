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
