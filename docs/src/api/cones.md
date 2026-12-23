# Cones module

See the [Cone interface and predefined cones](@ref) section.

```@meta
CurrentModule = Hypatia.Cones
```

```@docs
Cones
Cone
```

## Array utilities

```@docs
vec_length
vec_copyto!
svec_length
svec_side
svec_idx
block_idxs
scale_svec!
scale_svec_incr!
smat_to_svec!
svec_to_smat!
```

## Cone oracles

```@docs
dimension
get_nu
set_initial_point!
is_feas
update_feas
is_dual_feas
grad
update_grad
hess
update_hess
inv_hess
hess_prod!
inv_hess_prod!
use_dder3
dder3
```

## Predefined cone types

```@docs
Nonnegative
PosSemidefTri
DoublyNonnegativeTri
PosSemidefTriSparse
LinMatrixIneq
EpiNormInf
EpiNormEucl
EpiPerSquare
EpiNormSpectralTri
EpiNormSpectral
MatrixEpiPerSquare
GeneralizedPower
HypoPowerMean
HypoGeoMean
HypoRootdetTri
HypoPerLog
HypoPerLogdetTri
EpiPerSepSpectral
EpiRelEntropy
EpiTrRelEntropyTri
WSOSInterpNonnegative
WSOSInterpPosSemidefTri
WSOSInterpEpiNormEucl
WSOSInterpEpiNormOne
```

### Helpers for PosSemidefTriSparse

A [`PosSemidefTriSparse`](@ref) cone uses one of these implementations. Use [`PosSemidefTri`](@ref) for a pattern with all elements.

| implementation | patterns | real types | choose it for |
|:---|:---|:---|:---|
| [`PSDSparseDense`](@ref) | any | any | small or nearly dense matrices |
| [`PSDSparseCholmod`](@ref) | any | BLAS types | larger sparse matrices |
| [`PSDSparseChordal`](@ref) | chordal | any | chordal patterns, especially with larger cliques |

A pattern that is not chordal can be extended to a chordal one with [`chordal_extension`](@ref); see [Chordal extension of sparsity patterns](@ref).
Another implementation on the original pattern can be faster than [`PSDSparseChordal`](@ref) on the extended one.

```@docs
PSDSparseImpl
PSDSparseDense
PSDSparseChordal
PSDSparseCholmod
chordal_extension
```

### EpiPerSepSpectral helpers

```@docs
ConeOfSquares
VectorCSqr
MatrixCSqr
vector_dim
SepSpectralFun
NegLogSSF
NegEntropySSF
NegSqrtSSF
NegPower01SSF
Power12SSF
```
