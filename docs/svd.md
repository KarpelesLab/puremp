# Real singular value decomposition

For an *m* × *n* matrix A, `svd` returns the thin factors
A ≈ U diag(σ) Vᵀ. The *k* = min(*m*, *n*) singular values are sorted
in descending order. `u` has *k* columns and `vt` has *k* rows. Their
signs may vary, and a repeated singular value can have different
orthonormal bases.

Use `singular_values` when you only need the spectrum. It skips the
accumulation of singular vectors and the completion of a basis for zero
singular values. The spectral condition number uses this same path.

## Small singular values

A dependent column can keep shrinking across Jacobi sweeps without
becoming orthogonal to the others. The real and complex solvers use
the exact binary scale of the input to distinguish such a residual
from a small independent direction.

Let d be the largest power of two dividing all real and imaginary
components and H an upper bound on the Frobenius norm. At rank r,
some r × r minor has magnitude at least dʳ. Its magnitude is bounded
above by the product of the r largest singular values, so the smallest
positive one is at least d (d/H)ʳ⁻¹. Substituting min(m, n) for r gives
a conservative bound without knowing the rank. A residual many bits
below that bound can be discarded after a sweep.

This check supplements the cancellation test within a rotation.
The SVD is numerical. Very widely separated exponents can still require
more sweeps, and a computed tiny positive value can reflect roundoff.
Use the relative cutoff below when fitting a model.

## Repeated fits

A factorization can be shared by many right-hand sides. For example,
a measurement of the sum of two unknowns gives only one independent
constraint. The minimum-norm solution divides each observation equally.
The columns of the right-hand side below are separate experiments.

```rust
use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::svd};

let f = |x| Float::from_f64(x, 160, Nearest);
let a = Matrix::new(1, 2, vec![f(1.), f(1.)]);
let observations = Matrix::new(1, 2, vec![f(6.), f(12.)]);
let factors = svd(&a, 160, 32)?;
let fit = factors.solve_matrix(&observations, 112)?;
assert_eq!(fit.as_slice(), &[3., 6., 3., 6.].map(f));

let penalized = factors.solve_matrix_ridge(&observations, 112, &f(2.))?;
assert_eq!(penalized.as_slice(), &[1., 2., 1., 2.].map(f));
# Ok::<(), puremp::Error>(())
```

For a single observation vector, use `solve` or `solve_ridge`. To fit a
batch directly from A, `least_squares_matrix` and `ridge_least_squares_matrix`
compute one guarded SVD and apply the same weights to every column.
A solve projects the observations onto the columns of U, scales each
coordinate and maps the result back through V. This costs O((*m* + *n*) *r*)
operations per vector for *r* retained singular values. Forming the whole
`pseudoinverse` costs O(*m n r*) and stores *n* × *m* entries.

## Cutoffs and penalties

| Method | Weight for a singular value σ |
| --- | --- |
| `solve(b, p)` | 1/σ when σ > 2⁻ᵖ σ_max, zero otherwise |
| `solve_with_rcond(b, p, rcond)` | 1/σ when σ > rcond σ_max, zero otherwise |
| `solve_ridge(b, p, lambda)` with λ > 0 | σ/(σ² + λ²) |

The rank methods count the retained values. A singular value equal to
the cutoff is discarded. The condition number is σ_max/σ_min for full
numerical rank, or positive infinity for deficient rank. It is undefined
for empty matrices. Setting `rcond` to zero retains every positive value,
including roundoff residuals from exact dependencies.

Ridge regression minimizes ‖A x − b‖₂² + λ² ‖x‖₂². The nonnegative
parameter λ has the same units as a singular value. If you specify
the penalty as α ‖x‖₂², pass the square root of α. Every coefficient,
including any intercept, receives the same penalty. A positive λ uses
every positive singular value. At λ = 0 the solver uses the same
minimum-norm solution and relative cutoff as `solve`.

## Precision and convergence

`least_squares`, `ridge_least_squares` and `pseudoinverse` compute their
own factors at higher precision. For repeated solves, start with 40 to
64 extra bits in `svd` and check stability by increasing that precision.
The output precision of `solve` controls its default rank threshold.
More output bits cannot recover information lost in the original factors.

One Jacobi sweep visits every pair of working columns, using the
transpose of A for wide inputs. Convergence compares each inner product
to the product of the two local norms times a relative tolerance. An
already orthogonal set of columns needs zero sweeps. Increase the sweep
budget after `Error::NoConvergence`.

With the `parallel` feature, `svd_parallel` and `singular_values_parallel`
rotate disjoint pairs concurrently. The sequence of rotations seen by
each column stays the same. Matrix solves also have parallel variants
that preserve the order of arithmetic within each projection.
