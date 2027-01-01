# Exact linear algebra and regression

Enable `matrix` and `rational` for `Matrix<Rational>`. These routines
handle rank deficiency and zero dimensions exactly. They can serve
as references for floating-point fits, especially when a small singular
value makes a numerical rank decision sensitive to the cutoff.

## Rank, bases and solutions

`rref()` returns the reduced row echelon form and zero-based pivot
columns. `image_basis()` selects those columns of the original matrix.
`right_kernel_basis()` gives a basis as columns in order of increasing
free variable. For full column rank this is an n × 0 matrix.

For an m × n matrix A of rank r, `rank_factorization()` returns C and R
with shapes m × r and r × n. The columns of C are the pivot columns,
and R consists of the nonzero rows of the reduced echelon form.
To retain observations as well as features, `skeleton_indices()`
selects independent rows I and columns J. Their intersection
`U = A[I,J]` is nonsingular and `A = A[:,J] U⁻¹ A[I,:]`.

Use `solve_columns(B)` when all columns must have unique solutions.
For a consistent system, `solve_affine(B)` describes all solutions
by a particular solution P and a kernel basis K. The full family is
P + K Z for arbitrary Z of compatible dimensions.

```rust
use puremp::{Matrix, Rational as Q};
let a = Matrix::new(2, 3, [1, 2, 0, 0, 1, 1].map(Q::from).to_vec());
let b = Matrix::new(2, 1, vec![Q::ONE, Q::ONE]);
let (p, k) = a.solve_affine(&b).unwrap();
assert_eq!(a.mul(&p), b);
assert_eq!(a.mul(&k), Matrix::zeros(2, 1));
let (c, r) = a.rank_factorization();
assert_eq!(c.mul(&r), a);
```

## Regression and projections

For a matrix B with one or more observation columns, `least_squares(&b)`
chooses the minimum-norm minimizer of ‖A X − B‖². Norms are Frobenius
norms. Each column of X solves one regression. `pseudoinverse()`
returns the Moore–Penrose inverse A⁺. A direct fit avoids materializing
the n × m inverse.

```rust
use puremp::{Matrix, Rational as Q};
// Two identical feature columns. Equal coefficients minimize the norm.
let a = Matrix::new(3, 2, [1, 1, 2, 2, 0, 0].map(Q::from).to_vec());
let b = Matrix::new(3, 1, [2, 4, 7].map(Q::from).to_vec());
let x = a.least_squares(&b).unwrap();
assert_eq!(x.as_slice(), [Q::ONE, Q::ONE]);
assert_eq!(x, a.pseudoinverse().mul(&b));
assert_eq!(a.leverage_scores(), ["1/5".parse()?, "4/5".parse()?, Q::ZERO]);
# Ok::<(), puremp::Error>(())
```

`column_projector()` returns A A⁺, which projects observations onto
the fitted subspace. `row_projector()` returns A⁺ A, which removes
the component of a coefficient vector lying in the kernel.
`leverage_scores()` computes the diagonal of A A⁺ without storing
the full m × m projector. The scores sum to the rank.

`weighted_ridge_least_squares(&b, &weights, &lambda)` minimizes

```text
Σᵢ wᵢ ‖(A X − B)ᵢ‖² + λ² ‖X‖².
```

The nonnegative weights multiply squared residuals directly. Zero
weights drop observations before rank selection. With all weights zero
the result is zero. The nonnegative penalty parameter follows the
[same convention as the SVD solver](svd.md#cutoffs-and-penalties).
It applies to every coefficient, including an explicit intercept.
Use `weighted_least_squares` for λ = 0 or `ridge_least_squares`
for unit weights. Invalid weights, a negative penalty or incompatible
dimensions give `None`.

## How the exact computations work

Elimination clears denominators per row and updates integer minors
by the Bareiss recurrence with row swaps. Back substitution scales
the solution by the pivot minor. A maximal minor that remains nonzero
after reduction modulo a small prime certifies full rank. An inconclusive
test falls back to exact elimination.

For positive weights W = diag(wᵢ), tall designs use the normal equations
(Aᵀ W A + λ² I) X = Aᵀ W B. Wide designs use the smaller system
(A Aᵀ + λ² W⁻¹) Y = B and X = Aᵀ Y. With λ = 0 and deficient rank,
use the selected columns C, rows D and their intersection U. First
solve for Y minimizing ‖W^(1/2) (C Y − B)‖². The minimum-norm solution
of D X = U Y is then Dᵀ (D Dᵀ)⁻¹ U Y. Each system uses only the rank
in its square coefficient matrix.

Dense products can clear denominators by row on the left and by
column on the right. This reduces each output fraction once.
If a common denominator grows beyond 512 bits the implementation
uses ordinary fraction arithmetic. Compact integer blocks use signed
64-bit or 128-bit accumulation when a bound on the sum of absolute
products proves every partial sum fits. Larger entries retain
multiprecision arithmetic.
