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
after reduction modulo a small prime certifies full rank. A smaller
minor also certifies the rank when its size equals the number of
distinct nonzero columns or rows. Equality is checked on the original
rational entries. An inconclusive test falls back to exact elimination.

For positive weights W = diag(wᵢ), tall designs use the normal equations
(Aᵀ W A + λ² I) X = Aᵀ W B. Wide designs use the smaller system
(A Aᵀ + λ² W⁻¹) Y = B and X = Aᵀ Y. With λ = 0 and deficient rank,
use the selected columns C, rows D and their intersection U. First
solve for Y minimizing ‖W^(1/2) (C Y − B)‖². The minimum-norm solution
of D X = U Y is then Dᵀ (D Dᵀ)⁻¹ U Y. Each system uses only the rank
in its square coefficient matrix.

Dense products can clear denominators by row on the left and by
column on the right. This reduces each output fraction once.
A common denominator can exceed 512 bits if its bit length is at
most 1.25 times the average denominator length of the nonzero entries
in that row or column. This covers solutions whose denominators share
a large determinant. Unrelated fractions that exceed this budget use
ordinary fraction arithmetic. Compact integer blocks use signed
64-bit or 128-bit accumulation when a bound on the sum of absolute
products proves every partial sum fits. Larger entries retain
multiprecision arithmetic.

## Matrix polynomials and recurrences

Enable `poly` in addition to `matrix` and `rational`. Coefficients
are in ascending order. For square A, `minimal_polynomial()` gives
the monic polynomial of least degree with f(A) = 0. It divides
`characteristic_polynomial()`. The minimal polynomial of an empty
matrix is one. Rectangular inputs give `None`.

Use `minimal_polynomial_on(&b)` for the shortest common recurrence
of the columns of B, AB, A²B, … . If the coefficients are
c₀, …, cₖ₋₁, 1, then AᵏB = −Σ cᵢ AⁱB. A column can see only part
of a Jordan chain, so the recurrence may be shorter than for A itself.
The zero input has polynomial one.

The implementation first checks diagonal structure. A full-rank
Krylov matrix modulo a small prime certifies that the minimal and
characteristic polynomials coincide. An inconclusive reduction leads
to exact fraction-free elimination. After finding the least common
annihilator f for some columns, the next column v only requires a
relation g for f(A)v. Every common annihilator must be divisible by f,
so f g is again minimal. No eigenvalue factorization is required.

`evaluate_polynomial(&f)` uses blocks of matrix powers for higher
degrees. For a narrow input B, `apply_polynomial(&f, &b)` evaluates
f(A)B by Horner's rule without constructing f(A).
`evaluate_rational_function(&p, &q)` solves q(A) X = p(A) and
returns `None` if the denominator is singular, including removable
poles in the expression as supplied.

### Differentiating matrix functions

For a perturbation E of A, `polynomial_jvp(&f, &e)` computes the
Fréchet derivative `Df(A)[E]`. For example, for f(x) = x² the answer
is AE + EA. Replacing this by 2AE would require A and E to commute.
Use `evaluate_polynomial_with_jvp` to obtain the value and derivative
together, sharing the matrix powers. `polynomial_vjp(&f, &g)` maps
an upstream gradient G to `Df(Aᵀ)[G]` under the Frobenius inner product.

For a rational function use `rational_function_jvp(&p, &q, &e)`,
`rational_function_vjp(&p, &q, &g)` or `evaluate_rational_function_with_jvp`.
Differentiating q(A) X = p(A) gives q(A) dX = `Dp(A)[E]` − `Dq(A)[E]` X.
Both derivatives treat the coefficients as fixed. All these operations
are exact over the rationals and require the perturbation or upstream
gradient to have the same shape as the square input.

## Sylvester, Stein and Lyapunov equations

With `poly`, `matrix` and `rational` you can solve for the unknown
X over the rationals. The sign of Q follows the equations below.

| Method on A | Equation |
| --- | --- |
| `solve_sylvester(&b, &c)` | AX + XB = C |
| `solve_stein(&b, &c)` | X − AXB = C |
| `solve_continuous_lyapunov(&q)` | AX + XAᵀ + Q = 0 |
| `solve_discrete_lyapunov(&q)` | X = AXAᵀ + Q |

A and B are square. For A of size m and B of size n, C and X
are m × n. The Lyapunov equations require Q to have the shape of A.
All four methods return `None` for a shape error or a nonunique
or nonexistent solution. In the Sylvester equation uniqueness fails
when an eigenvalue of A and one of B sum to zero. In the Stein
equation it fails when a pair has product one.

For example, a stable linear update with independent centered noise
of covariance Q has stationary covariance X. The solver checks
uniqueness, leaving stability and the covariance assumptions to the
caller.

```rust
use puremp::{Matrix, Rational as Q};
let half = Q::new(1.into(), 2.into());
let a = Matrix::new(2, 2, vec![half.clone(), Q::ONE, Q::ZERO, half]);
let q = Matrix::<Q>::identity(2);
let x = a.solve_discrete_lyapunov(&q).unwrap();
assert_eq!(x, x.transpose());
assert_eq!(x, a.mul(&x).mul(&a.transpose()).add(&q));
```

When both factors are triangular, substitution visits the entries
in dependency order. Otherwise, a recurrence from the characteristic
polynomial of the smaller factor eliminates one side. The remaining
linear solve has order max(m, n). This avoids storing an mn × mn
matrix of coefficients. For example, put T = −B in the Sylvester
equation and let f be its characteristic polynomial. The upper-right
block of f([[A, C], [0, T]]) equals f(A)X − Xf(T) = f(A)X. The
recurrence evaluates that block directly.

## Rational Jordan chains

For a supplied rational eigenvalue λ, `jordan_block_lengths(&lambda)`
gives the block sizes in ascending order, with repetitions. For a basis
as well, `jordan_chains(&lambda)` returns a pair (B, lengths). Within
each block the first column is an eigenvector, and applying A − λI
moves each subsequent column one place to the left. Thus A B = B J
with ones directly above the diagonal of each Jordan block J. Both
operations work even if other eigenvalues are irrational or complex.
An absent eigenvalue gives no columns. A nonsquare matrix gives `None`.

```rust
use puremp::{Matrix, Rational as Q};
let a = Matrix::new(3, 3, [2, 3, 0, 0, 2, 0, 0, 0, 5].map(Q::from).to_vec());
let (b, blocks) = a.jordan_chains(&Q::from(2)).unwrap();
assert_eq!(blocks, [2]);
let j = Matrix::new(2, 2, [2, 1, 0, 2].map(Q::from).to_vec());
assert_eq!(a.mul(&b), b.mul(&j));
```

With N = A − λI, the rank drop from Nᵏ⁻¹ to Nᵏ counts chains of
length at least k. The implementation tracks independent columns
of each power and their original indices. This gives preimages for
vectors in ker N ∩ im Nᵏ⁻¹ and avoids solving for each lift separately.
`image_and_kernel()` also exposes the two bases from one elimination.

## Spectral projectors and singular dynamics

`spectral_projector(&lambda)` maps onto the generalized eigenspace at λ
along the other primary components. It commutes with A. For a
row-stochastic rational matrix, the projector at one gives the Cesàro
limit of powers of A even for periodic chains.

```rust
use puremp::{Matrix, Rational as Q};
let a = Matrix::new(2, 2, [0, 1, 1, 0].map(Q::from).to_vec());
let limit = a.spectral_projector(&Q::ONE).unwrap();
assert_eq!(limit, Matrix::filled("1/2".parse()?, 2, 2));
assert_eq!(a.mul(&limit), limit);
# Ok::<(), puremp::Error>(())
```

`drazin_inverse()` returns (D, k), where k is the first index
with rank Aᵏ = rank Aᵏ⁺¹. D inverts A on im Aᵏ and vanishes on
ker Aᵏ. The defining identities are A D = D A, D A D = D and
Aᵏ⁺¹ D = Aᵏ. Thus I − A D is the spectral projector at zero.
`group_inverse()` returns D for k ≤ 1, including ordinary inverses
at k = 0. Both functions require a square matrix.

The calculation factors each power Aʲ = C R at its actual rank.
The next step reduces A C, dropping columns as the rank falls.
At stabilization, D = C (R A C)⁻¹ R. For a singular matrix the
Drazin inverse can differ from the least-squares pseudoinverse.
