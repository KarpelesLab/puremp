# Choosing a numerical solver

The examples below use the default features. With default features disabled
enable `linalg,complex,numerics,sparse,roots,fft` to run them all. Each routine takes
the desired **output precision in bits**. Callbacks receive extra working
precision. Use the input's `precision()` when building constants, gradients
or Jacobians inside a callback.

| Problem | Rust API | Features |
|---|---|---|
| Solve a dense real system with one or more right-hand sides | `linalg::lu` or `cholesky`, then `solve` or `solve_matrix` | `linalg` |
| Fit a tall matrix with independent columns | [`qr_least_squares` or `pivoted_qr`](qr.md#least-squares-fits) | `linalg` |
| Find a minimum-norm least-squares solution, including deficient rank | [`least_squares` or `Svd::solve`](svd.md#repeated-fits) | `linalg` |
| Penalize large coefficients in a linear fit | [`ridge_least_squares` or `Svd::solve_ridge`](svd.md#cutoffs-and-penalties) | `linalg` |
| Find real singular values without vectors | [`singular_values`](svd.md) | `linalg` |
| Solve Poisson or heat equations on a rectangular grid | [`poisson2` or `Dirichlet2Plan`](#rectangular-grids) | `numerics,fft,matrix` |
| Solve a real tridiagonal system or its transpose | `tridiagonal_lu`, then `solve` or `solve_transpose` | `linalg` or `numerics` |
| Form the inverse of a square real matrix | `linalg::inverse` | `linalg` |
| Sine, cosine or tangent of a real matrix | `linalg::matrix_sin_cos`, `matrix_tan` | `linalg` |
| Hyperbolic functions of a real matrix | `matrix_sinh_cosh`, `matrix_tanh` | `linalg` |
| Directional change in a matrix function | `matrix_frechet`, `matrix_exp_frechet`, `matrix_log_frechet`, `matrix_sqrt_frechet` | `linalg` |
| [Complex matrix and Gram products](#complex-matrix-products) | `adjoint`, `checked_complex_mul`, `checked_adjoint_mul`, `checked_mul_adjoint` | `matrix,complex,float` |
| Complex matrix exponential, logarithm or square root | `complex_matrix_exp`, `complex_matrix_log`, `complex_matrix_sqrt` | `linalg,complex` |
| Real symmetric A, positive definite B in A x = λ B x | `generalized_symmetric_eigen` | `linalg` |
| Real symmetric tridiagonal matrix | `tridiagonal_eigenvalues`, `tridiagonal_eigen` | `linalg` |
| Hermitian eigensystem | `hermitian_eigen`, `generalized_hermitian_eigen` | `linalg,complex` |
| General A x = λ B x with invertible B | `generalized_eigen`, `complex_generalized_eigen` | `linalg,complex` |
| Generalized Schur form, including singular B | `generalized_schur`, `complex_generalized_schur` | `linalg,complex` |
| [Complex least squares](#complex-least-squares), ridge fits, numerical rank and pseudoinverse | `complex_least_squares`, `complex_ridge_least_squares`, `ComplexSvd::solve`, `complex_pseudoinverse` | `linalg,complex` |
| Complex singular values, with optional vectors | `complex_singular_values`, `complex_svd` | `linalg,complex` |
| Complex spectrum, Schur form or right eigenvectors | `complex_eigenvalues`, `complex_schur`, `complex_eigen` | `linalg,complex` |
| Sparse matrix and vector products | `SparseMatrix::checked_mul`, `checked_mul_vec` | `sparse,float` |
| Large-magnitude eigenpairs of a sparse symmetric matrix | `sparse::lanczos` | `sparse,linalg` |
| Sparse least squares | `sparse::lsqr`, `sparse::lsmr` | `sparse,float` |
| Sparse square system with a residual bound | `sparse::sparse_solve_refined`, `SparseRefiner` | `sparse,float` |
| Finite interval with locally varying smoothness | `numerics::integrate_gauss_kronrod` | `numerics` |
| Known breakpoints or infinite limits | `integrate_piecewise` | `numerics` |
| Repeated integrals or weighted expectations | `GaussRule` | `numerics` |
| Interpolate a smooth function, differentiate or integrate its polynomial | `ChebyshevSeries`, `ChebyshevPlan` | `numerics,fft` |
| Interpolate samples on an irregular grid | `CubicSpline` or `BarycentricInterpolator` | `numerics` |
| Differentiate tabulated data on a fixed stencil | `FiniteDifference`, `finite_difference_weights_exact` | `numerics` |
| Integrable endpoint singularities | `integrate_tanh_sinh` | `numerics` |
| Bracketed scalar root or unimodal minimum | `brent_root`, `minimize_brent` | `numerics` |
| Smooth ODE with interpolation or event location | `numerics::ode_dopri5_dense` | `numerics` |
| All level crossings and tangencies of one interpolated state component | `OdeTrajectory::component_roots` | `numerics,roots` |
| Stiff scalar or vector ODE | `ode_sdirk2`, `ode_bdf2` and their `_system` variants | `numerics,linalg` |
| Smooth minimization with an explicit Hessian | `minimize_trust_region` | `numerics,linalg` |
| Derivatives of a vector residual | `automatic_jacobian`, `finite_difference_jacobian` | `numerics,linalg` |
| Nonlinear least squares | `levenberg_marquardt`, `constrained_least_squares` | `numerics,linalg` |
| Nonlinear equality and inequality constraints | `numerics::minimize_constrained` | `numerics` |

## Matrix functions and sensitivities

`matrix_sin_cos(A, p)` returns the sine and cosine of a square matrix.
For example, if A² = −I then sin(A) = sinh(1) A and cos(A) = cosh(1) I.
Only a diagonal input reduces to applying the scalar function to each
diagonal entry. Both circular and hyperbolic pairs use one exponential of
a matrix of twice the original order. Tangents solve a linear system and
can lose accuracy when the corresponding cosine is poorly conditioned.

The Fréchet derivative gives the first-order change under a perturbation E.
For the function A ↦ A² this is AE + EA, even when A and E do not commute.
The following example passes a matrix function to `matrix_frechet`.

```rust
use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::{matrix_frechet, matrix_powi}};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let a = Matrix::new(2, 2, [0., 1., 0., 0.].map(f).to_vec());
    let e = a.transpose();
    let derivative = matrix_frechet(&a, &e, 96, |x, p| matrix_powi(x, 2, p))?;
    assert_eq!(derivative, a.mul(&e).add(&e.mul(&a)));
    Ok(())
}
```

Use a primary matrix function analytic around the spectrum. The generic
callback receives the block matrix `[A,E; 0,A]` and must return a matrix
of the same dimensions. The upper-right block contains the derivative.
The specialized square-root derivative instead solves a Sylvester equation.
The step limit applies separately to the square root and each Schur reduction.

For a complex square matrix use `complex_matrix_exp`, `complex_matrix_log`
and `complex_matrix_sqrt`. The exponential scales the matrix down before
summing a Taylor series and then squares the result repeatedly. For the
principal logarithm and square root keep the spectrum away from the
nonpositive real axis. Those functions generally use a Schur reduction.
For nondiagonal Hermitian inputs they also check positive definiteness
and preserve Hermitian symmetry in the output.
Diagonal inputs also support scalar branch choices on the negative real
axis via the sign of the imaginary zero. The logarithm excludes zero.

```rust
use puremp::{Complex, Float, Matrix, RoundingMode::Nearest,
    linalg::{complex_matrix_exp, complex_matrix_log, complex_matrix_sqrt}};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let z = |a, b| Complex::new(f(a), f(b));
    let a = Matrix::new(2, 2, vec![z(1.,0.), z(0.,2.), z(0.,0.), z(1.,0.)]);
    let root = complex_matrix_sqrt(&a, 96, 32)?;
    assert_eq!(root.mul(&root), a);
    let log = complex_matrix_log(&a, 96, 32)?;
    assert_eq!(complex_matrix_exp(&log, 96)?, a);
    Ok(())
}
```

## Complex matrix products

Use `a.adjoint()` to form a conjugate transpose Aᴴ. For matrices of
`Complex<Float>`, the following products work directly on rows and
columns without allocating a transpose.

| Product | Method | Required dimensions |
| --- | --- | --- |
| AB | `a.checked_complex_mul(&b, p, mode)` | Columns of A equal rows of B |
| AᴴB | `a.checked_adjoint_mul(&b, p, mode)` | Equal row counts |
| ABᴴ | `a.checked_mul_adjoint(&b, p, mode)` | Equal column counts |

Each method rounds each output component once. Append `_parallel` for
the parallel version with identical rounding.

For a Gram matrix, pass the same matrix twice. Use
`a.checked_adjoint_mul(&a, p, Nearest)` for columns or
`a.checked_mul_adjoint(&a, p, Nearest)` for rows. The two halves share
one exact inner product per pair. Rounding toward positive or negative
infinity can break Hermitian symmetry because the imaginary parts of
a conjugate pair have opposite signs.

## Complex factorizations

Write V* for the conjugate transpose of V. A thin complex SVD of an
m × n matrix A returns `u`, `singular_values` and `vh` with
A ≈ U diag(σ) V*. The `vh` field already contains V*. Singular values
appear in descending order. If you only need the values, use
`complex_singular_values` to skip the rotations of V and the construction
of U. Both methods use the same Jacobi convergence test.

Compare reconstructed matrices and subspaces when testing two
factorizations. Phases and bases of repeated singular values can
differ between equally accurate answers.

For a square complex matrix, use `complex_eigenvalues` to skip forming a
basis. Use `complex_schur` for a unitary basis Q and upper triangular T
with A ≈ Q T Q*. The columns of Q span nested invariant subspaces.
`complex_eigen` additionally solves triangular systems for right eigenvectors
and checks the residuals at working precision. It can return
`Error::NoConvergence` on a defective matrix even when the Schur form is
available. A small residual alone cannot ensure a well-conditioned
eigenvalue or eigenvector.

## Complex least squares

Use `complex_least_squares` to minimize ‖Ax − b‖₂. If several solutions
fit equally well, it returns the one with the smallest norm at the
chosen numerical rank. For example, the observation x₁ + i x₂ = 6 + 6i
is split between two coefficients. A ridge penalty shrinks both.

```rust
use puremp::{Complex, Float, Matrix, RoundingMode::Nearest, complex_svd};
let f = |x| Float::from_f64(x, 144, Nearest);
let z = |a, b| Complex::new(f(a), f(b));
let a = Matrix::new(1, 2, vec![z(1., 0.), z(0., 1.)]);
let b = [z(6., 6.)];
let fit = complex_svd(&a, 144, 32)?;
assert_eq!(fit.solve(&b, 96)?, [z(3., 3.), z(3., -3.)]);
assert_eq!(fit.solve_ridge(&b, 96, &f(2.))?, [z(1., 1.), z(1., -1.)]);
# Ok::<(), puremp::Error>(())
```

For multiple observations, put each right-hand side in a column of B.
Use `complex_least_squares_matrix` or reuse the factors with
`fit.solve_matrix(&b, p)`. The solver projects with Uᴴ, scales by the
reciprocals of the retained singular values and multiplies by V.
Compute reusable factors at higher precision than the requested output
when cancellation or a large condition number is a concern.

- `fit.rank(p)` counts singular values strictly above 2⁻ᵖ σₘₐₓ.
  Methods ending in `_with_rcond` replace 2⁻ᵖ with a cutoff in [0, 1].
  A zero cutoff keeps every computed positive singular value.
- `complex_condition_number` computes σₘₐₓ / σₘᵢₙ without singular vectors.
  It returns positive infinity for deficient numerical rank and
  `Error::Domain` for an empty matrix.
- `complex_pseudoinverse` returns the n × m Moore–Penrose inverse for the
  retained directions. For a fit, calling `solve` saves this allocation.
- `complex_ridge_least_squares` minimizes ‖Ax − b‖₂² + λ² ‖x‖₂². A
  positive λ gives each positive singular value the weight σ/(σ² + λ²).
  At λ = 0 the solver uses the default rank cutoff.

## Hermitian and generalized eigenproblems

For Hermitian A, `hermitian_eigen` computes ascending real eigenvalues
and orthonormal eigenvectors by Jacobi rotations. Supply conjugate pairs
exactly. For the generalized problem A x = λ B x with Hermitian positive
definite B, `generalized_hermitian_eigen` uses Cholesky reduction.
The resulting columns satisfy V* B V ≈ I. The corresponding solver for
real symmetric inputs uses the same normalization with a transpose.

```rust
use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::generalized_symmetric_eigen};

fn main() -> puremp::Result<()> {
    let matrix = |entries: [f64; 4]| {
        Matrix::new(2, 2, entries.map(|x| Float::from_f64(x, 96, Nearest)).to_vec())
    };
    let a = matrix([8., 6., 6., 6.]);
    let b = matrix([4., 2., 2., 2.]);
    let eig = generalized_symmetric_eigen(&a, &b, 96, 32)?;
    let v = eig.vectors;
    let residual = a.mul(&v).sub(&b.mul(&v).mul(&matrix([1., 0., 0., 3.])));
    assert!(residual.as_slice().iter().all(|x| x.abs() < Float::from_f64(1e-25, 96, Nearest)));
    Ok(())
}
```

For general real or complex square inputs with invertible B, use
`generalized_eigen` or `complex_generalized_eigen`. They solve B C = A
and compute the right eigenvectors of C. This reduction can lose accuracy
when B is poorly conditioned. Check the residual A x − λ B x in the
original coordinates.

For a singular or poorly conditioned B, use `generalized_schur` or
`complex_generalized_schur`. The QZ algorithm works directly on the pair
and returns unitary Q and Z with A ≈ Q S Z* and B ≈ Q T Z*. Both S and T
are complex upper triangular matrices, even for real inputs. Read each
eigenvalue as the pair (α, β) = (Sᵢᵢ, Tᵢᵢ). Divide α by β for a finite
eigenvalue. If β is zero, a nonzero α denotes an infinite eigenvalue of a
regular pencil. A zero pair is indeterminate. A very small β may be
indistinguishable from zero at working precision. The solver does not test
regularity. The columns of Z are Schur vectors and generally require
additional triangular solves to obtain eigenvectors.

```rust
use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::generalized_schur};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let a = Matrix::new(2, 2, [3., 1., 0., 2.].map(f).to_vec());
    let b = Matrix::new(2, 2, [1., 0., 0., 0.].map(f).to_vec());
    let pair = generalized_schur(&a, &b, 96, 64)?;
    assert_eq!(pair.steps, 0);
    assert!(pair.t.get(1, 1).abs().is_zero());
    assert!(!pair.s.get(1, 1).abs().is_zero());
    Ok(())
}
```

## Sparse least squares and residual bounds

`checked_mul` and `checked_mul_vec` form sparse products using one
rounding per output entry. Sparse multiplication groups matching nonzeros
by output column for one row at a time. A product may still become dense.
For repeated solves call `solve_matrix` on one sparse LU or Cholesky
factorization to handle all columns of a dense right-hand side.

LSQR and LSMR use Golub–Kahan bidiagonalization with vectors of length
m or n. They apply A and Aᵀ directly. LSQR minimizes the residual over
successive Krylov spaces in exact arithmetic. LSMR targets the normal
residual. Both routines use the absolute Euclidean norm of Aᵀ(b − Ax)
for their stopping test, recomputed after rounding x to the requested
precision. The residual b − Ax can stay large for inconsistent data.

```rust
use puremp::{Float, RoundingMode::Nearest, SparseMatrix, sparse::lsmr};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let a = SparseMatrix::new(2, 1, [(0, 0, f(1.)), (1, 0, f(1.))]);
    let fit = lsmr(&a, &[f(1.), f(3.)], 96, &f(1e-20), 4)?;
    assert_eq!(fit.solution, [f(2.)]);
    assert!(fit.residual > f(1.));
    assert!(fit.normal_residual < f(1e-20));
    Ok(())
}
```

For a nonsingular square matrix, `sparse_solve_refined` reuses sparse LU
factors and corrects the solution with residual solves. Each returned
residual component uses one exact dot product rounded away from zero,
so `residual_bound` rigorously bounds ‖b − Ax‖∞ for the supplied binary
values. Conditioning still affects the distance to the exact solution.
When a dense matrix fits, `linalg::solve_refined` can also bound that
distance. To refine multiple right-hand sides, construct
`SparseRefiner::new(&a, factor_precision)` once. Each
`solve(&b, output_precision, max_steps)` reuses the factors and checks
the rounded result against the original matrix.

## Tridiagonal systems

For a matrix of order *n*, pass the *n* diagonal entries and the *n* − 1
entries on each side, all in increasing row order. The two off-diagonals
may differ. With partial pivoting, elimination can introduce a second
upper band. The factors keep this band and the row swaps, so setup,
storage and each vector solve take linear work or space.

```rust
use puremp::{Float, RoundingMode::Nearest, tridiagonal_lu};

let f = |v| Float::from_f64(v, 128, Nearest);
// The zero at the start of the diagonal requires a pivot.
let lu = tridiagonal_lu(&[f(1.)], &[f(0.), f(2.)], &[f(3.)], 128)?;
assert_eq!(lu.solve(&[f(6.), f(5.)])?, [f(1.), f(2.)]);
assert_eq!(lu.solve_transpose(&[f(2.), f(7.)])?, [f(1.), f(2.)]);
assert_eq!(lu.determinant()?, f(-3.));
# Ok::<(), puremp::Error>(())
```

With `linalg`, `solve_matrix` and `solve_transpose_matrix` accept one
right-hand side per column. The vector methods also work with `numerics`
alone. The factors retain guard bits, and solutions use the precision
chosen at construction. A singular or numerically unresolved pivot gives
`Error::Domain`. For ill-conditioned systems, repeat at higher precision
and check the residual.

## Tridiagonal eigenpairs

For a symmetric tridiagonal matrix, supply the diagonal and just one of
the two adjacent diagonals. The implicit QL solver uses a per-eigenvalue
iteration limit. `tridiagonal_eigenvalues` uses linear memory and returns
ascending values. `tridiagonal_eigen` also computes the corresponding
orthonormal columns in a dense matrix. For example, the second difference
operator on three interior points has a middle eigenvalue of 2.

```rust
use puremp::{Float, RoundingMode::Nearest, tridiagonal_eigenvalues};

fn main() -> puremp::Result<()> {
    let f = |x| Float::from_f64(x, 128, Nearest);
    let values = tridiagonal_eigenvalues(&vec![f(2.); 3], &vec![f(-1.); 2], 128, 64)?;
    assert_eq!(values[1], f(2.));
    let expected = f(2.) - f(2.).sqrt(160, Nearest);
    assert!((&values[0] - expected).abs() < f(1.).ldexp(-126));
    Ok(())
}
```

## Sparse eigenpairs

For an exactly symmetric sparse matrix use `lanczos` to seek a few
large-magnitude eigenvalues. It builds an orthonormal basis from repeated
matrix-vector products and applies the same QL solver to the projected
tridiagonal matrix.
Each returned column v passes the numerical test ‖A v − λ v‖₂ ≤ tolerance
after rounding. Check that the starting vector overlaps each desired
eigenspace. A single run can miss eigenvalues or recover only one direction
in a repeated eigenspace. At step k, storage beyond A is O(kn + k²).

```rust
use puremp::{Float, RoundingMode::Nearest, SparseMatrix, sparse::lanczos};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let a = SparseMatrix::new(3, 3, [(0, 0, f(-7.)), (1, 1, f(2.)), (2, 2, f(4.))]);
    let tol = f(1e-20);
    let eig = lanczos(&a, &[f(1.), f(1.), f(1.)], 2, 96, &tol, 3)?;
    assert!((&eig.values[0] + f(7.)).abs() < tol);
    assert!((&eig.values[1] - f(4.)).abs() < tol);
    Ok(())
}
```

## Finite differences

Use `FiniteDifference` when the sample locations and evaluation point
stay fixed. Supply distinct nodes in any order and an order of derivative
less than the node count. The point can lie between nodes or at one end
of a one-sided stencil. Order zero interpolates the value.

```rust
use puremp::{FiniteDifference, Float, RoundingMode::Nearest};

let f = |v| Float::from_f64(v, 112, Nearest);
let nodes = [0., 0.5, 1., 2.].map(f);
let d = FiniteDifference::new(&nodes, &f(0.25), 2, 112)?;
let cubes = nodes.each_ref().map(|x| x * x * x);
assert_eq!(d.apply(&cubes)?, f(1.5));
assert_eq!(d.differentiate(|x| x * x)?, f(2.));
# Ok::<(), puremp::Error>(())
```

The weights differentiate the polynomial through all samples and include
the derivative factorial. `apply` centers the samples for positive orders
to avoid magnifying a common offset. For exact rational coordinates, use
`finite_difference_weights_exact`. Exact coefficients still amplify
measurement noise. Check sensitivity by changing the stencil width or
spacing, particularly for high orders.

## Barycentric interpolation

For many queries on a small grid, `BarycentricInterpolator::polynomial`
fits a single polynomial through all the samples. A high-degree fit on
equally spaced samples can oscillate near the endpoints. To control the
local degree, choose `floater_hormann`. With degree d it blends the
polynomials through consecutive groups of d + 1 nodes. All samples
contribute to the resulting rational function.

```rust
use puremp::{BarycentricInterpolator, Float, RoundingMode::Nearest};

let f = |v| Float::from_f64(v, 112, Nearest);
let x = [0., 0.5, 1., 2., 3.].map(f);
let squares = x.each_ref().map(|x| x * x);
let mut fit = BarycentricInterpolator::floater_hormann(&x, &squares, 2, 112)?;
assert_eq!(fit.eval_with_derivative(&f(1.5))?, (f(2.25), f(3.)));
fit.set_values(&x)?;
assert_eq!(fit.derivative(&f(0.5))?, f(1.));
# Ok::<(), puremp::Error>(())
```

Supply strictly increasing coordinates. Both constructors reject
extrapolation. `set_values` keeps the weights, grid and working precision.
Each off-grid query visits every node. Use `eval_many` to reuse temporary
storage. For local control and fast queries on large grids, consider a
cubic spline.

## Cubic splines

Use `CubicSpline` with at least two strictly increasing coordinates and
one value per coordinate. Each piece passes through its two endpoint
values. Choose an endpoint condition or a rule for the slopes.

| Constructor | When to use it |
|---|---|
| `natural` | The curvature should vanish at both endpoints. |
| `clamped` | You know the two endpoint slopes. |
| `periodic` | The data covers one period and repeats the first value at the last knot. The slopes and curvatures also match. |
| `not_a_knot` | You want a smooth interpolant without prescribed endpoint data. The first two pieces share a cubic, as do the last two. Two knots give a line and three give a parabola. |
| `pchip` | Each monotone section should stay monotone. Flat sections stay flat. |
| `akima` | Use up to five neighboring samples to estimate each slope. Changes in distant data leave the piece unchanged. |
| `makima` | Use modified Akima weights to reduce overshoot near flat sections. For strict monotonicity choose `pchip`. |
| `hermite` | You have a first derivative at every sample. |

The first four choices match second derivatives at the knots. The other
methods match first derivatives and can have jumps in curvature.
`second_derivative` uses the piece to the right at an interior knot.

```rust
use puremp::{CubicSpline, Float, RoundingMode::Nearest};

let f = |v| Float::from_f64(v, 128, Nearest);
let x = [0., 0.5, 2., 3.].map(f);
let y = [0., 1., 1., 4.].map(f);
let s = CubicSpline::pchip(&x, &y, 128)?;
assert_eq!(s.eval_many(&[f(0.5), f(1.25), f(2.)])?, vec![f(1.); 3]);
assert_eq!(s.derivative(&f(1.25))?, f(0.));
assert_eq!(s.integral(&f(0.5), &f(2.))?, f(1.5));
# Ok::<(), puremp::Error>(())
```

Construction takes linear time and storage. Single queries locate a piece
by binary search. Use `eval_with_derivatives` to obtain the value, slope
and second derivative with one search. `eval_many` preserves input order
and reuses the current piece for nearby queries. The integral uses the cubic on each interval
crossed, including any partial intervals. Reversed bounds negate it.
Every query must be inside the closed grid, even for a periodic spline.
Rounding and interpolation errors are separate. More precision can reduce
roundoff, while poorly sampled regions may need more knots.

## Chebyshev approximation

With `numerics,fft`, use `ChebyshevSeries::interpolate` for a smooth
function on a finite interval. Supply the number of samples, the two
endpoints, the output precision and the callback. The interior nodes
avoid evaluating at the endpoints. If endpoint values are important
and finite, use `interpolate_lobatto` to include both of them.

When the required degree is unknown, `interpolate_adaptive` starts with
nine Lobatto nodes and two extra samples away from the grid. It doubles
the degree at each refinement and samples only the new nodes. The
callback receives the same working precision throughout. On success
`evaluations` equals the final coefficient count plus two. A budget below
eleven or too small for the next complete grid gives `Error::ResourceLimit`.

The returned `Estimate` uses the high-degree coefficients, the residuals
at the two extra points and an allowance for output rounding to estimate
the maximum absolute error. It can miss narrow peaks or oscillations
that agree on the sampled points. Check sensitive results on a finer
grid or split the interval. Differentiation can amplify small errors.

For many functions on the same interval, a [Chebyshev plan](fft.md#chebyshev-interpolation)
reuses the grid and cosine transform. Its quadrature weights integrate
against ordinary length on the interval. The Gaussian Chebyshev rules
below use a different weight.

## Rectangular grids

`poisson2(&rhs, &dy, &dx, p)` solves −Δₕu = f with zero boundary values.
Each row of `rhs` stores a horizontal line of interior samples of f. A grid
with m rows and n columns spans (m + 1)dy vertically and (n + 1)dx
horizontally. Both spacings must be positive. For prescribed boundary
values use `Dirichlet2Plan::solve_with_boundary`. Supply top and bottom
from left to right and left and right from top to bottom. Omit the corners.

The [type-I sine basis](fft.md#sine-coefficients-on-an-interior-grid)
diagonalizes the five-point negative Laplacian L = −Δₕ. For mode k along
an axis with n interior samples and spacing h, the eigenvalue is
4 sin²(πk/(2(n+1))) / h². Add the two axis eigenvalues to get each
two-dimensional eigenvalue μ. The plan stores both one-dimensional
tables, taking O(m + n) space. Each solve uses two transforms and
O(mn) temporary space.

| Operation with zero boundaries | Equation | Multiplier for mode μ |
| --- | --- | --- |
| `solve(&rhs)` | Lu = f | 1/μ |
| `solve_shifted(&rhs, &s)` | (L + sI)u = f, s ≥ 0 | 1/(μ + s) |
| `heat(&initial, &t)` | du/dt = −Lu, t ≥ 0 | exp(−tμ) |

On a 2×2 grid with unit spacings, a constant interior has eigenvalue 2.
Its temperature at time ½ is exp(−1) times the initial temperature.

```rust
# #[cfg(feature = "fft")]
# {
use puremp::{Dirichlet2Plan, Float, Matrix, RoundingMode::Nearest};

let f = |x| Float::from_f64(x, 112, Nearest);
let plan = Dirichlet2Plan::new(2, 2, &f(1.), &f(1.), 112)?;
let mut interior = Matrix::filled(f(2.), 2, 2);
plan.solve_in_place(&mut interior, &mut plan.workspace())?;
assert_eq!(interior, Matrix::filled(f(1.), 2, 2));
let cooled = plan.heat(&interior, &f(0.5))?;
assert_eq!(cooled, Matrix::filled(f(-1.).exp(112, Nearest), 2, 2));
# }
# Ok::<(), puremp::Error>(())
```

For constant diffusivity κ, pass κt as the time. The exponential separates
into two factors, so each call computes only m + n exponentials. No time
step is needed. To check arithmetic error, increase p and compare the
solution or its stencil residual. To check the spatial approximation to
a continuous equation, refine the grid at fixed domain size.

## Reusable quadrature rules

Build a `GaussRule` once when integrating several functions against the
same weight. Each call to `integrate` samples the unweighted part of the
integrand once at each node. Use `integrate_values` for data already
evaluated at `rule.nodes()` in ascending order. The nodes and weights carry
extra precision. The dot product rounds once at the requested precision.

| Constructors | Interval | Weight or distribution |
| --- | --- | --- |
| `legendre`, `legendre_on` | `[−1,1]` or `[a,b]` | Uniform weight 1, interior nodes |
| `radau`, `radau_on` | `[−1,1]` or `[a,b]` | Weight 1, includes the left endpoint |
| `lobatto`, `lobatto_on` | `[−1,1]` or `[a,b]` | Weight 1, includes both endpoints |
| `chebyshev_first`, `chebyshev_second` | `[−1,1]` | 1/√(1−x²) and √(1−x²), respectively |
| `jacobi` | `[−1,1]` | (1−x)^α (1+x)^β with α, β > −1 |
| `hermite` | Entire line | exp(−x²) |
| `laguerre` | `[0,∞)` | exp(−x) |
| `generalized_laguerre` | `[0,∞)` | x^α exp(−x) with α > −1 |
| `standard_normal` | Entire line | Normal with mean 0 and variance 1 |
| `beta` | `[0,1]` | Beta with two positive shapes |
| `gamma` | `[0,∞)` | Gamma with positive shape and unit scale |

The last three rules include the probability density and its normalization.
For example, a single set of standard normal samples gives both the second
and fourth moments.

```rust
use puremp::{Float, GaussRule, RoundingMode::Nearest};

fn main() -> puremp::Result<()> {
    let rule = GaussRule::standard_normal(8, 128)?;
    let squares: Vec<_> = rule.nodes().iter().map(|x| x * x).collect();
    let second = rule.integrate_values(&squares)?;
    let fourth = rule.integrate(|x| { let y = x * x; &y * &y })?;
    assert_eq!(second, Float::from_f64(1., 128, Nearest));
    assert_eq!(fourth, Float::from_f64(3., 128, Nearest));
    Ok(())
}
```

For an integrable singularity, put its exponent in the rule and pass only
the smooth factor to the callback. For example, `jacobi` with α = −½ and
β = 0 integrates against 1/√(1−x), singular at the **right** endpoint.
With the change of variable t = (1+x)/2, the corresponding `beta`
expectation has shapes β+1 and α+1. Multiply that expectation by
2^(α+β+1) B(α+1,β+1) to recover the Jacobi integral. The generalized
Laguerre integral is Γ(α+1) times the unit-scale gamma expectation.

For other positive measures use `from_recurrence` with the diagonal and
positive off-diagonal of the orthonormal polynomial recurrence and the
total mass. The Golub–Welsch construction needs just the first row of
the eigenvectors and uses linear storage.

In exact arithmetic, an n-node Gaussian rule integrates polynomials
through degree 2n−1, Radau through 2n−2 and Lobatto through 2n−3.
Fixed-order rules give no error estimate. Compare different orders to
check discretization and repeat at higher precision to check rounding.
For uneven local accuracy requirements, use an adaptive method below.

## Adaptive quadrature and scalar search

For smooth integrands, `integrate_gauss_kronrod` shares 15 samples between
two polynomial rules, then bisects the interval with the largest estimated
error. Each split uses 30 more samples. For logarithmic or inverse square
root singularities at an endpoint, try `integrate_tanh_sinh`. It clusters
nodes near the ends and reuses old samples as the mesh is halved.
Both rules avoid evaluating the endpoints. Their error estimates can miss
narrow peaks and rapid oscillations.

Use `integrate_piecewise` for known jumps, corners or infinite bounds.
Pass the endpoints and any breakpoints in strictly increasing or decreasing
order. No supplied point is sampled. Each segment costs 15 initial samples
and all segments share one tolerance and callback budget. The next split
always goes to the panel with the largest estimated error. Each infinite
tail uses x = a ± (1 − t)/t for 0 < t < 1 about its finite endpoint a.
A whole line without an explicit breakpoint splits at zero. Each tail
must converge separately. The error estimate cannot establish convergence
of an improper integral.

```rust
use puremp::{Float, RoundingMode::Nearest, integrate_piecewise};

let f = |x| Float::from_f64(x, 96, Nearest);
let bounds = [Float::neg_infinity(96), f(0.), Float::infinity(96)];
let area = integrate_piecewise(
    |x| {
        let d = f(1.) + x.abs();
        f(1.) / (&d * &d)
    }, &bounds, 96, &f(1e-20), 30,
)?;
assert_eq!(area.value, f(2.));
assert_eq!(area.evaluations, 30);
# Ok::<(), puremp::Error>(())
```

With `std`, repeated calls at the same working precision can reuse a
Gauss–Kronrod rule through 4096 bits and normalized tanh–sinh nodes and weights through
2048 bits. Each thread keeps at most one rule and one bounded mesh.
The caches hold no interval bounds, callbacks or function values. A
nested integral can safely use a different precision.

For a continuous scalar function bracket a sign change and call
`brent_root`. For a unimodal objective over a closed interval, use
`minimize_brent`. Both return a coordinate in `value`. The tolerance
applies to that coordinate and includes final rounding. The accuracy of
the bracket depends on the signs and comparisons in callback arithmetic.

```rust
use puremp::{Float, RoundingMode::Nearest, numerics::{brent_root, integrate_tanh_sinh}};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let tol = f(1e-20);
    let area = integrate_tanh_sinh(
        |x| x.recip_sqrt(x.precision(), Nearest), &f(0.), &f(1.), 96, &tol, 1000,
    )?;
    assert!((area.value - f(2.)).abs() < tol);
    let root = brent_root(|x| x * x - f(2.), &f(0.), &f(2.), 96, &tol, 100)?;
    assert!((root.value - f(2.).sqrt(96, Nearest)).abs() < tol);
    Ok(())
}
```

## ODE output and event location

`ode_dopri5_dense` retains endpoint states and derivatives at accepted
steps. Use `times()` to inspect the mesh and `at(t)` for cubic Hermite
interpolation. Outside the interval `at(t)` gives `Ok(None)`. The final
integration error estimate excludes interpolation error.

```rust
use puremp::{Float, RoundingMode::Nearest, numerics::{EventDirection, ode_dopri5_dense}};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    // y(t) = 1 − t², with state [position, velocity].
    let path = ode_dopri5_dense(
        |_, y| vec![y[1].clone(), f(-2.)],
        &f(0.), &f(2.), &[f(1.), f(0.)], 96, &f(1e-14), 128,
    )?;
    let middle = path.at(&f(0.5))?.unwrap();
    assert!((&middle[0] - f(0.75)).abs() < f(1e-14));
    let event = path.first_event(
        |_, y| y[0].clone(), EventDirection::Falling, &f(1e-12), 64,
    )?.unwrap();
    assert!((event.time - f(1.)).abs() < f(1e-12));
    Ok(())
}
```

The event search checks accepted endpoints in integration order, then
bisects an interval with a matching crossing. The callback must be
continuous. An even number of crossings in a single step or a tangency
can go undetected. A narrow bracket describes uncertainty in locating an
interpolated zero. Check sensitivity to integration tolerance separately.

Use `events(callback, direction, interior_samples, time_tolerance, budget)`
to scan for multiple hits. One interior sample checks the midpoint of
every accepted step. The budget counts all samples and bisections.
A run of sampled zeros contributes its first point. Direction follows
integration order, including on backward solves.

With `roots`, `component_roots(index, &level, bits, max_bisections)`
isolates every polynomial root of the selected component minus the level,
including repeated roots. The rational brackets apply to the cubic built
from the stored binary data. They exclude integration and interpolation
error. Each step gets its own bisection budget. The search is confined
to that step's normalized time interval [0, 1]. A whole step at the
requested level gives `Error::Domain` because its roots are not isolated.

## Stiff integration

For stiff equations use `ode_sdirk2` or `ode_bdf2` and supply both the
derivative and its Jacobian with respect to the state. The scalar version
takes `(f(t,y), ∂f/∂y)`. The vector version takes a vector and a square
matrix whose entry (i,j) is ∂fᵢ/∂yⱼ. Both methods use Newton iteration and compare
one full step with two half steps. Rejected steps count against the
evaluation budget. Compare at tighter tolerances when fast transients matter.

SDIRK2 is a two-stage implicit Runge–Kutta method. BDF2 uses SDIRK2
for startup and retains two accepted states to compute variable-step
backward differences. Step sizes can grow by at most a factor of two.
Restart integration at known discontinuities.

## Trust regions and constraints

Use `minimize_trust_region` when a smooth objective has a readily available
symmetric Hessian. Set the initial radius in the same units as the
coordinates. Truncated conjugate gradients search for a step within
that Euclidean ball. The solver compares the decrease predicted by the
quadratic model with the actual decrease and adjusts the next radius.
A small final gradient can also indicate a saddle point or maximum.

```rust
use puremp::{Float, Matrix, RoundingMode::Nearest, numerics::minimize_trust_region};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let result = minimize_trust_region(
        |x| {
            let u = &x[0] - f(3.);
            (&u * &u, vec![&u + &u], Matrix::new(1, 1, vec![f(2.)]))
        },
        &[f(0.)], &f(1.), 96, &f(1e-18), 16,
    )?;
    assert_eq!(result.point, [f(3.)]);
    Ok(())
}
```

`minimize_constrained` minimizes a smooth objective using an augmented
Lagrangian with BFGS inner solves. Each evaluation returns the objective,
its gradient and a fixed sequence of constraints. Use `Equal(h, dh)` for
h = 0 and `LessEqual(g, dg)` for g ≤ 0. A lower bound x ≥ 1 becomes
1 − x ≤ 0 with derivative −1. Trial points can be infeasible. For a
function defined only inside a box, use `minimize_bounded` instead.

```rust
use puremp::{Float, RoundingMode::Nearest, numerics::{Constraint, minimize_constrained}};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let result = minimize_constrained(
        |x| {
            let t = &x[0];
            (t * t, vec![t + t], vec![Constraint::LessEqual(f(1.) - t, vec![f(-1.)])])
        },
        &[f(0.)], 96, &f(1e-12), 500,
    )?;
    assert!((&result.point[0] - f(1.)).abs() < f(1e-12));
    Ok(())
}
```

The solver checks feasibility, Lagrangian stationarity and complementary
slackness after rounding the coordinates and multipliers. These are local
first-order diagnostics. Their numerical scale depends on the units of the
objective and constraints. Compare alternative initial points for a
nonconvex problem.

For residual fitting use `constrained_least_squares` with the same
constraint convention. Supply a fixed number of residuals and one
Jacobian row per residual. The solver computes ½ ‖r‖₂² and Jᵀr with one
rounding per dot product. The returned stationarity check includes the
constraint gradients, so Jᵀr can be nonzero at a constrained solution.
For unconstrained residual fitting, `levenberg_marquardt` uses QR of an
augmented Jacobian for damped steps.

## Constructing Jacobians

Wrap a dual-valued residual with `automatic_jacobian` for
`solve_nonlinear` or `levenberg_marquardt`. Each solver evaluation
propagates one forward seed per input coordinate. The residual should give
consistent values across calls.

```rust
use puremp::{Dual, Float, RoundingMode::Nearest, numerics::{automatic_jacobian, solve_nonlinear}};

fn main() -> puremp::Result<()> {
    let f = |v| Float::from_f64(v, 96, Nearest);
    let residual = automatic_jacobian(|x| {
        vec![x[0].pow(2) - Dual::constant(f(2.))]
    });
    let result = solve_nonlinear(residual, &[f(1.)], 96, &f(1e-20), 20)?;
    assert!((&result.solution[0] - f(2.).sqrt(96, Nearest)).abs() < f(1e-20));
    Ok(())
}
```

For a callback that accepts only ordinary floats,
`finite_difference_jacobian(f, x, p)` computes the value and derivative
matrix from 2n + 1 evaluations. Central differences assume a smooth
function. Keep the higher precision provided to the callback through all
its calculations. Low precision or noisy evaluations can swamp the change
between neighboring points.

## Using multiple threads

Enable the optional `parallel` feature for explicit parallel entry points.
Use `puremp::parallel::with_threads(n, || ...)` to limit concurrency for a
group of calls. The serial APIs remain useful for small workloads. Parallel
callbacks must be deterministic and safe to share across threads. If a
callback fails, other calls in the same batch may still complete.

| Independent work | Parallel API |
|---|---|
| Dense factorizations and inversion | `lu_parallel`, `cholesky_parallel`, `qr_parallel`, `inverse_parallel` |
| Spectral computations on real matrices | `svd_parallel`, `singular_values_parallel`, `symmetric_eigen_parallel`, and with `complex`, `eigen_parallel` |
| Right-hand sides sharing real or complex SVD factors | `solve_matrix_parallel`, `solve_matrix_with_rcond_parallel`, `solve_matrix_ridge_parallel` |
| Sparse product rows | `SparseMatrix::checked_mul_parallel`, `checked_mul_vec_parallel` |
| Sparse products within each Lanczos step | `sparse::lanczos_parallel` |
| Right-hand sides sharing one dense or sparse LU or Cholesky factorization | `solve_matrix_parallel` |
| Tridiagonal right-hand sides | `TridiagonalLu::solve_matrix_parallel` and `solve_transpose_matrix_parallel` with `linalg` |
| Spline queries | `CubicSpline::eval_many_parallel` |
| Forward seeds and second derivatives | `dual::gradient_parallel`, `jacobian_parallel`, `hessian_parallel`, `hessian_vector_product_parallel` |
| Grid solves | `Dirichlet2Plan::solve_parallel`, `solve_in_place_parallel`, `solve_shifted_parallel`, `heat_parallel` with `fft,matrix` |
| SVD fits with many right-hand sides | `Svd::solve_matrix_parallel`, `solve_matrix_with_rcond_parallel`, `solve_matrix_ridge_parallel` |
| Solver Jacobian columns | `numerics::automatic_jacobian_parallel`, `finite_difference_jacobian_parallel` |
| Quadrature nodes within each sampling batch | `GaussRule::integrate_parallel`, `numerics::integrate_gauss_kronrod_parallel`, `integrate_piecewise_parallel`, `integrate_tanh_sinh_parallel` |
| Interpolation samples and cosine transform | `ChebyshevPlan::interpolate_parallel`, `ChebyshevSeries::interpolate_parallel` and `interpolate_adaptive_parallel` with `fft` |

For repeated solves, factor the matrix once and reuse its `solve_matrix`
or `solve_matrix_parallel` method. If you need the inverse itself,
`inverse_parallel` factors the matrix once with pivoted LU and solves for
the columns of the identity. A [worker pool](parallel.md#reusing-workers)
can amortize thread startup across these operations.

## Independent accuracy checks

With Python and mpmath installed, run
`python3 tools/numerics_differential.py --json /tmp/numerics.json` from
the checkout. The script builds a temporary Rust driver with Cargo in
offline mode. It tests 53, 113 and 256 bits by default. Use `--bits` for
other precisions, `--cases` for the number of random matrices at each
precision and `--seed` to change the sample.

The driver sends results as exact fractions. The script compares them
with analytic solutions or mpmath computations at two higher precisions.
The table reports the largest entrywise error divided by the larger of
one and the largest reference magnitude. Complex eigenvalues are matched
independently of their order, including the ratios from QZ. The checks
include dense references for tridiagonal spectra and solves, cubic spline
curvatures, Gaussian moments, Chebyshev interpolants and quadrature weights
from monomial systems, direct Fourier, sine and cosine sums, correlations,
dense references for Poisson and heat flow, augmented QR for ridge fits,
the discrete Laplacian spectrum, analytic Jacobians,
scalar roots and minima, and integrals with a cusp or singular endpoints.
Matrix, transform, moment, sparse, derivative and event checks allow 2^(4−p)
scaled error for p output bits. Adaptive quadrature, Brent searches and
optimization allow 2^(10−p).
The stiff solvers use a fixed absolute tolerance of 2^−18 and a check
threshold of 2^−15. These are regression thresholds for the chosen
examples. They give no guarantees for other inputs or conditioning.
The optional JSON report includes every request and per-case error.
