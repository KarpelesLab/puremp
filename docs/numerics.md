# Choosing a numerical solver

The examples below use the default features. With default features disabled
enable `linalg,complex,numerics,sparse` to run them all. Each routine takes
the desired **output precision in bits**. Callbacks receive extra working
precision. Use the input's `precision()` when building constants, gradients
or Jacobians inside a callback.

| Problem | Rust API | Features |
|---|---|---|
| Sine, cosine or tangent of a real matrix | `linalg::matrix_sin_cos`, `matrix_tan` | `linalg` |
| Hyperbolic functions of a real matrix | `matrix_sinh_cosh`, `matrix_tanh` | `linalg` |
| Directional change in a matrix function | `matrix_frechet`, `matrix_exp_frechet`, `matrix_log_frechet`, `matrix_sqrt_frechet` | `linalg` |
| Complex singular values and vectors | `complex_svd` | `linalg,complex` |
| Complex spectrum, Schur form or right eigenvectors | `complex_eigenvalues`, `complex_schur`, `complex_eigen` | `linalg,complex` |
| Sparse least squares | `sparse::lsqr`, `sparse::lsmr` | `sparse,float` |
| Sparse square system with a residual bound | `sparse::sparse_solve_refined` | `sparse,float` |
| Smooth ODE with interpolation or event location | `numerics::ode_dopri5_dense` | `numerics` |
| Stiff scalar or vector ODE | `numerics::ode_sdirk2`, `ode_sdirk2_system` | `numerics,linalg` |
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

## Complex factorizations

Write V* for the conjugate transpose of V. A thin complex SVD of an
m × n matrix A returns `u`, `singular_values` and `vh` with
A ≈ U diag(σ) V*. The `vh` field already contains V*. Singular values
appear in descending order. Compare reconstructed matrices and subspaces
when testing two factorizations. Phases and bases of repeated singular
values can differ between equally accurate answers.

For a square complex matrix, use `complex_eigenvalues` to skip forming a
basis. Use `complex_schur` for a unitary basis Q and upper triangular T
with A ≈ Q T Q*. The columns of Q span nested invariant subspaces.
`complex_eigen` additionally solves triangular systems for right eigenvectors
and checks the residuals at working precision. It can return
`Error::NoConvergence` on a defective matrix even when the Schur form is
available. A small residual alone cannot ensure a well-conditioned
eigenvalue or eigenvector.

## Sparse least squares and residual bounds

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
distance.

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

For stiff equations use the implicit SDIRK solver and supply both the
derivative and its Jacobian with respect to the state. The scalar version
takes `(f(t,y), ∂f/∂y)`. The vector version takes a vector and a square
matrix whose entry (i,j) is ∂fᵢ/∂yⱼ. It uses Newton iteration and compares
one full step with two half steps. Rejected steps count against the
evaluation budget. Compare at tighter tolerances when fast transients matter.

## General constraints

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
