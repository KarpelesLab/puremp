# Numerical computing cookbook

The [executable Rust example](../examples/numerical_cookbook.rs) checks
eight calculations, mostly at 128 bits. Run it from the repository root.

```sh
cargo run --example numerical_cookbook
```

To build only the required features, append
`--no-default-features --features std,stats,numerics,sparse,linalg,roots`.
The example returns an error if any method fails to converge or cannot
certify the requested rounding.

## Preserve a small dot product

For d = 2⁻¹⁰⁰, the dot product of (1 + d, −1) and (1 − d, 1) is −2⁻²⁰⁰.
Each input fits in 128 bits. The first product rounds to 1 at that
precision, so accumulating separately rounded products gives zero.
`Float::dot` accumulates exact products and rounds the sum once, recovering
the small result. Use `Float::checked_dot` to reject nonfinite inputs or
mismatched lengths.

For repeated dot products, retain a `FloatScratch` and an output `Float`.
The example first obtains zero with `mul_into` and separate additions.
It then reuses the same storage for a single rounding at the output
precision. The returned ordering compares the result with the exact sum.

```rust
let direction = scratch.dot_into(&mut sum, &x, &y, Nearest)?;
assert_eq!(direction, core::cmp::Ordering::Equal);
assert_eq!(sum, -(&d * &d));
```

Use `sum_into` for a slice of terms or `norm_into` for a Euclidean norm
with only the final square root rounded.

## Bound a special function

Evaluate Γ(3/2) with `checked_gamma` twice, rounding once toward negative
infinity and once toward positive infinity. The two returned **binary**
values bound the exact result. The printed decimal strings are for display.
The input 3/2 is exactly representable, so neither bound needs to account
for input uncertainty. For an uncertain input, bound its entire range
using interval arithmetic or a proof of monotonicity.

`Float::eval("3 / 2", 128, Nearest)` rounds at each step. For instance,
`sin(pi)` evaluates the sine of a rounded constant. Use `sinpi(1)` for
the exact zero. See [expression syntax and limits](../src/float/expression.rs).

## Recover an extreme upper-tail cutoff

For a chi-squared variable with two degrees of freedom, P(X > x) = exp(−x/2).
Set q = 2⁻²⁰⁰. At 128 bits, forming 1 − q rounds to 1 and passing that to
`checked_quantile` gives infinity. Pass q directly to
`checked_isf(&q, 128, Nearest)` to obtain approximately 277.2588722239781.
For comparison, form 1 − q exactly at 200 bits. Its `checked_quantile`
gives the same 128-bit cutoff. These checked methods certify rounding
for the supplied probability. Evaluating `checked_sf` at the rounded
cutoff recovers q at 96 bits in this example.

## Minimize with bounds and automatic derivatives

The quadratic (x − 3)² + (y + 2)² has its unconstrained minimum at (3, −2).
Impose −1 ≤ x ≤ 1 and −3 ≤ y ≤ 3. The callback for `minimize_bounded`
uses `dual::reverse_gradient` to evaluate the objective once and accumulate
all derivatives in one backward pass. Build constants with
`v[0].constant(...)` so every operand shares the same tape.
The constrained solution is (1, −2). Its x derivative is −4, so convergence
uses the projected gradient, which accounts for active bounds.

Use `dual::jacobian` when the callback returns a vector of residuals.
`levenberg_marquardt` accepts that vector and its Jacobian for least-squares
fitting. For a scalar function with many inputs, `minimize_lbfgs` limits
memory to a chosen history of gradient and step differences.

## Integrate a changing decay rate

Solve y′ = −2ty from y(0) = 1 to t = 1 using `numerics::ode_dopri5`.
The callback computes `-(t + t) * y` at the solver's working precision.
Dormand–Prince adapts the step size using the difference between
fourth- and fifth-order estimates. The example allows 2,000 derivative
evaluations and checks the absolute tolerance of 10⁻¹⁰ against both
the reported estimate and the known answer exp(−1). The estimate is
heuristic. Use `ode_dopri5_system` for coupled equations.

## Solve a nonsymmetric sparse system

Build the matrix from nonzero triples, then construct a Jacobi preconditioner
from its diagonal. Pass the preconditioner's `solve` operation to
`gmres_preconditioned`. A restart length of three spans the example's
three-dimensional system. The example checks the residual after rounding.

For this small system, convert to a dense matrix and compare with
`linalg::solve_refined`. The dense solver verifies infinity-norm bounds on
both the residual and the forward error for the exact binary inputs.
The example checks the forward error bound against the rational solution
(73, 115, 178)/59. The bounds apply only to the dense solution.
Verification requires quadratic storage. For large sparse systems with
repeated right-hand sides, consider factoring once with `sparse_lu`.

## Recover a generator from its exponential

A two-dimensional shear with generator A satisfying A² = 0 evolves by
exp(A) = I + A. Its principal square root I + A/2 advances the shear by
half a step. Compute it with `linalg::matrix_sqrt` and square it with
`linalg::matrix_powi` to recover the full step. Applying `matrix_log`
to the full step recovers A. Singular matrices and negative real
eigenvalues are outside the principal logarithm's domain. These matrix
functions give numerical approximations. Near the branch cut, repeat
the calculation at higher precision and inspect the residual.

## Isolate repeated complex roots

Pass the coefficients [4, 0, 4, 0, 1] in ascending order for (x² + 2)².
`isolate_complex_roots` should return two disjoint disks, each of radius
at most 2⁻¹⁰⁰ and multiplicity two. Their centers and radii are exact
rationals. Float inputs describe the exact polynomial stored in memory.
For rational complex coefficients, use `isolate_gaussian_roots` directly.

## Other languages

The [C header](../include/puremp.h), [Python examples](../python/README.md),
[NumPy guide](../python/NUMPY.md) and [WebAssembly guide](../wasm/README.md)
document the APIs exposed in each binding.
