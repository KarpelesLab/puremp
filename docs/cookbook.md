# Numerical computing cookbook

The [executable Rust example](../examples/numerical_cookbook.rs) uses
128-bit inputs and checks six calculations. Run it from the repository root.

```sh
cargo run --example numerical_cookbook
```

To build only the required features, append
`--no-default-features --features std,stats,numerics,sparse,linalg,roots`.
The example returns an error if any method fails to converge or cannot
certify the requested rounding.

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
`quantile` gives infinity. Use `isf(q, 128)` to obtain approximately
277.2588722239781. Verify by evaluating `sf` at 96 bits. This round trip
checks a numerical approximation. The distribution methods do not promise
correct rounding.

## Minimize with bounds and automatic derivatives

The quadratic (x − 3)² + (y + 2)² has its unconstrained minimum at (3, −2).
Impose −1 ≤ x ≤ 1 and −3 ≤ y ≤ 3. A closure calls `dual::gradient` to
evaluate the value and gradient together for `minimize_bounded`.
The constrained solution is (1, −2). Its x derivative is −4, so convergence
uses the projected gradient, which accounts for active bounds.

Use `dual::jacobian` when the callback returns a vector of residuals.
`levenberg_marquardt` accepts that vector and its Jacobian for least-squares
fitting. For a scalar function with many inputs, `minimize_lbfgs` limits
memory to a chosen history of gradient and step differences.

## Solve a nonsymmetric sparse system

Build the matrix from nonzero triples, then construct a Jacobi preconditioner
from its diagonal. Pass the preconditioner's `solve` operation to
`gmres_preconditioned`. A restart length of three spans the example's
three-dimensional system. The example checks the residual after rounding
and the solution (1, 2, 3). For repeated right-hand sides, compare the cost
of iteration with factoring once via `sparse_lu`. Missing diagonal entries
can prevent Jacobi or ILU(0) from working even for an invertible matrix.

## Recover a generator from its exponential

A two-dimensional shear with generator A satisfying A² = 0 evolves by
exp(A) = I + A. Compute the exponential and apply `matrix_log` to recover
A. The logarithm takes the principal branch. Singular inputs and detected
negative real eigenvalues are outside the domain. Near the branch cut,
repeat the calculation at higher precision and inspect the residual.
Both matrix functions return numerical approximations.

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
