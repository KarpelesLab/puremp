# Repeated arithmetic and performance checks

## Reusing storage

Reuse an `ArithmeticScratch` and its output values for repeated natural
number products, squares, divisions, GCDs and integer square roots.
Use `div_exact_into` when divisibility is known, `rem_into` for the
remainder alone, and `isqrt_rem_into` for the floor square root and
its remainder together. For a fixed modulus, `ModContext` reuses reduction
data for `reduce`, `mul`, `square` and `pow`. Their `_into` forms also
reuse an output `Nat`. Treat these operations as variable time.

For exact fractions, keep a `RationalScratch` and a `Rational` result.
Use `add_into`, `sub_into`, `mul_into`, `div_into` and `square_into` for
individual operations. Use `sum_into` and `dot_into` for slices, or
`addmul` and `submul` to update a running total one product at a time.
Results stay in lowest terms. Division by zero and mismatched dot product
lengths leave the destination unchanged.

For repeated binary floating-point calculations, retain a `FloatScratch`
and an output `Float`. The methods `add_into`, `sub_into`, `mul_into`,
`square_into`, `fma_into`, `div_into`, `sqrt_into` and `hypot_into` round
to the output precision and leave the destination unchanged on error.
When both `a + b` and `a - b` are needed, `a.checked_add_sub(&b, bits, mode)`
can share the operand alignment. To reuse storage, call
`scratch.add_sub_into(&mut sum, &mut diff, &a, &b, mode)`. Each output
keeps its own precision. Both remain unchanged if either result fails.

The vector methods `sum_into`, `dot_into` and `norm_into` round only the
final result. They return its ordering relative to the exact answer.
See the [dot product example](cookbook.md#preserve-a-small-dot-product).

Keeping both the result and workspace lets later calls reuse storage.
Changes in size, cancellation and large intermediate products can still
require allocations. Call `release` to free the workspace buffers.

The `Float` methods `add_assign_round`, `sub_assign_round`,
`mul_assign_round`, `square_assign_round`, `div_assign_round`,
`sqrt_assign_round`, `hypot_assign_round` and `fma_assign_round` replace
the receiver and report the rounding direction.
Use `round_assign` to change precision in place. `neg_assign` and
`checked_ldexp_assign` change the sign and binary scale, respectively,
without copying the significand.

## Parallel calls

Enable `parallel` and call an explicit threaded method such as
`Int::factorial_parallel`, `Float::dot_parallel`, `Float::pi_parallel`,
`Matrix::mul_parallel` or `stats::linear_regression_parallel`.
Use `parallel::with_threads(4, || Int::factorial_parallel(100_000))` to
limit a call to four threads including the caller. Small inputs can run
serially. For repeated calls, enable `parallel-pool` and create a
`parallel::ThreadPool` once. Its `install` method lets the closure use
the pool while borrowing local inputs. The [parallel guide](parallel.md)
lists all operations, feature combinations, reproducibility guarantees and
benchmark results.

## Benchmarks and verification

Run `cargo run --release --example bench` for a throughput harness across the
core operations and the derived types.

The [calibration guide](calibration.md) shows how to measure
algorithm crossovers on the deployment CPU. `Thresholds::DEFAULT` uses measured
x86-64 and ARM64 crossovers and portable values elsewhere. Custom profiles apply
only to calls made through the profile.

The [benchmark workflow](benchmarks.md) compares two revisions on one
runner and saves per-operation timings. The [differential test suite](differential.md)
compares results with independent Python, MPFR and MPC calculations. The
[fuzz targets](../fuzz/README.md) cover arithmetic, conversions, expressions,
special functions and numerical solvers.
The [library comparison guide](comparison.md) covers timing against
GMP, MPFR, Rug and num-bigint, and profiling Rust allocations.
[Public reports](comparison.md#public-reports) include native timing
ratios, allocation counts, total bytes requested and peak live bytes.

[Documentation index](README.md)
