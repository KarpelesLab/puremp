# Parallel operations

Enable `parallel` for scoped CPU workers on stable Rust. It enables `std`
and `int`, adds no dependencies and leaves the existing serial APIs
available. Keep the default features for the full set of operations.

```sh
cargo add puremp --features parallel
cargo run --release --features parallel --example parallel_bench
```

The second command runs the benchmark from a checkout of this repository.
The following example uses four threads at most, including the caller.

```rust
use puremp::{Float, Int, RoundingMode::Nearest, parallel};

let data = vec![Float::from_f64(0.5, 128, Nearest); 65536];
let total = parallel::with_threads(4, || Float::dot_parallel(&data, &data, 128, Nearest));
assert_eq!(total, Float::from_int(&Int::from(16384), 128, Nearest));
```

## Choosing a limit

- `parallel::threads()` reports the current budget. The initial budget is
  the available hardware parallelism, or one when unknown.
- `parallel::with_threads(n, || ...)` can lower the budget for the current
  thread. Zero inherits the budget. One forces serial execution. The
  previous setting is restored on return or panic.
- Parallel calls from a worker use a single thread. Separate top-level
  calls have independent budgets. When processing many small requests in
  a thread pool, set the limit inside each request or use serial methods.
- Workers borrow their inputs and join before returning. A task whose
  thread could not be started runs on the caller. Small workloads can
  run serially to avoid thread creation and temporary storage.

## Operations

The second column lists additional features when building with
`--no-default-features --features parallel`.

| Work | Additional features | Entry points |
| --- | --- | --- |
| Large integers | None | `Nat` and `Int` methods `mul_parallel`, `factorize_parallel`, plus `Int::factorial_parallel` and `Int::binomial_parallel` |
| Float reductions | `float` | `sum_parallel`, `dot_parallel`, `weighted_sum_parallel`, `norm_parallel`, `logsumexp_parallel` and their `checked_` variants |
| Dense matrices | `matrix` | `Matrix::mul_parallel` and, with `float`, `checked_mul_parallel` |
| Sparse matrices | `sparse,float` | `checked_mul_parallel`, `checked_mul_vec_parallel` and, with `linalg`, `lanczos_parallel` |
| Multiple right-hand sides | `linalg` or `sparse,float` | `solve_matrix_parallel` on dense or sparse LU and Cholesky factors |
| Transforms | `fft` | `fft_parallel`, `ifft_parallel`, `convolve_parallel`, `convolve_real_parallel`, and reusable `FftPlan` methods including `fft_in_place_parallel` and `ifft_in_place_parallel` |
| Polynomials | `poly` | `eval_many_parallel`. Add `fft` for `mul_fft_parallel` on integer, real and complex coefficients |
| Automatic differentiation | None | `dual::gradient_parallel`, `dual::hessian_vector_product_parallel` and, with `matrix`, `dual::jacobian_parallel` and `dual::hessian_parallel` |
| Numerical integration | `numerics` | `integrate_gauss_kronrod_parallel` and `integrate_tanh_sinh_parallel` |
| Solver Jacobians | `numerics,linalg` | `automatic_jacobian_parallel` and `finite_difference_jacobian_parallel` |
| Monte Carlo inference | `stats` | `bootstrap_interval_parallel`, `bootstrap_mean_interval_parallel`, `kolmogorov_smirnov_test_parallel` and `anderson_darling_test_parallel` |
| Lattice sieving | `lattice` | `SieveParams::with_threads(n)` sets a separate limit, one by default. The scoped budget also applies |

For a batch of independent calls, use [`parallel::map` or
`parallel::try_map`](special.md#parallel-evaluation). Both return results in
input order. The fallible variant reports the first error in input order.
Other callbacks can still run. Avoid side effects that depend on scheduling.
Use `map_indices(len, min_per_worker, f)` to set a minimum amount of work
per worker, or `for_each_chunk_mut(slice, size, f)` for disjoint writes.

## Accuracy and reproducibility

Float sums and dot products merge exact bins before rounding. A norm also
takes the square root after combining contributions. The FFT uses the same
butterfly order and roots for each result. Polynomial batches preserve the
Horner order at each point. These properties avoid rounding changes from
regrouping partial results.

For [resampling and goodness-of-fit](stats.md), successful calls with the
same deterministic statistic and seed produce the same result and leave the
random generator in the same state as their serial counterparts. A failure
may consume the rest of a batch. Numerical solvers still report the
[error estimates and convergence limits](numerics.md) of the underlying
methods.

## Other languages

The [C header](../include/puremp.h) declares the `_parallel` reductions,
`puremp_fmatrix_mul_parallel`, `puremp_parallel_threads` and a thread limit
on bootstrap mean intervals. Build with `--features ffi,parallel`. The
[Python wheel](../python/README.md#native-worker-limits) supports
`threads=` on these operations. Zero selects automatic scheduling and one
selects serial execution. In builds without `parallel`, explicit limits
above one return a null handle in C and raise an exception in Python.
The WebAssembly package runs serially.

## Example timings

Median wall time in milliseconds across seven interleaved runs per
configuration, including thread startup. This run used the release profile
with LTO disabled, Rust 1.100.0 on a 32-core AMD Ryzen Threadripper 9970X.
The harness compares every result with its serial reference. Timing varies
with input size, precision, processor and system load.

| Operation | Serial | 2 threads | 4 threads | 8 threads |
| --- | ---: | ---: | ---: | ---: |
| Factorial (131072) | 14.236 | 8.718 | 6.249 | 5.225 |
| Binomial (131072, 65536) | 13.566 | 8.313 | 6.223 | 5.588 |
| Float sum (65536) | 0.813 | 0.474 | 0.300 | 0.304 |
| Float dot (65536) | 2.178 | 1.281 | 0.854 | 0.663 |
| Float norm (65536) | 1.905 | 1.055 | 0.904 | 0.394 |
| LogSumExp (512) | 1.604 | 1.251 | 0.996 | 0.725 |
| Float matrix (64 x 64) | 9.348 | 5.195 | 2.990 | 1.768 |
| Planned FFT (2048) | 7.233 | 6.386 | 5.031 | 4.093 |
| Integer polynomial (2048) | 4.459 | 3.199 | 2.766 | 2.391 |
| Horner (128 x 512) | 1.616 | 1.290 | 0.824 | 0.523 |
| Bootstrap variance (512) | 26.827 | 11.657 | 5.893 | 3.533 |
| Anderson-Darling (512) | 36.239 | 18.841 | 9.884 | 5.365 |
