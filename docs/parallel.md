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
| Certified constants | `float` | `Float::pi_parallel`, `ln2_parallel`, `e_parallel`, `catalan_parallel`, `euler_gamma_parallel` and their checked variants |
| Float reductions | `float` | `sum_parallel`, `dot_parallel`, `weighted_sum_parallel`, `norm_parallel`, `logsumexp_parallel` and their `checked_` variants |
| Dense matrices | `matrix` | `Matrix::mul_parallel` and, with `float`, `checked_mul_parallel` |
| Sparse matrices | `sparse,float` | `checked_mul_parallel`, `checked_mul_vec_parallel` and, with `linalg`, `lanczos_parallel` |
| Multiple right-hand sides | `linalg` or `sparse,float` | `solve_matrix_parallel` on dense or sparse LU and Cholesky factors |
| Transforms | `fft` | `fft_parallel`, `ifft_parallel`, `convolve_parallel`, `convolve_real_parallel`, and reusable `FftPlan` methods including `new_parallel`, `fft_in_place_parallel` and `ifft_in_place_parallel` |
| Polynomials | `poly` | `eval_many_parallel`. Add `fft` for `mul_fft_parallel` on integer, real and complex coefficients |
| Automatic differentiation | None | `dual::gradient_parallel`, `dual::hessian_vector_product_parallel` and, with `matrix`, `dual::jacobian_parallel` and `dual::hessian_parallel` |
| Numerical integration | `numerics` | `integrate_gauss_kronrod_parallel` and `integrate_tanh_sinh_parallel` |
| Solver Jacobians | `numerics,linalg` | `automatic_jacobian_parallel` and `finite_difference_jacobian_parallel` |
| Batch statistics | `stats` | `mean_parallel`, `variance_parallel`, `std_dev_parallel`, `covariance_parallel`, `correlation_parallel`, `linear_regression_parallel` and the `sample_` variants of variance, standard deviation and covariance |
| Monte Carlo inference | `stats` | `bootstrap_interval_parallel`, `bootstrap_mean_interval_parallel`, `kolmogorov_smirnov_test_parallel` and `anderson_darling_test_parallel` |
| Lattice sieving | `lattice` | `SieveParams::with_threads(n)` sets a separate limit, one by default. The scoped budget also applies |

For a batch of independent calls, use [`parallel::map` or
`parallel::try_map`](special.md#parallel-evaluation). Both return results in
input order. The fallible variant reports the first error in input order.
Other callbacks can still run. Avoid side effects that depend on scheduling.
Use `map_indices(len, min_per_worker, f)` to set a minimum amount of work
per worker, or `for_each_chunk_mut(slice, size, f)` for disjoint writes.

For repeated transforms of the same length, reuse a plan. For lengths
other than powers of two, `FftPlan::new_parallel` can also parallelize
the transform of the Bluestein kernel during setup. Either kind of plan
supports both serial and parallel calls.

Large integer products can run independent input transforms concurrently
and reconstruct blocks of the output in parallel. Allow roughly one
extra result buffer for block reconstruction. Dense matrix products
can divide a wide row between workers even if there is only one input row.

## Accuracy and reproducibility

Float sums and dot products merge exact bins before rounding. A norm also
takes the square root after combining contributions. The FFT uses the same
butterfly order and roots for each result. Polynomial batches preserve the
Horner order at each point. These properties avoid rounding changes from
regrouping partial results.

The constant routines split large series into contiguous ranges and
combine exact integer results in order. The final rounding test and
precision budget are the same as in the serial versions. For example,
`Float::checked_pi_parallel_with_limit(65536, Nearest, 66000)` allows up
to 66,000 working bits. Small requests and table lookups stay serial.

For [batch moments and regression](stats.md#batch-statistics), workers
compute exact partial sums when the columns fit the accumulator limit.
Wider inputs use the same fallback as the serial method.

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

Times are in milliseconds. Each entry is the median of six benchmark
runs, each reporting the median of seven interleaved measurements per
configuration, including thread startup. The runs used the release profile
with LTO disabled and Rust 1.100.0 on eight cores of an AMD Ryzen
Threadripper 9970X. The harness compares every result with its serial
reference. Timing varies with input size, precision, processor and system
load. For short reductions, fewer workers can be faster. The Float vector,
matrix, FFT and statistics cases use 128-bit precision. The integer
product uses two pseudorandom 4,194,304-bit inputs. The integer polynomial
case squares a polynomial with 2,048 coefficients.

| Operation | Serial | 2 threads | 4 threads | 8 threads |
| --- | ---: | ---: | ---: | ---: |
| Factorial (131072) | 14.293 | 9.290 | 6.947 | 5.598 |
| Binomial (131072, 65536) | 13.775 | 8.497 | 7.356 | 6.135 |
| Integer multiply (4194304) | 11.733 | 8.056 | 6.217 | 4.130 |
| Pi (65536 bits) | 5.345 | 4.787 | 4.090 | 3.871 |
| Catalan (65536 bits) | 10.637 | 8.050 | 6.544 | 6.184 |
| Euler gamma (16384 bits) | 14.500 | 10.497 | 8.928 | 7.938 |
| Float sum (65536) | 0.320 | 0.185 | 0.151 | 0.149 |
| Float dot (65536) | 0.611 | 0.349 | 0.225 | 0.227 |
| Float norm (65536) | 0.567 | 0.389 | 0.222 | 0.206 |
| LogSumExp (512) | 1.699 | 1.320 | 0.913 | 0.589 |
| Float matrix (64 x 64) | 2.857 | 1.970 | 1.200 | 0.788 |
| Float row x matrix (256) | 0.817 | 0.544 | 0.384 | 0.289 |
| Planned FFT (2048) | 4.143 | 3.072 | 2.423 | 2.125 |
| Unplanned FFT (997) | 15.188 | 11.622 | 9.067 | 7.611 |
| Integer polynomial (2048) | 2.333 | 2.114 | 1.405 | 0.976 |
| Horner (128 x 512) | 1.708 | 1.179 | 0.664 | 0.486 |
| Variance (32768) | 0.519 | 0.319 | 0.245 | 0.211 |
| Correlation (32768) | 1.343 | 0.982 | 0.766 | 0.502 |
| Linear regression (32768) | 1.360 | 1.076 | 0.770 | 0.500 |
| Bootstrap variance (512) | 1.462 | 1.271 | 0.786 | 0.591 |
| Anderson-Darling (512) | 38.666 | 19.246 | 10.534 | 7.194 |
