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

## Reusing workers

For repeated calls, enable `parallel-pool`. This feature includes `parallel`
and adds the optional Rust dependency `rayon-core`. Create one pool outside
the hot loop. The ordinary `parallel` feature remains dependency-free.

```rust
use puremp::{Float, RoundingMode::Nearest, parallel::ThreadPool};

fn main() -> puremp::Result<()> {
    let pool = ThreadPool::new(8)?;
    let x = vec![Float::from_f64(0.5, 128, Nearest); 65536];
    let (sum, norm) = pool.install(|| {
        let sum = Float::sum_parallel(&x, 128, Nearest);
        let norm = Float::norm_parallel(&x, 128, Nearest);
        (sum, norm)
    });
    assert_eq!((sum.to_f64(), norm.to_f64()), (32768.0, 128.0));
    Ok(())
}
```

`new(8)` starts at most seven background workers. Zero uses the current
budget and one starts none. A worker creation failure returns
`Error::ResourceLimit`. Cloning a pool shares its workers. The pool does
not configure Rayon's global pool. The caller runs the closure and
participates in each scoped operation. Multiple callers sharing the pool
each contribute their own calling thread. Avoid callbacks that wait for
sibling jobs, as those jobs may run sequentially on the same worker.

`parallel::pooled()` reports whether a background pool is installed on
the current thread. `with_threads` still limits each operation. A smaller
budget may be faster for short operations. Both pool and limit are
restored on return or panic. Independent factorization walks can still
start their own scoped threads within the budget.

Use `parallel::map_init(values, grain, init, f)` when each worker needs
scratch space for a contiguous range. Each nonempty range constructs its
own state, reuses it across calls to `f` and drops it before returning.
The initializer may create a type that does not implement `Send`.

## Operations

The second column lists additional features when building with
`--no-default-features --features parallel`.

| Work | Additional features | Entry points |
| --- | --- | --- |
| Large integers | None | `Nat` and `Int` methods `mul_parallel`, `factorize_parallel`, plus `Int::factorial_parallel` and `Int::binomial_parallel` |
| Certified constants | `float` | `Float::pi_parallel`, `ln2_parallel`, `e_parallel`, `catalan_parallel`, `euler_gamma_parallel` and their checked variants |
| [π series and digits](pi_algorithms.md) | `float` | `Float::checked_pi_chudnovsky_parallel`, `checked_pi_machin_parallel`, `pi_digits_parallel` |
| Float reductions | `float` | `sum_parallel`, `dot_parallel`, `weighted_sum_parallel`, `norm_parallel`, `logsumexp_parallel` and their `checked_` variants |
| Dense matrices | `matrix` | `Matrix::mul_parallel`, `Matrix<Int>::determinant_parallel` and, with `float`, `checked_mul_parallel` |
| [Complex products](numerics.md#complex-matrix-products) | `matrix,complex,float` | `checked_complex_mul_parallel`, `checked_adjoint_mul_parallel`, `checked_mul_adjoint_parallel` |
| Dense factorizations | `linalg` | `lu_parallel`, `cholesky_parallel`, `qr_parallel`, `pivoted_qr_parallel`, `inverse_parallel`, `svd_parallel`, `singular_values_parallel`, `symmetric_eigen_parallel`. Add `complex` for `eigen_parallel` |
| Sparse matrices | `sparse,float` | `checked_mul_parallel`, `checked_mul_vec_parallel` and, with `linalg`, `lanczos_parallel` |
| Multiple right-hand sides | `linalg` or `sparse,float` | `solve_matrix_parallel` on dense or sparse LU and Cholesky factors, and on dense `PivotedQr` factors |
| Tridiagonal solves | `linalg` | `TridiagonalLu::solve_matrix_parallel` and `solve_transpose_matrix_parallel` |
| Sampled data | `numerics` | `CubicSpline::eval_many_parallel`, `BarycentricInterpolator::eval_many_parallel` and `FiniteDifference::differentiate_parallel` |
| [Batched SVD fits](svd.md#repeated-fits) | `linalg` | `solve_matrix_parallel`, `solve_matrix_with_rcond_parallel`, `solve_matrix_ridge_parallel` on `Svd` and, with `complex`, `ComplexSvd` |
| [Sine transforms](fft.md#sine-coefficients-on-an-interior-grid) | `fft` | `dst_i_parallel`, `idst_i_parallel`, `dst_ii_parallel`, `idst_ii_parallel` and methods on `DstIPlan` and `DctPlan` |
| Two-dimensional sine transforms | `fft,matrix` | `dst_i2_parallel`, `idst_i2_parallel`, `dst_ii2_parallel`, `idst_ii2_parallel` and methods on `DstI2Plan` and `Dct2Plan` |
| [Grid solves](numerics.md#rectangular-grids) | `numerics,fft,matrix` | `Dirichlet2Plan::solve_parallel`, `solve_in_place_parallel`, `solve_shifted_parallel`, `heat_parallel` |
| [Two-dimensional transforms](fft.md#two-dimensional-transforms) | `fft,matrix` | `fft2_parallel`, `ifft2_parallel`, `rfft2_parallel`, `irfft2_parallel`, `dct2_parallel`, `idct2_parallel` and the corresponding `Fft2Plan` and `Dct2Plan` methods |
| [Fourier and cosine transforms](fft.md) | `fft` | `fft_parallel`, `ifft_parallel`, `rfft_parallel`, `irfft_parallel`, `dct_parallel`, `idct_parallel` and the corresponding `FftPlan` and `DctPlan` methods |
| Convolution and correlation | `fft` | `convolve_parallel`, `convolve_real_parallel`, `correlate_real_parallel`, `autocorrelate_real_parallel` |
| [Repeated filtering](fft.md#repeated-filtering) | `fft` | `RealConvolutionPlan::new_parallel`, `with_fft_len_parallel`, `convolve_parallel`, `correlate_parallel`, `convolve_into_parallel`, `correlate_into_parallel` |
| Chebyshev interpolation | `numerics,fft` | `ChebyshevSeries::interpolate_parallel`, `ChebyshevSeries::interpolate_adaptive_parallel`, `ChebyshevPlan::interpolate_parallel` |
| Polynomials | `poly` | `eval_many_parallel`. Add `fft` for `mul_fft_parallel` on integer, real and complex coefficients |
| Automatic differentiation | None | `dual::gradient_parallel`, `dual::hessian_vector_product_parallel` and, with `matrix`, `dual::jacobian_parallel` and `dual::hessian_parallel` |
| Numerical integration | `numerics` | `GaussRule::integrate_parallel`, `integrate_gauss_kronrod_parallel`, `integrate_piecewise_parallel` and `integrate_tanh_sinh_parallel` |
| Solver Jacobians | `numerics,linalg` | `automatic_jacobian_parallel` and `finite_difference_jacobian_parallel` |
| Batch statistics | `stats` | `mean_parallel`, `variance_parallel`, `std_dev_parallel`, `covariance_parallel`, `correlation_parallel`, `linear_regression_parallel` and the `sample_` variants of variance, standard deviation and covariance |
| Model fitting | `stats` | `fit_mle_parallel` on `Normal`, `LogNormal`, `Gamma` and `Exponential`. Add `linalg` for `multiple_linear_regression_parallel` and `logistic_regression_parallel` |
| Monte Carlo inference | `stats` | `bootstrap_interval_parallel`, `bootstrap_mean_interval_parallel`, `kolmogorov_smirnov_test_parallel` and `anderson_darling_test_parallel` |
| Exact integer LLL | `lattice` | `lll_reduce_parallel`, `lll_reduce_delta_parallel`, `lll_reduce_transform_parallel`, `lll_reduce_transform_delta_parallel` |
| Certified floating-point LLL | `lattice` | `lll_reduce_fp_parallel`, `lll_reduce_fp_with_parallel`, `lll_reduce_fp_transform_parallel`, `lll_reduce_fp_transform_with_parallel` |
| BKZ | `lattice` | `bkz_reduce_parallel`, `bkz_reduce_with_parallel`, `bkz_reduce_transform_parallel`, `bkz_reduce_transform_with_parallel`, `bkz_reduce_with_stats_parallel`, `BkzState::new_parallel` |
| Independent reductions | `lattice` | `lll_reduce_fp_batch_parallel`, `lll_reduce_fp_with_batch_parallel`, `bkz_reduce_batch_parallel`, `bkz_reduce_with_batch_parallel` |
| Vector search | `lattice` | `shortest_vector_parallel`, `closest_vector_parallel`, `CvpPlan::new_parallel`, `CvpPlan::closest_vector_parallel`, `CvpPlan::closest_vectors_parallel` |
| Lattice sieving | `lattice` | `SieveParams::with_threads(n)` sets a separate limit, one by default. The scoped budget also applies |

For a batch of independent calls, use [`parallel::map` or
`parallel::try_map`](special.md#parallel-evaluation). Both return results in
input order. The fallible variant reports the first error in input order.
Other callbacks can still run. Avoid side effects that depend on scheduling.
Use `map_indices(len, min_per_worker, f)` to set a minimum amount of work
per worker, or `for_each_chunk_mut(slice, size, f)` for disjoint writes.

For repeated transforms of the same length, reuse a plan. At lengths with
a prime factor above 31, `FftPlan::new_parallel` can also parallelize
the transform of the Bluestein kernel during setup. Either kind of plan
supports both serial and parallel calls. For matrices, `Fft2Plan`, `DstI2Plan`
and `Dct2Plan` distribute independent rows or columns among workers for
each pass. Reuse `Fft2Workspace` for the
temporary buffers and benchmark the worker count on your matrix shape.

For real samples, `rfft` and `rfft_parallel` return the nonnegative
frequencies. For an input of length n > 0, the result has ⌊n/2⌋ + 1
bins. Pass the original length to `irfft(&bins, n, precision)` or
`irfft_parallel` to distinguish even and odd inputs. The inverse divides
by n. It requires real values for the DC bin and, for even lengths, the
Nyquist bin. All even lengths pack adjacent real samples into a half-length
complex transform, including lengths that require Bluestein convolution.
Odd lengths use a full transform.

Balanced integer products can split into three Karatsuba or five Toom
subproducts with a private workspace for each job. For larger operands,
number-theoretic transforms can process both inputs concurrently
and reconstruct blocks of the output in parallel. Allow roughly one
extra result buffer for block reconstruction. Dense matrix products
can divide a wide row between workers even if there is only one input row.
A tiled Float kernel uses eight adjacent columns when it can prove exact
fixed-point accumulation in 128 bits. Wider inputs use exact bins instead.

### Integer determinants

`Matrix<Int>::determinant_parallel` uses the same pivot order as
`determinant`. Each worker updates disjoint rows below the current pivot,
reusing buffers for the two products in each fraction-free elimination step.
The serial path handles small trailing submatrices. The worker threshold
depends on the pivot width, remaining rows and whether a pool is active.
The `parallel_bench` example includes a dense 48×48 case with 128-bit entries.

## Lattice reduction

Enable `lattice,parallel` for a single reduction. The optional `float`
feature adds multiprecision tiers before the exact fallback. Integer
rows represent basis vectors. Add `_parallel` to the
serial function name and keep its arguments, including any reduction
parameters or `BkzParams`.

For exact integer LLL, `lll_reduce_transform_parallel` returns the same
`(reduced, U)` as the serial function, with `U · input = reduced`. Dependent
rows leave the basis unchanged and give an identity transform. Larger
bases can share Gram products, fraction-free column updates and swap
updates across workers. A persistent pool helps when there are many
short updates.

To remove redundant generators and recover the relations between them,
use the certified floating-point reducer.

```rust
use puremp::{Int, parallel, lattice::lll_reduce_fp_transform_parallel};

let basis = vec![
    vec![Int::from(2), Int::ZERO],
    vec![Int::ONE, Int::ONE],
    vec![Int::from(3), Int::ONE],
];
let (reduced, transform) = parallel::with_threads(4, || {
    lll_reduce_fp_transform_parallel(&basis)
});
assert_eq!(reduced.len(), 2);
assert_eq!(transform.len(), 3);
```

The third row is the sum of the first two. The first row of the
transformation therefore gives an integer relation. Multiplying the
transformation by the input gives one zero row followed by the two
reduced rows.

For a single large basis, independent work includes modular rank checks,
exact integer products, coordinate updates and parts of the certificate.
Decisions about reduction coefficients and row insertions stay in order.
BKZ visits blocks in tour order. Adjacent blocks can reuse unchanged
Gram–Schmidt coefficients. When a block solution ends in a unit coefficient,
row additions and swaps preserve the exact data without rebuilding the
whole block. Within a build, changing the thread budget preserves the
serial result, including any transformation.

The BKZ transform uses the same convention as the floating-point LLL transform. For
an input with `m` rows and rank `r`, the first `m − r` rows of the transform
give relations. The remaining rows give the reduced vectors in input
coordinates. `bkz_reduce_with_stats_parallel(&basis, &params)` returns
`(reduced, stats)`. The counters report completed tours, insertions, LLL
swaps and enumeration nodes. The node count includes retries and work to
divide up the tree, so it can vary with scheduling.

For many small bases, distribute whole reductions. The batch functions
preserve input order and accept bases of different shapes. A singleton
batch uses the parallel reduction for one basis. With `parallel-pool`,
reuse a pool across batches.

```rust
use puremp::{Int, lattice::{BkzParams, bkz_reduce_with_batch_parallel}, parallel};

let pool = parallel::ThreadPool::new(4).unwrap();
let bases = vec![vec![vec![Int::from(2)]], vec![vec![Int::from(5)]]];
let params = BkzParams::new(12).with_max_tours(1);
let reduced = pool.install(|| bkz_reduce_with_batch_parallel(&bases, &params));
assert_eq!(reduced, bases);
```

### Resuming BKZ

`BkzState::new` prepares an independent basis and runs LLL once.
`BkzState::new_parallel` uses the current thread budget during setup
and again on each call. The state can be moved between pools.

```rust
use puremp::{Int, lattice::{BkzParams, BkzState}, parallel};

let rows = [[4, 0, 1], [1, 3, 1], [2, 1, 3]]
    .map(|row| row.map(Int::from).to_vec());
let mut state = BkzState::new_parallel(&rows, &BkzParams::new(2));
for size in [2, 3] {
    state.set_block_size(size);
    let stats = parallel::with_threads(4, || state.advance()).unwrap();
    assert_eq!(stats.tours, size - 1);
    assert_eq!(state.basis().len(), 3);
}
let (reduced, stats) = state.finish();
assert_eq!(reduced.len(), 3);
assert_eq!(stats.tours, 2);
```

Each `advance` runs a whole tour, including the last unchanged tour.
It returns `None` once the current block size has converged or the
cumulative tour limit is reached. Use `is_converged` to tell which
happened. Change the limit with `set_max_tours`, or pass `None` to
remove it. Changing the effective block size restarts the convergence
check and keeps the exact Gram data. `finish` runs final LLL without
starting another tour.

### Closest-vector queries

Use `closest_vector_parallel(&basis, &target)` for a single target.
For repeated queries, build a `CvpPlan` once. It owns the reduced basis,
the exact Gram–Schmidt data and the floating-point search coefficients
when representable. For nonorthogonal bases it also computes a triangular
projection matrix. This adds setup work and storage, then eliminates a
sequence of exact divisions for each target. The one-shot functions skip
this cache. Choose the worker limit separately at construction
and query time. The serial methods only need the `lattice` feature.

```rust
use puremp::{Int, lattice::CvpPlan, parallel};

let row = |x: i32, y: i32| vec![Int::from(x), Int::from(y)];
let basis = [row(3, 0), row(0, 5), row(6, 0)];
let plan = CvpPlan::new(&basis);
let targets = [row(4, 8), row(-8, 1), row(2, -6)];
let answers = parallel::with_threads(4, || plan.closest_vectors_parallel(&targets));
assert_eq!(answers, [row(3, 10), row(-9, 0), row(3, -5)]);
assert_eq!(plan.closest_vector(&targets[0]), answers[0]);
```

A batch shares the plan and gives each worker private search buffers.
Results follow input order. The plan accepts dependent rows and targets
outside the span. An empty basis accepts any target dimension. Otherwise
each target must match the input width. A zero lattice returns a zero
vector for each target and `None` from `shortest_vector`.

For one hard search, `shortest_vector_parallel`, `closest_vector_parallel`
and parallel BKZ first try a short serial search. If it needs more work,
workers split the most promising branches more deeply. They share a
tighter radius after verifying a candidate exactly and resolve ties in
the original traversal order. A worker checks its accumulated rounding
error before using a smaller radius. The same search can finish
`certified_shortest_vector_with` when `SieveParams::with_threads` allows
more than one thread and `parallel` is enabled.

Time can grow exponentially with the rank or BKZ block size. Orthogonal
bases need only nearest-plane rounding for CVP. Extreme scales or uncertain
floating-point bounds trigger a serial search with rational distances and
arbitrary-precision integer coefficients.

### Membership and coordinates

`lattice_contains(&basis, &target)` tests membership exactly.
`lattice_coordinates` returns one integer coefficient per input row or
`None` for a point outside the lattice. Dependencies can make the solution
nonunique. On a plan, `contains` and `reduced_coordinates` reuse the
projection. The latter returns coefficients on `plan.reduced_basis()`.
An integral projection alone is insufficient when the target is outside
the span, so the solver also checks reconstruction in that case.

### Bounded search

Use `vectors_within` for all distinct points in a closed ball, including
zero when it lies inside. The radius argument is **squared**. Results
follow traversal order, which can differ from distance order. Bound
memory with `with_max_vectors` and search work with `with_max_nodes`.
A callback can check a stop flag or deadline before each node.

```rust
use puremp::{Int, lattice::{CvpPlan, EnumerationLimits, EnumerationStatus}};
use std::sync::atomic::{AtomicBool, Ordering};

let stop = AtomicBool::new(false);
let cancelled = || stop.load(Ordering::Relaxed);
let limits = EnumerationLimits::new()
    .with_max_nodes(10_000)
    .with_max_vectors(50)
    .with_cancellation(&cancelled);
let plan = CvpPlan::new(&[vec![Int::from(2)]]);
let result = plan.vectors_within_with(&[Int::ONE], &Int::ONE, &limits);
assert_eq!(result.status, EnumerationStatus::Complete);
assert_eq!(result.vectors.len(), 2); // 0 and 2, both on the boundary
```

To process a large ball incrementally, call `plan.visit_vectors_within`.
The callback borrows the current point and its exact squared distance.
Copy only the points you need to keep. Return `ControlFlow::Continue(())`
to keep searching or `ControlFlow::Break(())` to stop immediately.
The summary counts the final callback and reports `VisitorStopped`.

`closest_vector_with_limits` starts from Babai's nearest-plane vector and
`shortest_vector_with_limits` starts from a shortest row of the reduced
basis. For these two calls the vector limit counts strict improvements.
The zero lattice has no nonzero shortest vector. Each call is also
available on `CvpPlan`.

Only `Complete` proves that all points were found or a candidate is
optimal. `NodeLimit`, `VectorLimit` and `Cancelled` preserve valid work
so far. These searches use serial integer arithmetic. A node is one trial
coefficient, including a rejected branch. Limits apply after basis
preparation and projection. Use the regular parallel searches when
there is no budget and a single optimum is needed.

### Lattice benchmarks

Run `cargo run --release --example lattice_bench -- --progressive` to
compare restarting BKZ against retaining the state for one tour each
at block sizes 4, 8 and 12. The example reports medians over nine
interleaved runs. Reinitializing can select another valid basis, so
the last column reports whether both runs gave identical rows.

For worker scaling, the example checks every output against its serial
result, including both matrices when tracking a transformation. Pool
startup and plan construction are outside the timed region. One-shot
queries include basis reduction.

```sh
export CARGO_PROFILE_RELEASE_LTO=false
cargo run --release --no-default-features --features lattice,float,parallel-pool --example lattice_bench -- --progressive
cargo run --release --no-default-features --features lattice,float,parallel-pool --example lattice_bench -- --parallel
cargo run --release --no-default-features --features lattice,float,parallel-pool --example lattice_bench -- --pool
```

Both tables report median milliseconds over three runs on an AMD Ryzen
Threadripper 9970X with Rust 1.100.0 and the features shown above. Each
progressive BKZ run used one core. Both methods gave identical rows for
all three seeded inputs.

| Basis | Restart | Resume | Speedup |
| --- | ---: | ---: | ---: |
| 16×16, 32 bits | 1.011 | 0.803 | 1.26× |
| 24×24, 64 bits | 6.841 | 4.492 | 1.52× |
| 32×32, 128 bits | 73.982 | 52.985 | 1.40× |

The worker benchmark used eight cores. Each run took the median of five
interleaved rounds. The serial column comes from the pooled runs.
LLL uses the certified floating-point algorithm unless marked exact.

| Operation | Serial | Scoped 8 | Pooled 2 | Pooled 4 | Pooled 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LLL 24×24, 64 bits | 0.524 | 0.524 | 0.527 | 0.524 | 0.527 |
| LLL 64×64, 128 bits | 9.024 | 8.832 | 9.024 | 9.031 | 9.016 |
| LLL 64×64, 1024 bits | 32.393 | 31.653 | 24.381 | 21.653 | 20.543 |
| LLL 40×40, 2048 bits | 20.087 | 18.571 | 14.421 | 12.617 | 11.492 |
| Knapsack 48, 100 bits | 11.631 | 11.576 | 11.635 | 11.611 | 11.603 |
| Transform 48×48, 512 bits | 9.845 | 9.802 | 8.784 | 8.618 | 8.391 |
| BKZ-6 32×32, 32 bits, one tour | 4.268 | 4.279 | 4.248 | 4.141 | 4.304 |
| BKZ-12 32×32, 32 bits, one tour | 5.781 | 5.840 | 5.773 | 5.746 | 5.684 |
| BKZ-20 32×32, 32 bits, one tour | 9.093 | 9.136 | 9.141 | 9.031 | 9.053 |
| Exact LLL 32×32, 128 bits | 26.674 | 26.428 | 17.091 | 14.352 | 11.689 |
| BKZ-12 32×32, 128 bits, one tour | 34.516 | 34.751 | 22.907 | 20.925 | 18.114 |
| LLL 16 bases 32×32, 128 bits | 28.024 | 7.724 | 15.367 | 9.620 | 7.983 |
| BKZ-12 8 bases 20×20, one tour | 7.538 | 2.310 | 3.979 | 2.660 | 1.879 |
| SVP 24×24, 32 bits | 1.401 | 1.419 | 1.405 | 1.404 | 1.403 |
| CVP 16 targets, 24×24, one-shot | 25.515 | 6.535 | 12.839 | 8.542 | 6.239 |
| CVP 16 targets, 24×24, prepared | 1.339 | 0.476 | 0.806 | 0.463 | 0.320 |
| CVP near-diagonal 24×24, one-shot | 10.965 | 2.348 | 6.084 | 3.827 | 2.256 |
| CVP near-diagonal 24×24, prepared | 10.709 | 1.991 | 5.931 | 3.274 | 2.024 |
| CVP skewed 36×36, prepared | 1.508 | 0.150 | 1.011 | 0.192 | 0.057 |

For exact LLL on the 32×32 basis, eight pooled workers reduced the time
from 26.67 ms to 11.69 ms. For 16 closest-vector queries, reusing a
plan cut the serial batch from 25.52 ms to 1.34 ms. Eight pooled workers
brought the prepared batch to 0.32 ms.

Small BKZ blocks and the 24-dimensional shortest-vector search showed
little benefit from threading. Measure representative inputs at several
thread counts on the deployment machine. The machine was shared and
timings varied across runs.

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
With `std`, each thread can reuse the last enclosure for each of e,
Catalan’s constant and Euler’s constant at the same working precision
through 8216 bits. Each call still applies its own rounding mode.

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
on bootstrap mean intervals. The `puremp_imatrix_*` lattice operations
and `puremp_cvp_plan_*` queries also take a thread limit.
Build with `--features ffi,parallel`. The
[Python wheel](../python/README.md#native-worker-limits) supports
`threads=` on these operations. Zero selects automatic scheduling and one
selects serial execution. In builds without `parallel`, explicit limits
above one return a null handle in C and raise an exception in Python.
See the [Python lattice examples](../python/README.md#integer-lattices)
for reusable queries. [WebAssembly](../wasm/README.md#integer-lattices)
runs serially.

## Example timings

Run both modes with the same executable from a checkout.

```sh
cargo run --release --features parallel-pool --example parallel_bench
cargo run --release --features parallel-pool --example parallel_bench -- --pool
```

Median milliseconds across seven interleaved runs per configuration on
eight cores of an AMD Ryzen Threadripper 9970X, Rust 1.100.0, release mode
with LTO disabled. The scoped column includes starting and joining threads
on every call. The pooled columns reuse one eight-thread pool and exclude
its construction. Each heading gives the maximum number of threads,
including the caller. The harness also tests limits of 16 and 32 when
available. Each result is checked against the serial implementation.

Float vectors, matrices, transforms and statistics use 128-bit precision.
The matrix input is made from binary64 values and fits the exact tiled
kernel. The integer product uses two pseudorandom 4,194,304-bit inputs.
The polynomial case squares a polynomial with 2,048 integer coefficients.
Processor load, data distribution and precision all affect timings.

| Operation | Serial | Scoped 8 | Pooled 2 | Pooled 4 | Pooled 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Factorial (131072) | 7.635 | 5.166 | 6.008 | 4.277 | 4.131 |
| Binomial (131072, 65536) | 0.399 | 0.400 | 0.397 | 0.400 | 0.400 |
| Integer multiply (4194304) | 11.671 | 4.218 | 7.976 | 4.751 | 3.190 |
| Pi (65536 bits) | 5.265 | 3.977 | 4.195 | 3.869 | 3.469 |
| Catalan (65536 bits) | 10.589 | 5.502 | 7.150 | 6.206 | 5.337 |
| Euler gamma (16384 bits) | 14.448 | 8.024 | 10.066 | 8.493 | 7.564 |
| Float sum (65536) | 0.327 | 0.148 | 0.170 | 0.088 | 0.074 |
| Float dot (65536) | 0.604 | 0.225 | 0.308 | 0.158 | 0.153 |
| Float norm (65536) | 0.565 | 0.279 | 0.275 | 0.141 | 0.138 |
| LogSumExp (512) | 1.681 | 0.795 | 1.062 | 0.476 | 0.472 |
| Float matrix (64 x 64) | 0.241 | 0.144 | 0.147 | 0.095 | 0.096 |
| Float row x matrix (256) | 0.804 | 0.386 | 0.432 | 0.235 | 0.227 |
| Planned FFT (2048) | 4.239 | 2.473 | 2.934 | 2.346 | 2.107 |
| Real FFT (4096) | 6.015 | 4.367 | 4.209 | 3.648 | 3.093 |
| Unplanned FFT (997) | 14.623 | 8.211 | 9.327 | 6.736 | 6.542 |
| Integer polynomial (2048) | 2.314 | 1.146 | 1.959 | 0.909 | 0.754 |
| Horner (128 x 512) | 1.674 | 0.715 | 0.969 | 0.557 | 0.433 |
| Variance (32768) | 0.487 | 0.360 | 0.278 | 0.175 | 0.170 |
| Correlation (32768) | 1.329 | 0.815 | 0.778 | 0.438 | 0.287 |
| Linear regression (32768) | 1.311 | 0.830 | 0.957 | 0.436 | 0.432 |
| Normal fit (32768) | 0.489 | 0.347 | 0.277 | 0.174 | 0.148 |
| Lognormal fit (4096) | 4.090 | 1.641 | 2.874 | 1.899 | 1.055 |
| LU (64 x 64) | 6.829 | 5.807 | 4.387 | 3.123 | 2.961 |
| Cholesky (64 x 64) | 3.935 | 3.945 | 2.847 | 2.079 | 2.152 |
| QR (64 x 64) | 30.683 | 13.261 | 17.766 | 11.153 | 10.158 |
| Bootstrap variance (512) | 1.453 | 0.569 | 1.180 | 0.713 | 0.692 |
| Anderson-Darling (512) | 1.961 | 0.668 | 1.320 | 0.852 | 0.674 |
