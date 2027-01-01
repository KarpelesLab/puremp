# Tracking arithmetic performance

To compare puremp with GMP, MPFR, Rug or num-bigint, see the
[library comparison guide](comparison.md). It also shows how to count
allocation requests for individual operations and reused workspaces.

The [Benchmarks workflow](../.github/workflows/benchmarks.yml) compares each
pull request's merge commit with the base commit. A push to `master` compares
the new and previous branch tips. It runs when library code, the manifest or
the benchmark suite changes. For a manual run, choose **Benchmarks** under
**Actions**, select **Run workflow** and supply a baseline revision available
in the checkout.

The job summary displays a table of latencies and potential regressions.
Download the `benchmarks-<commit>` artifact within 30 days to get
`summary.md` and `results.json`. The JSON contains the raw paired samples
in nanoseconds per operation, revision IDs, compiler version, features and
machine information. Timing flags create an advisory warning. Build failures,
invalid samples and missing workloads fail the job.

The workflow saves `parallel.txt` and `pooled.txt` with serial and threaded
wall times for 27 workloads. Each timed result must equal the serial result.
The first file includes worker startup. The second reuses a pool created
before timing. Both include allocation and final reductions.
See the [parallel guide](parallel.md) for input sizes and a local example.

The [lattice benchmark](parallel.md#lattice-reduction) writes
`lattice-scoped.txt` and `lattice-pooled.txt` in the same artifact. It
reports the median of five interleaved calls for each available limit
through eight threads. Cases include independent reductions, one-tour
BKZ at block sizes 6, 12 and 20, shortest-vector search and closest-vector
queries. The prepared cases exclude plan construction. The one-shot cases
include preprocessing for every target. The near-diagonal example isolates
a single query with many plausible branches.

## Workload and rounding checks

The paired runner checks expected values before timing these workloads.

- A dot product cancels 64 pairs of terms with widely separated exponents
  and retains the contribution of a single unit entry.
- A 16 × 16 second-difference system uses an existing LU factorization
  to measure repeated solves. The expected solution is the all-ones vector.
- A normal inverse survival function takes a probability of 2⁻²⁰⁰ directly.
- At 4096 bits, a product lies one integer unit below a rounding midpoint
  and a radicand lies one unit above a squared midpoint. Both cases exercise
  decisions that can require more work than random dense operands.
- Equal-exponent sums at 53 and 4096 bits and a 1024-bit floating-point
  product are compared with rounding the exact rational result.
- A 1024-bit integer product is divided back by one factor. A 512-bit
  dividend divided by a 256-bit divisor checks the quotient-only path
  against the full quotient and remainder.
- A 16384-bit divisor divides an exact multiple and the two adjacent
  integers. These cases check quotient correction after deferred products.

Both revisions must support the benchmark APIs. The current suite can
compare against revision `c7d2b58` or later. Wall-clock timings can vary
under load. Inspect the paired samples before attributing a change to code.

## Numerical workloads

Use `--numerics` to select the [numerical suite](../tools/numerics_benchmarks.rs).
Both revisions need real FFTs, DCT-II, convolution, hyperbolic sine, Taylor
reversion, quadrature, Chebyshev interpolation, cubic splines, logistic
regression, LU, QR, SVD and sparse Lanczos. To compare with a revision that
supports the full suite, run

```sh
python3 tools/benchmarks.py --numerics --base 1c40d25 --head HEAD --pairs 7 \
    --output target/benchmarks/numerics
```

The runner measures the following operations after checking representative
results against known values.

- Real FFTs at 514, 1,536 and 2,048 points, a 1,022-point DCT-II,
  a linear convolution of two distinct 2,048-sample signals and a
  self-convolution at 128 bits. Each call includes transform setup.
- One-shot real convolution of 4,096 samples with 23 coefficients and
  8,192 samples with 600 coefficients at 128 bits. The checks cover both
  edges and three complete windows of each kernel.
- Hyperbolic sine of −37 × 2⁻²² at 4,096 bits. Lower and upper bounds
  computed with directed rounding of (exp(x) − exp(−x))/2 at 96 extra
  bits must round to the same result.
- Multiplication and composition of order-128 geometric series. The
  composition uses both exact rationals and 128-bit floats. An order-256
  square root of 1 + t exercises a sparse input with a dense result.
- Exact reversion of t − t² and substitution of t + t² into a geometric
  series through degree 256. The final coefficients are a Catalan number
  and a Fibonacci number, respectively.
- Setup of 48-point Gauss–Legendre and 512-point Gauss–Chebyshev rules,
  and interpolation of x² at 512 interior Chebyshev nodes. The setup
  timings exclude evaluation of the second moment used for validation.
- Repeated tanh–sinh integration of x² on [0, 1] at 128 bits. Each
  call requests an absolute tolerance of 2⁻¹¹⁶ and allows 2,048 evaluations.
  The driver checks the result against 1/3 before timing.
- Full integral of an existing 1,024-piece clamped cubic spline at
  128 bits. Exact endpoint slopes make the spline reproduce x³ on
  [0, 1], where its integral is 1/4.
- Logistic regression with 512 observations split evenly across four
  distinct predictor rows. The fitted probabilities must reproduce
  the four observed rates of 7/8, 3/4, 1/4 and 1/8.
- A dense rational reciprocal of order 512 and exponential of order 256.
  The checks multiply the reciprocal back and take the logarithm of the
  exponential.
- Dense LU factorization and solution of a 96 × 96 second-difference
  system at 128 bits. This measures the general dense path on a matrix
  with many zeros. Use `tridiagonal_lu` when the three bands are available.
- Thin QR factorization of a dense 256 × 16 real matrix at 112 bits.
  The checks verify that QR reproduces the input and QᵀQ is the identity.
- Thin SVD and spectral condition number of a dense 64 × 8 matrix
  at 112 bits. The driver checks the reconstruction and compares the
  condition number with the ratio of the largest and smallest singular values.
- Three eigenpairs of a 32 × 32 second-difference matrix by sparse
  Lanczos at 112 bits. The initial vector is the first coordinate vector.

The output includes the raw paired samples and the feature list. These
cases measure specific signal sizes, coefficient patterns and spectra.
Change the inputs in the Rust driver to study other regimes.

## Exact matrices

Run the [exact matrix suite](../tools/exact_matrix_benchmarks.rs) with
two revisions that support rational rank, solve and inverse.

```sh
python3 tools/benchmarks.py --exact-matrix --base 52fe04a --head HEAD \
    --output target/benchmarks/exact-matrix
```

The suite forms 32 × 32 Gram matrices over the integers with three
operand widths and over rationals with denominators up to 29. A scalar
sum checks every entry. A 16 × 16 rational Gram product uses a shared
1,536-bit denominator. The characteristic polynomial cases use a dense
18 × 18 rational matrix and a 32 × 32 weighted cycle. For each monic
polynomial of degree n the driver compares n distinct evaluations with
independent determinants. For a 16 × 16 Hilbert matrix and a permuted
diagonally dominant rational system, the driver verifies the rank, an
all-ones solution and the product with the inverse. Repeating the first
column in place of the last tests rank deficiency separately. Setup
and verification are outside each timed loop.

## Machine learning and L-functions

To compare recent revisions, choose one of these optional suites. Both
sides of the comparison must have the required APIs. The following base
revisions are the earliest tested with each driver.

```sh
python3 tools/benchmarks.py --learning --base 2bfd5c4 --head HEAD \
    --output target/benchmarks/learning
python3 tools/benchmarks.py --attention --base 5f8aee4 --head HEAD \
    --output target/benchmarks/attention
python3 tools/benchmarks.py --lfunctions --base 39619e7 --head HEAD \
    --output target/benchmarks/lfunctions
```

The [machine learning driver](../tools/learning_benchmarks.rs) measures
cross-entropy with its gradient, entropy and a LayerNorm directional
derivative on 4,096 entries at 53 and 128 bits. For 128 repeated logits
it compares adjacent and interleaved occurrences and checks the permutation
of every gradient entry. The interleaved rows are also timed for entropy
and log-sum-exp. The attention tests use
two queries, 128 keys and width 32. They check the forward pass with
wider probabilities and compare the forward and reverse derivatives
using the adjoint identity. The mixed FP8 and FP4 linear layer uses
8 inputs, 1,024 features and 32 outputs. Quantization and the check
against decoded dot products happen outside the timed loop.

The [attention driver](../tools/attention_benchmarks.rs) times plan
construction separately from inference on 1,024 keys of width 64 and
values of width 16. It checks full attention, 32-key windows and
single-key selection against one-shot calls. Compact probabilities
must equal the corresponding entries of the full masked matrix. The
explicit Boolean masks are built outside the timing loop.

For N equal-size batches with fixed keys and values, estimate total
plan time as setup + N × prepared time. Compare this with N × one-shot
time from the same column of the report. The paired change column
compares revisions for each operation separately.

The [L-function driver](../tools/lfunctions_benchmarks.rs) measures a
3,654-dimensional symmetric power, a quartic Hardy function and its
derivative, isolation of the first three zeta zeros and strip counts
on either side of the first zero. It also compares prime and spectral
sums for 16 consecutive powers at σ = 3, using both zeta and a quartic
character modulo 5. It checks that the two enclosures intersect for
every power. The Hardy plan and certified zero tables are built before
timing the calls that reuse them.

## Repeating a comparison locally

Use Python 3.12 or later, Git, and the Rust toolchain required by both revisions.
From the repository root, run the following to compare the working tree with
the latest local commit.

```sh
python3 tools/benchmarks.py
```

To reproduce a CI result, check out the revision containing the same benchmark
suite and pass both commit IDs. For example, to compare the two latest commits
with more samples and treat flagged regressions as failures, run

```sh
python3 tools/benchmarks.py --base HEAD^ --head HEAD --pairs 11 --fail-on-regression
```

Both commands write to `target/benchmarks/`. Override the directory with
`--output DIR`. The script builds temporary release binaries with thin LTO,
using the same [Rust workload definitions](../tools/benchmarks.rs) for both
versions. It builds offline against puremp's dependency-free features.
Each revision must support the APIs and features exercised by the suite.

## Reading the results

Both binaries warm up once. Seven paired runs follow by default, alternating
which binary runs first. Each workload doubles its iteration count until a
batch takes at least 10 ms. The table shows the median latency for each
revision and the median of the paired latency changes. These medians are
computed separately, so the paired change can differ from the ratio of the
two displayed times.

A positive change means slower execution. A change is flagged only when its
magnitude exceeds 15% **and** three times the median absolute deviation of
the paired ratios, with at least 80% of the pairs moving in the same direction.
For example, a 20% slowdown in six of seven runs with a 2% median absolute
deviation is flagged. Repeat the comparison on an idle machine before
attributing a slowdown to a specific change. Shared runners can vary in CPU
frequency, scheduling and load.

## Calibrating local thresholds

Run `cargo run --release --example tune --features parallel` to compare
Karatsuba with Toom-3, Knuth with Burnikel–Ziegler, and Lehmer with Half-GCD.
The example verifies matching results before timing each pair. It also
compares reusable buffers, cached modular powers, parallel NTT multiplication
and Pollard rho factorization. Omit `--features parallel` to skip threaded
comparisons. Apply local crossover choices through `Thresholds` for individual
calls. The example leaves the library defaults unchanged.

Use the [calibration guide](calibration.md) to generate a reusable profile
and inspect the paired measurements from native ARM64 and x86-64 runners.
