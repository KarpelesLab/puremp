# Comparing arithmetic libraries

The [comparison executable](../tools/comparison/) checks equal results
before timing an operation. It compares puremp with num-bigint, Rug and
direct GMP calls for integers, and with Rug and direct MPFR calls for
binary floats. Rug uses GMP and MPFR internally. Its rows show the cost of
the high-level Rust API for the same native libraries. Rational rows
compare ordinary puremp operations with a reusable workspace and use
num-bigint for an independent check.

The executable has its own workspace, lockfile and optional profiling
allocator. None of its dependencies or native libraries enter puremp.

## Public reports

Open the latest successful [Library comparisons run on master](https://github.com/KarpelesLab/puremp/actions/workflows/comparison.yml?query=branch%3Amaster+is%3Asuccess)
for the arithmetic report. It runs on relevant changes and every Monday.
The run summary shows the revision, runner, compiler, median times, ratios
to the native libraries, requested bytes and peak live bytes. Download the
`comparisons-<revision>` artifact for the underlying CSV and Markdown files.
The ratio is puremp time divided by native time. Lower values are faster.

## Reproducing a run

Install Rust 1.95 or later, a C compiler and the GMP and MPFR development
headers and libraries. The system configuration was tested with GMP 6.3.0
and MPFR 4.2.2. If the installed versions are incompatible, add
`--no-default-features` to the Cargo commands to build the bundled native
libraries supplied by gmp-mpfr-sys. That build also requires make and m4.

Run these commands from the repository root on a quiet machine.

```sh
cd tools/comparison
rustc -vV
cargo tree --locked
cargo test --release --locked --features allocations
python3 -B -m unittest test_report
cargo run --release --locked -- --check
cargo run --release --locked --features cpu-time > timings.csv
cargo run --release --locked --features allocations > allocations.csv
```

Linux CI uses `cpu-time` to measure time spent executing on the benchmark
thread. The default timer and the fallback on other platforms measure
elapsed wall time. Use the same timer for both runs. CPU frequency changes
and contention for shared caches can affect either timer. The summary
flags a timing when the median absolute deviation exceeds 5% of the
median for puremp or its direct native reference.

The [release workflow](../.github/workflows/release-plz.yml) refreshes the
local puremp version in the comparison and WebAssembly lockfiles on a
version bump. To reproduce that step locally, run `cargo update -p puremp`
in both `tools/comparison` and `wasm`. This keeps the other libraries pinned.

The executable reports its architecture, operating system and native
header versions on standard error. Record these with the revision, CPU,
Rust version, flags and CSV files. On Linux, pin both runs to the same
available core using `taskset -c N` before each command. Use the same
compiler settings for repeated comparisons. A machine-specific
`RUSTFLAGS="-C target-cpu=native"` affects Rust code, while the installed
C libraries use their own build configuration.

## What is measured

- Deterministic xorshift operands have their high and low bits set.
  Integer cases use positive 256-, 1024-, 4096- and 16384-bit operands.
  Addition, multiplication and GCD use equal sizes. Division and remainder
  use a double-width dividend. Integer square root takes a double-width
  input and returns the floor. Modular powers use
  exponent 65537 and an odd modulus.
- Rational numerators and denominators have 256 or 1024 bits. From four
  pairwise coprime integers A, B, C and D, the harness forms *x* = AB/CD
  and *y* = −AC/BD. Addition and subtraction share the denominator factor
  D. Multiplication cancels B and C, and division cancels A and D.
  The suite also squares *x*. The `rational.addmul_submul` row starts
  at *x*, adds *xy* and subtracts *xy*, timing both updates together.
  The reference calculation forms full products with num-bigint, reduces
  the fraction and checks both signed numerator and positive denominator.
- `rational.sum` and `rational.dot` use eight fractions per vector.
  The left vector alternates signs and denominators CD and BD. The right
  vector uses positive entries and the same denominators in reverse order.
  Each numerator is coprime to its denominator. Ordinary calls use
  iterator sums, multiplying each pair first for the dot product. The
  independent checks accumulate full numerators over (CD)(BD) before
  reducing the final result.
- Scalar floating-point inputs are exact dyadics in [1, 2) at 53, 256, 1024 and
  4096 bits. All measured operations round to nearest with ties to even.
  The suite covers addition, multiplication, squaring, fused multiply-add,
  division, square root, hypotenuse, natural logarithm, exponential, sine
  and cosine.
  Each reference comparison uses the complete MPFR significand and binary
  exponent.
- `float.exp` and `float.ln` also measure pairs of output precisions
  starting at 8192, 9192, 16384, 16424, 32768 and 32808 bits. Each pair uses the same
  exact input, first at its own precision and then with one extra output
  bit. The first four pairs cover earlier reduction limits. The last
  two cover the current switch from table reduction to repeated squaring
  for `exp` and to the arithmetic–geometric mean for `ln`. With the initial
  24 guard bits, the 32832-bit log table covers requests through 32808
  bits. A hard rounding decision can require an earlier fallback.
  A separate 49152-bit measurement exercises both fallback algorithms.
  The test suite compares all thirteen output precisions with MPFR on five
  inputs in all five rounding modes.
- `float.square` compares `a.mul(&a, ...)` with Rug's square and
  `mpfr_sqr`. The `float.hypot` row compares the single-rounding
  Euclidean norm √(a² + b²) with Rug and `mpfr_hypot`.
- `float.fma` computes `a × b + c` with one final rounding. The same
  three operands go to puremp, Rug and `mpfr_fma`. The tests also compare
  results, signed zeros and rounding directions for cancellation and
  inexact sums in all five rounding modes.
- `float.sin_cos` measures a single paired call alongside the separate
  `float.sin` and `float.cos` rows. Each backend produces both outputs at the
  listed precision. Times and heap counts cover the pair. The harness checks
  each component against `mpfr_sin_cos` before timing, and the test suite
  also exercises inputs in all four quadrants.
- `float.sum`, `float.dot` and `float.norm` reduce 16 dense values with
  one final rounding. The left vector alternates signs and scales entry
  *i* by 2⁻ⁱ for *i* from 0 to 15. The right vector for the dot product
  has positive entries in [1, 2). Native calls use `mpfr_sum` and
  `mpfr_dot` with pointer arrays constructed before timing. For the norm,
  both MPFR and Rug compute the sum of squares exactly at 2(*p* + 15) + 4
  bits and round its square root to *p* bits. The tests check rounding
  directions for all three operations in every mode.
- Operands are built once. Each iteration creates, consumes and drops the
  result. Direct GMP and MPFR calls use fresh Rug-owned destinations.
  Text conversions and correctness checks occur outside the timed region.
  `nat.mul_reused` retains a puremp scratch buffer and result between
  iterations. The `float.*_reused` rows reuse a `FloatScratch` and
  a destination with the desired output precision. The `rational.*_reused`
  rows keep a `RationalScratch` and a result. Eight warmup calls let
  rational buffers rotate between intermediate and final sizes. Each
  result is checked against the corresponding ordinary operation.
  The warmed allocation budget for these exact workloads is zero.
  Other operand shapes and precision changes can require more storage.

`--check` runs the cross-checks alone. The test suite adds nonstandard
precisions and partial limbs. A mismatch exits with an error. Keep CSV
files only after a successful run.

Each timing row records the operation, input size, backend, batch size,
sample number, nanoseconds per operation, median and median absolute
deviation. After warmup, each backend doubles the batch size until a batch
takes at least 3 ms, then measures seven batches of that size. Compare
medians at matching sizes and inspect the raw samples when the difference
is near the observed variation. The same fixed inputs repeat in every
batch, so cached results and warm data can affect the timings.

The workspace comparison table pairs each `_reused` measurement with
its ordinary puremp operation at the same size. Speedup is the ordinary
median divided by the reused median, so values above one favor reuse.
Requests and bytes saved use the difference between the two allocation
profiles. A negative difference means reuse cost more on that input.

## Replaying high-precision MPFR checks

The regular comparison tests include transition points for elementary
functions. For a longer run with deterministic signed dyadic inputs, run
the following command in `tools/comparison`.

```sh
PUREMP_START=0 PUREMP_CASES=1000 cargo test --release --locked \
    transcendentals::stress -- --ignored --nocapture
```

Each case fixes an input, input and output precision, binary exponent,
and one of the five rounding modes. Output precision ranges from 13 to
131,072 bits. The test compares the complete significand and exponent
against MPFR, including separate and paired trigonometric evaluations,
two-argument arctangents across all quadrants, and inverse and
hyperbolic functions within their real domains. To
replay a failure, set `PUREMP_START` to the printed case number and
`PUREMP_CASES` to 1. Disjoint ranges can run concurrently.

The power checks use the same case numbering and sample each base
with the exponent −1/2 and a pair of opposite integer exponents.
They compare the rounded reciprocal square root and both integer
powers to independent MPFR operations.

```sh
PUREMP_START=0 PUREMP_CASES=1000 cargo test --release --locked \
    transcendentals::powers_stress -- --ignored --nocapture
```

For the root checks, replace `transcendentals::powers_stress` with
`transcendentals::roots_stress`. Each case checks an integer floor
root against GMP and a rounded real root against MPFR. The degrees
range from 2 to 4096. The output precision for the real root is
capped so the scaled integer argument fits in 131,072 bits.

Use `transcendentals::ratios_stress` for real powers with exact rational
exponents. The check reduces the exponent, brackets its root with
directed MPFR roundings and raises both endpoints to the integer
numerator. It requires agreement at the requested precision. The
denominators include 65,537 and 2³²−1.

For a separate check of exact polynomial isolation and rounding, use
the optional `root-checks` feature. The test compares every real root
of `x^k ± c` with MPFR for exact dyadic c and degrees 2 through 16
at selected orders. Inputs include repeated factors and additional
nonreal roots. Each comparison checks the full value and precision.

Use `algebraic_dense_stress` for precisions through 4096 bits and
additional dense factors of the form `1 + Q(x)^2`. These factors
are strictly positive on the real axis, so the reference roots
stay the same even when intermediate terms nearly cancel.

```sh
PUREMP_START=0 PUREMP_CASES=1000 cargo test --release --locked \
    --features root-checks transcendentals::algebraic_stress -- --ignored --nocapture
```

## Variable precision for elementary functions

The fixed-point series for small reduced arguments run in blocks. Higher
terms contribute fewer significant bits, so the evaluation starts at a
lower precision and restores whole limbs toward the constant term. The
bound for block b leaves at least b bits of protection when its local
error reaches the result. Summing these bounds costs at most twice the
largest local error.

For exponentials the bound accounts for k! in the denominator. For
sine and cosine, (2k)! and (2k+1)! are both at least (k!)². This
shortens the series and reduces the precision needed in the higher
blocks. Inverse tangent uses the same odd-power kernel as logarithm
with alternating signs. Inverse hyperbolic sine uses a nested rational
recurrence to avoid forming long products of numerator factors.

The following medians compare v0.3.13 with these changes on one
Linux Ryzen Threadripper 9970X with Rust 1.101.0. Each row uses seven
thread CPU samples at 32,768 bits on the same dense dyadic input
generated by `dyadic(32768, 1)` in the comparison harness.

| Operation | v0.3.13 (ms) | Updated series (ms) |
|---|---:|---:|
| `exp` | 1.246 | 1.088 |
| `sin` | 2.302 | 1.476 |
| `cos` | 2.552 | 1.870 |
| `sin_cos` | 2.628 | 1.933 |
| `atan` | 10.151 | 4.893 |

At 4,096 bits the paired sine and cosine now take 41 allocation
requests for 31,608 bytes. The previous budget allowed 69 requests
for 62,092 bytes.

### Arctangent reduction

At 384 through 33,024 working bits the inverse circular functions
can reduce a ratio using eight angles of the form atan(2⁻ᵏ). Each
angle corresponds to a rotation by the Gaussian integer 2ᵏ + i.
A sequence of short shifts suggests the rotations. The evaluator
computes their product exactly and checks the residual before using
it. The half-angle formula remains available for other precisions.
The table takes 32.25 KiB of significands. Regenerate it with
`python3 tools/atan_constants.py`. A separate binary-splitting test
checks every limb and verifies the direction of truncation.

The comparison harness includes `float.atan` at the four ordinary
precisions and at 8,192, 16,384, 32,768 and 49,152 bits. Five
alternating runs pinned to one CPU on the same machine gave these
medians of the seven-sample medians. CPU contention varied between
runs, so the individual ratios are indicative.

| Bits | v0.3.13 (µs) | Updated arctangent (µs) |
|---:|---:|---:|
| 1,024 | 33.13 | 5.67 |
| 4,096 | 181.08 | 36.58 |
| 8,192 | 938.60 | 108.11 |
| 16,384 | 3,507.60 | 495.02 |
| 32,768 | 12,118.67 | 2,210.11 |
| 49,152 | 29,920.38 | 11,660.26 |

### High-precision exponentials and logarithms

The table gives median thread CPU times in milliseconds on a Linux
Ryzen Threadripper 9970X with Rust 1.101.0, seven samples per row. The
baseline was v0.3.12. Both builds used the same dense dyadic inputs.
These timings illustrate the change on one machine.

| Operation | Bits | v0.3.12 (ms) | With variable precision and longer tables (ms) |
|---|---:|---:|---:|
| `exp` | 16384 | 0.488 | 0.314 |
| `exp` | 16385 | 0.833 | 0.309 |
| `exp` | 32768 | 2.957 | 1.255 |
| `ln` | 16384 | 0.464 | 0.295 |
| `ln` | 16425 | 0.540 | 0.310 |
| `ln` | 32768 | 1.719 | 1.181 |

The eleven extended prime logarithms add 22 KiB of constant data. At
32768 bits, the logarithm now uses a table of powers where the previous
version used the arithmetic–geometric mean. This increases peak live
heap storage for that input from about 87 KiB to 206 KiB. The exponential
at the same precision reduces peak storage from about 318 KiB to 178 KiB.

## Allocation profiling

`--features allocations` builds a separate executable that counts Rust
allocation requests on the benchmark thread during one warmed operation.
`allocations` includes zero-initialized allocations. `reallocations` counts
resize requests separately. `requested_bytes` sums each requested size,
including the full new size of each reallocation. `peak_live_bytes` measures
the maximum increase in live bytes relative to the warmed baseline. A resize
replaces its previous layout in one step. For example, growing a 64-byte
buffer to 128 bytes requests 192 bytes in total and peaks at 128 bytes.
The measurement excludes allocator overhead, stack space, prior allocations
and any transient copying inside the allocator. GMP and MPFR allocate outside the Rust allocator,
so the profile omits their rows and Rug's. Their correctness checks still
run.

For revision-to-revision comparisons within puremp, use the
[paired benchmark workflow](benchmarks.md).

## Checking allocation budgets

The [comparison workflow](../.github/workflows/comparison.yml) builds
bundled GMP and MPFR on x86-64 Linux and records seven samples per backend.
It reports timing medians without enforcing timing thresholds. A mismatch,
a missing workload or an allocation budget overrun fails the job.

From `tools/comparison`, run `python3 report.py .` after generating both
CSV files above. The [budgets](../tools/comparison/budgets.csv) count
allocations plus reallocations and total requested bytes per warmed puremp
operation. The byte ceilings allow approximately 10% headroom. For the dense,
fixed-precision inputs above, ordinary multiplication, division and square
root must fit in one request each. All `*_reused` rows, including
`float.sum_reused`, `float.dot_reused` and `float.norm_reused`, must make zero requests
after warm-up.
Review the count and byte deltas when changing a budget.

## Aligned arithmetic and quotient corrections

The following measurements compare 0.3.8 (`ef035d7`) with `251db1f` on
an AMD Ryzen Threadripper 9970X, Rust 1.100, GMP 6.3.0 and MPFR 4.2.2.
For each revision the ratios are medians of nine puremp/native time ratios
on the dense operands above. Runs alternated between binaries on one
logical CPU using Linux thread time. The timing pass selected the relevant
addition, multiplication and division rows. A separate full run verified
results and allocation limits. Treat differences of a few percent as
sensitive to machine load.

| Operation | Bits | 0.3.8 ratio | Updated ratio | Updated requests | Updated bytes |
|---|---:|---:|---:|---:|---:|
| Float addition | 53 | 1.048 | 0.953 | 1 | 8 |
| Float addition | 4096 | 1.203 | 1.099 | 1 | 512 |
| Float multiplication | 1024 | 1.483 | 0.762 | 1 | 128 |
| Integer multiplication | 1024 | 1.192 | 1.145 | 1 | 256 |
| Integer quotient | 256 | 1.461 | 1.056 | 1 | 40 |
| Integer quotient | 16384 | 1.094 | 1.066 | 2 | 22784 |

Equal-exponent addition now handles whole-limb precisions through 4096
bits. At 1024 bits the float product can skip low partial products when
a carry bound proves that the retained bits determine rounding. Ambiguous
cases use the existing precision-independent path. Fixed-size temporary
buffers keep the ordinary heap request to the result itself for the
first five rows. For repeated arithmetic, the warmed scratch paths use
zero allocations on their measured inputs.

For one dense 16384-bit divisor, an exact multiple and its two neighbors
take more time than an ordinary dividend. The algorithm needs to resolve
a possible correction of one quotient unit. It now splits the omitted
triangle of products into rectangular blocks and smaller triangles.
Even recursive division windows can split down to 48 limbs without
padding the divisor further.

The following medians use eleven runs with the [paired benchmark
operands](benchmarks.md#workload-and-rounding-checks), 800 divisions per
sample, an integer-only optimized build with `std` and process CPU time.
The ordinary dividend is `operand(512, 59)`. The divisor is
`d = operand(256, 23)` and the multiplier is `q = operand(256, 47)`.
The exact and adjacent cases are close to the earlier timings before
quotient-only division, while ordinary dividends retain the faster path.

| Dividend | 0.3.8 (µs) | Updated (µs) |
|---|---:|---:|
| d × q − 1 | 21.71 | 20.87 |
| d × q | 21.83 | 20.83 |
| d × q + 1 | 21.74 | 20.80 |
| Ordinary | 14.68 | 14.30 |

## Fixed-width arithmetic measurements

These runs used one logical CPU of an AMD Ryzen Threadripper 9970X with
Rust 1.100, GMP 6.3.0 and MPFR 4.2.2. Each ratio is the median of five
puremp/native time ratios using the Linux thread timer. Values below one
indicate lower measured time than the corresponding native call. The
floating-point runs alternated between `c7d2b58` and `0e35be5`. The
integer row compares the same baseline with a later run of `daed5dd`.

| Operation | Bits | Before | After | New heap requests | Requested bytes |
|---|---:|---:|---:|---:|---:|
| Float addition | 256 | 1.41 | 0.83 | 1 | 32 |
| Float addition | 1024 | 1.21 | 1.05 | 1 | 128 |
| Float multiplication | 256 | 1.33 | 0.66 | 1 | 32 |
| Float square root | 53 | 1.35 | 0.86 | 1 | 8 |
| Integer quotient | 16384 | 1.70 | 1.09 | 2 | 22784 |

These cases use the dense inputs described above. The 53-bit root uses
a hardware estimate under `std` and verifies the integer residual before
rounding. The equal-exponent addition shortcut applies to equal precision
in whole limbs through 2048 bits in these revisions. For additional cases near rounding
boundaries see the [paired workloads](benchmarks.md#workload-and-rounding-checks).
Native timings varied under load, especially for very short calls.

The quotient benchmark uses a dense dividend twice the divisor width.
The recursive division computes the high digits, then defers low products
when computing the last half-block. A dividend very close to a multiple
can require those products after all. The correction reuses multiplication
scratch, so the byte count matches the baseline with one fewer allocation.

In a separate seven-run check, the median CPU time on one dense 16,384-bit
divisor dropped from 21.6 to 15.1 µs for an ordinary dividend. For an exact
multiple and its two neighbors, the medians rose from 21.4–22.0 µs to
22.3–22.8 µs. These cases used the operands from the paired quotient
benchmark, with the ordinary dividend generated by `operand(512, 59)`.

## Earlier measurements

On an AMD Ryzen Threadripper 9970X with Rust 1.100, GMP 6.3.0 and MPFR
4.2.2, the following results used the `cpu-time` command above on Linux.
Each column shows the median of five runs pinned to the same logical CPU
at revision `38a5ba8`. Each ratio uses the native median from the same run.

| Operation | Bits | puremp (ns) | Native (ns) | Time ratio |
|---|---:|---:|---:|---:|
| Integer GCD | 1024 | 1584.0 | 1838.4 | 0.85 |
| Division | 256 | 45.5 | 54.0 | 0.86 |
| Division | 1024 | 175.4 | 166.7 | 1.04 |
| Division | 4096 | 1260.0 | 1280.1 | 0.99 |
| Square root | 256 | 104.3 | 100.4 | 1.04 |
| Square root | 1024 | 310.4 | 258.6 | 1.20 |
| Square root | 4096 | 1139.2 | 1063.1 | 1.08 |
| Multiplication | 256 | 45.9 | 26.1 | 1.82 |
| Multiplication | 1024 | 121.4 | 87.4 | 1.34 |
| Multiplication | 4096 | 888.5 | 753.6 | 1.18 |

The table describes these specific operands. CPU architecture, input
shape and precision affect the division algorithm and the amount of work
required to resolve rounding. In particular, a product or square root
close to a rounding boundary can need an additional exact calculation.
