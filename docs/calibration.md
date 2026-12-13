# Arithmetic crossover calibration

A crossover is the operand size at which puremp switches algorithms. The
`tune` example compares both algorithms on the same inputs, checks that their
answers agree and produces a candidate `Thresholds` value. Sizes count
64-bit limbs.

Run on the target machine using the compiler and CPU flags for your deployment.

```sh
cargo run --release --no-default-features --features std,int \
  --example tune -- --calibrate calibration
```

The report directory contains `samples.csv` with individual nanoseconds per
operation, `summary.md` with medians and win counts, and `thresholds.rs` with
the candidate Rust expression. Review the results, repeat on a quiet system
and check the sizes your application uses most often. A crossover can vary
with CPU model, memory bandwidth, compiler and operand shape.

| Field | Baseline | Candidate | Input at size n |
|---|---|---|---|
| `toom3` | Karatsuba | Toom-3 | Two distinct n-limb integers |
| `burnikel_ziegler` | Knuth | Burnikel–Ziegler | A 2n-limb dividend and n-limb divisor |
| `half_gcd` | Lehmer | Half-GCD | Two distinct n-limb integers |

Each size uses nine deterministic operand pairs, alternating which algorithm
runs first. Each timed batch lasts at least 3 ms. Speedup is the median of
the paired baseline time divided by the candidate time. A size qualifies
when at least six pairs favor the candidate and the median speedup reaches
1.03×. The first of two consecutive qualifying sizes becomes the proposed
crossover. An unresolved crossover keeps the compiled default and is flagged
in the summary.

## Using a profile

After reviewing the generated expression, copy `thresholds.rs` next to the
Rust source file that will consume it.

```rust
use puremp::{Nat, Thresholds};

const LOCAL: Thresholds = include!("thresholds.rs");

let a = Nat::pow10(2048);
let b = Nat::pow10(2032).add_u64(1);
let product = LOCAL.mul(&a, &b);
let (quotient, remainder) = LOCAL.div_rem(&product, &b).unwrap();
assert_eq!(quotient, a);
assert!(remainder.is_zero());
assert_eq!(LOCAL.gcd(&a, &b), Nat::one());
```

The profile applies to these calls. The usual `Nat` methods continue to use
`Thresholds::DEFAULT`. Squaring, NTT multiplication and Newton division have
independent selection rules. Calibration requires `std`, while the generated
profile works in an `int` build with `no_std`.

## Native runners

The [Arithmetic calibration workflow](../.github/workflows/calibrate.yml)
runs on native Linux ARM64 and x86-64 runners after relevant pushes to
`master` or a manual dispatch. Each job verifies the kernel architecture
and Rust compiler host, then compiles and runs an example using the generated
profile. The job summary includes the measurements. Each architecture's
artifact records the commit, CPU and compiler in `environment.txt` alongside
the report and profile. The files `scoped.txt` and `pooled.txt` compare
[worker scaling](parallel.md#example-timings) on that same architecture.
The workflow has read-only permissions.

Three local runs on an x86-64 Ryzen Threadripper 9970X with Rust 1.100.0
selected Toom-3 at 96 limbs, Burnikel–Ziegler at 96 and Half-GCD at 1280.
At 96 limbs, the in-place division kernel measured 1.13× the throughput of
Knuth division in all three runs. For other CPUs, use the native report
and repeat the measurements before changing an architecture default.

The [native Linux ARM64 run](https://github.com/KarpelesLab/puremp/actions/runs/49062638397)
selected 192 limbs for Toom-3, 96 for Burnikel–Ziegler and 1792 for Half-GCD.
At the selected sizes the median speedups were 1.035×, 1.148× and 1.039×,
respectively, with all nine paired inputs favoring the candidate at each
size. The timing step completed before a separate link check failed. That
check now runs through Cargo so the example and library use the same
release profile. These ARM64 defaults are a starting point for other chips.
