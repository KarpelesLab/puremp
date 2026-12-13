# puremp fuzz targets

This crate uses [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz)
and libFuzzer on nightly Rust. It is excluded from the main workspace.
Run these commands at the repository root.

```console
$ cargo install cargo-fuzz --locked
$ cargo +nightly fuzz list
$ cargo +nightly fuzz run float_ties -- -max_total_time=60 -max_len=4096
$ cargo +nightly fuzz run sparse_dense -- -runs=2000
```

| Target | Invariant |
| --- | --- |
| `nat_roundtrip` | Formatting a parsed decimal natural removes redundant leading zeros. |
| `int_div_rem` | Truncated division reconstructs the dividend and bounds the remainder. |
| `rational_reduce` | Fractions are reduced, with zero represented as 0/1. |
| `decimal_roundtrip` | Decimal display round-trips and addition agrees with exact rational arithmetic. |
| `poly_div_rem` | Rational polynomials satisfy the division identity and remainder degree bound. |
| `float_ties` | Addition, subtraction and rounding near binary midpoints give the expected adjacent value and direction in all five modes. |
| `decimal_fixed` | Fixed-scale division and context flags match independent `i128` calculations in all seven modes. |
| `sparse_dense` | Sparse matrix and polynomial products agree with dense arithmetic, including cancellation of duplicate entries. |
| `fft_convolution` | Transform inversion recovers the input and linear convolution matches an integer reference. |
| `series_identities` | Exact Taylor coefficients satisfy elementary function, reciprocal and derivative identities. |

The [fuzz workflow](../.github/workflows/fuzz.yml) runs all targets weekly
and on manual dispatch, with 60 seconds per target by default. It limits
inputs to 4096 bytes. Costlier targets also bound dimensions, degrees or
precision internally.

CI uploads crashes as artifacts. To reproduce a crash, supply the saved input
path after the target name, for example
`cargo +nightly fuzz run float_ties path/to/crash-input`. Preserve minimized
failures as regression tests. Local corpora and artifacts are ignored by Git.
