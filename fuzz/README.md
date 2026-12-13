# puremp fuzz targets

This crate uses [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz)
and libFuzzer on nightly Rust. It is excluded from the main workspace.
Run these commands at the repository root.

```console
$ cargo install cargo-fuzz --locked
$ cargo +nightly fuzz list
$ cargo +nightly fuzz run float_ties -- -max_total_time=60 -max_len=4096
$ cargo +nightly fuzz run sparse_dense -- -runs=2000
$ cargo +nightly fuzz run wire_roundtrip -- -runs=20000 -max_len=4096
$ cargo +nightly fuzz run float_expression -- -runs=5000 -max_len=50
$ cargo +nightly fuzz run special_functions -- -runs=1000 -max_len=5
$ cargo +nightly fuzz run numerical_solvers -- -runs=1000 -max_len=22
$ cargo +nightly fuzz run generalized_series -- -runs=1000 -max_len=8 -len_control=0
$ cargo +nightly fuzz run complex_special -- -runs=1000 -max_len=5 -len_control=0
$ cargo +nightly fuzz run finite_counts -- -runs=1000 -max_len=6 -len_control=0
$ cargo +nightly fuzz run matrix_derivative -- -runs=1000 -max_len=6 -len_control=0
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
| `wire_roundtrip` | Bounded scalar, complex and matrix decoders accept only canonical messages. Wrong type tags, trailing bytes and messages over the byte budget fail. |
| `float_expression` | Grouping preserves the result, including the sign of zero. Generated expressions with mixed precedence and fused operations match direct calls in all five rounding modes. |
| `special_functions` | Directed results for erf/erfc and regularized gamma and beta tails are equal or adjacent. Exact rational sums of each complementary pair bracket one. |
| `numerical_solvers` | Iterative refinement bounds cover the exact rational solution and residual. Both ODE solvers reproduce constant-acceleration motion within tolerance and respect the evaluation budget. |
| `generalized_series` | Terminating ₃F₂ agrees with exact rational summation. The real continuation of ₂F₁ satisfies Pfaff's transformation with an exact power-of-two scale. |
| `complex_special` | Rotating the input by a quarter turn relates erf to erfi, and Bessel J to I, with the correct directed rounding for each component. |
| `finite_counts` | Hypergeometric mass, cumulative probability and survival probability agree with counts from binomial coefficients for populations up to 40. |
| `matrix_derivative` | The Fréchet derivative of exp at a 2×2 matrix N with N² = 0 agrees within tolerance with E + (NE + EN)/2 + NEN/6. |

`wire_roundtrip` exercises raw [version 1 messages](../docs/wire.md) as
well as arbitrary payloads with an injected descriptor. This lets short
inputs reach the numeric decoders and the matrix dimension checks.

`float_expression` limits unstructured input to 48 characters of decimal
arithmetic and parentheses. It also builds valid expressions from four
bytes. `special_functions` uses dyadic inputs, small integer shape parameters
and up to 64 output bits. `numerical_solvers` uses row permutations of
strictly diagonally dominant systems of order 1 through 4 and runs the
ODE solvers in both time directions with at most 64 evaluations.

The [fuzz workflow](../.github/workflows/fuzz.yml) runs all targets weekly
and on manual dispatch, with 60 seconds per target by default. It limits
inputs to 4096 bytes. Costlier targets also bound dimensions, degrees or
precision internally.

CI uploads crashes as artifacts. To reproduce a crash, supply the saved input
path after the target name, for example
`cargo +nightly fuzz run float_ties path/to/crash-input`. Preserve minimized
failures as regression tests. Local corpora and artifacts are ignored by Git.
