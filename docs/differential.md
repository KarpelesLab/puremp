# Differential arithmetic tests

Run the test driver with Python 3.10 or newer and the project's Rust toolchain.
It uses the Python standard library, builds the Rust example in release mode,
then passes a batch of cases through one subprocess.

```sh
python3 tools/differential.py
python3 tools/differential.py --seed 42 --cases 5000
```

The fixed cases run every time. `--cases` controls the number of additional
random cases **per family**, with 250 by default. Use `--cases 0` for just the
fixed cases. Pass `--runner /path/to/differential` to test a prebuilt adapter.
The workflow runs the default corpus for pull requests and pushes to master.
Weekly and manual runs also use the workflow run ID as a seed for a larger
corpus.

## What the driver checks

| Family | Rust results | Independent reference |
| --- | --- | --- |
| `int` | Sum, difference, product, truncated quotient, remainder and GCD | Python integers and `math.gcd`, with the quotient sign applied after dividing the magnitudes |
| `rational` | Arithmetic, native float bits and conversion to `Float` | `fractions.Fraction` and exact binary rounding |
| `native` | Import of finite binary64 into `Int`, `Rational`, `Decimal` and `Float` | `Fraction.from_float`, truncation and the original bit pattern |
| `binary` | Mixed-precision `Float` arithmetic, square root of the magnitude, ternary results and directed conversion to binary32 and binary64 | Rational arithmetic, `math.isqrt` and exact midpoint comparisons |
| `decimal` | Context sum, product, quotient, inexact flag, division at a fixed exponent, square root of the magnitude and binary64 conversion | Python `decimal.Context` and `Fraction` |
| `trans` | Binary `exp(x)` and `ln(abs(x))` of nonzero dyadic inputs | High-precision `decimal.Context.exp` and `decimal.Context.ln` |

The corpus exercises all five binary and seven decimal rounding modes. Each
binary rounding check determines the step between representable values with
integer arithmetic. For square roots it compares the radicand to the square of
the midpoint. Native conversions also check the subnormal step, overflow and
the sign of underflow to zero.

For decimal square roots and transcendental functions, the driver starts
with a 100-digit reference. When it is inexact, both neighboring decimal
values must round to the same target result. Otherwise the driver retries
at 200 and 400 digits, then reports an unresolved reference. Fixed-exponent
division uses a 512-digit working quotient and the same neighbor check.
These checks cover the sampled inputs. They do not establish correct
rounding for every input or cover NaN payloads.

## Reproduce a mismatch

The driver prints its seed and case count first. Reuse both with the same
Python version to regenerate a run. For an individual mismatch, pipe the
printed input line into the example. For instance, the following line asks
for the sum, difference, product, truncated quotient, remainder and GCD.

```sh
printf 'int -17 5\n' | cargo run --quiet --release --no-default-features \
    --features std,decimal,float --example differential
# -12 -22 -85 -3 -2 1
```

Each request and reply occupies one line. The adapter accepts generated
test data and expects valid fields. The ordering of the named fields in
`tools/differential.py` defines the result columns. Add the failing example
to a focused Rust test when correcting a bug, so the regression is checked
by `cargo test` as well.
