## Zeros and prime powers

Enable `lfunctions` and `interval`. A `ZetaZeroTable` stores disjoint
brackets for positive ordinates γ of simple zeros 1/2 + iγ. Use
`isolate` to cover a segment of the critical line or `from_brackets`
to verify individual saved brackets. A list with gaps is valid for
finite sums. Neither constructor assumes the Riemann hypothesis.

### Landau's sum

For integer m ≥ 2 and a positive cutoff T, consider

```text
A(m,T) = −(2π √m / T) Σ exp(i γ log m).
```

The sum uses each stored ordinate once. With the positive critical-line
zeros through T, the real part is a numerical estimate of the von
Mangoldt function Λ(m), equal to log p at m = p^j and zero otherwise.
Landau's asymptotic theorem concerns all nontrivial zeros with their
actual real parts. Using a finite critical-line sample gives no
guarantee about the accuracy of coefficient recovery.

```rust
use puremp::{Float, Interval, RoundingMode::Nearest, lfunctions::ZetaZeroTable};

let f = |x| Float::from_f64(x, 80, Nearest);
let t = Interval::new(f(0.), f(30.), 80);
let table = ZetaZeroTable::isolate(&t, &f(1e-15), 512)?;
let sum = table.checked_landau_sum(2, &f(30.))?;
assert!(sum.re.lower() > &f(0.38) && sum.re.upper() < &f(0.39));
let coefficients = table.checked_landau_coefficients(2, 4, &f(30.))?;
assert_eq!(coefficients.len(), 4);
# Ok::<(), puremp::Error>(())
```

`checked_landau_coefficients(p, k, T)` divides by **log p** at all
k powers. This is the convention used by
[`log_derivative_coefficients`](log_derivative.md). The batch computes
each base rotation once, then bounds the accumulated error using the
unit norm of the exact rotations.

For example, with all 668 positive critical-line ordinates through 1024,
the real parts of A(m,1024) are approximately

| m | Finite sum | Λ(m) |
| --- | ---: | ---: |
| 2 | 0.69167 | 0.69315 |
| 3 | 1.08881 | 1.09861 |
| 4 | 0.68635 | 0.69315 |
| 6 | −0.02445 | 0 |
| 9 | 1.05313 | 1.09861 |

The outward-rounded intervals enclose the middle column before decimal
rounding. They need not contain the last column. For a custom weight on
positive ordinates use `checked_weighted_sum`. For a Fourier sample at a
real frequency x use `checked_exponential_sum(x)`.
