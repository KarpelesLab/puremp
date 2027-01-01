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

### A smoothed formula with both remainders bounded

For integer σ ≥ 2 and k ≥ 1, use the test function
h(x) = x^k exp(−(σ−1/2)x)/k! on x ≥ 0 and zero elsewhere.
Putting n = k+1, the identity is

```text
Σ_{m≥2} Λ(m) (log m)^k / (k! m^σ)
  = (σ−1)^(−n) + σ^(−n)
    − Σ_{j≥0} (σ+2j)^(−n)
    − Σ_ρ (σ−ρ)^(−n).
```

Here ρ ranges over all nontrivial zeros with multiplicities. This follows
by differentiating log ξ at σ to order n. The Hadamard product contributes
the zeros, the two linear factors give the pole terms and the logarithm
of Γ gives the middle sum. All series converge absolutely. At a positive
ordinate γ in the table the contribution includes the conjugate and is
2 Re(σ−1/2−iγ)^(−n).

```rust
use puremp::{Float, Interval, RoundingMode::Nearest};
use puremp::lfunctions::{WeilKernel, ZetaZeroTable};
let f = |x| Float::from_f64(x, 96, Nearest);
let table = ZetaZeroTable::isolate(&Interval::new(f(0.), f(30.), 96),
                                   &f(1e-20), 512)?;
let kernel = WeilKernel::new(6, 5)?;
let terms = kernel.compare(&table, 512)?;
let both = terms.intersection()?;
assert!(both.lower() > &f(0.00005849) && both.upper() < &f(0.00005850));
# Ok::<(), puremp::Error>(())
```

`arithmetic()` adds a one-sided tail to the finite prime sum.
Since Λ(m) ≤ log m, bound the tail after N by integrating
(log x)^n / (k! x^σ) from N to infinity when σ log N ≥ n.
Before the peak, replace log x by log x + log(1+1/N). On each interval
[m−1,m] the shifted logarithm is at least log m, and x ≤ m. Repeated
integration by parts evaluates the bound as a finite sum. For a general
multiplicative prefix, `series_sum` applies the weight to its logarithmic
derivative coefficients. The remainder estimate here is specific to ζ.

`spectral()` subtracts the finite zero sum and widens by a two-sided
error. To bound missing zeros, use the paired logarithmic derivative of
the Hadamard product and the functional equation at 1,

```text
Σ_ρ Re(1/ρ) = ξ′(1)/ξ(1) = 1 + (γ_E − log(4π))/2.
```

Subtract 1/(1/4+γ²) for each stored positive ordinate and call the
remaining mass R. A missing conjugate pair on the line contributes
at least 1/(1+γ²). For a quartet with real parts β and 1−β, the
contribution is at least 2/(1+γ²). Since |σ−ρ|² ≥ 1+γ², the sum of
the omitted inverse squares is at most 2R and each is at most R.
Consequently the absolute error for exponent n is at most 2 R^(n/2).
This covers gaps in the table and possible zeros off the line.
