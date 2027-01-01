## Zeros and prime powers

Enable `lfunctions` and `interval`. A `ZetaZeroTable` stores disjoint
brackets for positive ordinates γ of simple zeros 1/2 + iγ. Use
`isolate` to cover a segment of the critical line or `from_brackets`
to verify individual saved brackets. A list with gaps is valid for
finite sums. Neither constructor assumes the Riemann hypothesis.

Reloading verifies each sign change and proves strict monotonicity.
For a narrow bracket `[a,b]`, write h = b − a. With M ≥ |Z″| on
the bracket, Z′ stays within Mh of Z′(a), and Z(b) differs from
Z(a) + h Z′(a) by at most Mh²/2. A single joint evaluation often
settles both tests. If it cannot, the verifier evaluates the endpoints
and a derivative enclosure directly. A reflected bracket for an even
function can reuse the original proof. Reloading never assumes the
saved list is complete. Use `certify_through` to check for omissions.

With the `parallel` feature both table types offer `from_brackets_parallel`.
The verifier checks ordering across the entire input, then gives disjoint
groups to workers under the [thread budget](parallel.md). Each worker
constructs its own evaluation plan. A failure discards the entire result.

### Combining verified ranges

Use `merged` to combine two tables in memory. It copies the brackets in
increasing order in linear time, reusing their proofs. The brackets can
interleave. Overlaps, including shared endpoints and duplicates, are errors.
Signed tables must use the same character. The result uses the higher
output precision, keeps each bracket unchanged and obeys the same size
limit as `from_brackets`.

```rust
use puremp::{Float, Interval, RoundingMode::Nearest, lfunctions::ZetaZeroTable};
let f = |x| Float::from_f64(x, 96, Nearest);
let segment = |a, b| ZetaZeroTable::isolate(&Interval::new(f(a), f(b), 96),
                                            &f(1e-18), 512);
let mut first = segment(0., 16.)?;
assert!(first.certify_through(&f(16.), 512)?);
let mut both = first.merged(&segment(16., 30.)?)?;
assert_eq!(both.ordinates().len(), 3);
assert_eq!(both.complete_through(), Some(&f(16.)));
assert!(both.certify_through(&f(30.), 512)?);
# Ok::<(), puremp::Error>(())
```

Each certified cutoff remains valid because the result contains every
bracket from the original tables. The larger cutoff is retained. A new
full-strip count is needed to extend it. Saved endpoint lists still need
verification on reload.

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
rounding. They need not contain the last column. For a certified
enclosure of the last column use [individual coefficient recovery](coefficient_recovery.md).
For a custom weight on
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

For a sweep over k, use `compare_powers` or `compare_character_powers`.
The first kernel specifies σ and the initial power. The final power
is inclusive and must be at most 256. The arithmetic sums reuse log p
and multiply each unnormalized weight by log m to advance one degree.
On the spectral side each ordinate needs one reciprocal. After each
multiplication the old error radius scales by the modulus of that
reciprocal. Adding the widths of the two new components bounds the
additional rounding and input uncertainty.

```rust
use puremp::{Float, Interval, RoundingMode::Nearest};
use puremp::lfunctions::{WeilKernel, ZetaZeroTable};
let f = |x| Float::from_f64(x, 96, Nearest);
let t = ZetaZeroTable::isolate(&Interval::new(f(0.), f(30.), 96), &f(1e-18), 512)?;
let row = WeilKernel::new(3, 2)?.compare_powers(&t, 512, 8)?;
assert_eq!(row.len(), 7);
for terms in row {
    terms.intersection()?;
}
# Ok::<(), puremp::Error>(())
```

Use `prime_sums`, `series_sums`, `zero_sums`, `character_prime_sums`
or `character_zero_sums` to compute just the finite terms.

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

### Counting the whole critical strip

`zeta_zero_count(T, budget)` uses the argument principle for ξ to count
all nontrivial zeros at positive heights through T, with multiplicities.
The result is independent of any supplied brackets.

```rust
use puremp::{Float, Interval, RoundingMode::Nearest};
use puremp::lfunctions::{ZetaZeroTable, zeta_zero_count};
let f = |x| Float::from_f64(x, 96, Nearest);
let mut table = ZetaZeroTable::isolate(&Interval::new(f(0.), f(30.), 96),
                                       &f(1e-18), 512)?;
assert_eq!(zeta_zero_count(&f(30.), 256)?, 3);
assert!(table.certify_through(&f(30.), 256)?);
# Ok::<(), puremp::Error>(())
```

The contour starts at 2, goes up to 2+iT, then left to 1/2+iT.
Reflection in the critical line gives

```text
N(T) = 1 + θ(T)/π + arg ζ(1/2+iT)/π.
```

On the vertical segment the real part of ζ is positive. On each
horizontal piece, a cubic Hermite interpolant uses ζ and ζ′ at the
endpoints. For a piece of length h with normalized coordinate u in
`[0, 1]`, set v = u(1−u). A bound M on the fourth derivative gives
an interpolation error of at most M h⁴ v² / 24. This vanishes at
the endpoints, which matters when a height is close to a zero.

Project the cubic onto an axis. If a bounds its endpoints from below
and c bounds its two interior Bézier controls from below, then the
projected function is at least (1−3v)a + 3vc − M h⁴ v² / 24.
This is concave in v, so positivity at 0 and 1/4 certifies a whole
piece. The test tries each open coordinate half-plane and subdivides
when none works. Long heights are first truncated to 96 bits, with
a directed bound on the displacement using the first two derivatives.
A sample too close to an axis is evaluated at full input precision.

Consecutive half-planes share a
nonzero endpoint, so their centers track the continuous argument in
quarter turns. The final half-plane bounds the argument to within
π/2 of its center. The exact count is an integer, so nearest-integer
rounding with directed bounds suffices.

`certify_through` compares this count with the number of verified
brackets entirely below T. Equality certifies completeness through T.
For example, at heights 1024, 2048 and 4096 the counts are 668, 1561
and 3573. Each agrees with the number of simple positive zeros
isolated on the line. This is a finite statement.
A smaller number of brackets may simply mean the table has gaps.

After successful certification, each omitted inverse square is bounded
by C = min(R, 1/(1+T²)), which improves the error to 2 R C^((n−2)/2).
The table keeps its highest successful cutoff.

### Signed sums for Dirichlet characters

Use `DirichletZeroTable` to keep ordinates of either sign for one
primitive character. For a complex character the negative ordinates
are the reflections of the positive ordinates of its conjugate.
The following example includes both sides of the critical line in height.

```rust
use puremp::{Float, Interval, RoundingMode::Nearest};
use puremp::lfunctions::{DirichletCharacter, DirichletZeroTable, WeilKernel};
let chi = DirichletCharacter::from_exponents(
    5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
let f = |x| Float::from_f64(x, 96, Nearest);
let t = Interval::new(f(-10.), f(10.), 96);
let mut table = DirichletZeroTable::isolate(&chi, &t, &f(1e-18), 1024)?;
assert_eq!(table.ordinates().len(), 4);
assert!(table.certify_through(&f(10.), 512)?);
let row = table.checked_landau_coefficients(2, 4, &f(10.))?;
assert_eq!(row.len(), 4);
let test = WeilKernel::new(3, 4)?;
let both = test.compare_character(&table, 512)?.intersection()?;
assert!(both.re.upper() < &f(0.) && both.im.upper() < &f(0.));
# Ok::<(), puremp::Error>(())
```

For a signed sample the Landau normalization changes to

```text
Aχ(m,T) = −(π √m / T) Σ exp(i γ log m).
```

The complex target is χ(m)Λ(m). For example, using the 1,859 signed
ordinates through |γ| ≤ 1024 for the character above gives
Aχ(2,1024) ≈ 0.00547 + 0.69148i, close to i log 2.
`checked_landau_coefficients` divides by log p to estimate χ(p)^j.
The boxes enclose only the finite sums, even after a successful
completeness check. With a real character, exactly reflected brackets
give a zero imaginary part. `checked_exponential_sum` and
`checked_weighted_sum` also use each signed ordinate once.

In the smoothed formula the prime sum now includes χ(m). Its absolute tail has the same
majorant as for ζ, since |χ(m)| ≤ 1. For a nonprincipal character
the pole term vanishes and the gamma term uses σ+a in place of σ,
with a the parity. The transform (σ−ρ)^(−k−1) is evaluated at each
stored ordinate exactly once. The real and imaginary parts are
enclosed separately.

The omitted-zero bound uses the real part of the logarithmic
derivative of the entire completed function at 2. By reflection
across the critical line this is the sum of Re(1/(2−ρ)) over the
nontrivial zeros. Each term dominates |σ−ρ|^(−2) for σ ≥ 2. Removing
the stored terms leaves a nonnegative mass R. Use the bound
R C^((k−1)/2), with C = R or, after successful certification through
height T, C = min(R, 1/(1+T²)).
