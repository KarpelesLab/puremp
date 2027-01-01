## Recovering an individual von Mangoldt coefficient

A finite [Landau sum](explicit_formula.md#landaus-sum) estimates a
coefficient. To bound its error, use `mangoldt_plan` on the same table
and subtract the recovered interval. This works for Λ(m) with zeta
and for χ(m)Λ(m) with a primitive Dirichlet character.

```rust
use puremp::{Float, Interval, RoundingMode::Nearest, lfunctions::ZetaZeroTable};
let f = |x| Float::from_f64(x, 96, Nearest);
let mut z = ZetaZeroTable::isolate(&Interval::new(f(0.), f(128.), 96),
                                   &f(1e-19), 4096)?;
assert!(z.certify_through(&f(128.), 512)?);
let plan = z.mangoldt_plan()?;
let two = plan.recover(2, 14)?;
assert!(two.value().re.width() < f(0.000002));
let estimate = z.checked_landau_sum(2, &f(128.))?;
let error = estimate.re.sub(&two.value().re);
assert!(!error.contains_zero());
use puremp::lfunctions::SpectralCoefficient::RootOfUnity;
let four = plan.recover_auto(4)?;
assert_eq!(four.identify_prime_power(2)?,
           Some(RootOfUnity { exponent: 0, order: 1 }));
let six = plan.recover(6, 6)?;
assert!(six.certifies_zero()?);
assert!(six.value().re.contains_zero());
assert!(six.value().re.width() < f(0.16));
# Ok::<(), puremp::Error>(())
```

A nonzero von Mangoldt coefficient has magnitude at least log 2.
The entire box for six lies strictly inside that radius, so the
coefficient is exactly zero. An even stronger test uses the unique
expression m = bʲ with j maximal. If the coefficient is nonzero, b
must be prime and the coefficient has magnitude log b. Extracting
exact integer roots suffices to find b. This step needs no test of
primality. A wide interval can still be inconclusive.

Check `zero_tail_bound(m, order)` to compare different even orders
from 2 through 256 before evaluating the sums. Increasing the order
can make the bound worse for a short table. With a certified height
T, `recover_auto(m)` chooses an even order near T log(1+1/m)/e
to minimize the leading factor of the tail estimate. This choice
only affects the width and cost. Without a cutoff it uses order two.

At a prime power m = pʲ, `prime_power_coefficient(p)` divides by
log p, giving an enclosure for χ(p)ʲ. A wrong base is an error.
`identify_prime_power(p)` intersects the enclosure with the possible
values, zero and the roots of unity of the character's order. It
uses the monotonicity of each coordinate within each quadrant to
discard arcs of the circle. A single survivor certifies the exact
answer. For example, exponent 3 with order 4 means −i. Multiple
survivors yield `None`, including when rounding prevents separating
two candidates. Neither decision consults the character at m.

### Getting an exact result

Use `identify()` to find the full coefficient from the enclosure.
It checks zero and each possible phase after dividing by log b.
If the box isolates a nonzero value it also proves that b is prime.
An inconclusive result is `None`.

When an exact answer is required even with a short or incomplete
table, `plan.resolve(m)` uses a direct calculation if the spectral
test is inconclusive or reaches a resource limit. Use `source()` to
distinguish the two cases. For a direct calculation on its own, use
`von_mangoldt(m)` or `chi.von_mangoldt(m)`. These arithmetic methods
accept any positive 64-bit index, including one, and need only the
`lfunctions` feature. The character may be imprimitive.

```rust
use puremp::{Float, Interval, RoundingMode::Nearest,
    lfunctions::{MangoldtSource, ZetaZeroTable, von_mangoldt}};
let f = |x| Float::from_f64(x, 96, Nearest);
let empty = ZetaZeroTable::isolate(&Interval::new(f(0.), f(1.), 96),
                                   &f(1e-15), 32)?;
let plan = empty.mangoldt_plan()?;
assert!(plan.recover_auto(8)?.identify()?.is_none());
let c = plan.resolve(8)?;
assert_eq!(c.source(), MangoldtSource::Arithmetic);
assert_eq!((c.prime(), c.power()), (Some(2), 3));
assert!(c.enclosure(96)?.re.contains(&f(2.).checked_ln(144, Nearest)?));
assert!(von_mangoldt(36)?.is_zero());
# Ok::<(), puremp::Error>(())
```

### Why the arithmetic side has only one term

Put δ = log(1+1/m), n = order and u = δ/n. Take the density of the
sum of n independent uniforms on [−u,u], shift the center to log m
and scale it to height one. Write h for this spline and C for its
integral. By inclusion-exclusion at the center,

```text
E = Σ_{j < n/2} (−1)^j binomial(n,j) (n/2 − j)^(n−1)
C = 2u (n−1)! / E.
```

The support in the original variable is [m²/(m+1), m+1]. The left
endpoint is strictly above m−1, and h vanishes at both endpoints.
The transform, including the normalization by √m, is

```text
H(s) = √m ∫ h(x) exp((s−1/2)x) dx
     = C m^s sinhc((s−1/2)u)^n.
```

Here sinhc(x) = sinh(x)/x with the continuous value at zero.
Integrating H(s) times −L′/L(s) on a vertical line to the right of
one gives χ(m)Λ(m) by inversion of the absolutely convergent series.
The compact support stays strictly to the right of zero on the log
axis, so the left contour tends to zero. The transform decays at
least quadratically in height. Shifting past the poles of the
logarithmic derivative gives the explicit formula

```text
χ(m)Λ(m) = [q = 1] H(1) − Σ_{j≥0} H(−a−2j) − Σ_ρ H(ρ).
```

For zeta, q = 1 and a = 2. Otherwise a is the parity of χ.
The last sum includes multiplicities. A stored zero contributes
C √m exp(iγ log m) sinc(uγ)^n with sinc in radians. The zeta table
reflects each ordinate. A character table uses both signs as stored.

### Error from missing zeros

The trivial zeros have a positive transform. Since sinhc(x) ≤ exp(|x|),
the tail beginning at −b is at most
C exp(δ/2) r^b / (1−r²) with r = exp(δ)/m < 1.

Pair each missing nontrivial zero ρ = β+iγ with 1−conj(ρ), using the
functional equation and conjugation. This works even for nonreal χ.
The zeros removed from the sum lie on the line, so this symmetry
persists after removing them. Count each remaining zero on the line
as half a pair.

The two absolute sinhc factors agree and m^β + m^(1−β) ≤ m+1 by
convexity. Use the [remaining reciprocal mass](explicit_formula.md)
R of the table. For zeta, the pair contributes at least 1/(1+γ²)
to R. In the character formula it contributes at least 3/(4+γ²),
since the numerators of the real parts of 1/(2−ρ) sum to 3.
Hence the total missing contribution is bounded by C (m+1) times
R for zeta or R/3 for a character, times a common upper bound for

```text
(d + (y/u)²) |sinhc(a+iy)|^n,
```

where y = u|γ|, |a| ≤ u/2 and d is 1 for zeta or 4 for a character.
With r = u²/(4−u²), the inequality sinh(x) ≤ x cosh(x) for x ≥ 0
gives sinh²(a) ≤ r. The integral formula for sinhc and the real
and imaginary parts of sinh give two bounds,

```text
|sinhc(a+iy)|² ≤ min(1+r, (sin² y + r)/y²).
```

Set x = uT, with T the certified height or zero. For y ≥ x let
g bound |sinhc|² and let b bound y² |sinhc|². The expression above
is then at most (d g + b/u²) g^(n/2−1). Globally b ≤ 1+r and we
can use g = 1+r, or g = (1+r)/x² for x > 1.

On [x,π] for 1 < x < π, sinc² y and r/y² are decreasing, so
g = (sin² x + r)/x² suffices. If x ≥ π/2 then b = sin² x + r
also suffices on this interval.

For y ≥ π, use the smaller of the global bound on g and

```text
g = 1/(1 + 4.48²) + r/π².
```

Indeed, every nonzero extremum of sinc past π solves tan y = y
and has squared value 1/(1+y²). The first such y exceeds 4.48.
On (π,3π/2) the difference tan y − y is increasing and
tan(3π/2 − 4.48) > 0.23 > 1/4.48. Since sinc tends to zero,
this covers every later lobe. Take the larger bound from the
two intervals when both are present.

The plan uses no prime sum at the target. For a character it uses
the completed logarithmic derivative at 2 to compute R.
