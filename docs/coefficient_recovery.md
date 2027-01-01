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
coefficient is exactly zero. A wide interval can be inconclusive.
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

For a nontrivial zero ρ = β+iγ, 0 < β < 1, both the integral for
sinhc and its exponential form give

```text
|H(ρ)| ≤ C m exp(δ/2) min(1, (1/(u |γ|))^n).
```

Use the [remaining reciprocal mass](explicit_formula.md) R of the
table. For zeta the sum of 1/(1+γ²) over missing zeros is at most 2R
by reflection. For a signed character table the sum of 1/(4+γ²)
is at most R, since each term is bounded by Re(1/(2−ρ)).
For d equal to 1 or 4 the function

```text
(d+x²) min(1, (1/(u x))^n)
```

increases up to 1/u and then decreases. On x ≥ T it attains its
maximum at max(T, 1/u). Multiplying that maximum by the appropriate
mass bound and C m exp(δ/2) bounds the entire missing contribution.
Here T is the certified height or zero when completeness is unknown.
This accounts for gaps and any zeros off the critical line.
The plan uses no prime sum at the target. For a character it uses
the completed logarithmic derivative at 2 to compute R.
