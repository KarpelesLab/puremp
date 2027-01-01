
### Exact shifts and removal of the pole

With the `complex` and `float` features, both `Float` and
`Complex<Float>` support exact positive rational shifts. Each
Euler–Maclaurin evaluation retains the exact offset through refinement.
For |Im(s)| ≥ 64 and a shift r/q ≤ 8 with q ≤ 6, integer bases
r+kq let a sieve reuse powers of divisors. If F is the sum over
this progression, then ζ(s,r/q) = q^s F(s) and
ζ′(s,r/q) = q^s (F′(s) + ln(q) F(s)).

For a term t^(−s) on the critical line the amplitude is 1/√t. Only
the phase needs ln(t). The bounds for a positive base in `[a,b]` use
ln(b) − ln(a) ≤ (b−a)/a. For general s, if the width d of the real
exponent is below 1, the inequality exp(d) ≤ 1/(1−d) gives an upper
bound from a single exponential evaluation. The two components still
have to round unambiguously.

On the critical line a short sum can use fixed-point arithmetic at
up to 96 working bits. For integer bases through 524288 it stores
123 fractional bits, reduces the phase modulo four quarter turns,
and shares prime powers between residue classes. A bound on the
absolute error of each prime term propagates through products and
the two accumulators for value and derivative. The endpoint corrections
and integral remainder use directed multiprecision arithmetic.
Ambiguous rounding still triggers refinement.

```rust
use puremp::{Complex, Float, Rational, RoundingMode::Nearest};

let a: Rational = "1/3".parse()?;
let s = Complex::new(Float::from_f64(2., 64, Nearest), Float::zero(64));
let value = s.checked_hurwitz_zeta_rational(&a, 120, Nearest)?;
assert_eq!(value.re, s.re.checked_hurwitz_zeta_rational(&a, 120, Nearest)?);
# Ok::<(), puremp::Error>(())
```

The regularized functions return ζ(s,a) − 1/(s−1). Near s = 1
the integral term is evaluated using (exp(u) − 1)/u, with
u = (1−s) ln(t) at the Euler–Maclaurin endpoint t. At s = 1
its limit contributes −ln(t). This gives the finite part
−ψ(a), including Euler's constant at a = 1.

To compare the integer progression with direct summation at
s = 1/2 + 1024i, run the paired benchmark. It checks that both
methods round to the same values before timing.

```sh
cargo test --release --no-default-features --features float,complex --lib hurwitz_progression_timings -- --ignored --nocapture
```

### First derivatives

Use `checked_zeta_derivative` for ζ′(s) and
`checked_hurwitz_zeta_derivative` for the derivative in s with fixed
positive a. The suffix `_rational` selects an exact rational offset.
The regularized derivative evaluates ζ′(s,a) + 1/(s−1)². Its value at
s = 1 is the negative first generalized Stieltjes constant.

```rust
use puremp::{Float, Rational, RoundingMode::Nearest};

let one = Float::from_f64(1., 64, Nearest);
let a: Rational = "1/3".parse()?;
let slope = one.checked_hurwitz_zeta_regularized_derivative_rational(&a, 128, Nearest)?;
assert_eq!(slope.to_f64(), 3.25955751591791);
# Ok::<(), puremp::Error>(())
```

The product rule differentiates the rising factorials even where
a factor vanishes. Differentiating the integral remainder introduces
a logarithm. Its first and second moments against the power weight
bound the error, including the imaginary part close to the real axis.

Close to s = 0, a quadratic Taylor expansion and a Cauchy bound
resolve the side of the dyadic limits −1/2 for ζ and 1/2 for its
pole-subtracted form. Both terms matter when the real part of s is
of the same order as the square of its imaginary part.

### Logarithmic derivative

`checked_zeta_log_derivative` returns ζ′(s)/ζ(s) on both `Float` and
`Complex<Float>`. The evaluator encloses the value and first derivative
in one Euler–Maclaurin computation. Division uses the complex conjugate
and a bound on the squared modulus. If that bound includes zero the
calculation retries at higher precision. The final rounding applies
to the quotient.

```rust
use puremp::{Complex, Error, Float, RoundingMode::Nearest};

let two = Float::from_f64(2., 64, Nearest);
let d = two.checked_zeta_log_derivative(100, Nearest)?;
assert_eq!(d.to_f64(), -0.5699609930945329);
let s = Complex::new(two.neg(), Float::zero(64));
assert_eq!(s.checked_zeta_log_derivative(100, Nearest), Err(Error::Domain));
# Ok::<(), puremp::Error>(())
```

The pole at 1 and the zeros at negative even integers give
`Error::Domain`. Near 1, put δ = s−1 and A(s) = ζ(s) − 1/δ.
Then ζ′(s)/ζ(s) = −1/δ + (A + δ A′)/(1 + δ A). At a trivial
zero −2k reflection and the digamma recurrence separate the pole
1/(s+2k). In both cases the analytic part can determine directed
rounding even if it is much smaller than a working ulp of the pole.
The complex summation limits below also apply on the real axis.
An unresolved divisor or rounding gives `Error::ResourceLimit`.

### Stieltjes constants

With `float` alone, use `Float::checked_stieltjes(n, p, mode)` for γₙ.
The batch method `Float::checked_stieltjes_constants(n, p, mode)`
returns all orders from 0 through n. The generalized methods accept
a positive floating or exact rational offset a. The normalization is

ζ(1+z,a) = 1/z + ∑ γⱼ(a) (−z)ʲ/j!.

```rust
use puremp::{Float, Rational, RoundingMode::Nearest};

let a: Rational = "1/3".parse()?;
let v = Float::checked_generalized_stieltjes_constants_rational(8, &a, 120, Nearest)?;
let one = Float::from_f64(1., 64, Nearest);
assert_eq!(v[1].neg(), one.checked_hurwitz_zeta_regularized_derivative_rational(&a, 120, Nearest)?);
# Ok::<(), puremp::Error>(())
```

A batch shares logarithms, endpoint powers and a Taylor recurrence
for the Bernoulli corrections. Cauchy’s coefficient bound on |z| = r
turns one integral remainder estimate into an error for every order.
For higher orders, increasing r in powers of two reduces the factor
j!/rʲ in the bound for the jth derivative. The limits are n ≤ 256
and 8192 working bits.

### Digamma and polygamma

For complex z, call `z.checked_digamma(p, mode)` for the logarithmic
derivative of Γ, or `z.checked_polygamma(n, p, mode)` for its nth
derivative. Order zero is digamma. For n ≥ 1 the implementation
evaluates (−1)^(n+1) n! ζ(n+1,z). The positive integral exponent
allows shifts across the imaginary axis using only rational functions,
then Euler–Maclaurin summation with a complex offset in the right
half-plane. Nonpositive integers are poles.

On Re(z) = 1/2, one component of a positive-order polygamma can
be exponentially small. Differentiating the digamma reflection
identity gives that component from derivatives of tanh. At large
heights the code evaluates their alternating series in
exp(−2π |Im(z)|) and bounds the error by the first omitted term.

### Limits

The complex summation supports |Re(s)| ≤ 256, |Im(s)| ≤ 65536
and 8192 working bits including guards. Each rational component
can have up to 131,072 bits. For values at s = −n, the product of (n+1)
and the larger component bit length is limited to 262,144.
A floating offset is limited to 8192 bits and a stored exponent
of magnitude at most 65,536. The scalar Hurwitz zeta path for a
floating offset retains its own limits. Extreme exponents and
unresolved rounding decisions can return `Error::ResourceLimit`.

Off-axis polygamma evaluation supports n ≤ 1024, Re(z) ≥ −1024,
component magnitudes ≤ 2³⁰ and up to 8192 working bits. On the real
axis the scalar polygamma limits apply.

### Riemann xi and the critical line

The entire function ξ(s) = s(s−1) π^(−s/2) Γ(s/2) ζ(s)/2 is symmetric
under s ↦ 1−s. At both 0 and 1 its value is exactly 1/2. The
implementation uses reflection for Re(s) < 1/2 and removes the zeta
pole before multiplication near 1. For the smallest displacements a
Taylor bound distinguishes which side of 1/2 to round toward.

`checked_riemann_xi_derivative` returns ξ′(s). Reflection gives
ξ′(1−s) = −ξ′(s), so the derivative is purely imaginary on the
critical line and vanishes at 1/2. At 1 the derivative is
(2 + γ − ln(4π))/4. Close to 1 the implementation differentiates
the regular product (s−1)ζ(s) before applying the gamma factor.
For very small displacements the first Stieltjes constant enters
the bound for the imaginary component through ξ″(1).

```rust
use puremp::{Complex, Float, RoundingMode::Nearest};

let f = |x| Float::from_f64(x, 64, Nearest);
let s = Complex::new(f(0.5), f(14.125));
assert!(s.checked_riemann_xi_derivative(100, Nearest)?.re.is_zero());
let d = |x| f(x).checked_riemann_xi_derivative(100, Nearest);
assert_eq!(d(0.)?, d(1.)?.neg());
# Ok::<(), puremp::Error>(())
```

For real t the Riemann–Siegel theta function is the continuous phase
of π^(−s/2) Γ(s/2) along s = 1/2 + it, with θ(0) = 0. Hardy's real
function Z(t) = exp(i θ(t)) ζ(s) changes sign at the first simple zero.
The following interval brackets that zero.

```rust
use puremp::{Float, RoundingMode::Nearest};

let z = |t| Float::from_f64(t, 64, Nearest).checked_hardy_z(100, Nearest);
assert!(z(14.125)? < Float::zero(100));
assert!(z(14.25)? > Float::zero(100));
# Ok::<(), puremp::Error>(())
```

Xi uses the complex zeta work limits. Hardy Z supports |t| ≤ 65536.
Theta and its derivative support |t| ≤ 2³⁰. All use at most
8192 working bits.

### Riemann–Siegel theta derivative

Use `t.checked_riemann_siegel_theta_derivative(p, mode)` for
θ′(t) = (Re ψ(1/4 + it/2) − ln π)/2. This derivative is even,
with θ′(0) ≈ −2.68609. It crosses zero near 6.28984.

The digamma recurrence sums only the real part of each reciprocal.
At large heights the Euler–Maclaurin expansion can start without any
shifts. For z = 1/4 + it/2 and u ≥ 0, the inequality
|z+u| ≥ (|z|+u)/√2 bounds the integrated remainder even when the
real part of z is small. With k corrections this gives the error
bound 2^(k+1) |B₂ₖ| / (2k |z|^(2k)) for ψ(z).

Subtraction of ln π uses the full enclosure. This matters near the
stationary point, where the two values nearly agree. The initial
working precision is `max(48, max(t.precision(), p) + 32)` bits.
If the endpoints round differently, the code
retries with 64, 256, 1024 or 4096 extra bits over that initial
precision. Reaching the work limit or exhausting these retries
without agreement gives `Error::ResourceLimit`.

### Gram points

`Float::checked_gram_point(n, p, mode)` returns the correctly rounded
solution gₙ of θ(gₙ) = nπ on the increasing branch in [9, 2³⁰].
The first two points are g₋₁ ≈ 9.66691 and g₀ ≈ 17.84560. This
choice excludes the solution at zero when n = 0. Rounding down and
up gives a bracket for the exact phase crossing.

```rust
use puremp::{Float, RoundingMode::{TowardNegative, TowardPositive}};

let lo = Float::checked_gram_point(0, 96, TowardNegative)?;
let hi = Float::checked_gram_point(0, 96, TowardPositive)?;
assert_eq!(lo.next_up(), hi);
assert!(lo.checked_riemann_siegel_theta(128, TowardPositive)? < Float::zero(128));
assert!(hi.checked_riemann_siegel_theta(128, TowardNegative)? > Float::zero(128));
# Ok::<(), puremp::Error>(())
```

Gram points locate arguments where the phase factor is ±1. A Gram
interval can contain zero, one or several zeros of Hardy Z. Its
height limit of 65536 falls between g₈₆₀₇₆ and g₈₆₀₇₇.

For z = 1/4 + it/2 the trigamma series gives
θ″(t) = −Im ∑(k+z)⁻² / 4 > 0 for t > 0, summing from k = 0.
The sum of absolute values is bounded by replacing 1/4 with 0
in the denominators and using the first term plus an integral.
This gives θ″(t) ≤ 1/t² + π/(4t) < 1/t for t ≥ 9.
Directed endpoint evaluations in `tests/gram_points.rs` establish
θ(9) < −π, θ′(9) > 1/8 and 3,068,616,521 < θ(2³⁰)/π < 3,068,616,522.
Hence every index from −1 through 3,068,616,521 has exactly one
solution in the stated interval.

Five steps using the asymptotic phase choose a starting height.
The error bound works for any starting height in the interval.
At an exact dyadic center x let R bound 8 |θ(x) − nπ|. Since
θ′ > 1/8, the exact point lies within R of x. Along the segment
to that point, θ′ differs from θ′(x) by at most R/max(9, x−R).
Dividing the residual enclosure by this widened slope enclosure
and subtracting from x therefore encloses gₙ. Each step uses the
same dyadic center for both evaluations, with about half as many
working bits for the slope as for the residual.

Only agreement of both endpoints under the requested rounding
returns a value. The iteration uses at most 16 enclosures and
8192 working bits. Precision grows toward max(64, p+32), then
by up to 64 bits per retry. Larger indices, p > 8160 or unresolved
rounding give `Error::ResourceLimit`. An index below −1 or p = 0
gives `Error::Domain`.

### Certified zeros on the critical line

The derivative `checked_hardy_z_derivative` uses
Z′(t) = −Im(exp(i θ(t)) ζ′(1/2+it)). The phase derivative contributes
i θ′ Z, whose real part is zero.

With `interval` and `complex`, call
`bracket.hardy_z_zero(&tolerance, budget)` on a finite interval
within [−65536, 65536] whose endpoints give opposite signs. Interval
Newton iteration narrows the bracket, using bisection where the
derivative may vanish. A successful result proves the existence
of a zero in `result.enclosure`. When `result.unique` is true the
returned interval contains exactly one zero. The initial interval
can contain others. A sign test alone can miss even numbers of
zeros, including zeros of even multiplicity.

### Isolating all zeros

With `lfunctions` and `interval`, [finite spectral sums](explicit_formula.md)
can use a certified table of positive zero ordinates.

Use `interval.hardy_z_zeros(&tolerance, budget)` to certify all
zeros even when the endpoints have the same sign. At the first
failure of Gram's law, Z is negative at both g₁₂₆ and g₁₂₇. Searching
between them finds the two zeros near 282.46511 and 283.21119.
Searching between g₁₂₅ and g₁₂₆ certifies that interval is zero-free.

Each returned interval contains exactly one simple zero, its width
is at most `tolerance`, and the intervals are disjoint and ordered.
The rest of the input interval is zero-free. A single budget counts
evaluations of Z and Z′ for both subdivision and interval Newton
refinement. The search reuses endpoint values and reflects the
positive half of a symmetric input by evenness. An unresolved sign,
a multiple zero or an exhausted budget can prevent certification.
On failure the method returns an error without a partial list.

For width h and a bound M on |Z″|, the chord slope differs from Z′
at any point by at most Mh/2. With opposite endpoint signs and
endpoint magnitudes A and B, A+B > Mh²/2 proves strict monotonicity
and hence exactly one simple zero. With matching signs,
A+B+2 min(A,B) > Mh²/2 excludes all zeros. Indeed, at fraction u
of the width the interpolation error is at most Mh²u(1−u)/2,
while the chord magnitude is at least (A+B+2 min(A,B))u(1−u).
The search bisects any piece that fails its test.

The point method `checked_hardy_z_and_derivative` shares a single
progression sum and phase. The interval Newton search uses the same
joint calculation. It starts with lower precision on wide brackets,
bounds the effect of any midpoint displacement on both results, and
increases precision as the bracket contracts. For subdivision signs,
an exactly representable shorter input can use a low-precision
enclosure first. Any ambiguous sign triggers a full-precision check.

The interval evaluations of Z and Z′ widen a midpoint enclosure
with derivative bounds. On short intervals the Z range also uses
the chord with interpolation error at most Mh²/8. When strict
monotonicity is certified, just the two endpoint enclosures suffice.

The `verify_bounds` test checks bounds on each dyadic height band
using directed arithmetic. On the full range |Z′| ≤ 1018 and |Z″| ≤ 4425.
For k = 0, 1, 2 the magnitude of the kth derivative of Z is bounded
by |(D+a)ᵏ ζ(1/2+it)| with D denoting differentiation in s and
a = θ′(t) held fixed. The extra term i θ″ Z for k = 2 has zero
real part. The test applies this operator to Euler–Maclaurin through
the B₄ term, bounding θ′ by its values at the band endpoints and
integrating the remainder with up to two powers of the logarithm.

To reproduce the full search over [−4096, 4096] at 96 bits with
absolute tolerance 2⁻⁷², run

```sh
cargo test --release --no-default-features --features complex,interval --test hardy_zero all_supported_ordinates -- --ignored
```
