
## Quadratic Dedekind zeta functions

For the quadratic field K of fundamental discriminant D, let χ be
the primitive Kronecker character (D/·). Then ζ_K(s) = ζ(s)L(s,χ).
For example, ℚ(i) has D = −4. Its ideals of norm n are counted by
one quarter of the representations of n as a sum of two squares.

```rust
use puremp::{Int, Rational, lfunctions::QuadraticZeta};

let k = QuadraticZeta::new(-4)?;
assert_eq!(k.coefficients(10)?.coefficient(5), Some(&Int::from(2)));
assert_eq!(k.summatory(10)?, Int::from(9));
assert_eq!(k.zeta_at_nonpositive(0)?, "-1/4".parse::<Rational>()?);
# Ok::<(), puremp::Error>(())
```

Pass the field discriminant. The field ℚ(√2) has D = 8, whereas
ℚ(√5) has D = 5. With the `numberfield` feature a quadratic maximal
order supplies D via `order.quadratic_zeta()`. The character table
limits |D| to 65,536. The existing `Order::dedekind_zeta_coefficients`
also accepts larger discriminants by evaluating Kronecker symbols
directly at primes.

### Counting ideals

The Euler denominator at p is (1−X)(1−χ(p)X). It is (1−X)² for a split
prime, 1−X² for an inert prime and 1−X for a ramified prime. The
coefficient table uses a sieve and the two-term prime-power recurrence
through N ≤ 2²⁰. Every coefficient is at most the number of divisors of n,
so small integers suffice during the sieve.

For a single positive norm given as a product of prime powers, pass up to
2²⁰ pairs `(p, e)` to `coefficient_from_prime_powers`. Both entries are
`u64`. The primes must be strictly increasing and the exponents positive.
An empty list represents norm one. A split prime contributes e+1 choices
for distributing e between the two prime ideals. A ramified prime gives
one choice. An inert prime ideal has norm p², so it contributes one
choice for even e and zero for odd e. The method multiplies these
counts without constructing the norm or a coefficient table.

```rust
use puremp::{Int, lfunctions::QuadraticZeta};

let k = QuadraticZeta::new(-4)?;
let factors = [(2, 7), (3, 2), (5, u64::MAX)];
assert_eq!(k.coefficient_from_prime_powers(&factors)?, Int::ONE.mul_2k(64));
assert_eq!(k.coefficient_from_prime_powers(&[(3, 9)])?, Int::ZERO);
# Ok::<(), puremp::Error>(())
```

For a total count through N, set r = ⌊√N⌋ and S(x) = ∑_{d≤x} χ(d).
Summing χ(d) over md ≤ N gives

```text
A(N) = ∑_{j=1}^r (χ(j) ⌊N/j⌋ + S(⌊N/j⌋)) − r S(r).
```

The last term removes the double-counted square. Complete character
periods sum to zero, so S needs at most one period and S(0).

A local release build at D = −163 and N = 65,536 took a median of
16.13 ms to expand individually checked Euler factors, 0.61 ms for the
sieve and 1.85 µs to compute only the total. These are nine interleaved
measurements on one machine. To verify equal results and rerun them, use

```sh
cargo test --release --no-default-features --features lfunctions --test quadratic_zeta -- --ignored --nocapture
```

### Reusing character sums for ideal counts

The one-shot method `QuadraticZeta::summatory(n)` accepts n ≤ 2⁴⁸.
For repeated queries or larger endpoints, build a `QuadraticIdealPlan`
through N ≤ 2⁵⁶. A larger bound gives `Error::ResourceLimit`, and
a query above the plan's bound gives `Error::Domain`. The plan owns
its table, so it can outlive the field object.

```rust
use puremp::{Int, lfunctions::{QuadraticIdealPlan, QuadraticZeta}};

let field = QuadraticZeta::new(-4)?;
let plan = QuadraticIdealPlan::new(&field, 1 << 56)?;
assert_eq!(plan.discriminant(), -4);
assert_eq!(plan.summatory(10_000_000_007)?, Int::from(7_853_981_374u64));
# Ok::<(), puremp::Error>(())
```

The Python plan uses the same inclusive endpoints.

```python
from puremp import QuadraticIdealPlan, QuadraticZeta

plan = QuadraticIdealPlan(QuadraticZeta(-4), 1 << 56)
assert plan.summatory((1 << 48) + 1) == 221_069_929_749_819
```

Write q = |D|. The plan stores S from 0 through min(q, N).
Since each sign occurs φ(q)/2 ≤ 32,767 times per period, a signed
16-bit entry suffices. Each query uses at most 2²⁸ quotient pairs
and constant extra space. Iterating in blocks of q recovers χ(j)
from successive prefix sums. To look up S(h) for h = ⌊n/j⌋, use a
precomputed reciprocal to reduce h modulo q. Choose t with
2ᵗ < q ≤ 2ᵗ⁺¹. Replacing 1/q by ceil(2^(64+t)/q) / 2^(64+t)
increases h/q by less than 2^(−8−t), which is below 1/q. The floor
is therefore exact.

In a local release build at D = 65,521 and n = 65,536 a one-shot
count took 32.4 µs and a query with a prepared plan took 0.56 µs.
At n = 10¹² these times were 1.64 ms and 1.61 ms. To compare both
paths with grouping equal quotients, run

```sh
cargo test --release --no-default-features --features lfunctions --test quadratic_ideal_plan ideal_plan_timings -- --ignored --nocapture
```

### Values and the pole at one

`checked_zeta` and `checked_zeta_derivative` take a real argument.
`checked_complex_zeta` and `checked_complex_zeta_derivative` take
a complex one. Each result component rounds once in the requested
direction. For real quadratic fields every negative even integer is
a double zero. Use `zeta_at_nonpositive(n)` for the exact rational
value at −n, with 0 ≤ n ≤ 512.

For the regular coefficients through degree n at 1, use
`checked_laurent(n, p, mode)`. This multiplies the coefficients
of z ζ(1+z) by the character series through degree n+1 and omits
the residue. Orders through 255 use the [same work bounds](periodic_dirichlet.md#laurent-expansions)
as periodic series for the extra character coefficient.

At s = 1 the Laurent expansion is R/(s−1) + C + O(s−1). The residue
R = L(1,χ), the finite part C = γR + L′(1,χ) and the Euler–Kronecker
constant C/R are available separately.

```rust
use puremp::{Float, RoundingMode::Nearest, lfunctions::QuadraticZeta};

let k = QuadraticZeta::new(-4)?;
let quarter_pi = Float::checked_pi(100, Nearest)?.checked_ldexp(-2)?;
assert_eq!(k.checked_residue(100, Nearest)?, quarter_pi);
# Ok::<(), puremp::Error>(())
```

Write q = |D|. For D < 0 the functional equation gives R = πL(0,χ)/√q.
For D > 0 the cosine series of −ln(2 sin(πx)) and the quadratic Gauss
sum give R = −2/√q ∑_{1≤a≤q/2} χ(a) ln sin(πa/q). Pairing a and q−a
keeps the sine increasing. Since the character sums to zero on this
half-period, one can divide each sine by sin(π/q), form separate
products for the two character signs and take a single logarithm of
their quotient.

The algorithm generates uₐ = sin(aπ/q)/sin(π/q) by the recurrence
uₐ₊₁ = (2−4 sin²(π/(2q)))uₐ − uₐ₋₁, starting with 0 and 1.
With m = ⌊q/2⌋ and w working bits it widens the logarithm by
m(m+28) 2^(−w) on both sides for the accumulated fixed-point and
product errors. For D = 65,521 at 192 bits, local release timings
were 224.5 ms for the direct sum and 2.95 ms for the recurrence.
The following benchmark checks equality before timing both formulas.

```sh
cargo test --release --no-default-features --features lfunctions --lib quadratic_residue_timings -- --ignored --nocapture
```

### Completed and entire functions

With Γℝ(s) = π^(−s/2) Γ(s/2) and Γℂ(s) = 2(2π)^(−s) Γ(s), the
completion Λ_K(s) multiplies ζ_K(s) by q^(s/2) and either Γℝ(s)²
for D > 0 or Γℂ(s) for D < 0. Reflection Λ_K(s) = Λ_K(1−s)
also evaluates the completion at trivial zeros.

```rust
use puremp::{Complex, Float, RoundingMode::Nearest, lfunctions::QuadraticZeta};

let k = QuadraticZeta::new(5)?;
let z = |x| Complex::new(Float::from_f64(x, 64, Nearest), Float::zero(64));
let at_three = k.checked_completed_zeta(&z(3.), 100, Nearest)?;
assert_eq!(k.checked_completed_zeta(&z(-2.), 100, Nearest)?, at_three);
assert_eq!(k.checked_xi(&z(0.), 100, Nearest)?, k.checked_xi(&z(1.), 100, Nearest)?);
let d = |x| k.checked_completed_zeta_derivative(&z(x), 100, Nearest);
assert_eq!(d(-2.)?, d(3.)?.neg());
let slope = |x| k.checked_xi_derivative(&z(x), 100, Nearest);
assert_eq!(slope(0.)?, slope(1.)?.neg());
# Ok::<(), puremp::Error>(())
```

The entire function ξ_K(s) = s(s−1)Λ_K(s)/2 has the same value at 0
and 1, namely √q R/2 for D > 0 or L(0,χ)/2 for D < 0. Both Λ_K and
ξ_K are real on the real axis and on the critical line.
Their derivatives are purely imaginary on the critical line and
vanish at s = 1/2. `checked_completed_zeta_derivative` has
double poles at 0 and 1. `checked_xi_derivative` is entire.

For tiny nonzero heights t at it and 1+it, generalized Stieltjes
constants give the first four coefficients of z ζ_K(1+z). They
determine the derivative near the pole without cancellation of the
two product-rule terms. Reflection gives the expansion at zero.
For a real quadratic field the zero of ζ_K at 0 reduces the
coefficients needed there to L(1,χ) and L′(1,χ). Cauchy bounds
on |z| = 1/2 control the omitted terms separately in each component,
including corrections of order t² to exact limits.

Write V(z) = z Λ_K(1+z) = v₀ + v₁z + v₂z² + v₃z³ + … .
Then Λ′_K(1+z) = −v₀/z² + v₂ + 2v₃z + O(z²), and
ξ′_K(1) = (v₀+v₁)/2. On a diagonal where |Re z| = |Im z|, the
leading double pole is purely imaginary. Keeping its components
separate from the regular terms preserves the smaller real part.
Away from the pole each progression shares its powers and logarithms
between the value and derivative.

The release comparison below uses s = 1.25 + 3.25i and 96 output bits.
The separate calls apply the product rule to Λ(s) Λ(s,χ)/q^(a/2)
or ξ(s) Λ(s,χ)/q^(a/2), with parity a. They use 32 extra bits
and agree with both certified components before timing. These are
median milliseconds from nine interleaved trials on one machine.

| D | Λ′ separate | Λ′ direct | ξ′ separate | ξ′ direct |
|---:|---:|---:|---:|---:|
| −4 | 2.737 | 1.034 | 1.928 | 0.751 |
| 5 | 2.273 | 0.887 | 2.286 | 0.891 |
| −23 | 5.771 | 2.477 | 5.748 | 2.431 |
| 29 | 6.851 | 2.950 | 6.874 | 2.959 |

Run these comparisons, plus higher precision and larger heights, with

```sh
cargo test --release --no-default-features --features lfunctions --test quadratic_derivative_benchmark -- --ignored --nocapture
```

Numerical arguments require |Re(s)| ≤ 256 and |Im(s)| ≤ 65536. The
working budget allows 8192 bits including guard bits and 2¹⁹ progression
terms per refinement. The finite residue formulas avoid the progression
limit. Exact generalized Bernoulli sums require q(n+1)² ≤ 2²⁵.
Poles give `Error::Domain` at s = 1 for ζ_K and its derivative and
at 0 and 1 for Λ_K and its derivative. If the bounds cannot establish the requested
rounding within the budget, the call returns `Error::ResourceLimit`.
