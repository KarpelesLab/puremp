
## Dirichlet characters and real L-values

With the `lfunctions` feature, `DirichletCharacter` stores one period
of a character χ modulo q. Use `principal(q)` for the character equal
to one on units, or `quadratic(D)` for the Kronecker symbol (D/n).
Moduli range from 1 through 65,536. Each residue takes two bytes
in the stored table. A quadratic character uses Kronecker symbols at
primes, multiplicativity at composite indices and the parity relation
χ(q−a) = χ(−1) χ(a) for the second half of the period.

The character of discriminant −4 gives the Dirichlet beta function.
Its value at 2 is Catalan's constant.

```rust
use puremp::{Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let chi = DirichletCharacter::quadratic(-4)?;
assert_eq!(chi.real_value(3)?, -1);
assert_eq!(chi.real_value(4)?, 0);
assert_eq!(chi.l_at_nonpositive(2)?, "-1/2".parse()?);
let two = Float::from_f64(2., 53, Nearest);
assert_eq!(chi.checked_l(&two, 128, Nearest)?, Float::checked_catalan(128, Nearest)?);
# Ok::<(), puremp::Error>(())
```

### Dirichlet eta and beta

Both `Float` and `Complex<Float>` provide `checked_dirichlet_eta(p, mode)`
and `checked_dirichlet_beta(p, mode)`. For Re(s) > 0 the series are

```text
η(s) = 1 − 2⁻ˢ + 3⁻ˢ − 4⁻ˢ + …
β(s) = 1 − 3⁻ˢ + 5⁻ˢ − 7⁻ˢ + …
```

Both continue to entire functions. Near 1, η uses a cancellation-safe
evaluation of (1 − 2^(1−s)) ζ(s), with the limit ln 2 at 1. For real
s > 0, β integrates a Chebyshev approximation of 1/(1+t) using the
moments (2k+1)⁻ˢ. At degree n−1 the uniform error is at most 1/Tₙ(3).
For nonreal and negative arguments β uses the character of discriminant −4.

`checked_dirichlet_eta_derivative` and `checked_dirichlet_beta_derivative`
differentiate with respect to s. They share an Euler–Maclaurin plan
between the two residue classes of opposite sign. Near 1 their poles
cancel before summation, giving η′(1) = ln(2)(γ − ln(2)/2).
Large positive real arguments use the alternating sum of (ln n) n⁻ˢ
directly. The next omitted term bounds the error since these terms
decrease for s ≥ 2 and n ≥ 2.

```rust
use puremp::{Complex, Float, RoundingMode::Nearest};

let one = Float::from_f64(1., 53, Nearest);
assert_eq!(one.checked_dirichlet_eta(80, Nearest)?, Float::checked_ln2(80, Nearest)?);
assert_eq!(one.checked_dirichlet_beta_derivative(53, Nearest)?.to_f64(),
           0.19290131679691244);
let s = Complex::new(one.neg(), Float::zero(53));
assert!(s.checked_dirichlet_beta(80, Nearest)?.re.is_zero());
# Ok::<(), puremp::Error>(())
```

Real positive infinity gives value 1 and derivative 0. Complex inputs
must have finite components. On the real axis the sign of the imaginary
zero is preserved. Values and derivatives extend down to −256. Exact
values include negative integers through −512. For real s > 256,
derivatives support s ≤ 2⁴⁸ and use up to 512 terms, with a working
precision w satisfying w+16 ≤ 8s. Off the real axis, |Re(s)| ≤ 256 and
|Im(s)| ≤ 65536. Computations allow at most 8192 working bits, including
32 guard bits for numerical evaluation. Larger inputs, extreme exponents
and unresolved rounding can return `Error::ResourceLimit`.

### Finite parts at one

Write L(1+z,χ) = R/z + C + O(z). The exact rational `l_residue()`
is zero for nonprincipal characters. In that case the finite part
`checked_complex_l_finite_part` is just L(1,χ). For a principal character
modulo q the distinct primes dividing q give

```text
R = φ(q)/q
C = R (γ + ∑_{p|q} log(p)/(p−1)).
```

The generalized Euler constant C is the constant term of the ordinary
L-function. Its normalized value C/R is the Euler–Kronecker constant
returned by `checked_euler_kronecker` for principal characters.
Both methods round after incorporating every missing Euler factor.
At q = 1 both give Euler's constant. The pole still gives
`Error::Domain` when evaluating L itself.

```rust
use puremp::{Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let chi = DirichletCharacter::principal(9)?;
assert_eq!(chi.l_residue(), "2/3".parse()?);
let deleted = DirichletCharacter::principal(3)?;
assert_eq!(chi.checked_l_finite_part(100, Nearest)?,
           deleted.checked_l_finite_part(100, Nearest)?);
assert_eq!(DirichletCharacter::principal(1)?.checked_euler_kronecker(100, Nearest)?,
           Float::checked_euler_gamma(100, Nearest)?);
# Ok::<(), puremp::Error>(())
```

Use `checked_l_regularized` and `checked_l_regularized_derivative`
for L(s,χ)−R/(s−1) and its derivative on the real axis, including
s = 1. The complex counterparts are `checked_complex_l_regularized`
and `checked_complex_l_regularized_derivative`. Nonprincipal characters
have R = 0. For a principal character write δ = s−1 and decompose
each deleted factor as F(s) = F(1) + δ b(s). Multiplying R/δ + A(s)
by F changes the analytic part to A(s) F(s) + R b(s). Near the pole
`exprel` evaluates b and its derivative without subtracting nearly equal
values. The same calculation handles principal periods in
`PeriodicDirichletSeries` with only one Euler–Maclaurin sum.

### Laurent coefficients

`checked_l_laurent(n, p, mode)` returns the regular coefficients c₀
through cₙ at 1. For nonreal characters use `checked_complex_l_laurent`.
For example, the series for the character modulo one starts with γ,
−γ₁ and γ₂/2, where γⱼ are the Stieltjes constants.

```rust
use puremp::{Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let beta = DirichletCharacter::quadratic(-4)?;
let row = beta.checked_l_laurent(4, 100, Nearest)?;
let one = Float::from_f64(1., 53, Nearest);
assert_eq!(row[0], beta.checked_l(&one, 100, Nearest)?);
assert_eq!(row[1], beta.checked_l_derivative(&one, 100, Nearest)?);
# Ok::<(), puremp::Error>(())
```

The coefficient of zʲ in L(1+z,χ)−R/z is the jth derivative of
the regular part divided by j!. For primitive nonprincipal χ we
combine [Hurwitz series](periodic_dirichlet.md#laurent-expansions)
in the conductor. For induced characters, each extra Euler factor
1−χ*(p) exp(−z log p)/p multiplies this row before rounding. For
principal characters start with z ζ(1+z) so the residue participates
in every product.

### Logarithmic derivatives of L-functions

Use `checked_complex_l_log_derivative` for L′(s,χ)/L(s,χ).
For a real character and real argument, `checked_l_log_derivative`
returns a single `Float`. Modulus one gives ζ′(s)/ζ(s).

```rust
use puremp::{Complex, Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let chi = DirichletCharacter::quadratic(5)?;
let one = Float::from_f64(1., 64, Nearest);
let d = chi.checked_l_log_derivative(&one, 100, Nearest)?;
assert_eq!(d.to_f64(), 0.8276794767155049);
let s = Complex::new(one, Float::zero(64));
assert_eq!(chi.checked_complex_l_log_derivative(&s, 100, Nearest)?.re, d);
# Ok::<(), puremp::Error>(())
```

These methods use the sign F′/F. For Re(s) > 1 the prime-power
series for L′/L is −∑ₚ ∑ⱼ χ(p)ʲ log(p) p^(−js), with j ≥ 1.
The exact `DirichletSeries::log_derivative_coefficients` convention
stores the coefficients of **−F′/F** with the log(p) weights removed.
Negate the weighted sum to compare it with these analytic methods.

The primitive value and derivative share their progression sums.
For each missing Euler factor 1−t, where t = χ*(p) p^(−s), induction
adds t log(p)/(1−t). Each vanishing factor contributes 1/s near
zero. A primitive trivial zero adds another simple pole by reflection.
For instance the principal character modulo 30 has a zero of order
three at 0 and its logarithmic derivative has residue three there.

Poles and known zeros give `Error::Domain`. This includes 1 for
principal characters, trivial zeros and zeros introduced by induction
at 0. If an enclosure cannot separate the denominator from zero, or
cannot decide the final rounding within the complex work limits,
the result is `Error::ResourceLimit`.

To compare one shared evaluation with separate value and derivative
calls at 32 extra bits, run

```sh
cargo test --release --no-default-features --features lfunctions --test analytic_log_derivative -- --ignored --nocapture
```

The benchmark checks equality on its inputs before timing. Only the
shared call certifies the final rounding of the quotient.

### Combining local factors

For a real character, `euler_factor(p)` returns the factor with
denominator `1 − χ(p) X`. If p divides the modulus, the factor is one.
For example, combining the local factors of ζ and the beta function
gives the coefficients of the Dedekind zeta function of ℚ(i).

```rust
use puremp::{Int, lfunctions::{DirichletCharacter, dirichlet_coefficients}};

let zeta = DirichletCharacter::principal(1)?;
let beta = DirichletCharacter::quadratic(-4)?;
let a = dirichlet_coefficients(10, |p| {
    zeta.euler_factor(p)?.direct_sum(&beta.euler_factor(p)?)
})?;
assert_eq!(a, [1, 1, 0, 1, 2, 0, 0, 1, 1, 2].map(Int::from));
# Ok::<(), puremp::Error>(())
```

### Supplying exact roots of unity

For `from_exponents(q, r, table)`, the entry at index a gives χ(a).
Use `None` for zero and `Some(e)` for exp(2πi e/r). Entries must vanish
exactly on nonunits. Construction checks complete multiplicativity and
reduces the common order of the roots to the smallest possible value.
The character below takes values 0, 1, i, −i, −1 on residues 0 through 4.

```rust
use puremp::{Complex, Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let values = [None, Some(0), Some(1), Some(3), Some(2)];
let chi = DirichletCharacter::from_exponents(5, 4, &values)?;
assert_eq!(chi.exponent(7), Some(1));
let i = Complex::new(Float::zero(80), Float::from_f64(1., 80, Nearest));
assert_eq!(chi.checked_value(7, 80, Nearest)?, i);
assert_eq!(chi.pow(2), DirichletCharacter::quadratic(5)?);
assert_eq!(chi.checked_mul(&chi.conjugate())?, DirichletCharacter::principal(5)?);

let c = chi.l_at_nonpositive_coefficients(0)?;
assert_eq!(c[0].sub(&c[2]), "3/5".parse()?);
assert_eq!(c[1].sub(&c[3]), "1/5".parse()?);
# Ok::<(), puremp::Error>(())
```

Here L(0,χ) = (3 + i)/5. For any character of order r,
`l_at_nonpositive_coefficients(n)` gives the exact rational coefficients
of L(−n,χ) as a sum of powers of exp(2πi/r). The representation can
contain linear dependencies. For example, when r = 4, the real part is
the difference between entries 0 and 2.

### Modulus and conductor

The conductor f is the smallest divisor of q through which the
character on the units factors. Calling `primitive()` gives this
character χ* modulo f. Calling `induce(q)` extends a character to a
multiple of its modulus, setting the values at all new nonunits to zero.
Products use the least common multiple of the two moduli.

```rust
use puremp::lfunctions::DirichletCharacter;

let chi = DirichletCharacter::quadratic(-12)?;
assert_eq!(chi.conductor(), 3);
assert_eq!(chi.real_value(2)?, 0);
assert_eq!(chi.primitive().real_value(2)?, -1);
assert_eq!(chi.primitive().induce(12)?, chi);
# Ok::<(), puremp::Error>(())
```

### Character families and orthogonality

`CharacterFamily::all(q)` includes all characters modulo q.
`primitive(q)` selects those of conductor q and `of_conductor(q, f)`
selects those of conductor f dividing q. All three constructors accept
moduli from 1 through 65,536. Modulus one has one even primitive
character. A conductor congruent to 2 modulo 4 gives an empty family.

`orthogonality(a, b)` computes the exact integer
∑χ χ(a) conjugate(χ(b)) over the family. Its value at (1, 1)
is the number of characters. The parity variants return the even
part first and the odd part second, matching `DirichletCharacter::parity`.

```rust
use puremp::lfunctions::CharacterFamily;

let family = CharacterFamily::of_conductor(15, 5)?;
assert_eq!(family.count(), 3);
assert_eq!(family.counts_by_parity(), [1, 2]);
assert_eq!(family.orthogonality(1, 11), 3);
assert_eq!(family.orthogonality(1, 6), 0); // 6 is a nonunit modulo 15
assert_eq!(family.orthogonality_by_parity(1, 4), [1, -2]);
# Ok::<(), puremp::Error>(())
```

Both arguments must be units modulo q for a nonzero sum. On units
the unrestricted sum is φ(q) when q divides a−b, and zero otherwise.
Möbius inversion over conductors gives the restricted sum

```text
K(a,b) = ∑_{d|f, d|(a−b)} μ(f/d) φ(d).
```

At most six distinct primes divide f, so the family stores at most
64 pairs of divisors and signed weights. The even and odd sums are
(K(a,b) ± K(a,−b))/2.

### Exact second moments of twists

For a `DirichletSeries` with integer coefficients a(m), the unnormalized
second moment of a family is ∑χ |∑_{m≤n} a(m) χ(m)|². For example,
the three primitive characters modulo 5 yield 1+i, 0 and 1−i when
a(1) = a(2) = 1. The two nonzero sums come from odd characters.

```rust
use puremp::{Int, lfunctions::{CharacterFamily, DirichletSeries}};

let family = CharacterFamily::primitive(5)?;
let a = DirichletSeries::zeta(2)?;
assert_eq!(family.twisted_second_moment(&a, 2)?, Int::from(4));
assert_eq!(family.twisted_second_moment_by_parity(&a, 2)?,
           [Int::ZERO, Int::from(4)]);
# Ok::<(), puremp::Error>(())
```

First discard indices that are nonunits modulo q. Group the remaining
coefficients by residue modulo f, with f = q for an unrestricted family.
For each divisor d in the orthogonality formula, sum these groups into
classes Aᵣ modulo d. If d > 2, each unit r pairs with a distinct −r.
The even and odd contributions per pair are

```text
weight(d) (Aᵣ ± A₋ᵣ)² / 2.
```

For d = 1 or 2 the sole unit class contributes only to the even part,
with its full weight. An empty family or an empty prefix gives zero.
A prefix beyond the series bound gives `Error::Domain`.

There are at most 64 divisor weights. The two residue tables each
have at most q entries and at most the total limb count of the input.
Accumulations allow 2²⁵ units of work in 64-bit limbs. Addition costs
the larger operand length, and multiplication costs the product of
the lengths. A fused addition uses the sum of the factor lengths as an
upper bound on the product length. Exceeding the work limit gives
`Error::ResourceLimit`.

For 65,536 coefficients and primitive characters modulo 360,
the two moments took 140 µs together in a local release build.
Computing each twist and its squared absolute value separately
took 4.26 ms. To repeat the comparison, run

```sh
cargo test --release --no-default-features --features lfunctions --test character_family moment_timings -- --ignored --nocapture
```

In Python, `len(family)` gives the number of characters. The
orthogonality methods reduce signed integers modulo q. Parity
pairs are tuples, with `puremp.Int` entries for the second moments.

```python
from puremp import CharacterFamily, DirichletSeries

family = CharacterFamily.of_conductor(15, 5)
assert len(family) == 3
assert family.orthogonality_by_parity(1, -1) == (1, -2)
a = DirichletSeries.zeta(3)
assert family.twisted_second_moment_by_parity(a, 3) == (0, 4)
```

### Partial sums

For a nonnegative `Int` endpoint N, the sum is χ(1) + ⋯ + χ(N).
For real characters, `summatory` gives the exact integer. For every
character, `summatory_coefficients` counts each nonzero character value,
indexed by its exponent, and `checked_summatory` rounds both components
of the sum. At N = 0 every count and the sum are zero.

```rust
use puremp::{Int, Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let end = Int::from(12);
let beta = DirichletCharacter::quadratic(-4)?;
assert_eq!(beta.summatory(&end)?, Int::ZERO);

let values = [None, Some(0), Some(1), Some(3), Some(2)];
let chi = DirichletCharacter::from_exponents(5, 4, &values)?;
assert_eq!(chi.summatory_coefficients(&end)?, [3, 3, 2, 2].map(Int::from));
let sum = chi.checked_summatory(&end, 80, Nearest)?;
assert_eq!(sum.re, Float::from_f64(1., 80, Nearest));
assert_eq!(sum.im, sum.re);
# Ok::<(), puremp::Error>(())
```

A complete period contributes φ(q)/r copies of each root of order
dividing r. These counts are retained in the coefficient vector, even
when the period sums to zero. After division by q the implementation
scans the shorter of the remaining prefix and its complementary suffix.
For a nonprincipal character, computing the sum itself requires only
N modulo q. The coefficient vector is limited to 2²² 64-bit limbs
across all entries. Rounded sums allow 1 through 8160 bits and use the
same certification as Gauss and Jacobi sums.

### Power sums

`power_sum(&n, k)` computes the exact integer ∑ χ(a) aᵏ for a real
character over 1 ≤ a ≤ N. For any character of order r,
`power_sum_coefficients(&n, k)` groups the powers by exponent, so
entry j is the coefficient of exp(2πi j/r). Both methods accept
nonnegative `Int` endpoints. Setting k = 0 gives `summatory` and
`summatory_coefficients` with their original limits.

```rust
use puremp::{Int, lfunctions::DirichletCharacter};

let n = Int::from(12);
let beta = DirichletCharacter::quadratic(-4)?;
assert_eq!(beta.power_sum(&n, 2)?, Int::from(-72));

let values = [None, Some(0), Some(1), Some(3), Some(2)];
let chi = DirichletCharacter::from_exponents(5, 4, &values)?;
let c = chi.power_sum_coefficients(&n, 2)?;
assert_eq!(c, [158, 197, 97, 73].map(Int::from));  // 61 + 124i
# Ok::<(), puremp::Error>(())
```

Python accepts an integer endpoint and returns an `Int` or a tuple of
`Int` values in the same order.

```python
from puremp import DirichletCharacter

beta = DirichletCharacter.quadratic(-4)
n = 10**100
assert beta.power_sum(n, 2) == -(n*n // 2)
chi = DirichletCharacter.from_exponents(5, 4, [None, 0, 1, 3, 2])
assert chi.power_sum_coefficients(12, 2) == (158, 197, 97, 73)
```

Write N = qL + s with 0 ≤ s < q. A residue a contributes
`T_L(a) = ∑ (a + qt)^k` over 0 ≤ t < L, with one extra term for
a ≤ s. The implementation constructs both period polynomials from
the same table of integer power sums. It scans at most one period
for large N. For low degrees it can sum small powers of the residues
before multiplying by large coefficients. For a few progressions of
high degree it uses the Bernoulli polynomial from
`l_at_nonpositive_coefficients` to telescope each progression instead.

For k > 0 write m = k + 1, b = 1 + bit length of N and w = ⌈mb/64⌉.
Exceeding these bounds returns `Error::ResourceLimit`.

- k ≤ 512, mb ≤ 2¹⁸ and min(N, q) m² ≤ 2²⁵.
- The output estimate min(N, r) w is at most 2²² 64-bit limbs.
- For k ≥ 2, q > 1 and N > max(q, 4m), the work estimate
  `m w min(q ⌈b/64⌉, m + h)` is at most 2²⁷. Here h = q, or h = 2r
  when k ≤ 7, 8r ≤ q and m(b−1) > 128.

To compare with explicit summation at N = 65,536 and time the same
characters at N = 10¹⁰⁰ + 123, run

```sh
cargo test --release --no-default-features --features lfunctions \
  --test character_powers power_sum_timings -- --ignored --nocapture
```

### Finite sums and root numbers

The additive character uses the positive sign. For a character χ
modulo q, `checked_gauss_sum_at(k, p, mode)` returns the sum

```text
τₖ(χ) = ∑ χ(a) exp(2πi k a/q),     0 ≤ a < q.
```

Use `checked_gauss_sum` for k = 1. The frequency can be negative or
share a factor with q. For example, inducing the character modulo 4
to modulus 8 removes the frequency-one term. At frequency two, both
copies of the shorter period contribute.

```rust
use puremp::{Complex, Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let chi = DirichletCharacter::quadratic(-4)?.induce(8)?;
let zero = Float::zero(64);
assert_eq!(chi.checked_gauss_sum(64, Nearest)?, Complex::new(zero.clone(), zero.clone()));
let twice = chi.checked_gauss_sum_at(2, 64, Nearest)?;
assert_eq!(twice, Complex::new(zero, Float::from_f64(4., 64, Nearest)));
# Ok::<(), puremp::Error>(())
```

For primitive χ of parity a, `checked_root_number` returns
`τ₁(χ) / (iᵃ √q)`. This is the multiplier ε in
`Λ(s,χ) = ε Λ(1−s,conj(χ))`. A primitive real character has ε = 1.
For an imprimitive character call `primitive()` before asking for the
root number. Its extra Euler factors enter the completed L-function
separately.

The Chinese remainder theorem splits a primitive character into
characters χₕ at the prime powers h dividing q with gcd(h, q/h) = 1.
Its Gauss sum is the product of χₕ(q/h) τ₁(χₕ) over those factors.
For real χₕ the local sum is exactly i raised to the local parity
times √h. Only the nonreal factors need numerical summation.
The functional equation uses the same product for reflection.

The Jacobi sum `J(χ,ψ) = ∑ χ(a) ψ(1−a)` uses two characters with the
same modulus. The coefficient vector records the number of summands
for each power of the common root of unity. Its order is the least
common multiple of the two character orders.

```rust
use puremp::{Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let values = [None, Some(0), Some(1), Some(3), Some(2)];
let chi = DirichletCharacter::from_exponents(5, 4, &values)?;
assert_eq!(chi.jacobi_sum_coefficients(&chi)?, [0, 0, 1, 2]);
let j = chi.checked_jacobi_sum(&chi, 64, Nearest)?;
assert_eq!(j.re, Float::from_f64(-1., 64, Nearest));
assert_eq!(j.im, Float::from_f64(-2., 64, Nearest));
# Ok::<(), puremp::Error>(())
```

The numerical methods round each component once in the requested
mode. Zero components are positive. To resolve cancellation and
rounding ties, the implementation can test each component for
rationality using exact traces of roots of unity. The trace of a
root is a Ramanujan sum, evaluated by grouping exponents modulo
divisors of the common order. This takes space linear in q.
The precision must be positive and at most 8160 bits, reserving
at least 32 guard bits. Ambiguous rounding at the working limit returns
`Error::ResourceLimit`.

### Hardy Z on the critical line

For a primitive character of parity a, take the continuous phase

```text
θ(t) = Im log Γ((1/2 + a + it)/2) + (t/2) log(q/π) − Arg ε(χ)/2
Z(t) = exp(i θ(t)) L(1/2 + it, χ).
```

The logarithm of Γ is real on the positive axis and −π < Arg ε ≤ π.
The functional equation makes Z real even when χ takes complex values.
In that case Z need not be even. The derivative is
−Im(exp(iθ) L′), since the remaining term iθ′Z is purely imaginary.
The sign and zeros of Z can therefore be studied with real arithmetic.

```rust
use puremp::{Float, RoundingMode::Nearest};
use puremp::lfunctions::{DirichletCharacter, DirichletHardyPlan};

let beta = DirichletCharacter::quadratic(-4)?;
let plan = DirichletHardyPlan::new(&beta, 96)?;
let height = |x| Float::from_f64(x, 53, Nearest);
let (z, slope) = plan.checked_value_and_derivative(&height(6.), Nearest)?;
assert!(z > height(0.) && slope < height(0.));
assert!(plan.checked_value(&height(6.1), Nearest)? < height(0.));
# Ok::<(), puremp::Error>(())
```

For one evaluation use `chi.checked_hardy_z(t, p, mode)`,
`checked_hardy_z_derivative` or `checked_hardy_z_and_derivative`.
The plan caches the conductor and root-number terms and exposes
`checked_theta` and `checked_theta_derivative`. The paired method
shares both the rotation and the progression sums. For q = 1 this
agrees with [the Riemann zeta functions](complex_zeta.md).
All four quantities support |t| ≤ 65536 with 8192 working bits including
guards. An imprimitive character gives `Error::Domain`. Calling
`primitive()` first selects the inducing L-function.

With `interval` enabled, a sign change gives a bracket for
`hardy_z_zero`. To find all zeros on a closed line segment, including
two crossings between endpoints of the same sign, use `hardy_z_zeros`.

```rust
# #[cfg(feature = "interval")] {
use puremp::{Float, Interval, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let beta = DirichletCharacter::quadratic(-4)?;
let f = |x| Float::from_f64(x, 96, Nearest);
let t = Interval::new(f(0.), f(16.), 96);
let zeros = beta.hardy_z_zeros(&t, &f(1e-18), 1024)?;
assert_eq!(zeros.len(), 3);
assert!(zeros[0].lower() > &f(6.) && zeros[0].upper() < &f(6.1));
# }
# Ok::<(), puremp::Error>(())
```

On success each returned interval contains exactly one simple zero.
The search excludes zeros on the rest of that segment. It does not
count zeros off the critical line. If the budget runs out, the search
returns an error without a partial list.

The methods `checked_hardy_z_interval` and
`checked_hardy_z_derivative_interval` use the same bounds as the
search. For primitive χ with q > 1, summing Euler–Maclaurin expansions
over the residue classes cancels the integral term. The implementation
bounds the remaining finite sums, boundary terms and integral remainder
through two height derivatives. It caches those bounds on dyadic
height ranges during subdivision. Only real characters use even symmetry.

To count zeros in the entire critical strip, including any off the line,
call `chi.critical_strip_zero_count(&t, budget)`. This independent check
takes the change of argument of the completed L-function around the
rectangle. It shares the contour algorithm described in
[the zeta zero count](explicit_formula.md#counting-the-whole-critical-strip).
For a nonprincipal primitive character, periodic partial sums bounded
by q give the fourth-derivative estimate used by interpolation. A
successful count certifies that the horizontal boundaries are zero-free.

```rust
# #[cfg(feature = "interval")] {
use puremp::{Float, Interval, RoundingMode::Nearest, lfunctions::DirichletCharacter};
let f = |x| Float::from_f64(x, 80, Nearest);
let beta = DirichletCharacter::quadratic(-4)?;
let t = Interval::new(f(0.), f(16.), 80);
let all = beta.critical_strip_zero_count(&t, 512)?;
let on_line = beta.hardy_z_zeros(&t, &f(1e-15), 1024)?;
assert_eq!(all, on_line.len());
# }
# Ok::<(), puremp::Error>(())
```

For a nonreal character the counts at positive and negative heights
can differ. For the quartic character modulo 5 with χ(2) = i, the
strip count between 0 and 1024 is 929. Between −1024 and 0 it is 930.

### How rounding is certified

For a real character, `checked_l(s, p, mode)` evaluates the analytic
continuation of ∑ χ(n) n⁻ˢ, starting at n = 1. It rejects the pole at
s = 1 for the principal character. For every other character, the
residues of the poles at 1 cancel and the finite parts suffice.

At nonpositive integers it uses the exact Bernoulli polynomial formula

```text
L(−n,χ) = −qⁿ/(n+1) ∑_{a=1}^q χ(a) B_{n+1}(a/q).
```

The exact computation supports 0 ≤ n ≤ 512 and q (n+1)² ≤ 2²⁵.
At s = 1 the real implementation uses the
[quadratic zeta residue formulas](quadratic_zeta.md#values-and-the-pole-at-one)
for the primitive character. These avoid the progression term limit.
At other arguments, the implementation evaluates the primitive
character by Euler–Maclaurin summation on arithmetic progressions, or
by Riemann zeta for conductor one. It then multiplies by
`1 − χ*(p) p^(−s)` for each prime p dividing q but absent from f.
When χ*(p) = 1 and |s| ≤ 1/64, evaluating the factor as
`−expm1(−s ln p)` retains its relative accuracy near the zero.
Outward rounding and a bound on the periodic Bernoulli remainder
give an enclosure. The function returns a value only if both endpoints
agree after rounding in the requested mode.

The numerical path supports |s| ≤ 256, up to 8192 working bits
including guard bits, and at most 2¹⁹ progression terms per attempt.
Large conductors, extreme exponents and unresolved rounding can return
`Error::ResourceLimit`. For nonreal characters or arguments use
`checked_complex_l`.

### Timing exact values

The Bernoulli sums pair residues a and q−a using the reflection law
for Bernoulli polynomials. For L(−n, χ) through n = 5, polynomials in
a(q−a) with an extra factor q−2a in odd degree allow each group to
accumulate in a signed 64-bit or 128-bit integer. At higher degrees,
after the leading two terms the remaining powers differ by two, so
evaluation uses Horner's rule in a² with one common denominator.
The benchmark separates construction of character
tables from evaluation on previously constructed characters. It includes
a Gauss sum and two partial sums for a character with one quartic
and one quadratic factor.

```sh
cargo test --release --no-default-features --features lfunctions \
  --test dirichlet_l character_benchmarks -- --ignored --nocapture
```

### Calling from C

Build with the `ffi` feature and include `puremp.h`. Each character owns
a copy of its table. Use `SIZE_MAX` for zero entries. The real and complex
L-function calls borrow their inputs and return independently owned values.

```c
#include "puremp.h"

PurempComplex *quartic_l(const PurempComplex *s) {
    const size_t table[] = { SIZE_MAX, 0, 1, 3, 2 };
    PurempCharacter *chi = puremp_character_from_exponents(5, 4, table);
    if (!chi) return NULL;
    PurempComplex *value = puremp_character_complex_l(chi, s, 128, 0);
    puremp_character_free(chi);
    return value;  /* Caller frees a non-null result with puremp_complex_free. */
}
```

For an exact result, `puremp_character_l_at_nonpositive_coefficients`,
`puremp_character_power_sum_coefficients`,
`puremp_character_summatory_coefficients` and
`puremp_character_jacobi_sum_coefficients` return a one-row
`PurempMatrix`. Read a coefficient with `puremp_matrix_get(m, 0, j)`,
free the returned rational with `puremp_rat_free`, and release the row
with `puremp_matrix_free`. The [C tests](https://github.com/KarpelesLab/puremp/blob/master/tests/ffi_lfunctions.c)
show the exact and numerical APIs together.
