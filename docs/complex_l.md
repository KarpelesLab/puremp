
## Complex L-values and completed functions

Use `DirichletCharacter::checked_complex_l` when the argument or the
character takes nonreal values. Each component of the result rounds
independently to the requested precision. For arbitrary periodic
coefficients in the Gaussian rationals, use [`PeriodicDirichletSeries`].

```rust
use puremp::{Complex, Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let chi = DirichletCharacter::from_exponents(5, 4,
    &[None, Some(0), Some(1), Some(3), Some(2)])?;
let s = Complex::new(Float::from_f64(2., 80, Nearest),
                     Float::from_f64(1.25, 80, Nearest));
let value = chi.checked_complex_l(&s, 120, Nearest)?;
assert_eq!(value.conj(), chi.conjugate().checked_complex_l(&s.conj(), 120, Nearest)?);
# Ok::<(), puremp::Error>(())
```

The archimedean factors and completions follow these conventions.

| Function | Value |
|---|---|
| `checked_gamma_r` | Γℝ(s) = π^(−s/2) Γ(s/2) |
| `checked_gamma_c` | Γℂ(s) = 2 (2π)^(−s) Γ(s) |
| `checked_completed_zeta` | Λ(s) = Γℝ(s) ζ(s) |
| `chi.checked_completed_l` | Λ(s,χ) = q^((s+a)/2) Γℝ(s+a) L(s,χ) |

Here q is the modulus and a is the parity, 0 for even and 1 for odd
characters. The zeta completion has poles at 0 and 1. At a trivial
zero, the completed value can be finite even though the gamma factor
alone has a pole.

```rust
use puremp::{Complex, Float, RoundingMode::Nearest, lfunctions::checked_completed_zeta};

let z = |x| Complex::new(Float::from_f64(x, 64, Nearest), Float::zero(64));
let reflected = checked_completed_zeta(&z(-2.), 100, Nearest)?;
assert_eq!(reflected, checked_completed_zeta(&z(3.), 100, Nearest)?);
# Ok::<(), puremp::Error>(())
```

### Derivatives of the gamma factors

`checked_gamma_r_derivative` and `checked_gamma_c_derivative` differentiate
the factors with respect to s. The real factor multiplies Γℝ(s) by
(ψ(s/2) − ln π)/2, and the complex factor multiplies Γℂ(s) by
ψ(s) − ln(2π). Here ψ is the digamma function. Each derivative has
a double pole wherever its gamma factor has a simple pole.

For very small nonzero t at a pole plus it, the real part grows as
1/t² while the imaginary part is only O(t). The evaluation separates
the double pole and uses three Taylor coefficients of the analytic
factor. Cauchy bounds on a circle of radius 1/2 in the gamma argument
control the discarded terms separately in each component.

### Derivatives of completed functions

`checked_completed_zeta_derivative` and
`chi.checked_completed_l_derivative` differentiate the full completion
with respect to s. On the critical line the derivative of a primitive
real character's completion is purely imaginary. At the center it
vanishes exactly. For any primitive character the derivative satisfies
Λ′(s,χ) = −ε(χ) Λ′(1−s,χ̄), with the same root number ε as the value.

```rust
use puremp::{Complex, Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let beta = DirichletCharacter::quadratic(-4)?;
let z = |x| Complex::new(Float::from_f64(x, 60, Nearest), Float::zero(60));
let slope = |x| beta.checked_completed_l_derivative(&z(x), 100, Nearest);
assert!(slope(0.5)?.re.is_zero());
assert_eq!(slope(-3.)?.re, slope(4.)?.re.neg());
# Ok::<(), puremp::Error>(())
```

The same Euler–Maclaurin pass encloses the primitive L-value and
its derivative. The product rule then includes the gamma factor,
the conductor scaling and every additional Euler factor. The calculation
never divides by L or by a vanishing Euler factor. Reflection evaluates
the primitive derivative across the trivial zeros.

At 0 the principal character of modulus q > 1 has a finite completed
derivative. For a prime power q = pᵏ it is
(ln p)(γ − ln(4π q/p))/2. For two distinct primes p and r dividing
q it is −(ln p)(ln r). Three or more distinct primes give zero.
Near 0, pairing one factor with the pole of Λ(1−s) leaves products
of analytic functions. Near the pole at 1, the Laurent coefficients
use the first three Stieltjes constants. Separating the double pole
from the analytic remainder preserves directed rounding even if the
leading term is exactly representable.

### Evaluation and limits

For each residue r modulo the conductor f, Euler–Maclaurin summation
encloses the progression (r + kf)^(−s), k ≥ 0. The algorithm uses the
integer base directly. The periodic Bernoulli polynomial bound gives
an explicit error for the omitted tail. At s = 1 the pole terms cancel
for nonprincipal characters, so the algorithm sums finite parts.
Near 1, the complex L-value and derivative for a principal character
keep the pole separate while applying each missing Euler factor.
This preserves the small imaginary part of L′(1+it) even when the
real part grows like 1/t².

At nonpositive integers, exact Bernoulli polynomial coefficients
precede the evaluation of roots of unity. Cyclic differences of those
coefficients test whether a real or imaginary component is rational.
This resolves exact zeros, midpoints and directed rounding boundaries
for arbitrary character orders, including the factor √q in the
completion of an odd character at 0.

For Re(s) < 1/2 the completion uses the functional equation of the
primitive character at 1−s. Its multiplier is the Gauss sum divided by
i^a √f. For induced characters, the computation restores the factors
1 − χ*(p) p^(−s) for the omitted primes and scales the completion by
(q/f)^((s+a)/2). A principal character at s = 0 has completed value
−ln p for a prime power modulus p^k with k ≥ 1, or zero if at least
two distinct primes divide the modulus. Near 0 the algorithm writes
each vanishing factor as `u exprel(−u)` with u = s ln p. This keeps
the small real component on the imaginary axis and the correct order
of vanishing when several primes divide q.

The complex numerical path supports |Re(s)| ≤ 256 and |Im(s)| ≤ 65536,
up to 8192 working bits including guard bits, and 2¹⁹ progression
terms per refinement. Nonpositive integer sums also require
q (1−s)² ≤ 2²⁵. Real characters at real arguments in
`checked_complex_l` use the real L-value limits, and modulus one
uses the existing Riemann zeta implementation.

Nonfinite arguments, poles and zero output precision give
`Error::Domain`. Extreme exponents, large conductors and inconclusive
rounding within the budget can give `Error::ResourceLimit`. Each
successful numerical evaluation encloses the result until both ends
of each component agree after rounding in the requested mode.
