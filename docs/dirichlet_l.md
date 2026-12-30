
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
At other arguments, the implementation evaluates the primitive
character by Euler–Maclaurin summation on arithmetic progressions, or
by Riemann zeta for conductor one. It then multiplies by
`1 − χ*(p) p^(−s)` for each prime p dividing q but absent from f.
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
for Bernoulli polynomials. After the leading two terms the remaining
powers differ by two, so evaluation uses Horner's rule in a² with one
common denominator. The benchmark separates construction of character
tables from evaluation on previously constructed characters.

```sh
cargo test --release --no-default-features --features lfunctions \
  --test dirichlet_l character_benchmarks -- --ignored --nocapture
```
