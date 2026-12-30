
## Exact critical ratios

The completed critical values of a rational level-one cusp form
satisfy explicit integral linear equations. When the form is a
T₂ eigenform and the equations determine each parity up to scale,
`critical_periods()` gives exact rational ratios. For example, the
discriminant has Λ(Δ,3)/Λ(Δ,1) = 691/1620.

```rust
use puremp::{Rational, lfunctions::LevelOneCuspForm};

let periods = LevelOneCuspForm::discriminant().critical_periods()?;
assert_eq!(periods.ratio(3), Some(&"691/1620".parse::<Rational>()?));
assert_eq!(periods.quotient(3, 5)?, "14/9".parse()?);
assert_eq!(periods.scaled_l_quotient(4, 6)?, Rational::from(25));
# Ok::<(), puremp::Error>(())
```

The normalization uses the completed values
Λ(f,s) = (2π)^(−s) (s−1)! L(f,s). For odd s, `ratio(s)` divides
by Λ(f,1). For even s it divides by Λ(f,2). The method
`quotient(s,t)` returns Λ(f,s)/Λ(f,t). Multiplying this quotient
by (t−1)!/(s−1)! gives `scaled_l_quotient(s,t)`, which equals
L(f,s)/((2π)^(s−t) L(f,t)). Both arguments must be critical and
of the same parity, with nonzero denominator.

### Manin equations

Let k be the weight, w = k−2, and set

```text
Cⱼ = ∫₀^{i∞} zʲ f(z) dz = i^(j+1) Λ(f,j+1),    0 ≤ j ≤ w.
```

These integrals converge at the cusps. Substituting z = −1/u
gives Cⱼ = (−1)^(j+1) C_{w−j}. Split the path at 1 and use
z = u/(u+1) on the first segment and z = u+1 on the second.
The weight-k transformation on the first segment contributes
(u+1)ᵏ and the differential contributes (u+1)⁻². Expanding both
integrands gives the second family of equations

```text
Cⱼ = ∑_{t=j}^w binom(w−j,t−j) Cₜ + ∑_{t=0}^j binom(j,t) Cₜ.
```

Since f has real coefficients, Cₜ is imaginary for even t and real
for odd t. Separating these parts and removing the common factors
i and −1 respectively leaves the signs (−1)^⌊t/2⌋.

The integer matrices from `ManinRelations::new(k)` have columns
ordered by increasing critical integer s = t+1. `odd()` uses
1, 3, …, k−1 and `even()` uses 2, 4, …, k−2. Each matrix starts
with one reflection equation per column. The following k−1 rows
give the split-path equations, including any redundant rows.
The kernel methods return bases over the rationals, computed by
fraction-free elimination and exact back substitution.

```rust
use puremp::lfunctions::ManinRelations;

let system = ManinRelations::new(12)?;
assert_eq!(system.odd().cols(), 6);
assert_eq!(system.odd_kernel().len(), 2);
assert_eq!(system.even().cols(), 5);
assert_eq!(system.even_kernel().len(), 1);
# Ok::<(), puremp::Error>(())
```

The equations are necessary for any cusp form, even a sum of
eigenforms. Their kernels can contain extra solutions. For instance,
the odd-index system in weight 12 also permits a solution supported
only at the two endpoints.

### Isolating the eigenform

For `critical_periods()`, the code first checks T₂ f = λ f by exact
q-expansion arithmetic. Both sides lie in the specified level-one
space, so equality through the largest leading exponent in the
triangular basis suffices. The basis has integral coefficients and
leading coefficients one. Thus T₂ has an integral matrix in this
basis and a rational eigenvalue is integral.

The level-one Fourier normalization gives

```text
T₂ f(z) = 2^(k−1) f(2z) + (f(z/2) + f((z+1)/2))/2.
```

In the integral defining Cⱼ the first two terms contribute
(2^(w−j)+2ʲ) Cⱼ. The last gives the integral of (2u−1)ʲ f(u)
from 1/2 to i∞. Split it through 0. For the reversed path from
0 to 1/2 substitute u = v/(2v+1). This yields the additional
equations

```text
0 = (2^(w−j) + 2ʲ − λ) Cⱼ
  + ∑_{t=0}^j binom(j,t) 2ᵗ (−1)^(j−t) Cₜ
  − (−1)ʲ ∑_{t=0}^{w−j} binom(w−j,t) 2ᵗ Cₜ.
```

The augmented kernels must each have dimension one. Their first
entries must be nonzero. The code also certifies that Λ(f,1)
and Λ(f,2) are nonzero using the bounded Mellin integrals. The
ratios themselves are computed entirely from the exact rational
kernels. No rational approximation of a numerical value is used.

### Period polynomials and limits

For the polynomial P(X) = ∫₀^{i∞} f(z)(z−X)ʷ dz, the methods
`even_polynomial()` and `odd_polynomial()` return the two rational
polynomials A and B in

```text
P(X) = i Λ(f,1) A(X) + Λ(f,2) B(X).
```

A contains the even powers and B the odd powers. The coefficient
at degree w−j in the corresponding polynomial is
(−1)^⌊j/2⌋ binom(w,j) times `ratio(j+1)`.

The weight must be positive, even and at most 128. The weight-two
systems have trivial kernels. A zero form, a form failing the T₂
test, an ambiguous augmented kernel, or an invalid quotient gives
`Error::Domain`. Larger weights or an exhausted certification
budget give `Error::ResourceLimit`. The general Manin systems
remain available for forms failing the eigenform test.
