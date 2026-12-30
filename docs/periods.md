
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

### Relations for an arbitrary rational cusp form

Fix a positive even weight k ≤ 128 and let d be the dimension of the
level-one cusp space Sₖ. The table from `HeckePeriodRelations::new(k)`
works for every rational f in this space. For each critical integer
s, set r = 1 for odd s and r = 2 for even s. Then

```text
Λ(f,s) = ∑_{j=0}^{d−1} c(s,j) Λ(T₂ʲ f,r).
```

The rational coefficients form row s−1 of `matrix()`. The method
`coefficients(s)` returns this row. The powers denote repeated
application of T₂, with T₂⁰ the identity. This statement allows
vanishing periods and makes no assumption that the periods of
different forms are linearly independent. In dimension one the
single column recovers the two families of ratios above.

For example, Δ² has weight 24 and the associated cusp space has
dimension two. Its first Fourier coefficient is zero and the first
coefficient of T₂Δ² is one, so Δ² fails the eigenform test. Here the
middle critical value can be recovered from the second periods of
Δ² and T₂Δ².

```rust
use puremp::{Rational, RoundingMode::Nearest};
use puremp::lfunctions::{HeckePeriodRelations, ModularFormBasis};

let table = HeckePeriodRelations::new(24)?;
let row = table.coefficients(12).unwrap();
assert_eq!(row[0], "371437/2511648000".parse::<Rational>()?);
assert_eq!(row[1], "847/60279552000".parse::<Rational>()?);
let basis = ModularFormBasis::new(24, 2)?;
let f = basis.cusp_form(&basis.forms()[2])?;
let g = table.reference_form(&f, 12)?;
assert_eq!(f.checked_completed_l(12, 100, Nearest)?,
           g.checked_completed_l(2, 100, Nearest)?);
# Ok::<(), puremp::Error>(())
```

#### Proof and rank checks

Write A for the matrix of T₂ restricted to Sₖ and χ(X) = det(XI−A).
Compute the full Hecke matrix in the triangular basis through at
least q^(2d), check that the images of cusp forms have zero constant
term and take the d × d cusp block. The method `t2_matrix()` returns
this integral matrix. Integrality follows from the unit triangular
Fourier coefficients and the formula for T₂.

Fix one parity of s. Write v(f) for the vector of Λ(f,s) in increasing
order, and K for the matrix whose columns are the corresponding Manin
kernel basis. Then v(f) = Kx for some real vector x. The split-path
calculation above for T₂, before subtracting λ Cⱼ, gives an integer
matrix H with v(T₂ f) = H v(f). In the row j = s−1 keep columns t with
the same parity as j and multiply each coefficient of Cₜ by
(−1)^(⌊j/2⌋+⌊t/2⌋). The other columns contribute only to the orthogonal
real or imaginary component. Iterating this identity on cusp forms
gives v(T₂ʲ f) = Hʲ v(f).

Let e select the first coordinate. Make a matrix B with rows e Hʲ K
for j = 0 through d−1. For odd s append one more row e χ(H) K.
That extra row applied to x gives zero, because χ(A) = 0 by
Cayley–Hamilton and periods are linear in the form. Hence Bx is the
vector of reference periods in the formula, with one trailing zero
for odd s. The code checks that K has d columns for even s and d+1
for odd s, then verifies that B is invertible over the rationals.
Consequently v(f) = K B⁻¹(Bx), and the first d columns of K B⁻¹
give the claimed coefficients. This argument uses only actual
cusp-form periods in the Hecke identities. It needs no hypothesis
about simple eigenvalues or the action on extra kernel solutions.

When d = 0 the sole cusp form is zero and the table has k−1 rows and
no columns. For d > 0 any failed dimension, integrality or
invertibility check gives `Error::Domain`. All supported weights pass
the exact checks. The constructor also rejects zero or odd weight,
and weights above 128 exceed its resource limit.

The method `reference_form(&f, s)` evaluates the polynomial with
coefficients c(s,j) on T₂ applied to f by Horner's rule. The returned
form g satisfies Λ(g,r) = Λ(f,s). The weight must agree, s must be
critical and the input coordinates of f have the same 65,536-bit
budget as the critical L-value methods. Numerical evaluation of g
has its own coordinate and precision checks.

The test suite compares all ratios for one-dimensional cusp spaces,
checks arbitrary linear combinations against certified Mellin
integrals and verifies Δ² independently by direct quadrature.
To repeat the exact rank and reflection checks at every supported
weight, run

```sh
cargo test --release --no-default-features --features lfunctions --test critical_periods -- all_hecke_period_systems --ignored
```
