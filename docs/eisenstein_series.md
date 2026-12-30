
## Normalization and level

For primitive real Dirichlet characters χ₁ and χ₂ of conductors u and v,
require χ₁(−1)χ₂(−1) = (−1)ᵏ and 1 ≤ k ≤ 512. The series has level uv
and character χ₁χ₂. With q = exp(2πiτ) its expansion is

```text
Eₖ(χ₁,χ₂) = a(0) + ∑_{n≥1} a(n) qⁿ,
a(n) = ∑_{d | n} χ₁(n/d) χ₂(d) d^(k−1).
```

The positive coefficients are integers with a(1) = 1. The constant
term at infinity is L(1−k,χ₂)/2 when χ₁ is trivial. At weight one
the series is symmetric in the characters, so it also has constant
L(0,χ₁)/2 when χ₂ is trivial. All other constant terms vanish.
A trivial primitive character has modulus one.

With two trivial characters, the series is ζ(1−k)/2 times
[`QExpansion::eisenstein`], which uses constant term one.
In particular E₂(1,1) = −E₂/24 is quasimodular. This is the only
exception to holomorphic modularity in the family.

```rust
use puremp::{Int, Rational, lfunctions::{DirichletCharacter, EisensteinSeries, QExpansion}};

let one = DirichletCharacter::principal(1)?;
let chi = DirichletCharacter::quadratic(-4)?;
let f = EisensteinSeries::new(1, &one, &chi)?;
assert_eq!(f.level(), 4);
assert_eq!(f.constant_term()?, Rational::new(Int::ONE, Int::from(4)));
assert_eq!(f.coefficient(5)?, Rational::from(2));
assert_eq!(f.coefficient(7)?, Rational::ZERO);
let theta_squared = f.q_expansion(100)?.scale(&Rational::from(4))?;
assert_eq!(theta_squared, QExpansion::theta_series(2, 100)?);
# Ok::<(), puremp::Error>(())
```

Here 4E₁(1,χ₋₄) = (∑_{m∈ℤ} q^(m²))². For example, 5 has eight
ordered representations as a sum of two squares with signs.

## Local factors and coefficient tables

The Dirichlet series of the positive coefficients factors as
L(s,χ₁)L(s−k+1,χ₂). For a prime p, put α = χ₁(p) and β = χ₂(p)p^(k−1).
The local denominator is (1−αX)(1−βX) with X = p^(−s).
A prime dividing one conductor drops that character's parameter.
A prime dividing both gives denominator one.

```rust
use puremp::{Int, lfunctions::{DirichletCharacter, EisensteinSeries}};

let chi = DirichletCharacter::quadratic(5)?;
let one = DirichletCharacter::principal(1)?;
let f = EisensteinSeries::new(2, &one, &chi)?;
assert!(!f.is_quasimodular());
assert_eq!(f.euler_factor(2)?.polynomial().coeffs(), [1, 1, -2].map(Int::from));
assert_eq!(f.euler_factor(5)?.polynomial().coeffs(), [1, -1].map(Int::from));
assert_eq!(f.q_expansion(40)?.to_dirichlet_series()?, f.coefficients(40)?);
# Ok::<(), puremp::Error>(())
```

The table uses one prime divisor p of each composite n = pm and the
recurrence a(pm) = (α+β)a(m) − αβ a(m/p), omitting the last term when
p does not divide m. Each composite needs at most two products after
sieving. Small tables use signed 128-bit arithmetic whenever the divisor
bound 6(⌊√N⌋+1) N^(k−1) fits. Other tables use arbitrary precision.

Use `coefficients(N)` for the positive coefficients through N ≤ 2²⁰
and `q_expansion(N)` to include the constant through N ≤ 65,536.
The total limit is 2²² limbs per output. A nonzero constant requires
the other character's conductor times k² to be at most 2²⁵, the
limit of the generalized Bernoulli calculation. Positive coefficients
and local factors remain available independently.

For an isolated coefficient use `coefficient(n)`. Indices may exceed the
table limits. After removing all factors up to 65,536, the cofactor
must be one or a prime accepted by [`Int::is_prime_bpsw`]. The calculation
multiplies the corresponding prime-power coefficients of the local factors.
