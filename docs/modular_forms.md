
## Classical modular forms

Use `puremp::lfunctions::QExpansion` with the `lfunctions` feature.
For q = exp(2πiτ), an expansion records consecutive rational
coefficients of qⁿ. All constructor bounds are inclusive. The exponent
can be negative, as for the pole of the classical j-invariant.

### Eisenstein series and the discriminant

For a positive even weight k, `eisenstein(k, N)` computes the expansion

```text
Eₖ(q) = 1 − (2k/Bₖ) ∑_{n≥1} σ_{k−1}(n) qⁿ
```

through qᴺ. Here Bₖ is the Bernoulli number and σⱼ(n) is the sum of
jth powers of the divisors of n. The normalization gives constant
coefficient one. The weight-two series E₂ is quasimodular. Higher
weights can have nonintegral coefficients, such as 65520/691 for
the linear term of E₁₂.

The weight-12 cusp form Δ has two useful expressions,
`(E₄³ − E₆²)/1728` and `q ∏ (1 − qᵐ)²⁴`. The constructor uses the
product. The example checks the polynomial identity independently.

```rust
use puremp::{Rational, lfunctions::QExpansion};

let e4 = QExpansion::eisenstein(4, 80)?;
let e6 = QExpansion::eisenstein(6, 80)?;
let e4_cube = e4.mul(&e4)?.mul(&e4)?;
let delta = QExpansion::discriminant(80)?;
assert_eq!(e4_cube.sub(&e6.mul(&e6)?)?, delta.scale(&Rational::from(1728))?);
assert_eq!(delta.coefficient(3), Some(&Rational::from(252)));
# Ok::<(), puremp::Error>(())
```

For Δ the positive-index coefficients are Ramanujan's τ(n).
`to_dirichlet_series()` extracts integral coefficients from q¹ onward,
discarding the constant term and all negative powers. To get just
the τ table, call `DirichletSeries::ramanujan_tau` directly.

```rust
use puremp::{Int, lfunctions::{DirichletSeries, QExpansion}};

let tau = DirichletSeries::ramanujan_tau(100)?;
assert_eq!(tau.coefficient(2), Some(&Int::from(-24)));
assert!(tau.is_multiplicative());
assert_eq!(QExpansion::discriminant(100)?.to_dirichlet_series()?, tau);
# Ok::<(), puremp::Error>(())
```

### Laurent coefficients and precision

`first_exponent()` and `through()` specify the first and last stored
exponents. `coefficient(n)` returns `None` outside that range. In
arithmetic, terms before the stored range are zero. Terms after the
range are unknown. Addition and subtraction retain terms through the
smaller upper bound. In a product, multiplying by a pole brings unknown
coefficients into lower powers, while multiplying by a zero can extend
the known range.

The j-invariant is E₄³/Δ. Its leading exponent is −1. To compute
jΔ through degree 20 it suffices to know j through 19 and Δ through
21. The stored product starts at −1 with a zero coefficient.

```rust
use puremp::{Rational, lfunctions::QExpansion};

let j = QExpansion::j_invariant(19)?;
assert_eq!(j.first_exponent(), -1);
assert_eq!(j.coefficient(-1), Some(&Rational::ONE));
assert_eq!(j.coefficient(0), Some(&Rational::from(744)));
assert_eq!(j.coefficient(1), Some(&Rational::from(196884)));
let product = j.mul(&QExpansion::discriminant(21)?)?;
let e4 = QExpansion::eisenstein(4, 20)?;
assert_eq!(product.through(), 20);
assert_eq!(&product.coefficients()[1..], e4.mul(&e4)?.mul(&e4)?.coefficients());
# Ok::<(), puremp::Error>(())
```

The operator `theta()` is q d/dq. It multiplies each coefficient by
its signed exponent and preserves the entire window.

```rust
use puremp::lfunctions::QExpansion;

let delta = QExpansion::discriminant(50)?;
let e2 = QExpansion::eisenstein(2, 50)?;
assert_eq!(delta.theta()?, e2.mul(&delta)?);
# Ok::<(), puremp::Error>(())
```

### Computation and limits

Jacobi's identity gives a sparse series

```text
F(q) = ∏_{m≥1} (1 − qᵐ)³ = ∑_{k≥0} (−1)ᵏ (2k+1) q^{k(k+1)/2}.
```

For G = Fʳ, the identity F G′ = r F′ G gives a recurrence using
only triangular indices. Exponents r = 8 and r = −8 produce Δ/q and
q/Δ. The j-invariant uses one integer polynomial product and the
classical identity 691 E₄³ = 691 E₁₂ + 432000 Δ.

Stored exponents must lie between −65,536 and 65,536. Eisenstein
weights are limited to 512, and j-invariant orders to 8192. Each
table allows 2²² magnitude limbs of 64 bits, counting both parts of
a rational. A product clears denominators up to 4096 limbs per input
and allows up to 2²⁶ bits for the packed coefficient slots. Exceeding
any bound gives `Error::ResourceLimit`.
