
## Normalized level-one eigenforms

Call `basis.cusp_eigenforms()?` to obtain the full simultaneous
eigenbasis, including all conjugates. Choose any root α of
`polynomial()` for the T₂ eigenvalue. The qⁿ coefficient of that
eigenform is the exact algebraic number

```text
aₙ(α) = Nₙ(α) / χ′(α).
```

Here χ is the monic characteristic polynomial of T₂. The integral
polynomials Nₙ have degree below d = dim Sₖ. Arithmetic can use
polynomials modulo χ, with N₁ = χ′ as the common denominator.
The coefficient of X^(d−1) in Nₙ equals Tr(Tₙ) for n ≥ 1.

In weight 24 the two eigenforms are
E₄³Δ + (α − 696) Δ² for the roots of X² − 1080X − 20468736.
Their q³ coefficient is 195660 − 48α. The example checks both
conjugates at once, including a coefficient beyond the stored order.

```rust
use puremp::{Int, Poly, lfunctions::ModularFormBasis};

let basis = ModularFormBasis::new(24, 2)?;
let family = basis.cusp_eigenforms()?;
let chi = family.polynomial();
assert_eq!(chi.coeffs(), [-20468736, -1080, 1].map(Int::from));
let den = family.denominator();
assert_eq!(den, &chi.derivative());
let a3 = Poly::new([195660, -48].map(Int::from).to_vec());
assert_eq!(family.coefficient_numerator(3)?, a3.mul(den).rem(chi));
# Ok::<(), puremp::Error>(())
```

A one-dimensional space has χ′ = 1. For Δ the table therefore gives
Ramanujan's coefficients as constant polynomials.

```rust
use puremp::{Int, Poly, lfunctions::ModularFormBasis};

let family = ModularFormBasis::new(12, 8)?.cusp_eigenforms()?;
assert_eq!(family.coefficient_numerators()[2], Poly::constant(Int::from(-24)));
assert_eq!(family.coefficient_numerators()[6], Poly::constant(Int::from(-6048)));
# Ok::<(), puremp::Error>(())
```

### Construction and bounds

A squarefree reduction of χ modulo a prime certifies that χ has
distinct roots over the complex numbers. Every Hecke operator
commutes with T₂ and therefore preserves each eigenline. This
argument works for reducible χ as well.

Let F be the trace form, the sum of the normalized eigenforms.
Apply the polynomial divided difference

```text
V(X) = ((χ(X) − χ(T₂)) / (X − T₂)) F
```

to obtain the matrix returned by `coordinate_numerators()`.
In the row associated to each cusp basis vector, column j holds
the coefficient of Xʲ. The leading column is F. If χᵢ denotes
the coefficient of Xⁱ in χ, the downward recurrence is
V_{i−1} = T₂ Vᵢ + χᵢ F. At X = α the divided difference acts by
χ′(α) on the α-eigenline and by zero on all the others.
Taking Fourier coefficients of V gives the Nₙ.

The precomputed table includes q⁰ through the basis order. For an
isolated index beyond that order, `coefficient_numerator(n)` applies
the first row of Tₙ to V since a₁(Tₙ f) = aₙ(f). This supports
any `usize` whose prime divisors are at most 65,536. A larger prime
divisor gives `Error::ResourceLimit`.
An empty cusp space gives `Error::Domain`.
The characteristic polynomial, coordinate matrix and Fourier table
share a limit of 2²² integer limbs. Exceeding it or failing to
certify a simple spectrum within four word primes gives
`Error::ResourceLimit`.

To check the spectrum in every nonempty supported space and time
the maximal weight, run

```sh
cargo test --release --no-default-features --features lfunctions --test hecke_eigenforms -- --ignored --nocapture
```
