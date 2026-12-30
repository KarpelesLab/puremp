## Euler factors and Dirichlet coefficients

Use the `lfunctions` feature. At a rational prime `p`, write `X = p^(-s)`.
For a denominator `P(X) = 1 + c₁X + ⋯ + c_d Xᵈ`, the local factor expands as

```text
1 / P(X) = 1 + a(p) X + a(p²) X² + …
```

Pass the coefficients of **P** in ascending order. For example, the
matrix below has trace 3 and determinant 5. Its denominator is
`1 − 3X + 5X²`, so `a(p) = 3` and `a(p²) = 3² − 5 = 4`.

```rust
use puremp::{Int, Matrix, lfunctions::EulerFactor};

let a = Matrix::new(2, 2, [0, -5, 1, 3].map(Int::from).to_vec());
let f = EulerFactor::from_matrix(&a)?;
assert_eq!(f.polynomial().coeffs(), [1, -3, 5].map(Int::from));
assert_eq!(f.coefficients(3)?, [1, 3, 4, -3].map(Int::from));
assert_eq!(f.power_sums(2)?, [2, 3, -1].map(Int::from));
# Ok::<(), puremp::Error>(())
```

### Combining parameters exactly

If `P(X) = ∏ (1 − αᵢ X)`, the power sums are `∑ αᵢʲ`. They can be
computed from the coefficients by expanding `−XP′(X)/P(X)`. Newton's
identities recover a denominator from its power sums. This keeps the
arithmetic integral even for complex parameters such as the eigenvalues
in the first example.

| Method | Parameters of the result |
| --- | --- |
| `direct_sum` | All αᵢ and βⱼ, retaining multiplicity |
| `tensor` | All products αᵢβⱼ |
| `symmetric_power(k)` | Products of k parameters with repeated indices allowed, ignoring order |
| `exterior_power(k)` | Products of k parameters with distinct indices, ignoring order |
| `scale_parameters(&a)` | Multiply every parameter by the integer a |
| `base_change(f)` | Raise each parameter to the positive power f |

For example, the tensor square decomposes into the symmetric square
and the exterior square. This example checks the identity for the
parameters i and −i.

```rust
use puremp::{Int, lfunctions::EulerFactor};

let f = EulerFactor::new(vec![Int::ONE, Int::ZERO, Int::ONE])?;
let sym = f.symmetric_power(2)?;
let alt = f.exterior_power(2)?;
assert_eq!(f.tensor(&f)?, sym.direct_sum(&alt)?);
assert_eq!(alt.polynomial().coeffs(), [Int::ONE, -Int::ONE]);
# Ok::<(), puremp::Error>(())
```

These operations transform the given multisets. Use them as local
representation formulas at unramified primes. At ramified primes the
denominator alone can lose information about inertia. Supply the
appropriate local factors separately there.

### Reconstructing local factors and changing residue degree

Given the degree d and the traces s₁ through s_d of the powers of a
matrix, `EulerFactor::from_power_sums` reconstructs the denominator
by Newton's identities. Include the degree as the first entry. Each
division must be exact and the resulting denominator must have degree d.
If the matrix has zero eigenvalues, use the number of nonzero eigenvalues
with multiplicity for d.

```rust
use puremp::{Int, lfunctions::EulerFactor};

let f = EulerFactor::from_power_sums(&[2, 3, -1].map(Int::from))?;
assert_eq!(f.polynomial().coeffs(), [1, -3, 5].map(Int::from));
let above = f.base_change(2)?;
assert_eq!(above.polynomial().coeffs(), [1, 1, 25].map(Int::from));
let local = above.substitute_power(2)?;
assert_eq!(local.polynomial().coeffs(), [1, 0, 1, 0, 25].map(Int::from));
# Ok::<(), puremp::Error>(())
```

At an unramified place of residue degree f, Frobenius acts by its f-th
power. `base_change(f)` computes the factor in the variable (pᶠ)^(−s).
To express it in X = p^(−s), use `substitute_power(f)` to replace its
variable by Xᶠ. For example, the pair of operations above gives
(1−α₁²X²)(1−α₂²X²).

Each factor of two in f uses P(X)P(−X) = E(X²)² − X²O(X²)², with
P(X) = E(X²) + XO(X²). For the remaining odd part g the algorithm
selects every g-th power sum. If d ≥ 2 the bound df ≤ 2²⁰ applies,
along with the ordinary expansion limits on the selected trace table.
Substitution requires df ≤ 4,096.

### A finite coefficient table

The function `dirichlet_coefficients` requests a local factor at each
prime. It uses `a(mn) = a(m) a(n)` for coprime m and n. The first entry
of the result is `a(1)`. Entry `n − 1` gives `a(n)`.

For the Gaussian field ℚ(i), the Dedekind zeta function is
`ζ(s) L(s, χ₋₄)`. Its denominator at p is `(1 − X)(1 − χ₋₄(p) X)`.
The coefficients count nonzero integral ideals by norm.

```rust
use puremp::{Int, lfunctions::{EulerFactor, dirichlet_coefficients}};

let a = dirichlet_coefficients(10, |p| {
    let chi = Int::from(-4).kronecker(&Int::from(p));
    EulerFactor::from_parameters(&[Int::ONE, Int::from(chi)])
})?;
assert_eq!(a, [1, 1, 0, 1, 2, 0, 0, 1, 1, 2].map(Int::from));
# Ok::<(), puremp::Error>(())
```

With the `numberfield` feature, `Order::dedekind_zeta_coefficients` builds
this table directly from the maximal order. Quadratic fields use the
Kronecker character of the field discriminant. In general the denominator
has one term `1 − Xᶠ` for each distinct prime ideal above p with residue
degree f. This counts a ramified prime ideal once.

```rust
# #[cfg(feature = "numberfield")]
# {
use puremp::{Int, NumberField, Poly, Rational};

let field = NumberField::new(Poly::new([1, 0, 1].map(Rational::from).to_vec())).unwrap();
let order = field.maximal_order();
let at_two = order.dedekind_zeta_factor(&Int::from(2))?;
assert_eq!(at_two.polynomial().coeffs(), [Int::ONE, -Int::ONE]);
let a = order.dedekind_zeta_coefficients(10)?;
assert_eq!(a, [1, 1, 0, 1, 2, 0, 0, 1, 1, 2].map(Int::from));
# }
# Ok::<(), puremp::Error>(())
```

The table contains exact coefficients. Estimating the value of an
infinite Dirichlet series from a finite table also requires a tail bound.

### Size limits

An oversized request returns `Error::ResourceLimit`. The maximum
denominator degree is 4,096 and the maximum input matrix dimension is 128.
Local expansions and global tables support an inclusive bound through
2²⁰. Each coefficient or power sum vector has a budget of 2²² magnitude
limbs of 64 bits each. A local expansion of order m and degree d requires
`m × min(m, d) ≤ 2²⁴`. A power of index k and resulting degree D must also
fit `D × k² ≤ 2²⁴` when using Newton's identities. Symmetric powers of
degree-one factors use integer exponentiation with a 2²⁴-bit limit.
These limits apply to individual operations. They do not bound the work
of the supplied callback or the memory used by all temporary values.

### Expanding many parameters

`from_parameters` combines large collections in a balanced product tree,
using packed polynomial multiplication within the limb budget. For a
single repeated parameter a it builds (1−aX)ᵈ by the binomial recurrence.
Large sparse denominators use only their nonzero terms during expansion.

For 2,048 parameters cycling from −5 through 5, a local release build
took 24.2 ms for the tree and 87.3 ms for sequential multiplication by
linear factors. The benchmark checks equality before timing and reports
the median of nine alternating pairs. To run it locally, use

```sh
cargo test --release --no-default-features --features lfunctions --test euler_factors -- parameter_timings --ignored --nocapture
```
