## Euler factors and Dirichlet coefficients

Use the `lfunctions` feature. At a rational prime `p`, write `X = p^(-s)`.
For a local function with a nonconstant numerator see
[rational Euler factors](euler_ratios.md). Use `f.direct_sum_power(k)`
for k copies of a denominator, including the empty sum when k = 0.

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

### One coefficient at a large index

`coefficient(j)` and `power_sum(j)` accept a single unsigned 64-bit
index j. At a prime p, the former returns a(pʲ) and the latter returns
the trace of the jth power of the local parameter matrix. Index zero
gives one and the degree respectively.

```rust
use puremp::{Int, lfunctions::EulerFactor};

let f = EulerFactor::new([1, -1, -1].map(Int::from).to_vec())?;
assert_eq!(f.coefficient(100_000)?, Int::fibonacci(100_001));
assert_eq!(f.power_sum(100_000)?, Int::lucas(100_000));
let split = EulerFactor::new([1, -2, 1].map(Int::from).to_vec())?;
assert_eq!(split.coefficient(u64::MAX)?, Int::ONE.mul_2k(64));
# Ok::<(), puremp::Error>(())
```

For short prefixes these methods use the table recurrence. For a
denominator Q(Xᵍ) they return zero unless g divides j, then use Q
at j/g and multiply traces by g. With degree one the answer is an
integer power limited to 2²⁴ bits.

For larger indices the Bostan–Mori algorithm starts with numerator 1
for coefficients, or dP−XP′ for traces, including the degree d at
index zero. Multiply numerator and denominator by P(−X). The resulting
denominator has only even powers, so only terms of the numerator of
the same parity as j can contribute. Keep those terms, halve the
exponents after removing the parity bit, and repeat with floor(j/2).
The algorithm takes O(log j) polynomial products of bounded degree.

Before each step, numerator and denominator coefficients must fit
floor(2²⁵/(d+1)) bits each. A growth check can reject large requests
early. If M is the product of max(1, |αᵢ|), each denominator coefficient
has magnitude at most 2ᵈM, while Jensen's formula gives M ≤ ∑ |cᵢ|.
Every step squares M. Exceeding the budget gives `Error::ResourceLimit`.

For 1/(1−X)³² at index 16,384 a local release build took 0.30 ms
for one coefficient and 20.7 ms to build the prefix. To check the
results and time nine alternating pairs, run

```sh
cargo test --release --no-default-features --features lfunctions --test euler_isolated -- isolated_timings --ignored --nocapture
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
denominator alone can lose information about inertia and monodromy.
Use [Weil–Deligne parameters](weil_deligne.md) when those data are
available, or supply the local factors separately.

### Tensor products and repeated factors

`f.direct_sum_power(r)` raises the denominator polynomial to the rth
power. This repeats each parameter r times. The zeroth power gives the
empty factor.

When a denominator has the form A(Xʳ), the parameters are all rth
roots of the parameters of A. For a second factor B(Xˢ), write
g = gcd(r,s) and l = lcm(r,s). The pair a,b contributes all lth roots
of a^(s/g) b^(r/g), each g times. The tensor product reduces to two
base changes, a tensor product of smaller degree, a repeated direct
sum and one power substitution.

```rust
use puremp::{Int, lfunctions::EulerFactor};

let a = EulerFactor::from_parameters(&[Int::from(2)])?;
let b = EulerFactor::from_parameters(&[Int::from(3)])?;
let pair = a.substitute_power(4)?.tensor(&b.substitute_power(6)?)?;
let c = EulerFactor::from_parameters(&[Int::from(72)])?;
assert_eq!(pair, c.direct_sum_power(2)?.substitute_power(12)?);
# Ok::<(), puremp::Error>(())
```

For identical factors the diagonal contributes the parameter squares
and the off-diagonal contributes two copies of the exterior square.
For two degree-two factors a direct quartic formula suffices. To compare
these methods with reconstruction from traces, run

```sh
cargo test --release --no-default-features --features std,lfunctions \
    --lib tensor_timings -- --ignored --nocapture
```

### Symmetric powers in degree two

For parameters α and β, write D = αβ and let hⱼ be the coefficient of
Xʲ in the original local expansion. The kth symmetric power has d = k+1
parameters αᵏ, αᵏ⁻¹β, …, βᵏ in geometric progression. The finite
q-binomial theorem gives the following recurrence for the coefficients
cⱼ of its denominator, starting with c₀ = 1.

```text
cⱼ h_{j−1} = −c_{j−1} D^{j−1} h_{d−j}
c_{d−j} = (−1)^d D^{k(d−2j)/2} cⱼ
```

The second identity follows by pairing each parameter with Dᵏ divided
by that parameter. Only the first half needs the recurrence. If r is
the first index with h_{r−1} = 0 then β/α has order r and
αʳ = βʳ = −D h_{r−2}. Every complete cycle gives the same factor
1 − (αʳ)ᵏ Xʳ. The residual degree is less than r, so the ordinary
binomial coefficients of the complete cycles give cⱼ at every multiple
of r. This avoids all divisions by zero.

The degree limit now allows k up to 4,095 when the coefficients fit.
For the factor 1/(1 + 24X + 2048X²) of Δ at 2, the 32nd symmetric
power took 22 μs locally, compared with 3.65 ms using Newton identities.
To check equality and measure the median of nine alternating pairs, run

```sh
cargo test --release --no-default-features --features std,lfunctions --lib measure_quadratic_symmetric -- --ignored --nocapture
```

### Schur functors

Use `schur_trace(&partition)` for a Schur polynomial in the local
parameters, or `schur_functor(&partition)` for the entire local factor
of the corresponding polynomial representation of GLₙ. A partition
lists weakly decreasing nonnegative row lengths. Trailing zeros are
ignored. A row of length k gives the symmetric power and a column of
height k gives the exterior power. The empty partition has trace 1
and denominator 1−X. More than n nonempty rows give trace 0 and
denominator 1.

For example, tensoring the defining representation with its symmetric
square splits into the symmetric cube and the representation of
shape (2, 1). For three parameters the latter has dimension eight.

```rust
use puremp::{Int, lfunctions::EulerFactor};

let f = EulerFactor::new([1, -2, 3, -5].map(Int::from).to_vec())?;
let hook = f.schur_functor(&[2, 1])?;
assert_eq!(hook.degree(), 8);
assert_eq!(f.schur_trace(&[2, 1])?, Int::ONE); // e₁e₂ − e₃ = 2·3 − 5
assert_eq!(f.tensor(&f.symmetric_power(2)?)?,
           f.symmetric_power(3)?.direct_sum(&hook)?);
# Ok::<(), puremp::Error>(())
```

To compute the jth trace, apply the Schur polynomial to α₁ʲ,…,αₙʲ.
The Jacobi–Trudi identity gives either determinant

```text
s_λ = det(h_{λᵢ−i+j}) = det(e_{λ'ᵢ−i+j}).
```

Here λ' is the transposed diagram. The complete homogeneous polynomials
h are coefficients of the local expansion. The elementary symmetric
polynomials e are signed coefficients of the denominator. Both sequences
start at 1 and are zero at negative indices. The implementation chooses
the smaller determinant. For j > 1, Newton identities use every jth
power sum to supply these coefficients.

Each column of height n first contributes a factor of the determinant
α₁⋯αₙ. The remaining degree D follows from the Weyl dimension formula

```text
D = ∏_{1≤i<j≤n} (λᵢ − λⱼ + j − i)/(j − i).
```

The product through each successive rank is integral and nondecreasing,
so the calculation can stop at the first rank exceeding the degree
limit. The first D traces determine the new denominator. A single
`schur_trace` skips this dimension calculation and can still succeed
when the full factor would be too large.

For determinants of side b and maximum symmetric index a, b ≤ 128 and
both D a² and D b³ must be at most 2²⁴. A single trace uses D = 1 in
these checks. The matrix budget multiplies b² by the sum over rows of
one plus the largest entry length in 64-bit limbs. The result must
fit 2²² limbs. The determinant power has a 2²⁴-bit limit. Single rows
and columns use the existing power or coefficient methods.

### Complementary exterior powers

For n/2 < k < n, `exterior_power(k)` uses the smaller index m = n − k.
Write Δ = α₁⋯αₙ. Each m-subset with product β has complementary product
Δ/β. If b₀ through b_D are the denominator coefficients of the mth
exterior power, then D = binom(n, m) and each parameter occurs in
a = binom(n − 1, m − 1) subsets. Thus b_D = (−1)ᴰ Δᵃ. Reversing this
denominator and normalizing its constant term gives the coefficients
of the kth exterior power.

```text
cⱼ = (−1)ᴰ b_{D−j} Δ^{j−a}.
```

For j < a the divisions are exact because the result is a symmetric
polynomial over the integers. For k = n − 1 the input already supplies
the bⱼ and a = 1. The algorithm sets c₀ = 1 and needs only multiplication
for the remaining coefficients. For larger m the Newton work bound
applies at index m. The output degree and limb limits still apply.

```rust
use puremp::{Int, lfunctions::EulerFactor};

let f = EulerFactor::from_parameters(&[2, -3, 5, 7].map(Int::from))?;
let g = EulerFactor::from_parameters(&[-30, -42, 70, -105].map(Int::from))?;
assert_eq!(f.exterior_power(3)?, g);
# Ok::<(), puremp::Error>(())
```

On a local release build, the 47th exterior power in degree 48 took
6.4 μs, compared with 6.43 ms for the direct Newton calculation. The
18th power in degree 20 took 0.69 ms and 7.34 ms respectively. The
benchmark checks equality and times nine alternating pairs for each
input, reporting medians.

```sh
cargo test --release --no-default-features --features lfunctions --lib exterior_timings -- --ignored --nocapture
```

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

A denominator P(X) = Q(Xʳ) admits a shortcut. Write g = gcd(r,f)
and let R be the base change of Q by f/g. The result is R(X^(r/g))ᵍ.
Indeed, the f-th powers of the r roots of Tʳ = α give each solution
of T^(r/g) = α^(f/g) exactly g times. The smaller base change and
polynomial products must fit their respective limits. For example,
the formula applies through degree 4,096 to 1−Xʳ at any positive f.

```rust
use puremp::{Int, lfunctions::EulerFactor};

let p = EulerFactor::new(vec![Int::ONE, -Int::ONE])?.substitute_power(12)?;
let above = p.base_change(8)?;
let q = EulerFactor::from_parameters(&[Int::ONE; 4])?.substitute_power(3)?;
assert_eq!(above, q); // (1−X³)⁴
# Ok::<(), puremp::Error>(())
```

The table method removes each factor of two in f using
P(X)P(−X) = E(X²)² − X²O(X²)², with
P(X) = E(X²) + XO(X²). For the remaining odd part g the algorithm
selects every g-th power sum. In degree two the new denominator is
obtained directly from the single trace s_f and the original determinant
raised to f. This supports the full `usize` range of residue degrees
when the trace fits the single-term limits and the determinant power
fits 2²⁴ bits. The table method remains available for wider values.
For the table and squaring method in degrees d ≥ 2, df ≤ 2²⁰ applies,
along with the ordinary expansion limits on the selected trace table.
Substitution requires df ≤ 4,096.

For degrees 3 through 128, a large odd part of f or an index beyond
the table limit selects a polynomial calculation. Set Q(T) = TᵈP(1/T)
and compute Y = Tᶠ modulo Q by binary powering. If the remainder of
Yʲ is ∑ bᵢTⁱ then s_{fj} = ∑ bᵢ sᵢ. This follows by substitution at
each root of Q and counts repeated roots with their multiplicities.
Newton's identities recover the first d−1 coefficients. The new
determinant is the old determinant raised to f.

To compute the traces in blocks of size b = ⌊√(d−1)⌋, store the
remainders of Y through Yᵇ. In block q, replace each sᵢ in the dot
products by the trace of Y^(qb) Tⁱ. To advance to the next block,
extend those weights by the recurrence Q(T) = 0 and take their
shifted dot products with the remainder of Yᵇ. This takes
O(d²(log f + √d)) integer operations without a table of length df.

This method accepts any positive `usize` exponent when sizes permit.
The input coefficients, powered determinant, reduced coefficients,
traces and weights each have a magnitude limit of w = ⌊2²⁰/d⌋ bits.
Leading terms removed during polynomial division allow 2w+8 bits.
If a bound fails, the table method is still tried within its index limit.

At f = 4,093 a local release build took 0.21 ms for a degree-four
factor and 5.12 ms for (1−X)⁶⁴. The table method took 13.98 ms and
171.53 ms respectively. The benchmark checks exact equality and prints
medians of nine alternating pairs for each input.

```sh
cargo test --release --no-default-features --features lfunctions --lib base_change_timings -- --ignored --nocapture
```

### Removing summands, duals and adjoints

`determinant()` is the product of the nonzero parameters.
`exact_quotient(g)` reverses `direct_sum(g)` when g is a direct
summand. A nonzero remainder gives `Error::Domain`. Rational scaling
by a/b in lowest terms requires bʲ to divide every coefficient cⱼ.

The scaled contragredient replaces each α by q/α. Its coefficient
of degree j is qʲ c_{d−j}/c_d. Set q to one for the ordinary dual.
A pure factor is its own scaled dual for the corresponding q.

```rust
use puremp::{Int, lfunctions::EulerFactor};

let f = EulerFactor::ramanujan(2)?;
let q = f.determinant();
let dual = f.scaled_dual(&q)?;
assert_eq!(dual, f);
let scalar = EulerFactor::from_parameters(core::slice::from_ref(&q))?;
let adjoint = f.scaled_adjoint(&q)?;
assert_eq!(f.tensor(&dual)?.exact_quotient(&scalar)?, adjoint);
assert_eq!(adjoint, f.symmetric_power(2)?);
# Ok::<(), puremp::Error>(())
```

Use `f.scaled_tensor_dual(&g, &q)` for all ratios q αᵢ/βⱼ.
This allows cancellation between the two sets of parameters before
checking integrality. For instance, a parameter 6 paired with 3 gives
the integer parameter 2 at scale one.

The scaled adjoint contains the ratios q αᵢ/αⱼ with one copy of q
removed. It requires positive input degree. For example, with parameters
2 and 6 and q = 3, the scaled dual has nonintegral coefficients but the
scaled adjoint has parameters 1, 3 and 9. In such cases the algorithm
uses the complementary exterior power and applies the rational scale
after multiplying the traces. The paired ratios have product q², so
only half the power sums and Newton coefficients are needed. Each
division checks integrality. Zero scaling drops all parameters.

The usual degree and total limb limits apply. Dual and adjoint scaling
powers and rational scaling divisors are limited to 2²⁴ bits. Compare
the adjoint against direct tensor multiplication with the following
command.

```sh
cargo test --release --test euler_dual adjoint_timings -- --ignored --nocapture
```

### Exact local purity and real Weil polynomials

At a prime p, a factor of weight w is pure if every parameter has
squared absolute value q = pʷ. `is_pure` checks this for the supplied
polynomial, with no numerical root approximation. For a cusp eigenform
of weight k use w = k − 1. Here the two eigenforms in weight 24 are
checked together at 2.

```rust
use puremp::{Int, lfunctions::{EulerFactor, ModularFormBasis}};

let space = ModularFormBasis::new(24, 2)?;
let local = space.cusp_euler_factor(2)?;
let q = Int::ONE.mul_2k(23);
assert!(local.is_pure(&q)?);
let h = local.real_weil_polynomial(&q)?;
assert_eq!(h, space.cusp_hecke_polynomial(2)?);
assert_eq!(EulerFactor::from_real_weil_polynomial(&h, &q)?, local);
# Ok::<(), puremp::Error>(())
```

For an even degree 2m with c_{m+j} = qʲ c_{m−j}, there is a unique
monic polynomial H with P(X) = Xᵐ H(1/X + qX). This change of variables
pairs parameters of product q by their sum. Reciprocity alone does
not force purity. For example, 1 − 5X + 4X² has parameters 1 and 4,
both outside the circle of radius 2.

The purity check also handles odd degree, negative determinant and
repeated parameters. Squaring each parameter sends both real endpoints
to q. In odd degree the squared factor must contain 1 − qX. Remove one
copy and check reciprocity with q². The squared parameters have absolute
value q exactly when all roots of the resulting H are real and lie in
[−2q, 2q]. A Sturm sequence includes both endpoints and counts repeated
roots once. This is a local test at the supplied prime.

The transformations accept positive integer q and denominators of degree
d ≤ 1024. With h the largest input coefficient bit length and b the bit
length of q, they require (d + 1)(h + d(b + 1)) ≤ 2²⁷. Purity first
reduces a substitution P(X) = Q(Xʳ) by testing Q at qʳ, with a 2²²-bit
limit for qʳ. It accepts reduced degree up to 128 and bounds the Sturm
chain by m³ (h′ + 16) ≤ 2²⁷, with m the degree of H after squaring and
h′ its largest coefficient bit length. Larger computations can return
`Error::ResourceLimit`.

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
Degree-two symmetric powers use a linear number of coefficient steps
and share the degree and limb limits.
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
