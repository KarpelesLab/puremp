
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

The divisor table uses the same prime recurrence as
[`EisensteinSeries`](crate::lfunctions::EisensteinSeries) with both
characters trivial. That constructor also supports primitive real
characters and normalizes the coefficient of q to one.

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

### Hecke operators

For a level-one form of weight k the normalization is

```text
[qⁿ] Tₘ f = ∑_{d|gcd(m,n)} d^(k−1) a(mn/d²).
```

This includes the constant coefficient and any negative exponents.
The same formula works formally on an arbitrary expansion. Given
coefficients through qᴺ with N ≥ 0, the result is known through
q^⌊N/m⌋. For Δ the eigenvalue of Tₘ is τ(m), even at composite m.

```rust
use puremp::{Rational, lfunctions::{EulerFactor, QExpansion, ramanujan_tau}};

let delta = QExpansion::discriminant(100)?;
let t6 = delta.hecke(12, 6)?;
let eigenvalue = Rational::from(ramanujan_tau(6)?);
assert_eq!(t6, delta.truncate(16)?.scale(&eigenvalue)?);

let local = EulerFactor::ramanujan(2)?;
assert_eq!(local.coefficients(3)?[3], ramanujan_tau(8)?);
# Ok::<(), puremp::Error>(())
```

At a prime p, `u_operator(p)` retains the coefficients at multiples
of p and divides their exponents by p. The method `v_operator(p)`
substitutes qᵖ for q. They give Tₚ = Uₚ + p^(k−1) Vₚ.
For a normalized eigenform with integral coefficients the denominator
of the local factor is `1 − a(p) X + p^(k−1) X²`.

```rust
use puremp::lfunctions::{DirichletSeries, EulerFactor};

let tau = DirichletSeries::ramanujan_tau(256)?;
let from_primes = DirichletSeries::from_euler_product(256, |p| {
    EulerFactor::hecke(12, p, tau.coefficient(p).unwrap().clone())
})?;
assert_eq!(from_primes, tau);
# Ok::<(), puremp::Error>(())
```

For isolated large indices, `ramanujan_tau(n)` splits n into prime
powers and uses the Hecke recurrence. The product formula for Δ gives
the first 16 terms at compile time. For each larger prime p the weight-12
trace formula gives τ(p) directly. This supports any machine-sized index
whose prime divisors are at most 65,536. Hecke operator indices are
limited to 1 through 65,536 and weights to 0 through 512.

### Serre derivatives and twists

The Serre derivative is Dₖ f = θf − (k/12) E₂ f. Applied to a
modular form of weight k it gives a modular form of weight k+2.
The calculation uses the entire stored range, including negative
powers, and requires E₂ through the difference of its endpoints.
At weight zero it simply applies θ.

```rust
use puremp::lfunctions::QExpansion;

let e4 = QExpansion::eisenstein(4, 30)?;
let e6 = QExpansion::eisenstein(6, 30)?;
assert_eq!(e4.serre_derivative(4)?, e6.scale(&"-1/3".parse()?)?);
# Ok::<(), puremp::Error>(())
```

For a real Dirichlet character χ, `twist(&chi)` multiplies each
coefficient a(n) by χ(n), using the residue of n even for negative
exponents. At exponent zero the coefficient vanishes for characters
of modulus greater than one.

### Rankin–Cohen brackets

For f of weight k and g of weight l, `f.rankin_cohen(&g, k, l, n)`
uses the normalization

```text
[f,g]ₙ = ∑_{r=0}^n (−1)^r binom(k+n−1,n−r) binom(l+n−1,r)
                    · (θ^r f) (θ^{n−r} g).
```

Here θ = q d/dq and order zero is the ordinary product. For modular
forms the bracket is modular of weight k + l + 2n. For holomorphic
inputs at level one and n > 0 it is cuspidal since every term involves
a derivative with zero constant coefficient. For example, both brackets
below have weight 12. The coefficients of q determine the multiples
of Δ because the cusp space is one-dimensional.

```rust
use puremp::{Rational, lfunctions::QExpansion};

let e4 = QExpansion::eisenstein(4, 80)?;
let e6 = QExpansion::eisenstein(6, 80)?;
let delta = QExpansion::discriminant(80)?;
assert_eq!(e4.rankin_cohen(&e6, 4, 6, 1)?, delta.scale(&Rational::from(-3456))?);
assert_eq!(e4.rankin_cohen(&e4, 4, 4, 2)?, delta.scale(&Rational::from(4800))?);
# Ok::<(), puremp::Error>(())
```

The method works formally with Laurent expansions and preserves the
window that `f.mul(&g)` would use. Multiplication by a signed exponent
never decreases the order of vanishing. Each input weight and the
order can range from zero through 512. One common denominator per
input suffices for every term. For equal inputs of the same weight
the terms r and n−r cancel at odd orders and agree at even orders.
The method computes each pair once. Across the required products,
the estimated total packed size is limited to 2²⁹ bits, using the
input slot width plus n times the bit length of the largest absolute
endpoint. The usual limits on individual products also apply.

### Decomposing level-one forms

For weight k, `ModularFormBasis` uses the forms

```text
fⱼ = E₄ᵃ E₆ᵇ Δʲ,    4a + 6b + 12j = k,    b ∈ {0, 1}.
```

Indexing starts at j = 0. Each fⱼ has first nonzero term qʲ, so the
first d coefficients determine the coordinates in a space of dimension
d. All but the first basis vector are cusp forms. Weight zero gives
the constant functions. Weight two and odd weights give the zero
space. The maximum basis weight is 512 and its maximum order is 8192.

At high weights and moderate orders the constructor works down from
the final basis vector. Put J = E₄³/Δ and remove the leading term qʲ
from each row by writing gⱼ = q⁻ʲ fⱼ. Then g_{j−1} = (qJ)gⱼ. Each
step needs only one product, and both factors start at exponent zero.
The calculation retains the full order N in each gⱼ before restoring
qʲ and truncating. At long orders in smaller weights, using separate
powers of E₄³ and Δ keeps the intermediate integers smaller.

```rust
use puremp::{Rational, lfunctions::{ModularFormBasis, QExpansion}};

let basis = ModularFormBasis::new(12, 50)?;
let e12 = QExpansion::eisenstein(12, 50)?;
let coordinates = basis.decompose(&e12)?;
assert_eq!(coordinates, [Rational::ONE, "-432000/691".parse()?]);
assert_eq!(basis.compose(&coordinates)?, e12);

let t2 = basis.hecke_matrix(2)?;
assert_eq!(t2.get(1, 1), &Rational::from(-24));
# Ok::<(), puremp::Error>(())
```

A decomposition checks the entire supplied prefix. Its last exponent
must be nonnegative and at least d−1, and the basis must reach at
least that exponent. Any nonzero principal part or inconsistent
coefficient gives `Error::Domain`. Agreement for finitely many
coefficients alone cannot establish modularity.

Column j of `hecke_matrix(m)` gives the coordinates of Tₘ fⱼ.
Computing the matrix requires the basis through at least m(d−1).
For a nonempty basis, removing the first row and column gives
the action on cusp forms. For a form whose constant term vanishes,
`basis.cusp_form(&f)` recovers a `LevelOneCuspForm` for evaluation
of ordinary and completed L-values at the critical integers.

### Hecke action on cusp forms

Let d be the cusp dimension. The columns of
`basis.cusp_hecke_matrix(m)` describe Tₘ on the d integral basis
vectors f₁,…,f_d. The result is a `Matrix<Int>`. The method can
generate any extra Fourier coefficients it needs internally, so the
original basis only needs to reach qᵈ. This also works for d = 0,
returning a 0 × 0 matrix. The method `form.hecke(m)` applies Tₘ
to a rational `LevelOneCuspForm` and returns a new form of the same
weight. Both operations accept 1 ≤ m ≤ 65,536.

At weight 24 the basis of the cusp space is E₄³Δ, Δ². The second
column of T₂ is (1,384), so T₂Δ² = E₄³Δ + 384Δ². This equality
holds at every order. The example checks it through q³⁰.

```rust
use puremp::{Int, Rational, lfunctions::ModularFormBasis};

let b = ModularFormBasis::new(24, 2)?;
let t2 = b.cusp_hecke_matrix(2)?;
assert_eq!(t2.as_slice(), [696, 1, 20736000, 384].map(Int::from));
let square = b.cusp_form(&b.forms()[2])?;
let image = square.hecke(2)?;
let longer = ModularFormBasis::new(24, 30)?;
let expected = longer.compose(&[Rational::ZERO, Rational::ONE, Rational::from(384)])?;
assert_eq!(image.q_expansion(30)?, expected);
# Ok::<(), puremp::Error>(())
```

Write Aᵢⱼ = aᵢ(fⱼ) for 1 ≤ i,j ≤ d. The matrix A is unit lower
triangular over the integers. When md coefficients are available,
the Fourier formula gives the first d coefficients of each image.
A triangular solve then gives all columns of the action at once.

For larger m, the Hecke relations give

```text
Tᵢ Tⱼ = ∑_{a | gcd(i,j)} a^(k−1) T_{ij/a²}.
```

Hence we can multiply operators at distinct primes and form each prime
power by a two-term recurrence. For a large prime p there is a shorter
way to build the operator. Any Tₘ equals a unique ∑ cᵢ Tᵢ for 1 ≤ i ≤ d.
In fact, a₁(Tᵢ f) = aᵢ(f), so solving Aᵀc = (aₘ(fⱼ)) makes the first
coefficient agree for every f. Commuting both sides with each Tₙ then
gives agreement at every index n. This construction needs coefficients
only through max(m,d²), and c is integral.

For indices beyond the available basis precision the same c can be
obtained by a trace pairing. The Gram matrix Gᵢⱼ = Tr(Tᵢ Tⱼ) is
positive definite because the operators are independent and self-adjoint
for the Petersson inner product. For a prime p > d the system becomes
Gc = (Tr(Tᵢₚ)). The trace formula below supplies the right-hand side
without expanding any basis vector beyond q^(d²). At the maximum
weight, d = 42 and d² = 1764.

For d ≥ 10 we solve the integral trace pairing by Dixon lifting.
Choose a word prime ℓ for which G has an inverse modulo ℓ. Starting
from c = 0 and r equal to the right-hand side, solve Gt ≡ r modulo ℓ
with centered digits t. Add ℓⁱt to c at step i, then replace r by
(r − Gt)/ℓ. A vanishing residual certifies the exact solution. Smaller
systems use fraction-free elimination, also used as a fallback if
the first four primes fail or the lift exceeds 256 digits.

### Isolated Fourier coefficients

Use `form.coefficient(n)` on a rational cusp form to obtain just the
coefficient at qⁿ, including zero at n = 0. It accepts any `usize`
whose prime divisors are all at most 65,536. A larger prime divisor
or a rational output exceeding 2²² integer limbs gives
`Error::ResourceLimit`. The same index range applies to
`HeckeEigenforms::coefficient_numerator`.

For n ≥ 1 the identity aₙ(f) = a₁(Tₙ f) reduces the calculation
to one row. If a prime divides n exactly once, start with the row
for the largest such prime. For a large p the trace pairing gives
Tₚ = ∑ cᵢ Tᵢ, so aₚ(f) = ∑ cᵢ aᵢ(f) requires only d coefficients.
Apply the remaining prime powers by row-vector multiplication using
T_{p^{j+1}} = Tₚ T_{pʲ} − p^(k−1) T_{p^{j−1}}.

```rust
use puremp::{Rational, lfunctions::{LevelOneCuspForm, ramanujan_tau}};

let f = LevelOneCuspForm::discriminant();
let n = 9 * 65_536;
assert_eq!(f.coefficient(n)?, Rational::from(ramanujan_tau(n)?));
# Ok::<(), puremp::Error>(())
```

### Traces on the cusp space

The dimension of Sₖ is `basis.cusp_dimension()`. The trace of Tₘ
on this space is available for every index 1 ≤ m ≤ 65,536,
independently of the number of coefficients stored in the basis.
At weight 12 this recovers τ(m) even from a basis known only to q¹.

```rust
use puremp::{Int, lfunctions::ModularFormBasis};

let basis = ModularFormBasis::new(12, 1)?;
assert_eq!(basis.cusp_dimension(), 1);
assert_eq!(basis.cusp_hecke_trace(6)?, Int::from(-6048));
# Ok::<(), puremp::Error>(())
```

On a nonzero cusp space the weight k is even and at least 12. The
level-one Eichler–Selberg formula then takes the form

```text
Tr(Tₘ | Sₖ) = −½ ∑_{t²≤4m} P_{k−2}(t,m) H(4m−t²)
              −½ ∑_{d|m} min(d,m/d)^(k−1).
```

The polynomial Pⱼ(t,m) is the coefficient of zʲ in
1/(1−tz+mz²). It is also the coefficient of X in X^(j+1)
modulo X²−tX+m. Binary doubling evaluates consecutive coefficients
of X, beginning in 128-bit arithmetic and switching to larger integers
as needed. This includes t² = 4m without dividing by a root difference.

For m ≤ 65,536 and (k−1)m^(k/2−1) ≤ 2⁹² the entire trace sum
fits in signed 128-bit arithmetic. Both roots have magnitude √m,
so |Pⱼ| ≤ (j+1)m^(j/2). The class number count below uses at most
296² pairs (a,b) at any t, each contributing at most 24 to 12H.
There are at most 513 nonnegative t and 256 divisors below or at √m.
In this range we use the recurrence
P_{2j+2} = (t²−2m) P_{2j} − m² P_{2j−2}.

The Hurwitz class numbers have H(0) = −1/12. For D > 0 we count
positive definite integral forms ax²+bxy+cy² of discriminant −D,
including imprimitive forms. A reduced representative has
|b| ≤ a ≤ c, with b nonnegative on either equality boundary.
We enumerate the forms for every t at once. Write u = (t−b)/2 and
v = (t+b)/2, so ac = m−uv and uv ≡ m modulo a. The bound
3a² ≤ 4m−t² limits the moduli. For each g = gcd(u,a) dividing m,
the Farey sequence lists all units u/g modulo a/g with their inverses.
This determines v modulo a/g and leaves g choices modulo a. For each
pair of residues choose 0 ≤ b ≤ a congruent to v−u, including both
endpoints for residue zero. Take t ≡ 2u+b modulo 2a with
0 ≤ t² ≤ 4m+b²−4a² and t ≥ 0. This last inequality enforces c ≥ a.
Both signs of a nonzero b contribute in the strict interior.
Forms proportional to x²+y² or x²+xy+y² count with weights 1/2
and 1/3. Multiplication by 24 keeps the full trace sum integral
until the last exact division.

### Trace forms and moments

For consecutive traces, `basis.cusp_hecke_traces(N)` gives the integral
Dirichlet series with coefficients Tr(T₁), …, Tr(T_N). It accepts
0 ≤ N ≤ 65,536 and uses at most 2²² limbs for the coefficients.
The series is zero on an empty cusp space. Its first coefficient is d,
so for d > 1 the series is a sum of d normalized eigenform series.

A basis already known through qᴺ supplies the coefficients directly
from the trace form's coordinates. Otherwise, the method chooses
between expanding the form and using a shared class number table.
To build this table, fix 0 ≤ b ≤ a and let c run from a upward.
The discriminants D = 4ac−b² begin at 4a²−b² and increase by 4a.
Accumulate the reduced form weights above through D = 4N, then read
12H(4n−t²) from this table in each trace sum. This takes O(N√N)
terms and O(N) storage. At weight 12 the Jacobi recurrence directly
gives the trace series of Δ.

Use `basis.cusp_trace_form()?` for the form itself. This construction
requires positive even weight. In dimension d it computes only the
first d traces by the formula above.
Each normalized simultaneous eigenform has coefficient a(n) equal to
its Tₙ eigenvalue. Their sum, counting conjugates, therefore has
coefficient Tr(Tₙ) at every n ≥ 1. Its first d coefficients determine
the entire form by triangular elimination. The resulting
[`LevelOneCuspForm`](crate::lfunctions::LevelOneCuspForm) also supports
Hecke translation and critical L-values. After checking all coordinates
against the trace form, `q_expansion` can use the same class number
table. For n = mp ≤ 65,536 with m ≤ d and prime p > d, `coefficient(n)`
can use just one trace sum in place of solving the trace pairing.

The coefficient of qⁿ after applying Tₘ to the trace form is
Tr(Tₘ Tₙ). For a single such coefficient use
`basis.cusp_hecke_product_trace(m, n)`. Both indices range independently
from 1 to 65,536. The method uses the Hecke relation for mn ≤ 65,536
and otherwise computes the trace directly from the two matrices.

`basis.cusp_hecke_power_traces(m, N)` gives Tr(Tₘʲ) for 0 ≤ j ≤ N.
Entry zero is the dimension. The logarithmic derivative
−X P′(X)/P(X) for P(X) = det(I − X Tₘ) gives the positive moments.
The limits are 1 ≤ m ≤ 65,536, N ≤ 65,536 and 2²² limbs across the table.
In particular, for a prime p,
Tr(Tₚ²) = Tr(T_{p²}) + d p^(k−1).

```rust
use puremp::{Int, Rational, lfunctions::ModularFormBasis};

let b = ModularFormBasis::new(24, 2)?;
let traces = b.cusp_hecke_traces(100)?;
assert_eq!(traces.coefficient(2), Some(&Int::from(1080)));
let f = b.cusp_trace_form()?;
let q = f.q_expansion(100)?;
assert_eq!(traces, q.to_dirichlet_series()?);
assert_eq!(q.coefficient(1), Some(&Rational::from(2)));
assert_eq!(q.coefficient(100), Some(&Rational::from(b.cusp_hecke_trace(100)?)));
let t = b.cusp_hecke_power_traces(2, 4)?;
assert_eq!(t[0], Int::from(2));
assert_eq!(t[1], Int::from(1080));
assert_eq!(t[2], b.cusp_hecke_product_trace(2, 2)?);
assert_eq!(t[2], b.cusp_hecke_trace(4)? + Int::from(2).pow(24));
# Ok::<(), puremp::Error>(())
```

### Normalized eigenforms

For a nonempty cusp space, `basis.cusp_eigenforms()?` returns
[`HeckeEigenforms`](crate::lfunctions::HeckeEigenforms). Its integral
polynomials give exact normalized Fourier coefficients for every
root of the characteristic polynomial of T₂. The constructor
verifies that all roots are simple.

### Characteristic polynomials and local factors

The coefficient order in `basis.cusp_hecke_polynomial(m)` is ascending.
At a prime p, the local factor for the full cusp space is the product
over a simultaneous eigenbasis, with all conjugates included. Write
χ(Y) = det(YI−Tₚ), Q = p^(k−1) and d = dim Sₖ. The denominator is

```text
P(X) = det(I − X Tₚ + Q X² I) = X^d χ(X⁻¹ + QX).
```

In particular a normalized eigenform with Tₚ eigenvalue a contributes
1−aX+QX² to P. Both χ and P are defined over the integers even if
the individual eigenvalues are irrational. The denominator has degree
2d and its leading coefficient is Qᵈ. The method `cusp_euler_factor(p)`
computes through degree d by Horner evaluation and recovers the other
terms from P_{d+j} = Qʲ P_{d−j}. The zero space has χ = P = 1.

```rust
use puremp::{Int, lfunctions::ModularFormBasis};

let b = ModularFormBasis::new(24, 2)?;
let chi = b.cusp_hecke_polynomial(2)?;
assert_eq!(chi.coeffs(), [-20468736, -1080, 1].map(Int::from));
let local = b.cusp_euler_factor(2)?;
assert_eq!(local.degree(), 4);
assert_eq!(local.power_sums(1)?[1], b.cusp_hecke_trace(2)?);
# Ok::<(), puremp::Error>(())
```

Small spaces use the division-free characteristic polynomial algorithm
for integer matrices. Larger spaces use similarity reduction to upper
Hessenberg form modulo distinct word-sized primes, then expand leading
principal determinants along the last column. Chinese remaindering
stops separately for each coefficient once the combined modulus is
larger than twice its magnitude bound.

To see why the bound holds, equip cusp forms with
‖f‖ = sup y^(k/2) |f(x+iy)|. This quantity is finite by modularity
and decay at infinity. The summands of Tₘ are

```text
m^(k−1) d^(−k) f((az + b)/d),    ad = m,    0 ≤ b < d.
```

Each has norm at most m^(k/2−1) ‖f‖ since the imaginary part of the
argument is ay/d. There are σ₁(m) ≤ m² summands, so every eigenvalue
has magnitude at most m^(k/2+1). The coefficient of degree dim Sₖ − j
is an elementary symmetric function of these eigenvalues up to sign.
Its magnitude is bounded by 2^(dim Sₖ) m^((k/2+1)j).

### Products, partitions and theta series

Write F(q) = ∏_{n≥1}(1−qⁿ). Each pair (d, r) in `q_product`
contributes F(qᵈ)ʳ. For example, taking (1, −1) gives the
generating function for integer partitions. The related
`eta_quotient` includes the leading factor q^{∑dr/24} coming from
Dedekind's η(dτ). A fractional leading exponent gives `Error::Domain`.
These are formal expansions and need no assumption of modularity.

```rust
use puremp::{Rational, lfunctions::QExpansion};

let p = QExpansion::partitions(100)?;
assert_eq!(p.coefficient(100), Some(&Rational::from(190569292)));
let delta = QExpansion::eta_quotient(&[(1, 24)], 100)?;
assert_eq!(delta, QExpansion::discriminant(100)?);
# Ok::<(), puremp::Error>(())
```

The coefficient of qⁿ in `theta_series(d, N)` counts ordered
representations of n as a sum of d integer squares. Signs count
separately. For example, 5 = 1² + 2² has eight representations
in two dimensions. In one dimension the series also has a
classical product expression.

```rust
use puremp::{Rational, lfunctions::QExpansion};

let theta = QExpansion::theta_series(1, 64)?;
let product = QExpansion::eta_quotient(&[(2, 5), (1, -2), (4, -2)], 64)?;
assert_eq!(theta, product);
let squares = QExpansion::theta_series(2, 64)?;
assert_eq!(squares.coefficient(5), Some(&Rational::from(8)));
assert_eq!(theta.mul(&theta)?, squares);
# Ok::<(), puremp::Error>(())
```

These constructors accept a difference of at most 8192 between
the first and last stored exponents. A product takes up to 64 pairs
with positive dilations up to 65,536 and ∑|r| ≤ 512. The maximum
theta dimension is 512.

### Computation and limits

Jacobi's identity gives a sparse expansion of the cube of F

```text
F(q)³ = ∏_{m≥1} (1 − qᵐ)³ = ∑_{k≥0} (−1)ᵏ (2k+1) q^{k(k+1)/2}.
```

For G = Hʳ with H = F³, the identity H G′ = r H′ G gives a recurrence
using only triangular indices. Exponents r = 8 and r = −8 produce Δ/q
and q/Δ. The same recurrence applies to the pentagonal expansion of F
and to the series supported on squares in the theta calculation.
The j-invariant uses one integer polynomial product and the classical
identity 691 E₄³ = 691 E₁₂ + 432000 Δ.

Long Cauchy products use Kronecker substitution. After clearing
denominators the calculation packs each polynomial at a power of
two, multiplies the resulting integers and decodes just the needed
coefficients. Two guard bits per coefficient allow signed digits
and the borrow from the preceding digit.

For many distinct dilations, H = ∏ F(qᵈ)ʳ has a convenient
logarithmic derivative. Writing H = ∑ aₙ qⁿ gives

```text
bₙ = [qⁿ] q H′/H = −∑_{d|n} d r_d σ₁(n/d)
n aₙ = ∑_{i<n} aᵢ b_{n−i}.
```

The implementation solves the recurrence in blocks. Each completed
left half contributes to its right half by a polynomial product.
For shorter products, individual sparse powers are cheaper.
Multiplying or dividing by one Euler function uses pentagonal
shifts in descending or ascending order respectively.

Stored exponents must lie between −65,536 and 65,536. Eisenstein
weights are limited to 512, and j-invariant orders to 8192. Each
table allows 2²² magnitude limbs of 64 bits, counting both parts of
a rational. A product clears denominators up to 4096 limbs per input
and allows up to 2²⁶ bits for the packed coefficient slots. Exceeding
any bound gives `Error::ResourceLimit`.

### Reproducing the timings

Run the paired release benchmark and the maximum-order checks with

```sh
cargo test --release --no-default-features --features lfunctions --test lfunctions_benchmark -- modular --ignored --nocapture --test-threads 1
```

Each pair compares all coefficients before timing nine alternating
trials and printing the medians. The reference algorithms use
θΔ = E₂Δ for τ and direct series division of E₄³ by Δ for j.
The convolution comparison computes the entire integer polynomial
product before retaining the requested coefficients. The bracket
comparisons evaluate the defining sums using successive rational
derivatives and the common-denominator algorithm. The cusp matrix
comparison measures extraction from the full rational action and
direct integer triangular elimination, using the same basis each time.
The polynomial comparison measures the division-free ring method
and the modular method on the same T₂ operator.
To check large primes and prime powers, run

```sh
cargo test --release --no-default-features --features lfunctions --test cusp_hecke -- --ignored --nocapture --test-threads 1
```

The following check compares a full trace form with independent
pointwise traces through the same order.

```sh
cargo test --release --no-default-features --features lfunctions --test cusp_traces -- --ignored --nocapture
```

To compare an isolated prime coefficient with the first coefficient
of the full translated form, run

```sh
cargo test --release --no-default-features --features lfunctions --test cusp_coefficients -- --ignored --nocapture
```
