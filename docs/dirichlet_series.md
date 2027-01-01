
## Arithmetic with exact Dirichlet coefficients

Use `puremp::lfunctions::DirichletSeries` for a finite table of integers
a(1), …, a(N). The first vector entry is a(1), and `coefficient(n)`
looks up the mathematical index n. Indices after N are unknown.
Choose matching bounds for convolution, using `truncate` to shorten
either input when needed.

For multiplicative coefficients, the
[logarithmic derivative](log_derivative.md) stores exact traces at
prime powers and supports reconstruction of the original table.

### Multiplication and inversion

Multiplying two Dirichlet series gives the convolution
`c(n) = ∑_{d|n} a(d) b(n/d)`. For instance, squaring ζ gives the divisor
count, while inverting ζ gives the Möbius function μ.

```rust
use puremp::{Int, lfunctions::DirichletSeries};

let zeta = DirichletSeries::zeta(12)?;
let divisors = zeta.pow(2)?;
assert_eq!(divisors.coefficient(12), Some(&Int::from(6)));
assert_eq!(divisors.summatory(12)?, Int::from(35));
let mu = zeta.inverse()?;
assert_eq!(mu.coefficient(6), Some(&Int::ONE));
assert_eq!(mu.coefficient(12), Some(&Int::ZERO));
assert_eq!(mu.convolve(&divisors)?, zeta);

let sigma = DirichletSeries::divisor_sigma(1, 12)?;
let identity = mu.convolve(&sigma)?;
assert_eq!(identity.coefficient(12), Some(&Int::from(12)));
assert_eq!(identity.partial_sums()?[11], Int::from(78));
# Ok::<(), puremp::Error>(())
```

Inversion over the integers requires a(1) = ±1. For nonzero a(1) a
single recurrence computes any integral power that stays in the ring.
Let Ω(n) count prime factors with multiplicity and set
`D(a)(n) = Ω(n) a(n)`. The identity Ω(mn) = Ω(m) + Ω(n) gives the
product rule under convolution. For b = aʳ this yields

```text
a(1) Ω(n) b(n) = ∑_{dm=n, d>1} (r Ω(d) − Ω(m)) a(d) b(m),  n > 1.
```

The recurrence visits O(N log N) divisor pairs, independent of the
size of the signed exponent. If a(1) vanishes, a positive power r
has no terms before index 2ʳ.

Dense tables first try checked 64-bit arithmetic. Any overflow in
the inputs, products or intermediate sums triggers a retry with
arbitrary-precision integers. For sparse data the general algorithms
skip zero rows. Squaring pairs the terms indexed by (d, m) and
(m, d) and visits each diagonal term once.

When dense coefficients require arbitrary precision, a few coprime
pairs can quickly rule out multiplicativity. Before using Euler
products, the implementation checks **every** mixed index in both
inputs against the coprime splits in one `EulerProductPlan`.
Convolution, inversion and signed powers then need divisor sums
only at prime powers. The plan fills each remaining coefficient
with one multiplication.

In a local release run on 65,536 small dense entries, convolution
took 1.42 ms and the general algorithm took 6.13 ms. For σ₁₁
convolved with σ₅ the corresponding times were 9.86 ms and
40.73 ms, including verification of both tables. Sparse convolution
took about 0.25 ms with either method. To compare the general
and selected algorithms on dense, sparse, wide and multiplicative
inputs, run

```sh
cargo test --release --no-default-features --features lfunctions \
  --lib series_arithmetic_timings -- --ignored --nocapture --test-threads=1
```

### Exact convolution roots and rational powers

For a nonempty prefix with a(1) = 1, `root(k)` returns the unique
integer prefix b with b(1) = 1 whose k-fold convolution equals a.
`pow_ratio(p, q)` solves bᵠ = aᵖ with the same normalization and
reduces p/q before computing. It accepts any `i64` numerator,
including negative values. Both the degree k and the denominator q
must be positive `u64` values.

These operations test integrality **only through the supplied bound**.
For example, [1, 2, 0] has square root [1, 1, 0]. Appending zero to
the input would require 2 b(4) + b(2)² = 0, so the fourth coefficient
would be −1/2. A nonintegral coefficient gives `Error::Domain`, as
does a zero degree or denominator, an empty prefix or a(1) ≠ 1.
The normalization requirement applies even when p/q is an integer.

```rust
use puremp::{Error, Int, lfunctions::DirichletSeries as D};

let divisors = D::divisor_sigma(0, 100)?;
let zeta = D::zeta(100)?;
assert_eq!(divisors.root(2)?, zeta);
assert_eq!(divisors.pow_ratio(-3, 2)?, zeta.pow(-3)?);
let a = D::new([1, 2, 0, 0].map(Int::from).to_vec())?;
assert_eq!(a.truncate(3)?.root(2)?.coefficients(), [1, 1, 0].map(Int::from));
assert_eq!(a.root(2), Err(Error::Domain));
# Ok::<(), Error>(())
```

In Python the same operations return a new `DirichletSeries` and
raise `ValueError` on nonintegral output.

```python
from puremp import DirichletSeries

d = DirichletSeries.divisor_sigma(0, 100)
zeta = DirichletSeries.zeta(100)
assert d.root(2) == zeta
assert d.pow_ratio(-3, 2) == zeta**-3
```

The C functions `puremp_dirichlet_series_root` and
`puremp_dirichlet_series_pow_ratio` borrow the input and return
an owned series or `NULL` on error. Release a successful result
with `puremp_dirichlet_series_free`.

The product rule for D from the power recurrence gives
`q a ∗ D(b) = p D(a) ∗ b`. At n > 1 solve

```text
q Ω(n) b(n) = ∑_{dm=n, d>1} (p Ω(d) − q Ω(m)) a(d) b(m).
```

Each b(m) on the right is already known, and the division must
be exact. Conversely the recurrence forces D(bᵠ ∗ a⁻ᵖ) to vanish.
Since Ω(n) > 0 for n > 1, the normalized quotient is the unit.
For verified multiplicative data the calculation needs only the
prime powers, with Ω(ℓʲ) = j for each prime ℓ.

On a dense prefix of length 8,192 a local release run recovered
a cube root in 0.21 ms. Expanding the finite binomial series took
2.25 ms. To compare these methods on dense, large-integer and
multiplicative inputs, run

```sh
cargo test --release --no-default-features --features lfunctions \
  --test dirichlet_roots root_timings -- --ignored --nocapture
```

### Divisor tables

`DirichletSeries::divisor_sigma(k, n)` produces all σₖ values through
n, including the divisor counts for k = 0. The sieve shares the
[Eisenstein series](eisenstein_series.md) recurrence. For p prime,
σₖ(p) = 1 + pᵏ. At pm it multiplies σₖ(p) by σₖ(m), subtracting
pᵏ σₖ(m/p) when p divides m. Each composite index needs only one
prime divisor. The sieve stores these divisors in 16 bits since every
composite n ≤ 2²⁰ has a prime divisor at most 1024.

### Summing divisor functions at large endpoints

Use the associated functions on `DirichletSeries` when only the total
is needed. The endpoint is inclusive and zero gives the empty sum.

```rust
use puremp::{Int, lfunctions::DirichletSeries as D};

assert_eq!(D::divisor_count_summatory(12)?, Int::from(35));
assert_eq!(D::divisor_sigma_summatory(1, 12)?, Int::from(127));
assert_eq!(D::divisor_sigma_summatory(2, 1_000_000_000_000)?,
           "400685634387260677698918846901198264".parse()?);
# Ok::<(), puremp::Error>(())
```

For `r = floor(√N)`, every pair dm ≤ N has d ≤ r or m ≤ r. Summing
dᵏ over those two regions and removing the overlap gives

```text
∑_{n≤N} σₖ(n) = ∑_{j≤r} [jᵏ (qⱼ − r) + Sₖ(qⱼ)]
qⱼ = floor(N/j),    Sₖ(x) = 1ᵏ + ⋯ + xᵏ.
```

For k = 0 the result reduces to twice the sum of the quotients minus r².
Small powers use integer closed forms where they fit. For larger terms
the algorithm builds one Faulhaber polynomial, shares its coefficients
across all quotients and divides by the common denominator once. Very
short ranges can instead sum `dᵏ floor(N/d)` directly.

The divisor count and sum of divisors allow N ≤ 2⁴⁸, at most 2²⁴
quotients. Higher powers require N ≤ 2⁴⁰, k ≤ 512 and
`r (k+1)² ≤ 2²⁸`. This bounds both the number of polynomial terms and
the growth of their integer operands. Exceeding any limit gives
`Error::ResourceLimit`.

In one local release run, summing σ₁ through 65,536 took 2.17 ms
by constructing a coefficient table and 0.66 µs by the hyperbola
method. Through 10¹² the same direct method took 1.94 ms. To compare
the results and time both methods locally, run

```sh
cargo test --release --no-default-features --features lfunctions --test summatory divisor_timings -- --ignored --nocapture
```

### Mertens and summatory totient functions

`DirichletSeries::mertens(n)` returns the sum M(n) of the Möbius
function μ over 1 through n. `DirichletSeries::euler_phi_summatory(n)`
sums Euler's totient φ over the same interval, including φ(1) = 1.
Both return zero at n = 0. The maximum endpoint is 2⁴⁰. Larger
endpoints give `Error::ResourceLimit`.

Use `MertensPlan` to share the sieve between different endpoints.
Calling `mertens_and_totient` also shares the larger Möbius sums
between the two results. Queries above the plan's inclusive bound
give `Error::Domain`.

```rust
use puremp::{Int, lfunctions::{DirichletSeries, MertensPlan}};

assert_eq!(DirichletSeries::mertens(10)?, Int::from(-1));
assert_eq!(DirichletSeries::euler_phi_summatory(10)?, Int::from(32));
let plan = MertensPlan::new(10_000_000)?;
assert_eq!(plan.mertens(1_000_000)?, Int::from(212));
let (m, phi) = plan.mertens_and_totient(10_000_000)?;
assert_eq!(m, Int::from(1037));
assert_eq!(phi, Int::from(30_396_356_427_242u64));
# Ok::<(), puremp::Error>(())
```

For a plan through N, a blocked sieve tabulates M through B near
N^(2/3), capped at 2²² and always at least floor(√N). The identity
`∑_{dm≤x} μ(d) = 1` holds for every positive x. Split at
r = floor(√x), write qⱼ = floor(x/j) and isolate the term M(x) to get

```text
M(x) = 1 + r M(r) − x − ∑_{j=2}^r (M(qⱼ) + μ(j) qⱼ).
```

For a query n ≤ N the only extra values needed have x = floor(n/i)
with i ≤ h = floor(n/(B+1)). Fill them in decreasing order of i.
Each qⱼ = floor(n/(ij)) is either in the sieve or at the already
computed index ij. The second result then follows from φ = μ ∗ id,
where id(j) = j. With x = n and T(j) = j(j+1)/2,

```text
∑_{j≤n} φ(j) = ∑_{j=1}^r (μ(j) T(qⱼ) + j M(qⱼ)) − T(r) M(r).
```

The plan stores B+1 signed 32-bit sums and fewer than 2¹⁶ pairs of
64-bit words for frequent quotients. Each query needs at most 2¹⁸
additional 64-bit words. For N < 2³⁴, h ≤ √N < 2¹⁷. For larger N,
B = 2²² so h < 2¹⁸. The total number of terms in the M recurrence
is at most `∑_{i≤h} √(n/i) ≤ 2√(nh) ≤ 2³⁰`. The final totient sum
uses at most 2²⁰ more terms.

In a local release build, separate calls through 10¹⁰ took 40.0 ms
together. Building the plan took 7.31 ms and a joint query took
12.82 ms. To compare both methods locally, run

```sh
cargo test --release --no-default-features --features lfunctions --test summatory mertens_timings -- --ignored --nocapture
```

### Squarefree and higher-power-free counts

A k-free positive integer has no divisor dᵏ with d > 1. Both
`DirichletSeries::squarefree_count(n)` and
`DirichletSeries::power_free_count(k, n)` include the endpoint n,
return zero at n = 0 and accept every `u64` endpoint.
`PowerFreePlan` reuses the sieve at any smaller endpoint.
An exponent below two or a query above the plan's bound gives
`Error::Domain`. Every `u64` above zero is k-free for k ≥ 64.

```rust
use puremp::{Int, lfunctions::{DirichletSeries, PowerFreePlan}};

let squares = PowerFreePlan::new(2, 1_000_000_000_000)?;
assert_eq!(squares.count(10)?, Int::from(7));
assert_eq!(squares.count(squares.through())?, Int::from(607_927_102_274u64));
assert_eq!(DirichletSeries::power_free_count(3, 100)?, Int::from(85));
# Ok::<(), puremp::Error>(())
```

Möbius inversion counts k-free integers by summing μ(d) over
dᵏ i ≤ n. For d above a cutoff s near n^(1/(k+1)), count these
pairs in order of i. With xᵢ = floor((n/i)^(1/k)) and
L = floor(n/(s+1)ᵏ), the resulting count is

```text
∑_{d≤s} μ(d) floor(n/dᵏ) + ∑_{i≤L} (M(xᵢ) − M(s)).
```

For k ≥ 3, the largest xᵢ is at most 2,642,245. For squares the
plan through N sieves only to D near N^(2/5). For the remaining
h = floor(n/(D+1)²) values use the Mertens recurrence above,
in decreasing order of i. Its argument floor(xᵢ/j) equals x_{i j²}.
Whenever this exceeds D, the entry at i j² ≤ h is already available.
The recurrence uses at most (4/3) n^(1/4) h^(3/4) terms, by summing
(n/i)^(1/4) over i ≤ h. Since h ≤ 7,131, this is below 68 million
terms even at the largest endpoint.

The plan stores M densely through at most 2¹⁹. Further blocks use
two 64-bit sign masks and one 32-bit prefix per 64 indices. Including
the reciprocal table, the largest sieve through 50,888,704 uses
less than 22 MiB. A query uses at most 64 KiB for the h extra sums.
In a local release build, a squarefree count through 10¹² took
193 µs in one call and 87 µs with a shared sieve. A direct sum
using all Möbius values through √n took 4.70 ms. To repeat the
comparison and time larger endpoints, run

```sh
cargo test --release --no-default-features --features lfunctions --test power_free squarefree_timings -- --ignored --nocapture
```

In Python, pass integer endpoints from 0 through `2**64 - 1`.
The counts are `puremp.Int` values.

```python
from puremp import DirichletSeries, PowerFreePlan

plan = PowerFreePlan(3, 10**12)
assert plan.count(100) == 85
assert plan.count(plan.through) == 831_907_372_522
assert DirichletSeries.squarefree_count(10**6) == 607_926
```

### Character twists

Twisting by a real character multiplies each coefficient by 0, 1
or −1. For a character of any order r, `twisted_summatory` returns
the sum through a chosen index in r parts, one for each phase
exp(2πi e/r).

```rust
use puremp::{Int, lfunctions::{DirichletCharacter, DirichletSeries}};

let beta = DirichletCharacter::quadratic(-4)?;
let a = DirichletSeries::new((1..=6).map(Int::from).collect())?;
let b = a.twist(&beta)?;
assert_eq!(b.coefficients(), [1, 0, -3, 0, 5, 0].map(Int::from));
let parts = a.twisted_summatory(&beta, 6)?;
assert_eq!(&parts[0] - &parts[1], b.summatory(6)?);
# Ok::<(), puremp::Error>(())
```

### Recovering local factors

For a normalized multiplicative series, `to_euler_product` recovers
the denominator at each prime by inverting the known local coefficients.
It verifies multiplicativity by splitting each index into its largest
prime divisor’s full power and the coprime remaining factor. To inspect
only the powers of a single prime, call `euler_factor`.

```rust
use puremp::{Int, lfunctions::DirichletSeries};

let sigma = DirichletSeries::divisor_sigma(1, 25)?;
let local = sigma.euler_factor(5)?;
assert_eq!(local.polynomial().coeffs(), [1, -6, 5].map(Int::from));

let mut factors = sigma.to_euler_product()?.into_iter();
let rebuilt = DirichletSeries::from_euler_product(25, |p| {
    let (prime, local) = factors.next().unwrap();
    assert_eq!(prime, p);
    Ok(local)
})?;
assert_eq!(sigma, rebuilt);
# Ok::<(), puremp::Error>(())
```

The denominator at p is determined only through exponent
⌊logₚ N⌋. For example, the table above includes a(5²) but ends before
a(7²), so it determines the quadratic term for 5 and only the linear
term for 7. Reusing a factor beyond its known order requires additional
information.

### Repeated Euler products

`EulerProductPlan` stores the coprime split of each integer through N.
Reuse the plan when the local factors change but N stays fixed. Each
expansion computes the prime powers first. A single pass then fills
the remaining coefficients in order, with one product per composite
index that is not a prime power.

```rust
use puremp::{Int, lfunctions::{DirichletSeries, EulerFactor, EulerProductPlan}};

let plan = EulerProductPlan::new(1024)?;
let zeta = plan.expand(|_| EulerFactor::new(vec![Int::ONE, -Int::ONE]))?;
let square = plan.expand(|_| EulerFactor::new(vec![Int::ONE, Int::from(-2), Int::ONE]))?;
assert_eq!(square, zeta.convolve(&zeta)?);
assert!(square.is_multiplicative());
assert_eq!(square, DirichletSeries::divisor_sigma(0, 1024)?);
# Ok::<(), puremp::Error>(())
```

To measure locally, run the following manual benchmark.

```sh
cargo test --release --no-default-features --features lfunctions \
  --test lfunctions_benchmark -- --ignored --nocapture --test-threads 1
```

The harness checks equality before recording nine alternating pairs.
It reports the two median times and their ratio. The Euler row compares
one-shot expansion against a reused plan, excluding plan construction.
The divisor sum rows compare the sieve with both an Euler product
and convolution with a precomputed table of powers. In a local
release run the sieve built σ₃ in 0.80 ms and the Euler product
took 1.60 ms. At σ₁₁ both took about 5.25 ms. The last arithmetic
row compares binary exponentiation by convolution with the Ω
recurrence. Each table has 65,536 entries.

### Evaluating a finite Dirichlet polynomial

For a table through N, evaluate F(s) = ∑_{1≤n≤N} a(n) n^(−s) with
`checked_partial_sum` at a real argument or `checked_complex_partial_sum`
at a complex one. These functions include exactly the known terms.
For example, the first four terms of ζ at s = 1 sum to 25/12 even
though the infinite sum diverges.

```rust
use puremp::{Float, Rational, RoundingMode::Nearest, lfunctions::DirichletSeries};

let z = DirichletSeries::zeta(4)?;
let h: Rational = "25/12".parse()?;
assert_eq!(z.partial_sum_at_integer(1)?, h);
assert_eq!(z.partial_sum_at_integer(-2)?, Rational::from(30));
let s = Float::from_f64(1., 53, Nearest);
assert_eq!(z.checked_partial_sum(&s, 100, Nearest)?, Float::from_rational(&h, 100, Nearest));
# Ok::<(), puremp::Error>(())
```

Use `checked_partial_sum_derivative` or `checked_complex_partial_sum_derivative`
for the derivative of the same polynomial. Each term gains a factor
−ln n, so a(1) has no effect.

```rust
use puremp::{Float, Int, RoundingMode::Nearest, lfunctions::DirichletSeries};

// At s=1, the two derivative terms −ln(2)/2 and ln(4)/4 cancel.
let a = DirichletSeries::new([7, 1, 0, -1].map(Int::from).to_vec())?;
let one = Float::from_f64(1., 53, Nearest);
assert!(a.checked_partial_sum_derivative(&one, 120, Nearest)?.is_zero());
# Ok::<(), puremp::Error>(())
```

The ordinary evaluator visits indices in a tree. The children of m are mp for
primes p at most the smallest prime factor of m, with no restriction
at m = 1. Every index has exactly one nonincreasing prime factorization,
so this visits each term once. The edge to mp has weight p^(−s). Only
primes need a transcendental power and only primes up to √N occur
below the first level. The coefficients can be arbitrary integers.
For derivatives, each step adds −ln p to the logarithmic weight of
the parent. Near zero, a [Taylor expansion in logarithmic moments](finite_rounding.md)
can resolve much smaller components.

For a sparse table the evaluator keeps just the paths from nonzero
coefficients to the root. Dividing an index by its smallest prime
factor gives its parent. For example, the term at 30 follows the
path 1 → 5 → 15 → 30 even if the coefficients at 5 and 15 vanish.
If M is the last nonzero index, this method applies when M ≥ 256
and at most min(M/64, 4096) indices above 1 have nonzero coefficients.
It needs a sieve only through √M. Sorting the retained primes
preserves the order of operations and the directed bounds for both
the value and the derivative.

For real s = k/d in lowest terms, groups of indices r mᵈ with the
same d-th-power-free part r have a common factor r^(−s). The remaining
weights m^(−k) are rational. When the numerical bounds disagree, the
algorithm can resolve exact cancellation by summing these weights.
For example, at s = 1/2 the two terms 2^(−s) and −2·8^(−s) cancel.
For derivatives, expand ln n as ∑ vₚ(n) ln p and accumulate exact
weights for each pair (r,p). If all vanish, the derivative is zero.

The numerical methods require |Re(s)| ≤ 256, |Im(s)| ≤ 65536 and
8192 working bits including guards. Each component is rounded once.
Unresolved rounding or extreme exponents give `Error::ResourceLimit`.
The exact method `partial_sum_at_integer(s)` limits |s| times the
sum of the bit lengths of indices n ≥ 2 with a(n) ≠ 0 to 2²⁴.

In a local release build the first 4,096 terms of ζ(1/2+3i) at 128
bits took 9.81 ms using prime powers and 41.23 ms evaluating every
term directly. To repeat the equality check and nine alternating
timing pairs, run

```sh
cargo test --release --no-default-features --features std,lfunctions --lib dirichlet_polynomial_timings -- --ignored --nocapture
```

With eight active terms through 1,048,576 at the same argument
and precision, the sparse tree reduced the median time for the
value from 72.1 ms to 1.9 ms and for the derivative from 264.9 ms
to 2.5 ms in a local run. The following test compares both
endpoints of each component and times five alternating pairs.
It exercises the underlying trees directly, including for a tiny
argument where the rounded methods normally use the Taylor expansion.

```sh
cargo test --release --no-default-features --features std,lfunctions --lib sparse_dirichlet_timings -- --ignored --nocapture
```

### Enclosing an infinite series

With `interval`, `enclose_sum` and `enclose_complex_sum` also account
for omitted terms. **The caller must supply a valid bound**
|a(n)| ≤ C nᵏ for every n > N. A prefix alone cannot establish one.
The constant C is a nonnegative rational and k is a signed integer.
A zero constant encloses a finite polynomial.

For C > 0 set δ = Re(s) − k − 1 and M = N + 1. The method requires
δ > 0. Bounding the first omitted term and then integrating x^(−1−δ)
from M to infinity gives an absolute error at most
C M^(−δ) (1/M + 1/δ). This also works for an empty prefix. The real
and imaginary intervals include rounding error in the known terms.
They can be wide when δ is small.

The same coefficient bound also works for `enclose_sum_derivative`
and `enclose_complex_sum_derivative`. The error bound above is
multiplied by ln M + 1/δ. To see this, write ln n = ln M + ln(n/M).
For n > M and n−1 ≤ x ≤ n, ln(n/M) ≤ ln(x/M) + 1/M. Integrating
this upper bound times x^(−1−δ) from M to infinity adds
M^(−δ) (1/δ² + 1/(Mδ)) before multiplication by C.

```rust
# #[cfg(feature = "interval")]
# {
use puremp::{Float, Rational, RoundingMode::Nearest, lfunctions::DirichletSeries};

// Every omitted coefficient of the Riemann zeta function equals 1.
let z = DirichletSeries::zeta(100)?;
let s = Float::from_f64(12., 53, Nearest);
let enclosure = z.enclose_sum(&s, &Rational::ONE, 0, 110)?;
let value = enclosure.unique_rounding(53, Nearest)?.unwrap();
assert_eq!(value, s.checked_riemann_zeta(53, Nearest)?);
# }
# Ok::<(), puremp::Error>(())
```

### Work limits

The inclusive bound is at most 2²⁰. Integer coefficient tables and
partial accumulations have a budget of 2²² magnitude limbs of 64 bits
each. The initial coefficient raised to a power in the Ω recurrence is
limited to 2²⁴ bits. `divisor_sigma` supports exponents through 512.
Oversize requests return `Error::ResourceLimit`. The bounds apply to
individual tables and do not cover a caller's local factor callback.
