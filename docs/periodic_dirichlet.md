
### Specifying a period

Each vector starts at index 1. The final entry applies to multiples
of the period. For example, `[1, 0, −1, 0]` gives the Dirichlet beta
function, and `[1, −1]` gives the alternating zeta function.

```rust
use puremp::{Complex, Int, Rational, lfunctions::PeriodicDirichletSeries};

let beta = PeriodicDirichletSeries::new(vec![Int::ONE, Int::ZERO, -Int::ONE, Int::ZERO])?;
assert_eq!(beta.coefficient(7), Some(&Complex::from_real(Rational::MINUS_ONE)));
assert!(beta.residue().is_zero());
assert_eq!(beta.value_at_nonpositive(0)?, Complex::from_real("1/2".parse()?));
# Ok::<(), puremp::Error>(())
```

Use `from_rationals` or `from_complex` for exact rational or complex
rational coefficients. The series converges absolutely for Re(s) > 1.
Grouping the terms by residue class gives the meromorphic continuation

```text
F(s) = q^(−s) ∑_{r=1}^q a(r) ζ(s,r/q).
```

Its only possible pole is at s=1, with residue equal to the average
of the coefficients. At s=−n use ζ(−n,x) = −B_{n+1}(x)/(n+1).
One scaled polynomial with integer coefficients evaluates all
nonzero classes. A balanced sum combines the rational terms.

### Values, derivatives and finite parts

Use `checked_complex_value_and_derivative` to obtain both F and its
derivative with respect to s. Each component rounds independently.
Real inputs and real periods also support `checked_value` and
`checked_derivative`.

```rust
use puremp::{Complex, Float, Int, RoundingMode::Nearest, lfunctions::PeriodicDirichletSeries};

let f = PeriodicDirichletSeries::new(vec![Int::ONE, -Int::ONE])?;
let s = Complex::new(Float::from_f64(1., 64, Nearest), Float::zero(64));
let (value, slope) = f.checked_complex_value_and_derivative(&s, 100, Nearest)?;
assert_eq!(value.re.to_f64(), std::f64::consts::LN_2);
assert!(slope.re.is_finite());
# Ok::<(), puremp::Error>(())
```

For a period with mean R, the regularized methods evaluate
G(s) = F(s) − R/(s−1) and G′(s), including the finite parts at 1.
The constant period `[1]` gives the familiar Euler and Stieltjes constants.

```rust
use puremp::{Float, Int, RoundingMode::Nearest, lfunctions::PeriodicDirichletSeries};

let f = PeriodicDirichletSeries::new(vec![Int::ONE])?;
let one = Float::from_f64(1., 53, Nearest);
assert_eq!(f.checked_regularized(&one, 96, Nearest)?,
           Float::checked_euler_gamma(96, Nearest)?);
assert_eq!(f.checked_regularized_derivative(&one, 96, Nearest)?,
           Float::checked_stieltjes(1, 96, Nearest)?.neg());
# Ok::<(), puremp::Error>(())
```

For a principal character period, evaluation at 1 uses the
[finite product over missing primes](dirichlet_l.md#finite-parts-at-one).
The derivative uses the quadratic term of z F(1+z). Both paths avoid
a separate Hurwitz sum for each active residue.

The Euler–Maclaurin computation works with integer bases r+kq.
Near 1, each class subtracts 1/(q(s−1)) from its integral using the
analytic function (exp(u)−1)/u. The common pole cancels exactly for
a zero-mean period. For other periods its contribution to F or F′
is restored once using exact rational arithmetic on both components.
This resolves cancellations even on diagonals where one component
of the pole vanishes.

At an integer argument an exact zero can defeat interval refinement.
If the coefficients depend only on gcd(n,q), divisor inversion gives
F(s) = ζ(s) P(s) with P(s) = ∑ b(d) d^(−s) over divisors d of q.
The implementation tests each coordinate separately when ordinary
rounding is inconclusive. For P′(s) it collects the rational coefficient
of each ln p. At s=1 the pole of ζ removes one order of vanishing, so
a zero derivative also requires the quadratic logarithm terms to cancel.
The test uses up to 65,536 input bits across the divisor coefficients
of each coordinate.

For example, the period `[1, −7, 1, 9]` gives
F(s) = (1 − 4·2^(−s))² ζ(s), so both F(2) and F′(2) are exactly zero.

A nonfinite argument, zero precision or an ordinary evaluation at a
pole gives `Error::Domain`. Numerical continuation supports |Re(s)| ≤ 256,
|Im(s)| ≤ 65536, up to 8192 working bits and at most 2¹⁹ terms per
refinement, counting only active classes. Exact nonpositive values
also use the bounds of `value_at_nonpositive`. Extreme exponents,
excessive work or inconclusive rounding give `Error::ResourceLimit`.
This can occur for exact cancellations outside the recognized cases.

### Laurent expansions

`checked_complex_laurent(n, p, mode)` returns n+1 independently
rounded coefficients of F(1+z) − R/z from degree zero through n.
Use `checked_laurent` for real periods. In the identity

```text
z F(1+z) = exp(−z log q) / q · ∑ a(r) z ζ(1+z,r/q)
```

the implementation sums the generalized Stieltjes constants by
order before multiplying by the common exponential. It uses the
exact mean of the period for the pole. The same methods for a
[Dirichlet character](dirichlet_l.md#laurent-coefficients) also
support higher-order complex roots of unity.

Orders through 256 and output precisions through 8,160 bits are
supported. Each refinement allows 2²⁶ units of work, charging
(n+1)(⌊w/6⌋ + n + 16) per active Hurwitz series at w working bits.
An unresolved rounding decision, including an unrecognized exact
zero, can give `Error::ResourceLimit`.

### When to evaluate the pair together

All active classes share the Bernoulli corrections and a cache of
powers of small integer bases. Very sparse periods skip the dense sieve.
The paired method also reuses each power and its logarithm in both sums.

The table gives median milliseconds in one local release run over nine
rotating trials at s = 1/2 + 3.25i and 96 output bits. The Hurwitz
column combines separate zeta and zeta derivative calls at 32 extra
bits. Its rounded result and the two separate periodic calls agreed
with the certified pair on every input before timing.

| Period | Active classes | Hurwitz calls | Separate periodic calls | Paired method |
|---:|---:|---:|---:|---:|
| 2 | 2 | 1.290 | 0.549 | 0.328 |
| 8 | 8 | 5.704 | 1.587 | 0.941 |
| 32 | 32 | 23.471 | 5.300 | 3.157 |
| 4096 | 1 | 0.901 | 0.746 | 0.394 |
| 65536 | 1 | 1.061 | 0.735 | 0.401 |

Run the same comparisons, including real arguments and larger heights, with

```sh
cargo test --release --no-default-features --features lfunctions --test periodic_benchmark -- --ignored --nocapture
```
