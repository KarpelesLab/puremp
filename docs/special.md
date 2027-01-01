# Checked real special functions

Enable the `float` feature to use these methods, including in a
`no_std` build with an allocator. Each checked method takes the desired
precision in bits and a rounding mode. On success it returns the correctly
rounded value for the stored binary inputs. A decimal rounded on input
can change the answer, especially near a pole or a branch point.

## Hyperbolic differences and ratios

`coshm1(x)` computes cosh(x) − 1 directly. Its leading term is x²/2,
which can be far below the spacing of representable values near one.
`sinhc`, `tanhc` and `asinhc` compute sinh(x)/x, tanh(x)/x and asinh(x)/x
respectively. All three return one at zero. The four functions also have
outward-rounded interval versions.

```rust
use puremp::{Float, RoundingMode::{Nearest, TowardPositive}};

let one = Float::from_f64(1., 96, Nearest);
let x = one.ldexp(-2000);
let (s, c) = x.checked_sinh_cosh(96, Nearest)?;
assert_eq!(s, x);
assert_eq!(c, one);
assert_eq!(x.checked_coshm1(96, Nearest)?, one.ldexp(-4001));
assert_eq!(x.checked_sinhc(96, TowardPositive)?, one.next_up());
# Ok::<(), puremp::Error>(())
```

Use `checked_sinh_cosh` when both results are needed. The pair can share
the exponential or series calculation, with each result rounded separately.
All five checked methods offer a `_with_limit` variant to cap working
precision.

## Logistic functions

Use `checked_sigmoid` to convert log odds to a probability and
`checked_logit` for the inverse on the open interval `(0,1)`. For
log likelihoods, `checked_log_sigmoid(x)` retains the small negative
tail even when the probability rounds to one. The related function
`softplus(x)` gives ln(1 + exp(x)) and equals −log_sigmoid(−x).

```rust
use puremp::{Float, RoundingMode::Nearest};
let x = Float::from_f64(1000., 128, Nearest);
let one = Float::from_f64(1., 128, Nearest);
assert_eq!(x.checked_sigmoid(128, Nearest)?, one);
let log_p = x.checked_log_sigmoid(128, Nearest)?;
assert!(log_p < Float::zero(128));
assert_eq!(log_p, -(-x).checked_softplus(128, Nearest)?);
# Ok::<(), puremp::Error>(())
```

The four functions also provide `checked_*_with_limit` methods and
outward-rounded interval bounds. For predictions from fitted coefficients
see [logistic regression](stats.md#multiple-predictors).

## Inverting probabilities

Use the smaller probability directly. Suppose the upper tail probability
of a gamma variable with shape 1 and unit scale is 2⁻¹⁰⁰⁰. At 128 bits,
subtracting it from one would give exactly one.

```rust
use puremp::{Float, Int, RoundingMode::Nearest};
fn main() -> puremp::Result<()> {
    let q = Float::from_int_exp(&Int::ONE, -1000, 1, Nearest);
    let a = Float::from_int(&Int::ONE, 128, Nearest);
    let cutoff = a.checked_gamma_q_inv(&q, 128, Nearest)?;
    assert_eq!(cutoff, -q.ln(128, Nearest));
    Ok(())
}
```

| Forward operation on shape `a` | Inverse with respect to `x` |
|---|---|
| `checked_gamma_p(&x, p, m)` | `checked_gamma_p_inv(&q, p, m)` |
| `checked_gamma_q(&x, p, m)` | `checked_gamma_q_inv(&q, p, m)` |
| `checked_regularized_beta(&b, &x, p, m)` | `checked_regularized_beta_inv(&b, &q, p, m)` |
| `checked_regularized_beta_complement(&b, &x, p, m)` | `checked_regularized_beta_complement_inv(&b, &q, p, m)` |

Positive shapes and probabilities in [0, 1] are required. The search
compares each candidate with the exact root through directed evaluations
of the forward function. It first brackets the binary exponent, then
determines the significand one bit at a time. In nearest mode it explicitly
checks the midpoint, including ties. The search interval for interior
roots is 2⁻⁶⁵⁵³⁶ to 2⁶⁵⁵³⁶. Special cases can bypass the search.

## Branches and normalizations

- `x.checked_lambert_w(p, mode)` selects the real solution of w exp(w) = x
  with w ≥ −1. For −1/e ≤ x < 0, `checked_lambert_wm1` selects w ≤ −1.
- `checked_ei` evaluates the real exponential integral at nonzero x,
  taking the principal value on the positive axis. `checked_e1` evaluates
  E₁(x) = −Ei(−x) for x > 0.
- `checked_fresnel_s` and `checked_fresnel_c` use phase πt²/2 and
  integrate from zero to x. Both approach 1/2 as x tends to +∞.
  The calculation retains the signed corrections to 1/2 at large
  positive x and to x for C near zero until the final rounding step.
- `checked_dawson` evaluates exp(−x²) ∫₀ˣ exp(t²) dt and preserves signed
  zero. The related `checked_erfcx` evaluates exp(x²) erfc(x). Use the
  scaled function directly for large positive x to avoid overflow in exp(x²).
- `checked_erfi` gives the real value of −i erf(ix). For x large enough
  to cause overflow in exp(x²), use Dawson's integral to evaluate the
  scaled quantity √π exp(−x²) erfi(x)/2.

## Sine and cosine integrals

The receiver is the upper integration limit x in radians. The following
functions use the real branch of the logarithm.

| Rust method | Definition | Domain |
|---|---|---|
| `checked_si` | Si(x) = ∫₀ˣ sin(t)/t dt | All real x |
| `checked_ci` | Ci(x) = γ + ln(x) − Cin(x) | x > 0 |
| `checked_cin` | Cin(x) = ∫₀ˣ (1 − cos(t))/t dt | All real x |
| `checked_si_ci` | The pair (Si(x), Ci(x)) | x > 0 |

Si is odd and preserves signed zero. Cin is even and returns positive
zero at either zero. Its leading term is x²/4. The direct series retains
this term when subtracting Ci from γ + ln|x| would lose it.

```rust
use puremp::{Float, RoundingMode::Nearest};

let x = Float::from_f64(1., 96, Nearest);
let (si, ci) = x.checked_si_ci(96, Nearest)?;
assert_eq!(si.to_f64(), 0.946083070367183);
assert_eq!(ci.to_f64(), 0.33740392290096816);
assert_eq!(x.ldexp(-500).checked_cin(96, Nearest)?, x.ldexp(-1002));
# Ok::<(), puremp::Error>(())
```

The series uses fixed-point integer arithmetic. Its truncation bound
allows for growth before the largest term.
Near zero the sign of the first omitted term can decide directed
rounding. For large x the pair shares a single phase reduction and
two [auxiliary asymptotic series](https://dlmf.nist.gov/6.12#ii).
Their remainders are bounded by the first omitted terms. The ascending
series supports |x| ≤ 16,384 and the maximum degree is 2²⁰. Larger
arguments require the asymptotic bounds to certify both endpoints
at the requested precision. The leading binary exponent is limited
to ±65,536.

## Hyperbolic and exponential integrals

`checked_shi` evaluates Shi(x) = ∫₀ˣ sinh(t)/t dt and preserves signed
zero. For positive x, `checked_chi` evaluates
Chi(x) = γ + ln(x) + ∫₀ˣ (cosh(t) − 1)/t dt. Call `checked_shi_chi` for
both values at the same positive argument.

```rust
use puremp::{Float, RoundingMode::Nearest};

let x = Float::from_f64(1., 96, Nearest);
let (shi, chi) = x.checked_shi_chi(96, Nearest)?;
assert_eq!(shi.to_f64(), 1.0572508753757286);
assert_eq!(chi.to_f64(), 0.8378669409802082);
# Ok::<(), puremp::Error>(())
```

For positive x, Shi(x) + Chi(x) = Ei(x) and Shi(x) − Chi(x) = E₁(x).
Use `checked_e1` for the difference. At large x the two hyperbolic
integrals can round to the same number even though E₁(x) remains
strictly positive.

Near zero these functions share the series for Si and Cin with
positive terms. For large x the pair shares an expansion for Ei(x)
whose error bound also covers ±E₁(x). E₁ has its own alternating
expansion. The implementation keeps the binary exponent separate
until after rounding so an intermediate exponential can exceed the
output range. The ascending series has the same argument and degree
limits as the sine and cosine integrals.

## Complex arguments

With `complex` and `float`, the methods `checked_erf`, `checked_erfc`,
`checked_erfi`, `checked_dawson`, `checked_bessel_j` and `checked_bessel_i`
also accept a `Complex<Float>` receiver. Bessel methods take a signed
integer order of magnitude at most 65,536 before the output precision and
rounding mode.

Axis arguments use real identities. Elsewhere, the sum of absolute
components is limited to 32 for the error functions and Dawson, and
4096 for Bessel J and I. A geometric bound covers omitted terms in
each component of the power series. Working precision grows with the
estimated cancellation. Evaluation retries until both components round
unambiguously or the precision or series budget is exhausted.

Four more functions take a `Complex<Float>` receiver and the same
`(p, mode)` arguments as their real counterparts.

- `checked_gamma` and `checked_ln_gamma` have poles at the nonpositive
  integers. Log gamma is real on the positive axis and continues without
  wrapping its phase. At a nonintegral x < 0, the phase on the upper lip
  is −π ceil(−x). For example, log Γ(−1.5 + 0i) has phase −2π.
- `checked_riemann_zeta` (alias `checked_zeta`) has a pole at 1.
  Euler–Maclaurin summation encloses both components off the real axis.
- `checked_lambert_w` solves W exp(W) = z on the principal branch.
  Its cut extends left from −1/e. For arguments in the upper half-plane,
  the imaginary part of W lies between zero and arg(z). A monotone
  equation in this variable isolates the root. A series handles tiny z.

For both cuts, imaginary +0 selects the upper lip and −0 selects the
lower lip. Poles return `Error::Domain`. Real values on the real axis
use the scalar implementation. The complex algorithms allow up to 8192
working bits, including guard bits. Gamma and log gamma require real
part ≥ −1024 and component magnitudes ≤ 2³⁰. Zeta requires |Re(z)| ≤ 256
and |Im(z)| ≤ 65536. Lambert W bounds the leading binary exponent of
each nonzero component by ±65536. Excessive exponents or unresolved
rounding can give `Error::ResourceLimit` even within these ranges.

## Hypergeometric series

The receiver is the argument x. Pass parameters in the order shown below,
then the output precision and rounding mode.

| Function | Rust call |
|---|---|
| Confluent limit ₀F₁ | `x.checked_hypergeometric_0f1(&b, p, mode)` |
| Kummer ₁F₁ | `x.checked_hypergeometric_1f1(&a, &b, p, mode)` |
| Gauss ₂F₁ | `x.checked_hypergeometric_2f1(&a, &b, &c, p, mode)` |
| Generalized pFq | `x.checked_hypergeometric_pfq(&upper, &lower, p, mode)` |

A nonpositive integer in any lower parameter gives `Error::Domain`.
A nonpositive integer upper parameter terminates the series, so the method can evaluate an
exact polynomial even outside the usual convergence radius. For example,
₂F₁(−2, 1, 1, x) = (1 − x)².

```rust
use puremp::{Float, RoundingMode::Nearest};
fn main() -> puremp::Result<()> {
    let f = |x| Float::from_f64(x, 80, Nearest);
    let x = f(3.0);
    let value = x.checked_hypergeometric_2f1(&f(-2.0), &f(1.0), &f(1.0), 80, Nearest)?;
    assert_eq!(value, f(4.0));
    Ok(())
}
```

For nonterminating ₂F₁, x may be any finite value below 1. At x = 1,
Gauss's gamma quotient applies when c − a − b > 0. Beyond the central
region, successive Taylor expansions of the hypergeometric differential
equation continue both the value and derivative. Bounding pairs of terms
by a geometric series encloses both tails. This works even when the
parameters differ by integers. Each attempt has a budget of 2048 steps
and 2²⁰ Taylor terms.

For pFq, pass two slices of up to 64 `Float` values each. After matching
upper and lower parameters cancel, nonterminating series with p ≤ q
converge for all finite x. With p = q + 1 the series needs |x| < 1,
except for ₁F₀ and ₂F₁ which also allow the negative real axis and
convergent values at one. The direct series uses up to min(128w + 1024,
2²⁰) terms at w working bits. Exceeding the term budget gives
`Error::NoConvergence`.

## Orthogonal polynomials

Call the method on x with the degree `n: u32`, precision and rounding mode.
The following normalizations determine which polynomial you get.

| Method | Normalization |
|---|---|
| `checked_legendre` | Pₙ(1) = 1 |
| `checked_laguerre` | Ordinary Lₙ(0) = 1 |
| `checked_hermite` | Physicists' H₁(x) = 2x |
| `checked_chebyshev_t` | First kind, T₁(x) = x |
| `checked_chebyshev_u` | Second kind, U₁(x) = 2x |

The recurrences use integers and round once at the end. Both these
polynomials and terminating hypergeometric series have a maximum degree
of 4096 and a work limit of 2²² bits on the estimated size of the
intermediate values. Exceeding a limit gives `Error::ResourceLimit`.

## Elliptic functions

The receiver is the parameter **m = k²**. For a modulus k = 1/2, pass
m = 1/4. Amplitudes φ are in radians. The characteristic n must be
less than one.

| Function | Call on parameter `m` |
|---|---|
| K(m), E(m), Π(n\|m) | `checked_elliptic_k(p, mode)`, `checked_elliptic_e(p, mode)`, `checked_elliptic_pi(&n, p, mode)` |
| F(φ\|m), E(φ\|m), Π(n;φ\|m) | `checked_elliptic_f(&phi, p, mode)`, `checked_incomplete_elliptic_e(&phi, p, mode)`, `checked_incomplete_elliptic_pi(&n, &phi, p, mode)` |
| sn(u\|m), cn(u\|m), dn(u\|m) | `checked_jacobi_sn(&u, p, mode)`, `checked_jacobi_cn(&u, p, mode)`, `checked_jacobi_dn(&u, p, mode)` |

The Legendre integrals accept m < 1, including negative m. At m = 1
both forms of E exist. F and incomplete Π require |φ| < π/2 in that
case. The algorithm reduces arbitrary real amplitudes by whole periods
and applies [Carlson's symmetric forms](https://dlmf.nist.gov/19.25)
and [duplication identities](https://dlmf.nist.gov/19.26.iii).
Monotonicity in each positive argument bounds the final integrals
between two explicit diagonal values.

The Jacobi functions accept 0 ≤ m ≤ 1. The small positive argument t
satisfies t − t³/3 ≤ sn(t|m) ≤ t. This initial enclosure propagates
through [Jacobi duplication](https://dlmf.nist.gov/22.8), with explicit
trigonometric and hyperbolic formulas at the endpoints.

## Spherical Bessel and Struve functions

Each Rust method takes an order, the result precision and a rounding mode.
Spherical orders are nonnegative integers (`u32`). For positive x these
functions equal √(π/(2x)) times the corresponding cylindrical function
of order n + 1/2. In particular, this fixes the scale of kₙ.

| Method | Normalization at order zero | Domain |
|---|---|---|
| `checked_spherical_bessel_j` | sin(x)/x | All real x |
| `checked_spherical_bessel_y` | −cos(x)/x | x ≠ 0 |
| `checked_spherical_bessel_i` | sinh(x)/x | All real x |
| `checked_spherical_bessel_k` | π exp(−x)/(2x) | x > 0 |

At zero, j₀ and i₀ return one and higher orders vanish. Negative
arguments have parity (−1)ⁿ for jₙ and iₙ, and (−1)ⁿ⁺¹ for yₙ.
The implementation chooses between ascending series and recurrence
from elementary functions. It allows n ≤ 65,536 and |x| ≤ 2⁴⁰.

The Struve methods `checked_struve_h` and `checked_struve_l` take
signed integer orders (`i64`). Both Hₙ and modified Lₙ have leading
term 2xⁿ⁺¹ / (π (2n+1)!!) at positive x near zero. At n = −1 the
limit is 2/π. For n < −1 zero is a pole. Both methods allow
|n| ≤ 65,536 and |x| ≤ 16,384.

## Large arguments and limits

For |x| ≤ 256, the Airy functions can use ascending series. Larger
arguments up to 2³² use [real Airy asymptotics and remainder bounds](https://dlmf.nist.gov/9.7.iii).
Integer-order Bessel functions support |n| ≤ 65,536. The argument
limit is 2¹⁰²⁴ in magnitude for J and Y and 2⁶⁰ for I and K. Y and K
require positive x. Beyond |x| = 16,384, n² must be at most 128 |x|.
When n² > |x|, the implementation starts at orders zero and one and
encloses the three-term recurrence with extra guard bits.
The [Hankel remainder](https://dlmf.nist.gov/10.17.iv) bounds J and Y.
The [modified Bessel remainder](https://dlmf.nist.gov/10.40.iii) bounds
K directly and I through [continuation of K](https://dlmf.nist.gov/10.34.E5).
A large argument can still fail to support a high requested precision
because the asymptotic series reach a smallest term and then diverge.

These methods reject invalid inputs with `Error::Domain`. They can return
`Error::ResourceLimit` or `Error::NoConvergence` when the proof does
not fit their budgets. In particular, all working precisions are bounded
by 2²⁴ bits and input leading exponents by ±65,536. Exponents outside
the representable range can give `Error::Overflow`.

For extremely small nonzero arguments, a symmetric error bound around
one can leave a directed rounding decision unresolved. For ₀F₁, ₁F₁,
₂F₁ and generalized pFq the implementation checks whether the first
correction dominates all later terms. A separate ratio bound handles
cylindrical J and I with an exact leading term. Both checks prove the
side of the rounding boundary even at arguments such as 2⁻¹⁰⁰⁰⁰.

## Special functions on intervals

Enable `interval` for outward-rounded `Interval` methods. Each method
below uses the precision of its input.

| Methods with the `checked_` prefix | Domain |
|---|---|
| `gamma`, `ln_gamma`, `digamma`, `polygamma(n)`, `e1` | Positive reals |
| `zeta` | x > 1 |
| `ei` | Either side of zero, with no zero in the interval |
| `erfi`, `erf_inv`, `erfc_inv` | Same as for individual real inputs |
| `elliptic_k`, `elliptic_e` | Parameters below 1 for K, up to 1 for E |
| `lambert_w`, `lambert_wm1` | Same as for each real branch |

For the gamma minimum the solver estimates the positive digamma root m.
The true minimum lies in [1, 2]. Convexity of log Γ gives the global lower
bound log Γ(m) − |ψ(m)| for any m in this interval. This guarantees a
valid enclosure even if the Newton estimate is imperfect.

## Python and C bindings

Python methods on `Float` use the Rust names without `checked_`. Pass the
rounding mode explicitly when evaluating a forward gamma or beta tail to
select the certified implementation. Here the upper tail is much smaller
than one unit in the last place at one.

```python
from puremp import Float, RoundingMode

shape = Float(2, 96)
q = Float(2.0**-200, 96)
x = shape.gamma_q_inv(q, precision=144)
assert shape.gamma_q(x, precision=96, rounding=RoundingMode.NEAREST) == q
```

For pFq, pass iterables of upper and lower parameters. The default
precision is the largest precision among the Python `Float` inputs.
In C, pass the pointer to each array of borrowed handles followed by
its length. Empty arrays may use a null pointer.

```python
from puremp import Float

x = Float(-31, 96)
assert x.hypergeometric_pfq([0.25, 0.75], [1.5]) == x.hypergeometric_2f1(0.25, 0.75, 1.5)
assert Float(1).spherical_bessel_j(0) == Float(1).sin()
```

With the `ffi` feature, C callers pass the receiver as the first argument.
The [header](https://github.com/KarpelesLab/puremp/blob/master/include/puremp.h)
lists the rounding modes. Forward gamma
and beta tails with a rounding argument have a `_rounded` suffix. Every
successful call returns a new handle. A failed evaluation returns `NULL`.

```c
#include "puremp.h"

int main(void) {
    PurempFloat *a = puremp_float_from_double(2.0, 96);
    PurempFloat *q = puremp_float_from_double(0x1p-200, 96);
    PurempFloat *x = puremp_float_gamma_q_inv(a, q, 144, 0);
    PurempFloat *tail = puremp_float_gamma_q_rounded(a, x, 96, 0);
    int ok = tail && puremp_float_cmp(tail, q) == 0;
    puremp_float_free(tail);
    puremp_float_free(x);
    puremp_float_free(q);
    puremp_float_free(a);
    return ok ? 0 : 1;
}
```

See [the accuracy checks](https://github.com/KarpelesLab/puremp/blob/master/docs/differential.md#special-functions-and-distributions-with-mpmath)
to compare the bindings with independent reference values.

## Parallel evaluation

Enable `parallel` alongside `float` to evaluate independent arguments
on several CPU cores. `parallel::try_map` preserves input order and
reports the first error in that order. Use `parallel::map` when you
want an individual `Result` for each argument, including failed inputs.

```rust
# #[cfg(feature = "parallel")]
# {
use puremp::{Float, RoundingMode::Nearest, parallel};

let inputs: Vec<_> = (1..=16)
    .map(|k| Float::from_f64(k as f64 / 2., 128, Nearest))
    .collect();
let values = parallel::with_threads(4, || {
    parallel::try_map(&inputs, |x| x.checked_gamma(128, Nearest))
})?;
assert_eq!(values[1], inputs[1]); // Γ(1) = 1
assert_eq!(values[5], inputs[3]); // Γ(3) = 2
# }
# Ok::<(),puremp::Error>(())
```

This also works for `Complex<Float>` with the `complex` feature.
Use larger chunks with `parallel::map_indices` to amortize thread
creation over many inexpensive evaluations. Keep each callback
independent of its neighbors and of the order of execution.
