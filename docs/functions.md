# Elementary functions and interval bounds

For finite inputs in their domains, the checked `Float` methods below
certify rounding in the requested mode. They use exact special cases or
refine an enclosure until both bounds round to the same value.

| Family | Methods with a `checked_` prefix |
|---|---|
| Roots and arithmetic–geometric mean | `sqrt`, `sqrt_ratio`, `sqrt_rational`, `cbrt`, `rootn`, `recip_sqrt`, `agm` |
| Exponentials, powers and logarithms | `exp`, `expm1`, `exp2`, `exp10`, `pow`, `powi`, `pow_ratio`, `ln`, `log1p`, `log2`, `log10` |
| Shifted functions in bases 2 and 10 | `exp2m1`, `exp10m1`, `log2p1`, `log10p1` |
| Exponential ratio and remainders | `exprel` for (exp(x) − 1)/x, `expm1mx` for exp(x) − 1 − x, `log1pmx` for ln(1 + x) − x |
| Cosine minus one | `cosm1` for cos(x) − 1, `cospi_m1` for cos(πx) − 1 |
| Sums and differences in the log domain | `logaddexp`, `logsubexp`, `logsumexp`, `weighted_logsumexp`, `signed_logsumexp`, `log1mexp` |
| [Logistic functions](special.md#logistic-functions) | `sigmoid`, `sigmoid_derivative`, `log_sigmoid`, `softplus`, `logit` |
| [Binary loss](machine_learning.md#binary-loss) | `binary_cross_entropy_with_logits` |
| [Smooth activations](machine_learning.md#smooth-activations) | `silu`, `silu_derivative`, `gelu`, `gelu_derivative` |
| [Categorical probabilities and losses](machine_learning.md) | `softmax`, `log_softmax`, `softmax_entropy`, `softmax_cross_entropy`, `softmax_kl_divergence` |
| [Normalization](machine_learning.md#normalization-and-cosine-similarity) | `layer_norm`, `rms_norm`, `l2_normalize`, `cosine_similarity` |
| Error functions and related integrals | `erf`, `erfc`, `erfcx`, `erfi`, `erf_inv`, `erfc_inv`, `dawson` |
| Hypergeometric series | `hypergeometric_0f1`, `hypergeometric_1f1`, `hypergeometric_2f1`, `hypergeometric_pfq` |
| Orthogonal polynomials | `legendre`, `laguerre`, `hermite`, `chebyshev_t`, `chebyshev_u` |
| Gamma and derivatives | `gamma`, `ln_gamma`, `digamma`, `polygamma` |
| Incomplete gamma | `lower_incomplete_gamma`, `upper_incomplete_gamma`, `gamma_p`, `gamma_q`, `gamma_p_inv`, `gamma_q_inv` |
| Incomplete beta | `incomplete_beta`, `regularized_beta`, `regularized_beta_complement`, `regularized_beta_inv`, `regularized_beta_complement_inv` |
| Lambert W and exponential integrals | `lambert_w`, `lambert_wm1`, `ei`, `e1` |
| [Sine and cosine integrals](special.md#sine-and-cosine-integrals) | `si`, `ci`, `cin`, `si_ci` |
| [Hyperbolic integrals](special.md#hyperbolic-and-exponential-integrals) | `shi`, `chi`, `shi_chi` |
| Fresnel integrals | `fresnel_s`, `fresnel_c` |
| Legendre elliptic integrals | `elliptic_k`, `elliptic_e`, `elliptic_pi`, `elliptic_f`, `incomplete_elliptic_e`, `incomplete_elliptic_pi` |
| Jacobi elliptic functions | `jacobi_sn`, `jacobi_cn`, `jacobi_dn` |
| Zeta and polylogarithms | `zeta`, `riemann_zeta`, `hurwitz_zeta`, `polylog` |
| Airy and integer-order Bessel functions | `airy_ai`, `airy_bi`, `bessel_j`, `bessel_y`, `bessel_i`, `bessel_k` |
| Spherical Bessel functions | `spherical_bessel_j`, `spherical_bessel_y`, `spherical_bessel_i`, `spherical_bessel_k` |
| Struve functions | `struve_h`, `struve_l` |
| Constants | [`pi`](pi.md), `e`, `ln2`, `euler_gamma`, `catalan` |
| [Additional constants](more_constants.md) | `tau`, `sqrt_pi`, `inv_pi`, `golden_ratio`, `apery`, `glaisher`, `khinchin` |
| Circular functions and inverses | `sin`, `cos`, `sin_cos`, `tan`, `asin`, `acos`, `atan`, `atan2` |
| Cardinal sines | `sinc` for sin(x)/x, `sincpi` for sin(πx)/(πx) |
| Angles in multiples of π | `sinpi`, `cospi`, `sin_cospi`, `tanpi`, `asinpi`, `acospi`, `atanpi`, `atan2pi` |
| Hyperbolic functions and inverses | `sinh`, `cosh`, `sinh_cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| [Hyperbolic differences and ratios](special.md#hyperbolic-differences-and-ratios) | `coshm1` for cosh(x) − 1, `sinhc`, `tanhc`, `asinhc` for the corresponding functions divided by x, with value one at zero |

## Complex arithmetic and vector norms

With `float` and `complex`, `Complex<Float>` supports multiplication,
division and fused multiply-add at an explicit precision. Use
`z.checked_mul(&w, p, mode)`, `z.checked_div(&w, p, mode)` or
`z.checked_fma(&w, &b, p, mode)`. Each component rounds once, even
when a large product cancels with another term.

| Vector operation | Exact expression before rounding |
| --- | --- |
| `Complex::checked_sum` | Σ xⱼ |
| `Complex::checked_dot` | Σ xⱼ yⱼ |
| `Complex::checked_inner_product` | Σ conj(xⱼ) yⱼ |
| `Complex::checked_squared_norm` | Σ (Re(xⱼ)² + Im(xⱼ)²) |
| `Complex::checked_norm` | Square root of the exact sum of squares |

Use the inner product for orthogonal projections. For a vector with
one entry 3 + 4i, its dot product with itself is −7 + 24i, its inner
product with itself is 25 and its norm is 5. Both product routines
require equal lengths. All inputs must be finite. An empty sum gives
positive zero in each component.

## Square roots of ratios

Use `x.checked_sqrt_ratio(&y, p, mode)` to round √(x/y) directly.
An intermediate quotient can overflow or conceal the side of a
rounding boundary. The method keeps the exponent wide and tracks
the division remainder through the square root. It accepts finite
inputs with a nonzero divisor and a nonnegative ratio. For an exact
`Rational` use `Float::checked_sqrt_rational(&r, p, mode)`. The real
expression name for the two-argument operation is `sqrt_ratio(x, y)`.

## Linear interpolation

Use `a.checked_lerp(&b, &t, p, mode)` for the point a + t(b − a).
A weight of 0 returns a, 1 returns b, and weights outside that
range extrapolate. Use `a.checked_midpoint(&b, p, mode)` for t = ½.
Both methods round the exact result once, even when a + b would
overflow or a tiny weight would make 1 − t round to one. All
arguments must be finite.

In expressions use `lerp(a, b, t)` and `midpoint(a, b)`.

## Calculating in log space

Use `x.checked_logsubexp(&y, p, m)` for ln(exp(x) − exp(y)) when
x > y. One use is the logarithm of an interval probability from two
log cumulative probabilities. The computation treats the gap near zero
with `expm1` and the far tail with `log1p`. This retains the sign of a
tiny correction even when it only affects directed rounding.

For positive sums, `Float::checked_logsumexp` shares the exponential
of repeated values when a bounded table can compress the input.
Every occurrence contributes, including ties for the maximum.

For S = Σ wᵢ exp(xᵢ), `Float::checked_weighted_logsumexp` returns
ln S when S is positive. The weights may have either sign.
`Float::checked_signed_logsumexp` returns `Some((ln |S|, sign))`
with sign +1 or −1, and `None` for an exact zero. Both inputs must
have equal length and contain only finite values. The signed method
also has a `_parallel` variant.

The reduction groups equal logits and removes terms whose weights
cancel exactly before choosing the largest remaining logit. It uses
`expm1` for close logits, separates the linear term when an exact
small shift allows it, and accumulates dyadic products before
rounding. This preserves small second differences. Near unit mass,
the calculation subtracts one in the accumulator and uses `log1p`.
Unresolved cancellation can give `Error::ResourceLimit`. A zero sum
is reported only after exact cancellation of every group.

```rust
use puremp::{Float as F, RoundingMode::Nearest};
let f = |x| F::from_f64(x, 96, Nearest);
let x = [f(10000.), f(2.), f(10000.)];
let w = [f(1.), f(-1.), f(-1.)];
assert_eq!(F::checked_signed_logsumexp(&x, &w, 96, Nearest)?, Some((f(2.), -1)));
# Ok::<(), puremp::Error>(())
```

## Preserving small differences

Use `expm1(x)` for `exp(x) − 1` and `log1p(x)` for `ln(1 + x)` near zero.
The pairs `exp2m1` and `log2p1`, `exp10m1` and `log10p1` preserve small
differences in bases two and ten. All four have interval versions.
For negative x, `checked_log1mexp` gives ln(1 − exp(x)) even when exp(x)
would round to one. Use `checked_logsumexp` for a nonempty slice of finite
logarithms. It shifts by the largest input before exponentiation.

Near zero, `exprel` approaches one and returns one at zero.
`expm1mx` starts at x²/2, while `log1pmx` and `cosm1` start at −x²/2.
Use these functions directly to preserve small results. All four
and `cospi_m1` also support outward-rounded intervals.

```rust
use puremp::{Float, RoundingMode::Nearest};

let x = Float::from_f64(1., 96, Nearest).ldexp(-2000);
let leading = Float::from_f64(-1., 96, Nearest).ldexp(-4001);
assert_eq!(x.cosm1(96, Nearest), leading);
assert_eq!(x.log1pmx(96, Nearest), leading);
assert_eq!(x.expm1mx(96, Nearest), leading.neg());
assert_eq!(x.coshm1(96, Nearest), -leading);
```

To compare absolute values across precisions without allocating copies,
use `x.cmp_abs(&y)`. It returns `None` if either argument is NaN.

## Angles and interval arithmetic

Use `sin_cos` for an angle in radians and `sin_cospi` for an angle in
half turns. The inverse functions ending in `pi` return half turns.
Both cardinal sines return one at zero. `sincpi` returns exact zero at
every other integer. Interval bounds can widen around outer extrema.
On finite intervals, `checked_sinpi`, `checked_cospi` and `checked_tanpi`
account for interior extrema and poles. For example, the ordinary
radian functions on [1, 2] have to account for π/2.

```rust
use puremp::{Error, Float, Interval, RoundingMode::Nearest};

let one = Float::from_f64(1.0, 128, Nearest);
let two = Float::from_f64(2.0, 128, Nearest);
let range = Interval::new(one.clone(), two, 128);
assert_eq!(range.checked_sin().unwrap().upper(), &one);
assert!(matches!(range.checked_tan(), Err(Error::Domain))); // π/2 lies inside
```

For an interval that straddles zero, `checked_square` keeps the lower
bound at zero. Use `checked_powi` for integer powers and `checked_pow_ratio`
for exact rational exponents. Both `Float` and `Interval` accept negative
bases for odd reduced denominators. Use `checked_fma` to enclose a product
plus a sum with a single rounding at each corner.
Outward rounding is also available for `log1p`, `expm1`, the hyperbolic
functions and their inverses, `erf`, `erfc`, `erfcx` and the four logistic
functions. A `checked_logit` interval must lie strictly between zero and one.

## Precision and domain limits

Checked elementary functions normally allow 4096 extra bits for argument
reduction and rounding. Use a method such as `checked_sin_with_limit` to
set an absolute working precision. A large angle or an input close to a rounding
boundary can require more bits. A failed proof returns `Error::ResourceLimit`.
The precision limit does not cap total memory. Ordinary elementary methods
such as `sin` allow 65536 extra bits and can panic on exhaustion or exponent overflow.
Use `checked_zeta` for nonnegative arguments or `checked_riemann_zeta`
for either sign. Both exclude the pole at one.
With `float` and `complex`, the [zeta guide](complex_zeta.md)
covers exact rational Hurwitz shifts, derivatives, pole removal,
Stieltjes constants, Riemann xi, the Riemann–Siegel theta function,
[Gram points](complex_zeta.md#gram-points) and Hardy Z.
With `interval`, use `Interval::hardy_z_zeros` to
[isolate every critical-line zero in a range](complex_zeta.md#isolating-all-zeros)
within [−65536, 65536]. A successful search certifies one simple zero
per bracket and excludes zeros in the gaps. It can find two zeros
between consecutive Gram points even when both endpoint signs agree.

`checked_ln_gamma` takes positive real arguments. `checked_gamma` also
handles negative nonintegers. For positive inputs at least 2⁶³ the
ordinary `gamma` returns infinity and `checked_gamma` reports overflow.

See the [special functions guide](special.md) for real branches,
parameter conventions and working limits. Airy functions accept |x| ≤ 2³².
Integer-order Bessel functions support |x| ≤ 2⁴⁰ and |n| ≤ 65,536. For
|x| > 16,384 they require n² ≤ |x|. Y and K require x > 0. Real polylogarithms
support integer orders from −256 to 256. For positive orders use x ≤ 1,
excluding x = 1 at order one. Nonpositive orders allow any finite x ≠ 1.
See each method for its precision limits and possible errors.

## Probability tails

For a small upper tail use `a.checked_gamma_q(&x, p, mode)` or
`a.checked_regularized_beta_complement(&b, &x, p, mode)` directly.
Invert those tails with `a.checked_gamma_q_inv(&q, p, mode)` or
`a.checked_regularized_beta_complement_inv(&b, &q, p, mode)`.
Subtracting a rounded lower tail from one can lose every significant bit.
The incomplete gamma and beta methods without `checked_` return numerical
approximations. The shorter `erf_inv` and `erfc_inv` methods round to nearest.

## Real expressions

`Float::eval("sqrt(2) + ln2", 128, Nearest)` rounds each literal,
constant and operation at the given precision. For example, `sin(pi)`
uses a rounded π. Use `sinpi(1)` for an exact zero. The same bounded
[expression syntax](../src/float/expression.rs) is available through
`puremp_float_eval` in C and `Float.eval` in Python and WebAssembly.
Use `RealFunction::get("polygamma")` to look up a function once and
evaluate it on existing floats. `RealFunction::ALL` lists available
names and parameter order. The [calculator](cli.md) shows the
corresponding signatures with `puremp --functions`.

[Documentation index](README.md)
