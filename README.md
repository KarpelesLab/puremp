# puremp

[![CI](https://github.com/KarpelesLab/puremp/actions/workflows/ci.yml/badge.svg)](https://github.com/KarpelesLab/puremp/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/puremp.svg)](https://crates.io/crates/puremp)
[![docs.rs](https://img.shields.io/docsrs/puremp)](https://docs.rs/puremp)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust, MIT-licensed, arbitrary-precision arithmetic — **integers, rationals,
MPFR-class floating point, and base-10 decimals**, plus derived **modular
integers, complex numbers, polynomials, matrices, interval & ball arithmetic,
p-adic numbers, finite fields, elliptic curves, and exact real algebraic numbers** — with no foreign-code
dependencies. Use it from Rust, C, [Python](python/README.md),
[WebAssembly](wasm/README.md) or the command-line calculator.

## Why

A GMP + MPFR-class toolkit that is:

- **Pure, safe Rust** — no C, no inline assembly, no intrinsics. The only
  `unsafe` in the crate is the opt-in C ABI module.
- **Clean-room & MIT-licensed** — algorithms come from the open literature
  (Knuth; Brent & Zimmermann's *Modern Computer Arithmetic*; the HAC), never
  from GMP/MPFR source. Use it anywhere, including closed-source projects.
- **`no_std` + `alloc`** — runs on bare metal with an allocator; no OS
  assumptions in the core. Verified on 32-bit `thumbv7em-none-eabi` in CI.

## Quick start (Rust)

```toml
[dependencies]
puremp = "0"
```

```rust
use puremp::{Int, Rational};

let big = Int::from_i64(2).pow(100);
assert_eq!(big.to_string(), "1267650600228229401496703205376");

let sum = Rational::new(Int::from_i64(1), Int::from_i64(2))   // 1/2
    .add(&Rational::new(Int::from_i64(1), Int::from_i64(3))); // + 1/3
assert_eq!(sum.to_string(), "5/6");
```

The [numerical cookbook](docs/cookbook.md) walks through eight examples,
including inverse tail probabilities, constrained optimization and root
isolation. Run them with `cargo run --example numerical_cookbook`.
For more examples, see the guides to [special functions](docs/special.md),
[probability and fitting](docs/stats.md) and [numerical solvers](docs/numerics.md).

### Almost π

How long does 355/113 stay the closest fraction to π as you raise
the denominator limit? Try the [π guide](docs/pi.md) or ask the calculator.

```console
$ puremp -e 'best_pi(314)'
355/113
$ puremp -e 'best_pi(16603)'
355/113
$ puremp -e 'best_pi(16604)'
52163/16604
$ puremp --pi-hex-block 47 12
0082efa98ec4
```

Run `cargo run --release --example almost_pi` to see
[eight methods certify the same 3,141 decimal places](docs/almost_pi.md).
For a single expansion use `Float::pi_digits(3141)?`. To compare
Chudnovsky and Machin through one million places, see the
[π benchmark](docs/pi_algorithms.md#reproducing-the-timings).

### Updating existing numerical code

The following changes let you control the final rounding or retain small
terms that would otherwise disappear. Here `p` is the output precision in
bits and `mode` is a `RoundingMode`. Each checked Rust call returns a `Result`.

| Current calculation | Rust replacement | What changes |
|---|---|---|
| Sum products in a loop | `Float::checked_dot(&x, &y, p, mode)` | Rounds once after cancellation. |
| Multiply two `Matrix<Float>` values | `a.checked_mul(&b, p, mode)` | Rounds each exact row-column product once. |
| Take the log of a small survival probability | `law.checked_logsf(&x, p, mode)` | Can retain a finite log even when the probability is too small to represent. |
| Compute sine and cosine of π times x | `x.checked_sin_cospi(p, mode)` | Uses x directly and preserves exact half turns. |

For Python, install the wheel and its bundled library together. If you
set `PUREMP_LIBRARY`, point it at the matching build. See the
[matrix examples](python/README.md#floating-matrices-and-numpy) for `@`
and for using `solve_refined` to obtain error bounds.

## Choosing a conversion

Parse a decimal string when its digits are the input. Use `from_f64` or
`from_f32` to recover the exact value stored in a binary float. For example,
the literal `0.1_f64` is slightly greater than one tenth.

```rust
use puremp::{Decimal, Float, Rational, Rounding, RoundingMode};

let tenth: Rational = "0.1".parse().unwrap();
let binary = Rational::from_f64(0.1).unwrap();
assert!(binary > tenth);
assert_eq!(binary.to_f64(), 0.1);

let value = Rational::from_str_radix("a.8", 16).unwrap();
assert_eq!(value.to_decimal_string(3), "10.500");
let rounded = Decimal::from_rational(&value, 2, Rounding::HalfEven);
assert_eq!(rounded.to_string(), "10");

let x = Float::from_rational(&tenth, 256, RoundingMode::Nearest);
let lower = x.to_f64_round(RoundingMode::TowardNegative);
let upper = x.to_f64_round(RoundingMode::TowardPositive);
assert_eq!(lower.next_up(), upper);
```

| Goal | API and behavior |
|---|---|
| Import a native float | `Rational`, `Dyadic` and `Decimal` preserve finite inputs exactly. `Int` and `Nat` truncate toward zero. These constructors return `None` for NaN, infinity or a negative integer result for `Nat`. |
| Export to a native float | `to_f32` and `to_f64` round directly to nearest, breaking ties to even. `Float` also supports directed rounding with `to_f32_round` and `to_f64_round`. |
| Require an exact decimal result | `Decimal::checked_div_exact` and `Decimal::from_rational_exact` return `None` for repeating expansions such as `1/3`. |
| Control decimal precision | `Decimal::div` and `Decimal::from_rational` take **significant digits**. `Decimal::quantize(-2, mode)` keeps two fractional places. `Rational::to_decimal_string(2)` prints two places with ties away from zero. |
| Preserve decimal scale | `Decimal::to_exact_string()` records the coefficient and exponent, including for zero. The `serde` feature uses plain decimal strings for exponents from −1024 through 0 and the compact exponent form otherwise. |

`Rational::from_str_radix` and `write_radix` support bases 2 through 62.
Base-ten integers and decimals can include a scientific exponent of
magnitude at most 65,536. For example, `"1.25e-2".parse::<Rational>()`
gives exactly 1/80. Fractions with a slash use two integer digit strings.
With `num-traits`, integer conversions via `ToPrimitive` truncate toward zero.
The inherent `Rational::to_i64` returns `None` for a non-integer.

## Precision, scale and input limits

Use a fixed exponent when the unit is part of the result. For example,
`12451 / 10000` is exactly `1.2451`. Rounding it first to four significant
digits would give `1.245`, which rounds to `1.24` at two places under
ties-to-even. Direct division at exponent −2 gives `1.25`.

```rust
use puremp::{DecimalContext, Limits, Rounding};

let limits = Limits::new(100, 1024, 64);
let amount = limits.parse_decimal("12451").unwrap();
let units = limits.parse_decimal("10000").unwrap();
let mut ctx = DecimalContext::new(4, Rounding::HalfEven);
let each = ctx.div_quantized(&amount, &units, -2).unwrap();
assert_eq!(each.to_string(), "1.25");
assert!(ctx.status().inexact);
ctx.clear_status();
```

`DecimalContext` rounds arithmetic to significant digits unless an operation
specifies a fixed exponent. Status flags accumulate until cleared. For a
single calculation, `Decimal::div_quantized`, `sqrt`, `recip` and `pow` are
also available directly. Use `to_scientific_string` or `to_engineering_string`
to avoid expanding a large exponent into a long run of zeros.

`Limits` checks input bytes, integer magnitude bits and precision. Its
`mul`, `pow`, `shl`, `add_decimal` and `quantize` methods check growth.
For fractions, `check_rational` applies the bit limit to the numerator and
denominator separately. `mul_rational` and `div_rational` check both inputs
and cancel common factors before multiplying. `pow_rational` bounds each
component throughout exponentiation and accepts signed powers.
Bounds apply only to calls made through the limits object. Temporary buffers
still require memory. The `checked_*` methods handle arithmetic errors such
as a zero denominator, an invalid root or an unrepresentable exponent.

## Elementary functions and interval bounds

For finite inputs in their domains, the checked `Float` methods below
certify rounding in the requested mode. They use exact special cases or
refine an enclosure until both bounds round to the same value.

| Family | Methods with a `checked_` prefix |
|---|---|
| Roots and arithmetic–geometric mean | `sqrt`, `cbrt`, `rootn`, `recip_sqrt`, `agm` |
| Exponentials, powers and logarithms | `exp`, `expm1`, `exp2`, `exp10`, `pow`, `powi`, `pow_ratio`, `ln`, `log1p`, `log2`, `log10` |
| Shifted functions in bases 2 and 10 | `exp2m1`, `exp10m1`, `log2p1`, `log10p1` |
| Exponential ratio and logarithmic remainder | `exprel` for (exp(x) − 1)/x, `log1pmx` for ln(1 + x) − x |
| Cosine minus one | `cosm1` for cos(x) − 1, `cospi_m1` for cos(πx) − 1 |
| Sums and differences in the log domain | `logaddexp`, `logsumexp`, `log1mexp` |
| [Logistic functions](docs/special.md#logistic-functions) | `sigmoid`, `log_sigmoid`, `softplus`, `logit` |
| Error functions and related integrals | `erf`, `erfc`, `erfcx`, `erfi`, `erf_inv`, `erfc_inv`, `dawson` |
| Hypergeometric series | `hypergeometric_0f1`, `hypergeometric_1f1`, `hypergeometric_2f1`, `hypergeometric_pfq` |
| Orthogonal polynomials | `legendre`, `laguerre`, `hermite`, `chebyshev_t`, `chebyshev_u` |
| Gamma and derivatives | `gamma`, `ln_gamma`, `digamma`, `polygamma` |
| Incomplete gamma | `lower_incomplete_gamma`, `upper_incomplete_gamma`, `gamma_p`, `gamma_q`, `gamma_p_inv`, `gamma_q_inv` |
| Incomplete beta | `incomplete_beta`, `regularized_beta`, `regularized_beta_complement`, `regularized_beta_inv`, `regularized_beta_complement_inv` |
| Lambert W and exponential integrals | `lambert_w`, `lambert_wm1`, `ei`, `e1` |
| [Sine and cosine integrals](docs/special.md#sine-and-cosine-integrals) | `si`, `ci`, `cin`, `si_ci` |
| [Hyperbolic integrals](docs/special.md#hyperbolic-and-exponential-integrals) | `shi`, `chi`, `shi_chi` |
| Fresnel integrals | `fresnel_s`, `fresnel_c` |
| Legendre elliptic integrals | `elliptic_k`, `elliptic_e`, `elliptic_pi`, `elliptic_f`, `incomplete_elliptic_e`, `incomplete_elliptic_pi` |
| Jacobi elliptic functions | `jacobi_sn`, `jacobi_cn`, `jacobi_dn` |
| Zeta and polylogarithms | `zeta`, `riemann_zeta`, `hurwitz_zeta`, `polylog` |
| Airy and integer-order Bessel functions | `airy_ai`, `airy_bi`, `bessel_j`, `bessel_y`, `bessel_i`, `bessel_k` |
| Spherical Bessel functions | `spherical_bessel_j`, `spherical_bessel_y`, `spherical_bessel_i`, `spherical_bessel_k` |
| Struve functions | `struve_h`, `struve_l` |
| Constants | [`pi`](docs/pi.md), `e`, `ln2`, `euler_gamma`, `catalan` |
| [Additional constants](docs/more_constants.md) | `tau`, `sqrt_pi`, `inv_pi`, `golden_ratio`, `apery`, `glaisher`, `khinchin` |
| Circular functions and inverses | `sin`, `cos`, `sin_cos`, `tan`, `asin`, `acos`, `atan`, `atan2` |
| Cardinal sines | `sinc` for sin(x)/x, `sincpi` for sin(πx)/(πx) |
| Angles in multiples of π | `sinpi`, `cospi`, `sin_cospi`, `tanpi`, `asinpi`, `acospi`, `atanpi`, `atan2pi` |
| Hyperbolic functions and inverses | `sinh`, `cosh`, `sinh_cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| [Hyperbolic differences and ratios](docs/special.md#hyperbolic-differences-and-ratios) | `coshm1` for cosh(x) − 1, `sinhc`, `tanhc`, `asinhc` for the corresponding functions divided by x, with value one at zero |

Use `expm1(x)` for `exp(x) − 1` and `log1p(x)` for `ln(1 + x)` near zero.
The pairs `exp2m1` and `log2p1`, `exp10m1` and `log10p1` preserve small
differences in bases two and ten. All four have interval versions.
For negative x, `checked_log1mexp` gives ln(1 − exp(x)) even when exp(x)
would round to one. Use `checked_logsumexp` for a nonempty slice of finite
logarithms. It shifts by the largest input before exponentiation.

Near zero, `exprel` approaches one and returns one at zero. Both
`log1pmx` and `cosm1` start at −x²/2. Use them directly to preserve
small results. The four functions `exprel`, `log1pmx`, `cosm1` and
`cospi_m1` also support outward-rounded intervals.

```rust
use puremp::{Float, RoundingMode::Nearest};

let x = Float::from_f64(1., 96, Nearest).ldexp(-2000);
let leading = Float::from_f64(-1., 96, Nearest).ldexp(-4001);
assert_eq!(x.cosm1(96, Nearest), leading);
assert_eq!(x.log1pmx(96, Nearest), leading);
assert_eq!(x.coshm1(96, Nearest), -leading);
```

To compare absolute values across precisions without allocating copies,
use `x.cmp_abs(&y)`. It returns `None` if either argument is NaN.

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

Checked elementary functions normally allow 4096 extra bits for argument
reduction and rounding. Use a method such as `checked_sin_with_limit` to
set an absolute working precision. A large angle or an input close to a rounding
boundary can require more bits. A failed proof returns `Error::ResourceLimit`.
The precision limit does not cap total memory. Ordinary elementary methods
such as `sin` allow 65536 extra bits and can panic on exhaustion or exponent overflow.
Use `checked_zeta` for nonnegative arguments or `checked_riemann_zeta`
for either sign. Both exclude the pole at one.
With `float` and `complex`, the [zeta guide](docs/complex_zeta.md)
covers exact rational Hurwitz shifts, derivatives, pole removal,
Stieltjes constants, Riemann xi, the Riemann–Siegel theta function,
[Gram points](docs/complex_zeta.md#gram-points) and Hardy Z.
With `interval`, use `Interval::hardy_z_zeros` to
[isolate every critical-line zero in a range](docs/complex_zeta.md#isolating-all-zeros)
within [−1024, 1024]. A successful search certifies one simple zero
per bracket and excludes zeros in the gaps. It can find two zeros
between consecutive Gram points even when both endpoint signs agree.

`checked_ln_gamma` takes positive real arguments. `checked_gamma` also
handles negative nonintegers. For positive inputs at least 2⁶³ the
ordinary `gamma` returns infinity and `checked_gamma` reports overflow.

See the [special functions guide](docs/special.md) for real branches,
parameter conventions and working limits. Airy functions accept |x| ≤ 2³².
Integer-order Bessel functions support |x| ≤ 2⁴⁰ and |n| ≤ 65,536. For
|x| > 16,384 they require n² ≤ |x|. Y and K require x > 0. Real polylogarithms
support integer orders from −256 to 256. For positive orders use x ≤ 1,
excluding x = 1 at order one. Nonpositive orders allow any finite x ≠ 1.
See each method for its precision limits and possible errors.

For a small upper tail use `a.checked_gamma_q(&x, p, mode)` or
`a.checked_regularized_beta_complement(&b, &x, p, mode)` directly.
Invert those tails with `a.checked_gamma_q_inv(&q, p, mode)` or
`a.checked_regularized_beta_complement_inv(&b, &q, p, mode)`.
Subtracting a rounded lower tail from one can lose every significant bit.
The incomplete gamma and beta methods without `checked_` return numerical
approximations. The shorter `erf_inv` and `erfc_inv` methods round to nearest.

`Float::eval("sqrt(2) + ln2", 128, Nearest)` rounds each literal,
constant and operation at the given precision. For example, `sin(pi)`
uses a rounded π. Use `sinpi(1)` for an exact zero. The same bounded
[expression syntax](src/float/expression.rs) is available through
`puremp_float_eval` in C and `Float.eval` in Python and WebAssembly.
Use `RealFunction::get("polygamma")` to look up a function once and
evaluate it on existing floats. `RealFunction::ALL` lists available
names and parameter order. The [calculator](docs/cli.md) shows the
corresponding signatures with `puremp --functions`.

## Euler factors and Dirichlet L-functions

With the default `lfunctions` feature, you can work with [Euler factors
and exact Dirichlet coefficients](docs/euler_factors.md), construct
[Dirichlet characters](docs/dirichlet_l.md) and evaluate [complex
L-functions, gamma factors and completions](docs/complex_l.md).
For example, the quadratic character of discriminant −4 gives the
Dirichlet beta function. Its value at 2 is Catalan's constant.

```rust
use puremp::{Float, RoundingMode::Nearest, lfunctions::DirichletCharacter};

let beta = DirichletCharacter::quadratic(-4)?;
let s = Float::from_f64(2.0, 53, Nearest);
assert_eq!(beta.checked_l(&s, 128, Nearest)?, Float::checked_catalan(128, Nearest)?);
# Ok::<(), puremp::Error>(())
```

Run `cargo run --example lfunctions` to count Gaussian ideals in two ways,
check a Dedekind zeta enclosure, recover Ramanujan coefficients from
a local Hecke factor and certify a critical-line zero between Gram points.
The [example](examples/lfunctions.rs) works with just `std,lfunctions,interval`.

The following guides cover the main calculations.

| Task | Start with |
|---|---|
| Compute exact special values and power sums | [Bernoulli and Euler numbers and polynomials](docs/bernoulli.md) with `rational`. Add `poly` for reusable polynomials. |
| Change local parameters or recover a denominator from traces | [`EulerFactor`](docs/euler_factors.md) for tensor products, symmetric and exterior powers, [Schur functors](docs/euler_factors.md#schur-functors) and unramified base change |
| Compute one distant local coefficient or trace | [`EulerFactor::coefficient` and `power_sum`](docs/euler_factors.md#one-coefficient-at-a-large-index) accept a 64-bit exponent and avoid constructing the whole table |
| Work with rational local factors | [`EulerRatio`](docs/euler_ratios.md) for quotients, signed traces, tensors and exact reconstruction from a prefix |
| Test local purity | [Real Weil polynomials](docs/euler_factors.md#exact-local-purity-and-real-weil-polynomials) and [duals and adjoints](docs/euler_factors.md#removing-summands-duals-and-adjoints) |
| Compute with arithmetic functions | [`DirichletSeries` and `EulerProductPlan`](docs/dirichlet_series.md) for convolution, inversion, [exact roots and rational powers](docs/dirichlet_series.md#exact-convolution-roots-and-rational-powers) |
| Evaluate logarithmic derivatives | [ζ′/ζ](docs/complex_zeta.md#logarithmic-derivative), [L′/L](docs/dirichlet_l.md#logarithmic-derivatives-of-l-functions) and [exact coefficients of the negative logarithmic derivative](docs/log_derivative.md) |
| Compute large divisor, Möbius and totient sums | [Grouped sums and reusable sieves](docs/dirichlet_series.md) with `MertensPlan` for repeated endpoints |
| Count squarefree and higher-power-free integers | [`PowerFreePlan`](docs/dirichlet_series.md#squarefree-and-higher-power-free-counts) supports the full `u64` endpoint range |
| Evaluate a periodic Dirichlet series | [`PeriodicDirichletSeries`](docs/periodic_dirichlet.md) accepts rational or Gaussian rational coefficients |
| Sum a character or compute its root number | [`DirichletCharacter`](docs/dirichlet_l.md) for exact periods, arbitrary integer endpoints, Gauss and Jacobi sums |
| Sum weighted characters or families | [Character power sums](docs/dirichlet_l.md#power-sums), [orthogonality](docs/dirichlet_l.md#character-families-and-orthogonality) and [second moments](docs/dirichlet_l.md#exact-second-moments-of-twists) |
| Count ideals and compute residues | [`QuadraticZeta`](docs/quadratic_zeta.md#counting-ideals) for individual factored norms and [`QuadraticIdealPlan`](docs/quadratic_zeta.md#reusing-character-sums-for-ideal-counts) for counts through 2⁵⁶. With `numberfield`, `Order::dedekind_zeta_coefficients` counts ideals by norm in general number fields. |
| Compute Fourier coefficients | [`QExpansion` and `ModularFormBasis`](docs/modular_forms.md) for Eisenstein series, Δ, j, eta quotients, theta series and Rankin–Cohen brackets |
| Construct Eisenstein series from two characters | [`EisensteinSeries`](docs/eisenstein_series.md) for primitive real pairs in weights 1 through 512 |
| Compute Hecke traces, matrices and local factors | [Cusp spaces](docs/modular_forms.md) with `ModularFormBasis`, including traces of products and powers |
| Choose a normalized Hecke eigenform | [Exact coefficients](docs/hecke_eigenforms.md) and [certified real embeddings](docs/hecke_embeddings.md) for level-one cusp forms through weight 512 |
| Evaluate critical values | [`LevelOneCuspForm`](docs/cusp_l.md) for ordinary and completed values and [exact period relations](docs/periods.md) for level-one cusp forms |

For example, this computes an exact quotient of completed values of
Ramanujan's discriminant Δ and checks its functional equation at
128-bit precision.

```rust
use puremp::{Rational, RoundingMode::Nearest, lfunctions::LevelOneCuspForm};

let delta = LevelOneCuspForm::discriminant();
let periods = delta.critical_periods()?;
assert_eq!(periods.quotient(3, 1)?, "691/1620".parse::<Rational>()?);
let values = delta.checked_completed_critical_values(128, Nearest)?;
assert_eq!(values[0], values[10]); // Λ(Δ,1) = Λ(Δ,11)
# Ok::<(), puremp::Error>(())
```

For a [finite table](docs/dirichlet_series.md#evaluating-a-finite-dirichlet-polynomial),
`checked_partial_sum` and `checked_partial_sum_derivative` use only
the supplied coefficients. To [enclose the infinite series and its
derivative](docs/dirichlet_series.md#enclosing-an-infinite-series),
enable `interval` and supply a valid bound on every omitted coefficient.
For example, every coefficient of ζ equals one.

```rust
use puremp::{Float, Rational, RoundingMode::Nearest, lfunctions::DirichletSeries};

let z = DirichletSeries::zeta(100)?;
let s = Float::from_f64(12., 53, Nearest);
let range = z.enclose_sum(&s, &Rational::ONE, 0, 110)?;
assert_eq!(range.unique_rounding(53, Nearest)?, Some(s.checked_riemann_zeta(53, Nearest)?));
let slope = z.enclose_sum_derivative(&s, &Rational::ONE, 0, 110)?;
assert_eq!(slope.unique_rounding(53, Nearest)?, Some(s.checked_zeta_derivative(53, Nearest)?));
# Ok::<(), puremp::Error>(())
```

See also the [C header](include/puremp.h),
[Python examples](python/README.md#dirichlet-characters-and-l-functions),
[optional WebAssembly build](wasm/LFUNCTIONS.md) and [calculator](docs/cli.md).
The [reference checks](docs/differential.md#analytic-functions-and-character-sums)
and [timing comparisons](docs/comparison.md) include commands for local runs.

## Algebra, derivatives and numerical solvers

```rust
use puremp::{Dual, Rational};

let x = Dual::variable(Rational::from(3));
let y = x.pow(3) - x;
assert_eq!(y.value, Rational::from(24));
assert_eq!(y.derivative, Rational::from(26));
```

`Dual<T>` propagates a directional derivative. Nest dual numbers for higher
derivatives. With `Dual<Float>`, elementary functions include `ln`, `exp`,
`sqrt`, `sin`, `cos` and `tan`. With `alloc`, use `reverse_gradient` for
a scalar function of many inputs. `ReverseTape::pullback` computes a
weighted sum of output gradients in one backward pass.

| Task | API | Considerations |
|---|---|---|
| Compute several derivatives at once | `Taylor::variable`, `derivatives` | The coefficient of order `k` is the derivative divided by `k!`. Use equal orders for arithmetic. |
| Expand [powers and roots](docs/series.md#rational-powers-and-real-roots) | `Taylor::pow_ratio`, `rootn`, `cbrt` | Odd reduced denominators allow negative centers. Rational centers must admit the exact root. |
| Expand a [linear ODE solution](docs/series.md#first-order-linear-differential-equations) | `solve_linear_ode`, `solve_second_order_ode` | Order-n input series give the solution through order n + 1 or n + 2, respectively. |
| Expand an [implicit function](docs/series.md#implicit-equations) | `solve_implicit`, `lambert_w`, `lambert_wm1` | At a simple root, supply the residual and its partial derivative. Both real Lambert W branches have dedicated methods. |
| Invert or approximate a [Taylor series](docs/series.md) | `revert`, `pade` | Reversion requires a zero constant and invertible slope. A Padé approximant can have poles. |
| Differentiate a function of several variables | `dual::gradient`, `jacobian`, `hessian`, `hessian_vector_product`, `directional_derivatives` | Use a Hessian-vector product to avoid building the full Hessian. |
| Simplify or differentiate a polynomial | `Expr`, `derivative`, `substitute` | Products expand into named monomials with exact rational coefficients. |
| Convert physical quantities | `Unit`, `Quantity`, `Dimension` | Scales are rational and multiplicative. Offset units require a separate conversion. |
| Transform [real or complex samples](docs/fft.md) | `fft`, `ifft`, `rfft`, `irfft`, `dct`, `idct` | Reuse `FftPlan` and its workspace or `DctPlan` for repeated transforms at any length. |
| Transform [interior](docs/fft.md#sine-coefficients-on-an-interior-grid) or [midpoint samples](docs/fft.md#sine-coefficients-on-a-midpoint-grid) | `dst_i`, `idst_i`, `dst_ii`, `idst_ii` | Use `DstIPlan` for interior values between zero endpoints. Midpoint transforms share `DctPlan` with cosine transforms. Append `2` for matrices. |
| [Solve Poisson or heat equations](docs/numerics.md#rectangular-grids) | `poisson2`, `Dirichlet2Plan` | Specify positive row and column spacings and supply just the interior samples. Reuse the plan for different sources, shifts or times. |
| Transform [rectangular matrices](docs/fft.md#two-dimensional-transforms) | `fft2`, `ifft2`, `rfft2`, `irfft2`, `dct2`, `idct2` | `Fft2Plan` and `Dct2Plan` reuse `Fft2Workspace`. The real FFT stores the nonnegative frequencies along the last axis. |
| [Interpolate irregular samples](docs/numerics.md#cubic-splines) | `CubicSpline` | Choose `pchip` to preserve monotone sections, `akima` or `makima` for local slope estimates, `periodic` for repeating data or `hermite` for known slopes. |
| [Fit one polynomial or a rational function](docs/numerics.md#barycentric-interpolation) | `BarycentricInterpolator::polynomial`, `floater_hormann` | Evaluate values and slopes at or between nodes. Reuse weights with `set_values`. |
| [Differentiate tabulated samples](docs/numerics.md#finite-differences) | `FiniteDifference`, `finite_difference_weights_exact` | Reuse a stencil on distinct nodes in any order, or obtain exact coefficients for rational coordinates. |
| Compare or filter signals | `convolve`, `convolve_real`, `correlate_real`, `autocorrelate_real` | Cross-correlation includes all overlapping lags. Autocorrelation returns nonnegative lags. |
| [Filter many signals with one kernel](docs/fft.md#repeated-filtering) | `RealConvolutionPlan` | Reuse the kernel spectrum, scratch space and output storage for real convolution or correlation. |
| [Interpolate a smooth function](docs/fft.md#chebyshev-interpolation) | `ChebyshevSeries::interpolate`, `interpolate_lobatto`, `interpolate_adaptive` | Choose interior nodes or include both endpoints. Adaptive refinement reuses earlier samples and estimates the maximum absolute error. |
| [Reuse a cosine grid](docs/fft.md#reusing-a-grid) | `ChebyshevPlan::new`, `ChebyshevPlan::lobatto` | Transform samples, evaluate a series on the grid or obtain Fejér I and Clenshaw–Curtis integration weights. |
| [Integrate across jumps or infinite tails](docs/numerics.md#adaptive-quadrature-and-scalar-search) | `integrate_piecewise` | Provide the endpoints and known breakpoints in order. All segments share one error estimate and evaluation budget. |
| Integrate repeatedly against one weight | [`GaussRule`](docs/numerics.md#reusable-quadrature-rules) | Reuse fixed nodes and weights. Compare different orders to check accuracy. |
| Find a symmetric tridiagonal spectrum | `tridiagonal_eigenvalues`, `tridiagonal_eigen` | Only the two distinct diagonals are needed. Eigenvalues alone take linear storage. |
| Solve a [tridiagonal system](docs/numerics.md#tridiagonal-systems) | `tridiagonal_lu` | Pass three bands. Reuse one factorization for the system and its transpose. |
| [Fit one or more observation vectors](docs/svd.md) | `least_squares_matrix`, `ridge_least_squares_matrix`, `Svd::solve`, `Svd::solve_ridge` | Reuse an SVD for many observations or penalty parameters. A positive λ adds λ² ‖x‖² to the squared residual. Use `singular_values` for the spectrum alone. |
| Build or transpose a dense matrix | `Matrix::from_fn`, `transpose_in_place`, `into_transpose`, `into_vec` | Owned transposition keeps the entry buffer and supports elements without `Clone`. For a rectangular matrix it uses a bit per entry. |
| Decompose a real matrix | `qr`, `svd`, `symmetric_eigen` | QR and SVD return thin factors. Jacobi methods take a sweep limit and can return `Error::NoConvergence`. |
| [Estimate rank or fit a dense model](docs/qr.md) | `pivoted_qr`, `qr_least_squares` | Reuse the factor for full-column-rank fits. Use `least_squares` for a minimum-norm solution when the matrix is rank deficient or underdetermined. |
| Analyze a nonsymmetric real matrix | `schur`, `eigenvalues`, `eigen` | With `complex`, use `eigen` for right eigenvectors or `eigenvalues` for the spectrum alone. |
| Factor a complex matrix | `complex_qr`, `complex_cholesky`, `complex_svd`, `complex_schur`, `complex_eigen` | Enable `complex` and `linalg`. Cholesky requires a Hermitian positive definite matrix. |
| Solve A x = λ B x | `generalized_symmetric_eigen`, `generalized_hermitian_eigen`, `generalized_eigen`, `complex_generalized_eigen` | The structured solvers require positive definite B. The general solvers require invertible B. For Hermitian A alone, use `hermitian_eigen`. |
| Compute a complex matrix function | `complex_matrix_exp`, `complex_matrix_log`, `complex_matrix_sqrt` | The logarithm and square root use the principal branch. Accuracy can degrade near the branch cut. |
| Compute a matrix function | `matrix_exp`, `matrix_log`, `matrix_sqrt`, `matrix_pow`, `matrix_powi` | These are numerical. The principal logarithm requires a spectrum disjoint from the nonpositive real axis. Use `matrix_powi` for integer powers. |
| Compute matrix sines and cosines | `matrix_sin_cos`, `matrix_sinh_cosh` | Use `matrix_tan` or `matrix_tanh` when the corresponding cosine is invertible. |
| Differentiate a matrix function | `matrix_frechet`, `matrix_exp_frechet`, `matrix_log_frechet`, `matrix_sqrt_frechet` | Supply a direction matrix of the same shape. |
| Solve A X + X B = C | `solve_sylvester` | A and B must be square. Uniqueness requires the spectra of A and −B to be disjoint. |
| Bound the error in A x = b | `solve_refined` | Returns rigorous residual and forward error bounds in the infinity norm for the supplied binary values. |
| Solve a dense system | `lu`, `cholesky`, `inverse` | Reuse the factor's `solve` method for multiple right-hand sides. Cholesky requires a symmetric positive definite matrix. |
| Solve a sparse system | `conjugate_gradient`, `bicgstab`, `gmres`, `gmres_preconditioned`, `sparse_lu` | Use conjugate gradient for symmetric positive definite systems. Try Jacobi or `ilu0` to precondition restarted GMRES. |
| Fit a sparse linear model | `lsqr`, `lsmr` | Solve a rectangular least-squares problem using products with the matrix and its transpose. |
| Multiply sparse matrices | `checked_mul`, `checked_mul_vec` | Round each output entry once. For repeated solves use `solve_matrix` on a sparse LU or Cholesky factor. |
| Refine a sparse solution | `sparse_solve_refined`, `SparseRefiner` | Reuse sparse LU factors to correct a solution and bound its residual. |
| Solve a sparse positive definite system | `sparse_cholesky`, `conjugate_gradient_preconditioned` | Reuse a Cholesky factor for repeated solves or precondition with `ichol0` or `Ssor`. |
| Minimize a differentiable function | `minimize_bfgs`, `minimize_lbfgs`, `minimize_bounded` | Supply a gradient. Choose L-BFGS to limit storage or bounded minimization for box constraints. |
| Minimize with an explicit Hessian | `minimize_trust_region` | Supply the objective, gradient and Hessian. |
| Minimize with smooth constraints | `minimize_constrained` | Supply equality and inequality constraints and their gradients for the augmented Lagrangian. |
| Solve nonlinear equations or fit residuals | `solve_nonlinear`, `levenberg_marquardt`, `constrained_least_squares` | Supply a Jacobian. The evaluation budget includes rejected steps. |
| Multiply polynomials | `Poly::mul_fft` | With `fft` and `poly`, integer products are exact. Real and complex products use a requested precision. |
| Fit linear models | `least_squares`, `pseudoinverse`, `condition_number` | The `_with_rcond` variants let you specify the relative singular value cutoff. |
| Find polynomial roots | `polynomial_roots`, `complex_roots` | Results include multiplicities. Small residuals alone cannot certify the accuracy of a root. |
| Compute with [exact real roots](docs/algebraic.md) | `SturmSequence`, `Algebraic`, `RealRootTable` | Count, compare and round roots or determine the exact sign of another polynomial there. See also [C, Python and WebAssembly queries](docs/sturm_bindings.md). |
| Bound real roots | `isolate_real_roots`, `isolate_float_roots` | Obtain disjoint rational intervals, midpoint error bounds and multiplicities. Float coefficients represent exact binary values. |
| Bound complex roots | `isolate_complex_roots`, `isolate_gaussian_roots` | Obtain disjoint disks with exact rational centers and radii, and root multiplicities. |
| Bound a zero of a continuous function | `Interval::bisect_root`, `Interval::newton_root` | Supply enclosing callbacks and a sign bracket. Check `CertifiedZero::unique` for a uniqueness proof. |
| Summarize data in chunks | `StreamingStats`, `StreamingCovariance` | Use `push` for one observation or `merge` for a partition. |
| Estimate uncertainty | `bootstrap_interval`, `bootstrap_mean_interval` | Pass a random source for reproducible percentile intervals. |
| Summarize observations | `mean`, `variance`, `sample_variance`, `covariance`, `correlation`, `quantile` | Choose population or sample moments explicitly. |
| Evaluate probability tails | `checked_sf`, `checked_isf`, `checked_logsf` | Pass small upper-tail probabilities directly. See the [distribution table](docs/stats.md#selecting-a-distribution) for parameter conventions. |
| Predict [binary outcomes](docs/stats.md#multiple-predictors) | `LogisticRegression::predict_log_odds`, `predict_probabilities`, `predict_log_probabilities` | The probability pairs are in class order (zero, one). A small tail can survive even when the other probability rounds to one. |
| Fit a distribution | `fit_mle` | All 13 continuous and six count models support fitting. Some count models require known parameters. |
| Store mostly zero data | `SparseMatrix<T>`, `SparsePoly<T>` | Repeated entries are summed and zeros are discarded. |
| Eliminate variables | `MultiPoly<T>`, `groebner_basis` | Choose `Lex`, `GrLex` or `GrevLex` and an exact coefficient field. |
| Optimize with rational constraints | `LinearProgram` or `simplex` | Variables are nonnegative. `LpResult` distinguishes an optimum, infeasibility and an unbounded ray. |
| Integrate or solve a system of ODEs | `integrate`, `solve_ivp`, `ode_dopri5`, `ode_dopri5_system` | Specify binary precision, absolute tolerance and an evaluation budget. Use the callback input's precision for intermediate calculations. |

`integrate` and `solve_ivp` target smooth integrands and smooth, nonstiff systems.
Their error estimates use successive approximations and include output
rounding. They can miss narrow peaks or oscillations. Split the domain at
known changes. For a certified integral, supply `integrate_certified` with
a callback enclosing **all** values on each interval. For smooth functions,
`integrate_simpson_certified` also uses a fourth-derivative enclosure
to tighten the error bound. `integrate_gauss3_certified` uses a sixth
derivative enclosure. To round a quantity computed by an interval callback,
`Float::checked_adaptive` increases working precision until the two bounds
round identically or the supplied limit is reached.

For adaptive integration of a smooth, nonstiff initial value problem,
use `ode_dopri5` for one variable or `ode_dopri5_system` for a vector.
The Dormand–Prince 5(4) pair estimates local error and adjusts the step
size. Rejected steps also consume the evaluation budget.

Use `ode_dopri5_dense` to interpolate a trajectory. `OdeTrajectory::events`
checks subdivisions for crossings and may miss tangencies. With `roots`,
`component_roots` isolates every isolated root of a stored cubic component
at a given level, including repeated roots. Its certificates cover the
interpolant and exclude integration error. For stiff problems enable
`linalg` and supply a Jacobian to `ode_sdirk2` or `ode_bdf2`. Use the
corresponding `_system` methods for vector states.

For integration with embedded error estimates or endpoint singularities,
see [Gauss–Kronrod and tanh–sinh quadrature](docs/numerics.md#adaptive-quadrature-and-scalar-search).
The same guide covers Brent searches, Jacobian construction, sparse
Lanczos iteration and generalized Schur decomposition.

The 13 continuous distributions offer `checked_pdf` and `checked_logpdf`.
The five univariate count laws and `Multinomial` offer `checked_pmf` and
`checked_logpmf`. All 18 univariate laws have `checked_cdf`, `checked_sf`,
`checked_logcdf` and `checked_logsf`. Continuous laws round inverse tails
with `checked_quantile` and `checked_isf`. Discrete `quantile` and `isf`
return integer counts. The [statistics guide](docs/stats.md) covers
rounding, fitting, hypothesis tests, regression and bootstrap intervals.
It also covers categorical and Dirichlet models, Bayesian updates,
multivariate normal data and simulated goodness-of-fit tests.

Each model supports sampling. Pass a `SeedRng` for reproducible draws.
The `stats` feature works with any `RandomSource`. Continuous models use
finite dyadic grids, so their sampled tails are finite.

## Quick start (CLI)

```console
$ cargo run --bin puremp
puremp> 2 ** 100
1267650600228229401496703205376
puremp> x = 1000
puremp> x * x - 1
999999
puremp> (2**64) * (2**64)
340282366920938463463374607431768211456
puremp> :quit
```

The CLI evaluates expressions over exact rationals. `/` produces a reduced
fraction (`1/3 + 1/6` gives `1/2`), and `%` returns the truncated remainder
of two integers. Literals can be decimal, hexadecimal (`0x`), binary (`0b`),
or octal (`0o`). Use `puremp -e 'modpow(3,-1,7)'` for a single expression
or `puremp --approx 20 -e 'sqrt(2)'` for decimal approximations. The
[calculator guide](docs/cli.md) covers scripting, number theory and limits.

## Rounded and rigorous arithmetic

`Float` accepts a precision in bits and a rounding mode. The `from_int_ternary`,
`from_rational_ternary`, `from_f32_ternary`, and `from_f64_ternary` constructors
also return an `Ordering` comparing the result to the exact input. Use
`fma` for a product plus a sum rounded once, and `hypot` for the length
of a two-dimensional vector. `next_up`, `next_down` and `ulp` describe the
local spacing of representable values. Use `Interval` or `Ball` when the
computation needs bounds on the exact result.

Use `Float::checked_sum` and `Float::checked_dot` when large terms can
cancel. They accumulate exact binary terms and round once. Intermediate
products in a dot product can even exceed the exponent range. The
`sum_ternary` and `dot_ternary` variants also report the rounding direction.
Use `checked_weighted_sum` for a dot product with weights and `checked_norm`
for the Euclidean length. The latter accumulates squares exactly and
rounds only the final square root.

`x.frexp()` returns a fraction and an `i128` exponent. Reconstruct a finite
input exactly with `fraction.checked_ldexp(exponent)?`. For remainders,
`fmod` truncates the quotient and `remainder` rounds it to the nearest
integer with ties to even. `remquo` also returns the low 31 bits of the
quotient magnitude with the quotient's sign.

For finite arithmetic with explicit errors, use `checked_add`, `checked_sub`,
`checked_mul`, `checked_div`, `checked_sqrt` and `checked_round`.

For complex float division, `z.checked_div(&w, precision, mode)` rounds
each component of the exact quotient once. `div_rounded` uses the same
calculation and returns NaNs for invalid inputs. The generic `/` operator
still uses the component type's arithmetic. Complex `sin_cos` and
`sinh_cosh` share intermediate results and use guard bits.

For correctly rounded complex components use the `checked_` methods for
`exp`, `ln`, `sqrt`, `pow`, `sin`, `cos`, `tan`, `cot`, `sinh`, `cosh`, `tanh`
and the inverse functions `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`.
The same componentwise guarantee applies to `checked_erf`, `checked_erfc`,
`checked_erfi`, `checked_dawson`, `checked_bessel_j` and `checked_bessel_i`.
Signed zeros choose the side of a branch cut. For example, the principal
square roots of −4 + 0i and −4 − 0i are +2i and −2i respectively.
These methods can return `Error::ResourceLimit` if either component
remains ambiguous at the working precision limit.

```rust
use puremp::{Ball, Int, Interval, Rational};

let p = 32;
let one = Interval::from_rational(&Rational::ONE, p);
let third = Interval::from_rational(&Rational::new(Int::ONE, Int::from(3)), p);
assert!(one.checked_div(&third).is_some());
assert!(one.checked_div(&third.sub(&third)).is_none());

let ball = Ball::from_int(&Int::from(7), 2);
assert!(!ball.radius().is_zero());  // The two-bit midpoint rounds 7 to 8.
```

`Ball::div` returns an indeterminate ball (NaN midpoint and infinite radius)
when the divisor contains zero. Square roots enclose the roots of the
nonnegative portion of the input.

## Quick start (C)

Build the static and/or shared library and link against the header in
[`include/puremp.h`](include/puremp.h):

```console
$ cargo rustc --lib --release --features ffi --crate-type staticlib
$ cargo rustc --lib --release --features ffi --crate-type cdylib
$ cc myprog.c -I include target/release/libpuremp.a -lpthread -ldl -lm -o myprog
```

```c
#include "puremp.h"
#include <stdio.h>

int main(void) {
    PurempInt *two = puremp_int_from_i64(2);
    PurempInt *big = puremp_int_pow(two, 100);
    char *s = puremp_int_to_string(big);
    printf("2^100 = %s\n", s);
    puremp_string_free(s);
    puremp_int_free(big);
    puremp_int_free(two);
    return 0;
}
```

`PurempComplex`, `PurempInterval`, `PurempMatrix` and `PurempFMatrix` copy their inputs.
`PurempMatrix` uses exact rationals. `PurempFMatrix` works with binary
floats and provides numerical solvers and descriptive statistics.
Accessors return owned handles that remain valid after the original is freed.
See the [C examples](tests/ffi_smoke.c) for cleanup and error handling.

## Quick start (Python)

The [Python bindings](python/README.md) use Python 3.10 or later.
[Platform wheels](https://github.com/KarpelesLab/puremp/actions/workflows/wheels.yml)
include the shared library. From a checkout with Cargo installed, build and
install a wheel in your current Python environment with

```sh
python3 -m pip install ./python
```

```python
from puremp import Decimal, Float, Interval, Matrix, Rational

assert str(Decimal("12451").div_quantized(10000, -2)) == "1.25"
third = Float(Rational(1, 3), precision=160)
assert third.to_string(8) == "0.33333333"
assert 1 in Interval(1, 2).sin()
assert Matrix([[1, 2], [3, 4]]).determinant() == -2
```

Python's [`FloatMatrix`](python/README.md) supports `+`, `-` and `@` with one
rounding per entry. Use `qr`, `svd` or `eigen` to obtain factors or complex
eigenpairs. `solve_refined` returns a solution with residual and forward
error bounds. For spectral diagnostics use `singular_values`. Fit several columns
at once with `least_squares` or `ridge_least_squares`. Other methods
include `solve`, `cholesky`, `pseudoinverse`,
`condition_number`, `exp`, `log`, `sqrt`, `powi`, `pow` and `solve_sylvester`.
Both Python matrix types support `from_numpy`
and `to_numpy`. The default object arrays preserve arbitrary precision.
The optional [NumPy module](python/NUMPY.md) provides array conversion
and elementwise functions, reductions and batched matrix multiplication.
The [scalar solvers](python/NUMERICS.md) work with Python callbacks.
See [distribution fitting](python/README.md#fitting-distributions) for Python likelihood estimates.

## JavaScript and WebAssembly

The [WebAssembly package](wasm/README.md) builds Node and browser modules
with TypeScript declarations. Construct large integers and rationals from
strings to avoid rounding through a JavaScript number. The standalone
workspace keeps wasm-bindgen out of the Rust library's dependencies.
Use `FloatVector` to round a sum, dot product or Euclidean norm once.
`FloatMatrix` supports arithmetic, decompositions and linear solves.
`Distribution` and `DiscreteDistribution` expose direct and logarithmic tails.
Both support likelihood fits, as does `Multinomial`. Pass synchronous
JavaScript callbacks to `integrate` and `solveIVP` for scalar problems.
The bindings accept all five rounding directions.

## Saving values

For portable binary data, import `puremp::Wire` and call `to_wire_bytes`.
Use `from_wire_bytes_with_limits` to set input, magnitude and precision
budgets when decoding. The [format specification](docs/wire.md) includes
example bytes and validation rules.

Enable `serde` together with the features for the types you need. Exact
encodings preserve binary precision, decimal scale, sparse coordinates
and Taylor order. See the [encoding table](docs/serialization.md) for
component order, validation and examples.

## Feature flags

| Feature | Default | Enables |
|---|:---:|---|
| `std` | ✔ | `std::error::Error` and system I/O (implies `alloc`) |
| `alloc` | ✔ | Heap-backed arbitrary-precision types (required by every layer) |
| `int` | ✔ | `Nat`, `Int`, `ModInt`, `Limits`, `ArithmeticScratch`, `ModContext` and `Thresholds` |
| `rational` | ✔ | `Rational` and `InfRational` (implies `int`) |
| `dyadic` | ✔ | `Dyadic` — exact `n·2⁻ᵏ` binary fractions (implies `int`) |
| `decimal` | ✔ | `Decimal` — exact base-10 floating point (implies `int`) |
| `padic` | ✔ | `Padic` — fixed-precision `p`-adic numbers ℤ_p/ℚ_p (implies `rational`) |
| `complex` | ✔ | `Complex<T>` — generic complex / Gaussian integers |
| `poly` | ✔ | `Poly<T>` — generic univariate polynomials |
| `matrix` | ✔ | `Matrix<T>` — dense matrices with exact linear algebra |
| `sparse` | ✔ | Sparse matrices and univariate polynomials, plus iterative solvers, preconditioners, sparse LU and Cholesky with `float` |
| `multivariate` | ✔ | Sparse multivariate polynomials and Gröbner bases (implies `sparse`) |
| `simplex` | ✔ | Two-phase simplex over the rationals |
| `numerics` | ✔ | Cubic splines, barycentric interpolation, finite differences, tridiagonal solves, fixed and adaptive quadrature, ODEs with dense output and events, BFGS, L-BFGS and constrained optimization. Add `fft` for Chebyshev interpolation, `fft,matrix` for rectangular grid solves or `linalg` for stiff ODEs, Newton systems, trust regions and nonlinear least squares (implies `float`) |
| `integral` | ✔ | Certified quadrature with interval callbacks (implies `interval`) |
| `stats` | ✔ | Descriptive statistics, continuous and discrete distributions, sampling, fitting and confidence intervals (implies `float`) |
| `roots` | ✔ | Numerical polynomial roots and certified real and complex root isolation (implies `poly`, `complex` and `float`) |
| `wire` | ✔ | Portable binary encoding for enabled numeric types (implies `int`) |
| `fft` | ✔ | [Fourier, sine and cosine transforms](docs/fft.md), convolution and correlation. Add `matrix` for 2D transforms or `poly` for polynomial products (implies `complex` and `float`) |
| `linalg` | ✔ | LU, Cholesky, QR, SVD, real Schur form, matrix functions and Fréchet derivatives, verified linear solves, least squares and condition numbers. Add `complex` for general eigenpairs and complex factorizations (implies `matrix` and `float`) |
| `series` | ✔ | [Taylor series, reversion and Padé approximants](docs/series.md) (implies `rational`) |
| `lfunctions` | ✔ | [Euler factors, Dirichlet series, modular forms and L-functions](#euler-factors-and-dirichlet-l-functions) (implies `poly`, `matrix`, `complex` and `float`) |
| `symbolic` | ✔ | Exact polynomial expressions (implies `multivariate`) |
| `units` | ✔ | SI dimensions and exact quantities (implies `rational`) |
| `lattice` | ✔ | Exact LLL, certified floating-point LLL, BKZ transforms and statistics, membership, [bounded search](docs/parallel.md#bounded-search), shortest and closest vectors, [reusable closest-vector plans](docs/parallel.md#closest-vector-queries) and sieving (implies `rational`) |
| `interval` | ✔ | `Interval` — outward-rounded arithmetic, adaptive rounding and certified roots (implies `float`) |
| `ball` | ✔ | `Ball` — midpoint–radius (mid-rad) rigorous arithmetic, Arb-style (implies `interval`) |
| `algebraic` | ✔ | `Quadratic` (ℚ(√d)) and general real `Algebraic` numbers |
| `galois` | ✔ | `GaloisField` / `GfElement` — finite field extensions `GF(pᵏ)` (implies `int`) |
| `elliptic` | ✔ | `EllipticCurve` / `Point` over GF(p) and ℚ — group law, Jacobian scalar mult, Schoof point counting (implies `rational`) |
| `numberfield` | ✔ | Algebraic number fields `ℚ(θ)` — embeddings, generated subfields, composita, relative norms and traces, ring of integers, ideals and prime factorization, unit group, regulator and class group (implies `rational`, `poly`, `matrix`, `complex`, `float` and `lattice`) |
| `identify` | ✔ | Inverse symbolic calculator (`identify`, `machin_like`) via PSLQ (implies `lattice` + `float`) |
| `primality` | ✔ | Primality proving with auditable certificates — Pocklington + BLS `n∓1`, and Atkin–Morain **ECPP** for the general case (implies `int` + `poly`) |
| `float` | ✔ | `Float` and `FixedFloat` (implies `rational` and `int`) |
| `dlog` | | Discrete logarithm — BSGS, Pollard rho, Pohlig–Hellman, index calculus in `𝔽_p*` (implies `int`) |
| `gnfs` | | General Number Field Sieve integer factorization (implies `numberfield`) |
| `num-traits` | | Ecosystem numeric traits and primitive conversions for enabled types |
| `rand` | | Lets `rand_core::RngCore` generators drive `Nat` and `Int` random generation |
| `serde` | | Serialization for enabled number types |
| `parallel` | | [Scoped CPU workers](docs/parallel.md) for arithmetic, constants, matrix products, determinants and solves, lattice reduction and vector searches, transforms, derivatives, quadrature, batch statistics and simulation (implies `std` and `int`) |
| `parallel-pool` | | [Reusable worker pools](docs/parallel.md#reusing-workers) for repeated parallel operations (implies `parallel`, adds `rayon-core`) |
| `ffi` | | C and Python bindings for numbers, intervals, matrices, lattice reduction and search, solvers and statistics (includes `lattice`) |
| `cli` | ✔ | The `puremp` binary (implies `std` and `rational`) |
| `simd` | | **Nightly only.** `core::simd` for the f64 vector kernels used by the lattice code (`cargo +nightly build --features simd`); stable builds use autovectorized scalar kernels. Because of it, `--all-features` needs nightly — on stable, list the features explicitly |

Beyond the base types, `Int`/`Rational` provide a number-theory toolkit —
`factorize` (trial division → Pollard rho → Lenstra ECM → quadratic sieve),
`sqrt_mod` (Tonelli–Shanks), `jacobi`/`legendre`, `crt`, `random_prime`,
`factorial`/`binomial`/`fibonacci`, and continued-fraction `approximate` — plus
`ModInt` for modular arithmetic.

The exact-algebra layers stack on top of these:

- `Poly::factor` factors a rational polynomial into irreducible factors over ℚ
  (Berlekamp–Zassenhaus with **van Hoeij** recombination on the floating-point
  LLL, fed gradually: each round adds whichever columns carry the most
  information per lifted p-adic digit — **power sums** of the modular factors'
  roots, or **CLDs**, coefficients of the logarithmic derivative `f·g'/g`
  bounded from both ends of `f` — provably factor-free lattice directions are
  pruned after each round. Reconstruction raises the Hensel precision by
  candidate degree, verifies factors by exact division and recovers the
  largest factor from the quotient. Highly
  split inputs like `x¹²⁰ − 1` (39 modular factors) stay polynomial-time
  instead of falling back to trial recombination, and products with large
  random coefficients, where power sums would relift far past the Mignotte
  bound, are 7–8× faster (two degree-20 factors with 256-bit coefficients:
  27 ms, from 212 ms).
- `Algebraic` is a real root of a rational polynomial, with exact `+ − × ÷`,
  comparison, and `sqrt` — and `Algebraic::from_float` recovers one *exactly* from
  a floating-point approximation.
- `lattice::lll_reduce` applies exact LLL. Use `lll_reduce_transform` for
  the change of basis. On dependent inputs exact LLL returns the original
  rows and the transform is the identity. The faster `lll_reduce_fp`
  implements Nguyen–Stehlé L², certifies the output and handles dependent
  generators. Use `lll_reduce_fp_transform` to keep the unimodular change
  of basis. For stronger block Korkine–Zolotarev reduction, `bkz_reduce`
  and `bkz_reduce_transform` accept the same generating rows. Use
  `bkz_reduce_with_stats` to count swaps, insertions, nodes and tours.
  [`BkzState`](docs/parallel.md#resuming-bkz) lets you inspect each tour
  and change the block size without starting over.
  `find_integer_relation` recognizes constants such as `a·√2 + b`, and
  `minimal_polynomial` recovers a real algebraic number's defining polynomial.
- `lattice::shortest_vector` finds a shortest nonzero vector.
  `closest_vector` minimizes Euclidean distance to one target and
  `babai_nearest_plane` gives a fast approximation. `lattice_contains` tests
  membership and `lattice_coordinates` recovers integer coefficients.
  [Bounded search](docs/parallel.md#bounded-search) supports cancellation,
  node limits and listing all points within a squared radius.
  [`CvpPlan`](docs/parallel.md#closest-vector-queries) reuses the reduction
  and projection for many targets. The `parallel` feature adds
  [threaded reduction and search](docs/parallel.md#lattice-reduction),
  including ordered batches.
  See [C](tests/ffi_smoke.c), [Python](python/README.md#integer-lattices)
  and [WebAssembly](wasm/README.md#integer-lattices) for binding examples.
- `lattice::sieve_shortest_vector` takes the sieving route instead of
  enumeration (a kernel following *The General Sieve Kernel*, Albrecht et al.
  2019: progressive sieving, BGJ1 bucketing eight centers to a database scan, a
  SimHash pre-filter, dimensions for free, pumps, and pump-and-jump BKZ via
  `sieve_bkz`). It is heuristic — always an exact lattice vector, shortest with
  high probability — and overtakes exact enumeration around rank 45 (2.8× at
  rank 50, 23× at rank 55, >250× at rank 60; rank 80 in 52 s, or 24 s with
  `SieveParams::with_threads(8)`, which buys time only: the answer depends on
  the seed alone). The database is carried through each insertion by an exact
  unimodular rewrite of its coefficients, so a pump keeps the reduction work of
  every dimension it has sieved. `certified_shortest_vector` proves the answer
  by re-enumerating with the sieve's norm as the radius.
- `Poly<T>` and `Matrix<T>` are generic over any `Ring` — including the
  context-carrying `ModInt` (ℤ/nℤ) and `GfElement` (GF(pᵏ)), so polynomials and
  matrices over finite fields and modular integers work, not just over `Int`/`Rational`.
  Over a `Field`, `FieldMatrix` gives `determinant`/`inverse`/`solve`/`rank` by
  Gaussian elimination, `FactorOverField` factors polynomials over a finite
  field (Cantor–Zassenhaus), and `RingMatrix` gives a division-free determinant
  and characteristic polynomial (Samuelson–Berkowitz) over *any* commutative ring
  — including non-fields like ℤ/nℤ (composite `n`) or `Matrix<Poly<Int>>`.
  `Matrix::try_new`, `try_get`, and `try_get_mut` provide fallible construction
  and element access. `get` and `set` panic on an out-of-bounds coordinate.

For a bare `no_std` build: `--no-default-features` (add `--features int` for the
integer types).

## Design & provenance

Bottom-up layers, each building only on the ones below: machine-word carry
primitives (`adc`/`sbb`/`mac`) → unsigned magnitudes (`Nat`, home of the hard
algorithms) → tagged signed `Int` → `Rational`, with the optional `Float` and
the derived types layered on top. Signed integers inline single-limb magnitudes
(no heap allocation until a value exceeds 64 bits).

The implementation is **clean-room**: GMP and MPFR are LGPL and their source is
never consulted. Algorithms come from the open literature —

- Knuth, *TAOCP* Vol. 2 §4.3 (schoolbook arithmetic; Algorithm D for division);
- Brent & Zimmermann, *Modern Computer Arithmetic* (sub-quadratic multiply/
  divide, GCD, base conversion);
- Menezes, van Oorschot & Vanstone, *Handbook of Applied Cryptography*;
- Karatsuba and Toom–Cook multiplication, Burnikel–Ziegler and
  Möller–Granlund division.
- Lenstra–Lenstra–Lovász (LLL) lattice reduction, Cantor–Zassenhaus
  and van Hoeij polynomial factorization.
- Newton identities for algebraic numbers, Sturm sequences for real-root
  isolation and Sturm–Tarski queries for polynomial signs.

Correctness is checked against published values and, in the dev-only test
harness, a trusted reference — never a runtime dependency.

**Non-goals:** constant-time / side-channel resistance across the general API
(for constant-time crypto see the sibling `purecrypto` crate); drop-in GMP/MPFR
C-header compatibility (puremp ships its own cleaner C ABI).

Run `cargo run --release --example bench` for a throughput harness across the
core operations and the derived types.

## Repeated arithmetic and performance checks

Reuse an `ArithmeticScratch` and its output values for repeated natural
number products, squares, divisions, GCDs and integer square roots.
Use `div_exact_into` when divisibility is known, `rem_into` for the
remainder alone, and `isqrt_rem_into` for the floor square root and
its remainder together. For a fixed modulus, `ModContext` reuses reduction
data for `reduce`, `mul`, `square` and `pow`. Their `_into` forms also
reuse an output `Nat`. Treat these operations as variable time.

For exact fractions, keep a `RationalScratch` and a `Rational` result.
Use `add_into`, `sub_into`, `mul_into`, `div_into` and `square_into` for
individual operations. Use `sum_into` and `dot_into` for slices, or
`addmul` and `submul` to update a running total one product at a time.
Results stay in lowest terms. Division by zero and mismatched dot product
lengths leave the destination unchanged.

For repeated binary floating-point calculations, retain a `FloatScratch`
and an output `Float`. The methods `add_into`, `sub_into`, `mul_into`,
`square_into`, `fma_into`, `div_into`, `sqrt_into` and `hypot_into` round
to the output precision and leave the destination unchanged on error.
The vector methods `sum_into`, `dot_into` and `norm_into` round only the
final result. They return its ordering relative to the exact answer.
See the [dot product example](docs/cookbook.md#preserve-a-small-dot-product).

Keeping both the result and workspace lets later calls reuse storage.
Changes in size, cancellation and large intermediate products can still
require allocations. Call `release` to free the workspace buffers.

The `Float` methods `add_assign_round`, `sub_assign_round`,
`mul_assign_round`, `square_assign_round`, `div_assign_round`,
`sqrt_assign_round`, `hypot_assign_round` and `fma_assign_round` replace
the receiver and report the rounding direction.
Use `round_assign` to change precision in place. `neg_assign` and
`checked_ldexp_assign` change the sign and binary scale, respectively,
without copying the significand.

Enable `parallel` and call an explicit threaded method such as
`Int::factorial_parallel`, `Float::dot_parallel`, `Float::pi_parallel`,
`Matrix::mul_parallel` or `stats::linear_regression_parallel`.
Use `parallel::with_threads(4, || Int::factorial_parallel(100_000))` to
limit a call to four threads including the caller. Small inputs can run
serially. For repeated calls, enable `parallel-pool` and create a
`parallel::ThreadPool` once. Its `install` method lets the closure use
the pool while borrowing local inputs. The [parallel guide](docs/parallel.md)
lists all operations, feature combinations, reproducibility guarantees and
benchmark results.

The [calibration guide](docs/calibration.md) shows how to measure
algorithm crossovers on the deployment CPU. `Thresholds::DEFAULT` uses measured
x86-64 and ARM64 crossovers and portable values elsewhere. Custom profiles apply
only to calls made through the profile.

The [benchmark workflow](docs/benchmarks.md) compares two revisions on one
runner and saves per-operation timings. The [differential test suite](docs/differential.md)
compares results with independent Python, MPFR and MPC calculations. The
[fuzz targets](fuzz/README.md) cover arithmetic, conversions, expressions,
special functions and numerical solvers.
The [library comparison guide](docs/comparison.md) covers timing against
GMP, MPFR, Rug and num-bigint, and profiling Rust allocations.
[Public reports](docs/comparison.md#public-reports) include native timing
ratios, allocation counts, total bytes requested and peak live bytes.

## Roadmap

Candidate directions not yet implemented, all specifiable from open literature
(so they preserve the clean-room provenance). Ordering is rough interest, not
commitment. Brent & Zimmermann's *Modern Computer Arithmetic* (MCA; freely
available drafts) is the umbrella reference for much of this list.

**Faster algorithms** (existing operations, correct today, just not maximally fast):

- **Deeper multi-prime argument reduction** — certified `exp` and `ln` can
  use precomputed prime logarithms through 32,768 bits. Measure whether
  more primes and a higher-precision search for a reducing combination
  improve performance beyond this range. Johansson, arXiv:2207.02501.

- **Sieve throughput** — the reduction pass buckets BGJ1-style (eight centers
  per database scan), pre-filters pairs with a SimHash and threads its bucket
  search, which puts the crossover against enumeration at rank ≈ 45. BDGL
  multi-level bucketing and triple sieving are what move it to the ranks the
  paper reaches; after the center batching the scan is compute-bound, and the
  read-only search is the only part BDGL has to replace.
  Becker–Ducas–Gama–Laarhoven, SODA 2016; Herold–Kirshanova–Laarhoven, PKC 2018.
- **Dimensions for free** — `f` is capped at `d/8`, well under Ducas's
  `d·ln(4/3)/ln(d/2πe)`, because lifted vectors start missing `λ1` beyond that;
  better saturation would let the cap rise. The pump's down phase is also still
  off by default: carrying the database through insertions (now exact) did not
  make it pay — a reduced database keeps yielding reductions, so the stall test
  no longer cuts the re-sieves short. Ducas, EUROCRYPT 2018.
- **BKZ 2.0** — `bkz_reduce` enumerates each block exhaustively; extreme
  pruning, in-block preprocessing and Gram–Schmidt-slope early abort would make
  block sizes past ~30 practical. Chen–Nguyen, ASIACRYPT 2011; Gama–Nguyen–Regev,
  EUROCRYPT 2010.

**Candidate new capabilities** (new operations / types):

- **GNFS at scale** — the general number-field sieve is implemented end-to-end
  (`Int::factor_gnfs`, correct to ~19 digits) but not yet tuned to surpass SIQS:
  it uses plain base-`m` polynomial selection and line sieving. Kleinjung-style
  selection, lattice sieving, and large-prime relations are the path from a
  correct pipeline to the ~100+ digit range SIQS can't reach.
- **Index calculus at scale** — `dlog::IndexCalculus` finds relations by
  rational reconstruction and trial division, which is practical to ~100-bit
  `p` (about 5 s at 96 bits). Sieving (the linear sieve or the Gaussian-integer
  method of Coppersmith–Odlyzko–Schroeppel), and later NFS-DL reusing the GNFS
  pipeline, would carry it to cryptographic sizes. Subgroups with `q² | p − 1`
  are also not handled yet.
- **SEA at cryptographic sizes** — the Elkies improvement to Schoof is implemented
  (exact point counting to ~64-bit `p` with a modular-polynomial table for
  `ℓ ≤ 31`). The Atkin match-and-sort step and a larger `Φ_ℓ` table would extend
  it to full cryptographic sizes. Atkin; Blake–Seroussi–Smart ch. VII.
- **Wider ECPP** — the Atkin–Morain prover uses 62 discriminants with
  precomputed Hilbert class polynomials of degree up to six. Computing
  more polynomials at runtime or adding APR-CL could reduce the number
  of primes reported as `Unproven`.
- **Number fields beyond quadratics** — the class group / regulator have a
  rigorous analytic certificate for quadratic fields; a general-degree `hR`
  certificate and a faster relation engine (sieving / NUCOMP) would extend
  Buchmann's method, and general `r ≥ 2` fundamental units remain.

## License

MIT — see [`LICENSE`](LICENSE).
