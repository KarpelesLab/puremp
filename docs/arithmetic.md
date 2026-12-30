# Conversions, precision and rounding

Use `Int` and `Rational` for exact arithmetic, `Decimal` when a decimal
scale matters and `Float` for a chosen number of significant binary bits.
For error bounds, see [intervals and balls](#rounded-and-rigorous-arithmetic)
and [elementary functions](functions.md).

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

### Complex numbers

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

### Intervals and balls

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

## Saving values

For portable binary data, import `puremp::Wire` and call `to_wire_bytes`.
Use `from_wire_bytes_with_limits` to set input, magnitude and precision
budgets when decoding. The [format specification](wire.md) includes
example bytes and validation rules.

Enable `serde` together with the features for the types you need. Exact
encodings preserve binary precision, decimal scale, sparse coordinates
and Taylor order. See the [encoding table](serialization.md) for
component order, validation and examples.

## Updating existing numerical code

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
[matrix examples](../python/README.md#floating-matrices-and-numpy) for `@`
and for using `solve_refined` to obtain error bounds.

[Documentation index](README.md)
