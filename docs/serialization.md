# Serializing puremp values

For compact binary messages, the [wire format](wire.md) defines the type
tags, byte order and size checks. It works independently of Serde.

Enable `serde` with the features for the types you use. It also works with
`default-features = false` and an allocator. Scalar values use strings to
preserve arbitrary precision in formats such as JSON. Structured values
use tuples and sequences in the order below. Generic containers require
serializable elements.

For example, a Taylor series stores every coefficient, including zeros
at the highest orders. With features `series,serde` and the `serde_json` crate,
the following example preserves the expansion order.

```rust
use puremp::{Rational, Taylor};

let series = Taylor::variable(Rational::from(2), 3);
let json = serde_json::to_string(&series).unwrap();
assert_eq!(json, r#"["2","1","0","0"]"#);
let restored: Taylor<Rational> = serde_json::from_str(&json).unwrap();
assert_eq!(restored.order(), 3);
```

## Numbers and settings

| Type | Representation |
|---|---|
| `Nat`, `Int`, `Rational`, `InfRational`, `Dyadic` | Text parsed by the corresponding type, such as `"-22/7"` for a rational |
| `Float` | Exact binary encoding such as `"5p-2@3"` for 1.25 with 3 bits or `"-0@53"` for negative zero |
| `Decimal` | Plain text when the exponent lies in −1024 through 0, otherwise the compact exact exponent form |
| `ModInt` | `[value, modulus]` with modulus greater than 1 |
| `Padic` | `[prime, valuation, unit, absolute_precision]`. For zero, the valuation is null and the unit is `"0"`. |
| `FixedFloat` | `[float, rounding_code]` with codes 0–4 in the order nearest, toward zero, toward positive, toward negative, away from zero |
| `Interval` | `[lower, upper, precision]` |
| `Ball` | `[midpoint, radius]` with a nonnegative 30-bit radius |
| `Complex<T>`, `Dual<T>` | `[real, imaginary]` and `[value, derivative]` respectively |
| `Quadratic`, `Algebraic` | `[rational_part, surd_coefficient, radicand]` and `[defining_polynomial, lower, upper]` respectively |
| `DecimalContext` | `[precision, rounding, status]`. The status flags are inexact, overflow, invalid and division by zero. |
| `Limits`, `Thresholds` | `[max_input_bytes, max_bits, max_precision]` and `[toom3, burnikel_ziegler, half_gcd]` respectively |
| `RoundingMode`, `Rounding`, `Relation`, `MonomialOrder`, `Error`, `NumericalError` | Case-sensitive Rust variant names, such as `"HalfEven"` |

## Containers, expressions and results

| Type | Representation |
|---|---|
| `Poly<T>`, `Taylor<T>` | Coefficients in ascending order of degree. A Taylor series has at least one coefficient. |
| `Matrix<T>` | `[rows, cols, row_major_entries]` |
| `SparseMatrix<T>` | `[rows, cols, [[row, col, value], …]]` with strictly increasing coordinate pairs |
| `SparsePoly<T>` | `[[exponent, coefficient], …]` with increasing exponents |
| `MultiPoly<T>` | `[variable_count, [[powers, coefficient], …]]` with lexicographically increasing power vectors |
| `Expr` | `[variable_names, multivariate_polynomial]` |
| `Dimension` | Seven signed exponents in metre, kilogram, second, ampere, kelvin, mole, candela order |
| `Unit`, `Quantity` | `[dimension, positive_scale]` and `[dimension, value_in_SI]` respectively |
| `LinearProgram` | `[objective, [[coefficients, relation, rhs], …]]` with constraints normalized to nonnegative right-hand sides |
| `LpResult` | `[0, solution, [value]]` for an optimum, `[1, [], []]` for infeasibility, or `[2, point, ray]` for an unbounded objective |
| `Estimate<T>` | `[value, absolute_error_estimate, evaluations]` |
| `Qr`, `Svd`, `SymmetricEigen` | `[q, r]`, `[u, singular_values, vt]` and `[values, vectors]` respectively |

Sparse encoders walk stored entries directly, so a large empty region does
not require a dense temporary. Matrix shapes and coordinate ranges are
checked on input. Decoding solver results checks their structure. To verify
a numerical result, check residuals against the original problem.

## Input size and portability

Bound the size of untrusted messages before decoding. Serde does not apply
`Limits` automatically. A finite nonzero binary value must specify a positive
precision and cannot request more than the larger of 65536 bits or four
times the byte length before `@`. Canonical strings from
`Float::to_exact_string` satisfy this bound. Indices and dimensions must
fit the receiving platform's `usize`. Recreate arithmetic workspaces and
cached reductions locally.
