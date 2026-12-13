# Portable binary format, version 1

Enable `wire` together with the types you need. The format has no dependency
on Serde, the system byte order, word size or internal limb layout. The
[Serde formats](serialization.md) remain available for human-readable
interchange. A message contains exactly one value.

```rust
use puremp::{Int, Limits, Wire};

let value = Int::from(-257);
let bytes = value.to_wire_bytes();
assert_eq!(bytes, [80, 77, 1, 2, 5, 1, 1]);
let limits = Limits::new(1024, 4096, 256);
assert_eq!(Int::from_wire_bytes_with_limits(&bytes, &limits).unwrap(), value);
```

## Framing and integer encodings

A message starts with the three bytes `50 4d 01` in hexadecimal, then the
type descriptor and payload. A composite descriptor includes its element
descriptor once, even for an empty matrix. Elements use their payload alone.
There is no implicit padding or checksum. When using `write_wire` with
several messages, record message boundaries in the enclosing protocol.

- `U` is a minimal unsigned LEB128 integer of at most 64 bits. Each byte
  carries seven low-order bits, least significant group first. Bit 7 means
  another group follows. The last group may be zero only for zero itself.
- `S` is a signed 64-bit integer mapped to `U` by ZigZag encoding. A
  nonnegative `x` maps to `2x`, and a negative `x` maps to `-2x-1`.
- A magnitude is an unsigned integer in the shortest little-endian byte
  string, with zero represented by the empty string.

## Type descriptors

Tags below are decimal. The names in the payload column refer to payloads
without headers or type tags.

| Tag | Type | Payload |
|---:|---|---|
| 1 | `Nat` | `U(byte_count)` followed by the magnitude |
| 2 | `Int` | `U(2 × byte_count + negative)` followed by the magnitude. Negative zero is invalid. |
| 3 | `Rational` | `Int` numerator and `Nat` positive denominator, in lowest terms |
| 4 | `Decimal` | `Int` coefficient and `S` exponent, retaining scale even for zero |
| 5 | `Float` | One class byte, followed by the fields below |
| 6 | `ModInt` | `Nat` residue and `Nat` modulus, with residue below the modulus and modulus at least 2 |
| 7 | `Dyadic` | `Int` numerator and `S` scale. A nonzero numerator is odd and a zero numerator has scale zero. |
| 8 | `Interval` | `U` positive precision, then `Float` lower and upper bounds in order, excluding NaN |
| 16, T | `Complex<T>` | Real and imaginary payloads of type T |
| 17, T | `Matrix<T>` | `U` rows, `U` columns and the entries of type T in row-major order |

Finite nonzero floats use class byte 0 for positive or 1 for negative,
followed by the `S` binary exponent and a nonzero `Nat` significand.
The precision equals the significand's bit length. The remaining classes
encode positive zero (2), negative zero (3), positive infinity (4), negative
infinity (5) and NaN (6). These carry a positive `U` precision instead.

| Value | Complete message in hexadecimal |
|---|---|
| Integer −257 | `50 4d 01 02 05 01 01` |
| Rational −2/3 | `50 4d 01 03 03 02 01 03` |
| Decimal 1.50 | `50 4d 01 04 02 96 03` |
| Binary 1.25 at 3 bits | `50 4d 01 05 00 03 01 05` |
| Binary negative zero at 53 bits | `50 4d 01 05 03 35` |

## Input validation

Use `from_wire_bytes_with_limits` for external messages. The byte budget
applies to the whole message. The bit budget bounds integer components,
absolute binary exponents, absolute dyadic scales and binary precision.
The precision budget applies to binary precision, decimal digit count and
absolute decimal exponents. A matrix's dimensions must fit the receiving
platform's `usize`. A decoder rejects overflow, trailing data, invalid
type tags, overlong lengths and noncanonical numeric payloads. These
checks do not bound the cost of subsequent arithmetic.
