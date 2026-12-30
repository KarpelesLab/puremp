# Almost π

How close can you get to π with a denominator of at most 314?
The answer is 355/113. Raising the limit to 16,603 still gives the
same fraction. One more step changes the answer.

```console
$ puremp -e 'best_pi(7)'
22/7
$ puremp -e 'best_pi(314)'
355/113
$ puremp -e 'best_pi(16603)'
355/113
$ puremp -e 'best_pi(16604)'
52163/16604
```

To see eight ways to compute π, run
`cargo run --release --example almost_pi`. Each method certifies the
same 3,141 places. The [walkthrough](almost_pi.md) explains the bounds
and how to reproduce the timings.

## Digits and offsets

The Rust APIs here require the `float` feature. They work with
`no_std` and an allocator. The digit APIs return strings truncated at
the requested place. Ordinary decimal formatting of a rounded binary
float can change the last digit.

```rust
use puremp::Float;

fn main() -> puremp::Result<()> {
    assert_eq!(Float::pi_digits(6)?, "3.141592");
    assert_eq!(Float::pi_digits(3141)?.len(), 3143);
    assert_eq!(Float::pi_hex_digits(8)?, "3.243f6a88");
    assert_eq!(Float::pi_hex_block(0, 8)?, "243f6a88");
    assert_eq!(Float::pi_hex_block(47, 12)?, "0082efa98ec4");
    Ok(())
}
```

For a prefix, request 0 through 2²⁴ fractional digits. Zero gives
`"3"`. WebAssembly limits prefixes to 1,000,000 places. For a block,
count fractional hexadecimal digits from zero. A zero-length block
gives an empty string. Nonempty blocks support offsets through 2²⁶
and lengths through 4,096. Extraction time grows with the offset.
Use a prefix for many adjacent blocks.

For decimal output the library bounds π between adjacent binary
numbers, multiplies by 10ⁿ and compares the exact floors. It increases
precision if they differ. In hexadecimal, the downward-rounded
significand of π at 2 + 4n bits already equals floor(π × 16ⁿ).
See [computing π](pi_algorithms.md) for the precision limits,
the automatic switch to Chudnovsky, parallel evaluation and a
[million-place benchmark](pi_algorithms.md#reproducing-the-timings).

### How a block is certified

The Bailey–Borwein–Plouffe formula is

```text
π = Σ 16⁻ᵏ (4/(8k+1) − 2/(8k+4) − 1/(8k+5) − 1/(8k+6)),  k ≥ 0.
```

At offset s we need the fractional part of 16ˢπ. For k ≤ s, replace
16^(s−k) by its remainder modulo each denominator. The difference
contributes only whole numbers. This avoids constructing the preceding
digits and keeps working memory independent of the offset for a fixed
output size and guard precision.

With w fractional bits, take terms through k = s + w/4. Measuring
errors in units of 2⁻ʷ, a term costs less than eight units from
truncating its four divisions. The geometric tail costs at most
8/15 of a unit. The implementation uses a radius of
8(s + 1 + w/4) + 1 units and compares the digits at both endpoints.
Short blocks can use wrapping 128-bit arithmetic because the whole
interval is narrower than a digit block at that scale. If the answer
is ambiguous, a wider integer computation retries with more guard
bits. An unresolved boundary returns `Error::ResourceLimit`.

## Closest fractions and signed errors

```rust
use puremp::{Int, Rational, RationalApproximation, RealFunction};

fn main() -> puremp::Result<()> {
    let max = Int::from(314);
    assert_eq!(Rational::best_pi(&max)?.to_string(), "355/113");
    let pi = RationalApproximation::for_constant("pi", &max)?;
    assert!(pi.error_upper.is_negative()); // 355/113 is too large.
    let phi = RealFunction::get("golden_ratio").unwrap().best_rational(&max)?;
    assert_eq!(phi.value.to_string(), "377/233");
    Ok(())
}
```

The bounds enclose **constant minus fraction**. All three fields are
exact rationals. Use a positive denominator limit of at most 4,096
bits. Supported names include `pi`, `e`, `ln2`, `euler_gamma`, `catalan`
and the [seven additional constants](more_constants.md).

The algorithm encloses the constant and applies continued fractions
to each endpoint. At the first denominator over the limit,
`Rational::approximate` compares the last admissible convergent with
the furthest admissible intermediate fraction. This comparison is why
the fraction can change at 16,604, before the next full convergent.

For two fixed fractions the difference of their squared distances to x
is linear in x up to a constant. A fraction that wins at both endpoints
therefore wins throughout the interval. Disagreement triggers a finer
enclosure. The routine can spend up to 4,096 additional bits before
returning a resource error. Subtracting the winning fraction from the
endpoints gives `error_lower` and `error_upper`.

## Exact arctangent identities

The [Machin verifier](machin.md) tests a₀ π/4 + Σ aᵢ atan(1/nᵢ) = 0
using integer products. It tracks whole turns, so adding 8 to a₀ turns
a true relation into a false one even though the final direction agrees.

```console
$ puremp -e 'verify_machin(1,5,-4,239,1)'
1
$ puremp -e 'verify_machin(9,5,-4,239,1)'
0
```

Use `puremp::pi::verify_machin` directly. With `identify`,
`machin_like` checks the same condition before returning a discovered
identity.

## Other interfaces

| Operation | [Calculator](cli.md) | [Python](../python/README.md) | [WebAssembly](../wasm/README.md) |
| --- | --- | --- | --- |
| Decimal prefix | `--pi-digits 6` | `Float.pi_digits(6)` | `Float.piDigits(6)` |
| Hexadecimal prefix | `--pi-hex 8` | `Float.pi_hex_digits(8)` | `Float.piHexDigits(8)` |
| Hexadecimal block | `--pi-hex-block 47 12` | `Float.pi_hex_block(47, 12)` | `Float.piHexBlock(47, 12)` |
| Closest fraction | `best_pi(314)` | `best_pi(314)` | `bestPi(314)` |
| Other constants | `best_apery(314)` | `best_rational("apery", 314).value` | `bestRational("apery", 314).value` |
| Exact identity | `verify_machin(1,5,-4,239,1)` | `verify_machin([5,239], [1,-4,1])` | `verifyMachin([5,239], [1,-4,1])` |

WebAssembly returns owned handles for the approximation and each
rational getter. Call `.free()` on each one. See the examples in the
[binding guide](../wasm/README.md#constants-and-π-digits).

In [C](../include/puremp.h), use `puremp_float_pi_digits`,
`puremp_float_pi_hex_digits` and `puremp_float_pi_hex_block`. Release
each result with `puremp_string_free`. For a fraction alone,
`puremp_best_pi(limit)` returns a new rational. To get signed bounds,
supply two distinct output slots to `puremp_best_rational`.

```c
#include "puremp.h"
#include <assert.h>

int main(void) {
    PurempInt *limit = puremp_int_from_i64(314);
    PurempRat *lo = NULL, *hi = NULL;
    PurempRat *q = puremp_best_rational("pi", limit, &lo, &hi);
    assert(q && lo && hi && puremp_rat_to_double(hi) < 0);
    puremp_rat_free(q);
    puremp_rat_free(lo);
    puremp_rat_free(hi);
    puremp_int_free(limit);
    return 0;
}
```

`puremp_verify_machin` takes two arrays and their lengths. It returns
1 for a true identity, 0 for a false one and −1 on error. The
[C fixture](../tests/ffi_pi.c) also shows invalid-input handling.
