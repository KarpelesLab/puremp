# puremp

[![CI](https://github.com/KarpelesLab/puremp/actions/workflows/ci.yml/badge.svg)](https://github.com/KarpelesLab/puremp/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/puremp.svg)](https://crates.io/crates/puremp)
[![docs.rs](https://img.shields.io/docsrs/puremp)](https://docs.rs/puremp)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**puremp** is a pure Rust library for arbitrary-precision arithmetic.
Work with exact integers, fractions and decimals, or choose the precision
and rounding mode for binary floats. Use intervals and balls when you
need a bound on the result.

[Documentation](docs/README.md) · [API reference](https://docs.rs/puremp/) ·
[Rust](#quick-start-rust) · [CLI](#quick-start-cli) · [Python](#quick-start-python) ·
[C](#quick-start-c) · [JavaScript](#javascript-and-webassembly) ·
[Releases](https://github.com/KarpelesLab/puremp/releases)

## Why

- **No native dependencies.** The arithmetic is safe Rust. Only the
  optional C interface uses `unsafe`.
- **Control over rounding.** Choose one of five rounding modes. Checked
  functions such as `checked_sqrt` return an error if they cannot certify
  the requested rounding.
- **Optional features.** Select just the types you need. The core runs on
  `no_std` targets with an allocator, including 32-bit ARM.
- **MIT licensed.** The [clean-room implementation](docs/design.md)
  uses algorithms from published literature.

## Quick start (Rust)

With Rust 1.95 or newer, run `cargo add puremp` or add this dependency
to `Cargo.toml`.

```toml
[dependencies]
puremp = "0.3"
```

```rust
use puremp::{Float, Int, Rational, RoundingMode::Nearest};

let big = Int::from(2).pow(100);
assert_eq!(big.to_string(), "1267650600228229401496703205376");

let half = Rational::new(1.into(), 2.into());
let third = Rational::new(1.into(), 3.into());
assert_eq!(half.add(&third).to_string(), "5/6");

let root = Float::eval("sqrt(2)", 128, Nearest).unwrap();
assert_eq!(root.to_decimal_string(20), "1.41421356237309504880");
```

The square root uses 128 bits of precision. The final assertion checks
its decimal representation rounded to 20 places.
See the [numerical cookbook](docs/cookbook.md) for worked examples.

## Quick start (CLI)

Install the calculator with `cargo install puremp`. Run `puremp` for an
interactive session or pass one expression with `-e`.

```console
$ puremp -e '1/3 + 1/6'
1/2
$ puremp --approx 20 -e 'sqrt(2)'
1.41421356237309504880
```

The [calculator guide](docs/cli.md) covers variables, number bases,
scripting and limits.

### Almost π

Why does 355/113 stay the closest fraction to π until the denominator
limit reaches 16,604? See [how puremp certifies the closest fraction](docs/pi.md#closest-fractions-and-signed-errors).
From a checkout, run `cargo run --release --example almost_pi` to see
[eight methods agree on 3,141 decimal places](docs/almost_pi.md).

## What you can compute

| Task | Start here |
| --- | --- |
| <a name="choosing-a-conversion"></a>Convert numbers without losing precision | [Conversions](docs/arithmetic.md#choosing-a-conversion) · <a name="precision-scale-and-input-limits"></a>[Decimal scale and input limits](docs/arithmetic.md#precision-scale-and-input-limits) |
| <a name="rounded-and-rigorous-arithmetic"></a>Bound rounding errors | [Intervals and balls](docs/arithmetic.md#rounded-and-rigorous-arithmetic) · <a name="updating-existing-numerical-code"></a>[Updating numerical code](docs/arithmetic.md#updating-existing-numerical-code) |
| <a name="elementary-functions-and-interval-bounds"></a>Evaluate functions and constants | [Elementary functions](docs/functions.md) · [Special functions](docs/special.md) · [π digits](docs/pi.md) · [Constants](docs/more_constants.md) |
| <a name="algebra-derivatives-and-numerical-solvers"></a>Find roots, derivatives and integrals | [Methods by task](docs/methods.md) · [Exact algebraic roots](docs/algebraic.md) · [Solvers](docs/numerics.md) |
| Solve systems and fit models | [Linear algebra](docs/methods.md#dense-linear-algebra) · [Least squares](docs/svd.md) · [Statistics](docs/stats.md) |
| Transform and approximate functions | [Fourier transforms](docs/fft.md) · [Taylor series](docs/series.md) |
| <a name="euler-factors-and-dirichlet-l-functions"></a>Explore number theory | [Euler factors and L-functions](docs/lfunctions.md) · [Modular forms](docs/modular_forms.md) |
| <a name="saving-values"></a>Save and exchange values | [Portable binary format](docs/wire.md) · [Serde](docs/serialization.md) |

## Quick start (Python)

With Python 3.10+ and Cargo, run `python3 -m pip install ./python` from
a checkout. [Platform wheels](python/README.md) include the Rust library.

```python
from puremp import Float, Rational

third = Rational(1, 3)
assert third + Rational(1, 6) == Rational(1, 2)
assert Float(third, precision=160).to_string(8) == "0.33333333"
```

See [NumPy integration](python/NUMPY.md) and [Python solvers](python/NUMERICS.md).

## Quick start (C)

Build the static library from a checkout with
`cargo rustc --lib --release --features ffi --crate-type staticlib`.
The [C guide](docs/bindings.md#quick-start-c) includes the link command
and explains ownership of the handles in [puremp.h](include/puremp.h).

```c
#include "puremp.h"
#include <stdio.h>

int main(void) {
    PurempRat *q = puremp_rat_from_str("10/12");
    if (!q) return 1;
    char *s = puremp_rat_to_string(q);
    puremp_rat_free(q);
    if (!s) return 1;
    puts(s);  /* 5/6 */
    puremp_string_free(s);
    return 0;
}
```

## JavaScript and WebAssembly

Follow the [build instructions](wasm/README.md#build-and-test), then
run this example in Node.js from the repository root.

```js
const { Float } = require('./wasm');
const pi = Float.pi(160);
console.log(pi.toFixed(20)); // 3.14159265358979323846
pi.free();
```

The [browser build](wasm/README.md#browser) provides an ES module.
Both builds include TypeScript declarations.

## Feature flags

The default build includes the calculator and most arithmetic types.
For integers alone with `no_std` and an allocator, use this dependency.

```toml
[dependencies]
puremp = { version = "0.3", default-features = false, features = ["int"] }
```

See the [feature table](docs/features.md) for dependencies and defaults.
The optional `simd` feature requires nightly Rust, as does `--all-features`.

<a name="repeated-arithmetic-and-performance-checks"></a>

## Performance

On a Ryzen Threadripper 9970X, the [π benchmark](docs/pi_algorithms.md#reproducing-the-timings)
produced one million certified decimal places in 614 ms on one thread
and 449 ms with up to four threads. Both timings include conversion to text.

See [reusing storage](docs/performance.md), [parallel operations](docs/parallel.md)
and [comparisons with GMP, MPFR, Rug and num-bigint](docs/comparison.md).

## License

[MIT](LICENSE) · <a name="design--provenance"></a>[Design and provenance](docs/design.md) ·
<a name="roadmap"></a>[Roadmap](docs/roadmap.md) · [Changelog](CHANGELOG.md)
