# puremp for JavaScript

This directory builds a local JavaScript package with a WebAssembly module
and TypeScript declarations. It imports the parent Rust library with the
`float` and `stats` features and their integer and rational dependencies. The bindings
use a separate Cargo workspace.

## Build and test

Run these commands in `wasm/` with Rust 1.95 or newer and Node.js 22 or newer.
The CLI version must match the pinned Rust `wasm-bindgen` dependency.
The tests use built-in Node modules and have no npm dependencies.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version '=0.2.121' --locked --bin wasm-bindgen
npm run build
npm test
```

From this directory, Node can now load the generated CommonJS entry point.

```js
const { Int, Rational, Float, version } = require('.');
console.log(version());
console.log(new Int('2').pow(100).toString());
// 1267650600228229401496703205376
const x = new Rational('1/3');
console.log(x.add(new Rational('1/6')).toString()); // 1/2
const pi = Float.pi(192);
console.log(pi.toFixed(40)); // 3.1415926535897932384626433832795028841972
console.log(pi.div(new Float('6', 192)).sin().toFixed(12)); // 0.500000000000
```

### Browser

Run `npm run build:web` and `npm run test:web`. The smoke test loads the
generated browser ES module in Node with a WebAssembly response. For a
browser, serve `pkg/web` over HTTP with the `.wasm` file served as
`application/wasm`. Keep the JavaScript and WebAssembly files together.

```html
<script type="module">
  import init, { Float } from './pkg/web/puremp.js';
  await init();
  const root = new Float('2', 160).sqrt();
  document.body.textContent = root.toFixed(30);
  root.free();
</script>
```

## Numeric types

Pass exact input as strings, including `bigint.toString()` for a JavaScript
BigInt. Arithmetic leaves operands unchanged and returns new values.
Each generated wrapper owns a WebAssembly allocation. Call `.free()` when
finished, especially for long-running loops. A freed wrapper must never be
used again. See the generated `pkg/puremp.d.ts` for all method signatures.

All three classes support `add`, `sub`, `mul`, `div`, `neg`, `abs`, `compare`
and `toString`. Comparison returns −1, 0 or 1. Pass operands of the same
class. Invalid numeric arguments and checked Rust errors throw a JavaScript
`Error`.

### Int

`new Int(decimal)` parses a signed decimal integer. `Int.fromRadix(text, base)`
and `toString(base)` accept bases 2 through 62. `bitLength` is the width of
the absolute value.

- `div` truncates toward zero. `rem` has the dividend's sign and `mod`
  returns a nonnegative remainder.
- `pow(n)` accepts a nonnegative integer JavaScript number. `isqrt()` gives
  the floor of the square root of a nonnegative integer.
- `gcd`, `lcm`, `modInverse` and `modPow(exponent, modulus)` take Int values.
  Negative modular exponents require an inverse. `isProbablePrime()` uses
  the Baillie–PSW test.
- `toRational()` is exact. `toFloat(bits)` rounds to the requested precision.

### Rational

`new Rational(text)` parses an integer, a fraction with a positive
denominator or a decimal such as `'1.25e-4'`. `Rational.fromInts(n,d)`
accepts two Int values and normalizes the sign. `numerator` and
`denominator` are Int values.

- `reciprocal()` and `pow(n)` are exact. Powers accept signed integer
  JavaScript numbers.
- `floor()`, `ceil()`, `trunc()` and `round()` return Int values. The last
  rounds to nearest with ties to even.
- `toFloat(bits)` rounds once from the exact fraction. `toFixed(places)`
  returns decimal text with ties rounded away from zero.

### Float

`new Float(text, bits)` rounds from the same exact input syntax as Rational.
`Float.fromNumber(value, bits)` starts from a finite JavaScript number, so
any previously lost digits stay lost. `precision` is measured in binary
bits. `Float.pi(bits)`, `Float.e(bits)`, `Float.ln2(bits)`, `Float.eulerGamma(bits)` and `Float.catalan(bits)` compute constants.

Arithmetic and mathematical functions take an optional final precision,
defaulting to the largest operand precision. For example, `x.sqrt(256)`
computes a 256-bit square root of the stored input. Rounding is nearest
with ties to even. For explicit precision conversion, `x.round(bits, mode)`
accepts `nearest`, `zero`, `up`, `down` and `away`. The latter four mean toward
zero, positive infinity, negative infinity and away from zero, respectively.

| Group | Methods |
| --- | --- |
| Arithmetic | `sqrt`, `pow`, `hypot`, `fma(multiplier, addend)` with one rounding |
| Exponentials and logarithms | `exp`, `exp2`, `expm1`, `ln`, `log2`, `log1p` |
| Circular functions in radians | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `y.atan2(x)` |
| Pi-scaled arguments | `sinpi`, `cospi` |
| Hyperbolic functions | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| Special functions | `erf`, `erfc`, `erfInv`, `erfcInv`, `gamma`, `lnGamma`, `digamma`, `polygamma(n)` |
| Zeta and polylogarithms | `zeta`, `riemannZeta` (including negative inputs), `s.hurwitzZeta(a)`, `x.polylog(n)` |
| Airy and Bessel | `airyAi`, `airyBi`, `besselJ(n)`, `besselI(n)`, `besselY(n)`, `besselK(n)` |
| Gamma tails | `a.gammaP(x)`, `a.gammaQ(x)`, `a.lowerIncompleteGamma(x)`, `a.upperIncompleteGamma(x)` |
| Beta tails | `a.incompleteBeta(b, x)`, `a.regularizedBeta(b, x)`, `a.regularizedBetaComplement(b, x)` |

`toString()` returns decimal text for round trips at the same precision.
`toFixed(places)` formats as for Rational. `toRational()` returns the exact
stored dyadic fraction. `toNumber()` can round, underflow or overflow.

## Expressions and probability

`Float.eval(expression, precision)` rounds each literal and operation at
the given precision. It accepts arithmetic, powers, function calls and
the constants `pi`, `ln2`, `e`, `euler_gamma` and `catalan`. For example,
`Float.eval("sqrt(2) * pi", 160)` evaluates at 160 bits.

Use `Distribution.normal(mean, sigma)`, `Distribution.studentT(df)`,
`Distribution.chiSquared(df)` or `Distribution.fisherF(df1, df2)` with
Float arguments. The resulting object provides `pdf`, `cdf`, `sf`,
`quantile` and `isf`. Each takes a Float and a precision in bits and
returns a numerical approximation. `sf` and `isf` evaluate upper tails
directly to preserve tiny probabilities. Endpoints that would produce
infinity throw an error. Free the distribution when finished.

## Limits

Float values must be finite. Precision ranges from 1 to 1,048,576 bits.
The magnitude of a stored binary exponent is limited to 2²⁴. Exact integer
and rational powers use the same conservative bit growth limit, estimated
from the base width times the absolute exponent. Decimal exponent magnitude
and requested decimal places are limited to 1,000,000. Checked functions
can fail when the Rust evaluation budget cannot certify a rounding decision.
These checks do not limit all run time or memory usage. Bound untrusted
inputs at the application boundary.

The standalone lockfile includes the parent library version. After changing
that version, refresh it from this directory with
`cargo update --offline -p puremp` before a locked build.
