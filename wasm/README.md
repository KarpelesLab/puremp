# puremp for JavaScript

This directory builds a local JavaScript package with a WebAssembly module
and TypeScript declarations. It imports the parent Rust library with the
`float`, `poly`, `fft`, `stats`, `linalg`, `complex`, `numerics` and `lattice` features and their
dependencies. The bindings use a separate Cargo workspace.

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

### L-functions

The [optional L-functions package](LFUNCTIONS.md) adds exact Dirichlet
characters, Euler factors, Dirichlet series and modular forms, along
with real and complex L-values, derivatives and completions.
Build and test it separately with `npm run build:lfunctions` and
`npm run test:lfunctions`. It has its own entry point at
`pkg/lfunctions/puremp.js`.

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
- `toRational()` is exact. `toFloat(bits, mode?)` rounds to the requested precision.

### Integer lattices

Build an `IntMatrix` from a flat row-major `IntVector`. Each row is one
generator or target. The vector copies integers on `push`, and the matrix
copies the vector. Both types return independent `Int` handles from `get`
using zero-based indices.

```js
const { Int, IntVector, IntMatrix, CvpPlan } = require('.');
function vector(...values) {
    const v = new IntVector();
    for (const value of values) {
        const x = new Int(String(value));
        v.push(x);
        x.free();
    }
    return v;
}
const data = vector(3, 0, 0, 5);
const basis = new IntMatrix(2, 2, data);
data.free();
const point = vector(6, -5);
const coefficients = basis.latticeCoordinates(point);
const first = coefficients.get(0);
console.log(first.toString()); // 2, since (6, -5) = 2(3, 0) - (0, 5)
first.free();
coefficients.free();
const plan = new CvpPlan(basis);
basis.free();
console.log(plan.contains(point)); // true
point.free();
const queryData = vector(4, 8, -8, 1);
const targets = new IntMatrix(2, 2, queryData);
queryData.free();
const answers = plan.closestVectors(targets);
const x = answers.get(1, 0);
console.log(x.toString()); // -9
x.free();
answers.free();
targets.free();
plan.free();
```

Use `basis.lllReduceFp()` for certified floating-point LLL or
`basis.bkzReduce(blockSize)` for BKZ. Both return an `IntMatrix` and drop
dependent rows. `basis.shortestVector()` returns an `IntVector` or
`undefined` for the zero lattice. Both `basis.closestVector(target)` and
`plan.closestVector(target)` take and return an `IntVector`. A plan reuses
the reduced basis. `plan.closestVectors(targets)` preserves row order.
All targets must match the number of basis columns.

For a quick approximation, `basis.babaiNearestPlane(target)` and
`plan.babaiNearestPlane(target)` return an `IntVector` using exact
nearest-plane rounding. They skip enumeration and can miss the closest point.

`basis.latticeContains(target)` and `plan.contains(target)` test exact
membership. To recover integer coefficients, choose the rows you want to use.

- `basis.latticeCoordinates(target)` returns an `IntVector` with one coefficient
  per original row. For dependent generators it returns one possible solution.
- `plan.reducedCoordinates(target)` returns an `IntVector` with one coefficient
  per independent row of `plan.reducedBasis()`. The returned basis is an
  independent copy you can use after freeing the plan.

Both coordinate methods return `undefined` for a target outside the lattice.
For a zero lattice, only the origin is a member and its reduced coordinates
are an empty `IntVector`.

The matrix and the square Gram matrix of the input basis must each fit
the 1,048,576-entry matrix limit. WebAssembly calls run synchronously.
Search time can grow exponentially with lattice rank or BKZ block size.
Use a Web Worker for large jobs in a browser.

### Rational

`new Rational(text)` parses an integer, a fraction with a positive
denominator or a decimal such as `'1.25e-4'`. `Rational.fromInts(n,d)`
accepts two Int values and normalizes the sign. `numerator` and
`denominator` are Int values.

- `square()`, `reciprocal()` and `pow(n)` are exact. Powers accept signed integer
  JavaScript numbers.
- `floor()`, `ceil()`, `trunc()` and `round()` return Int values. The last
  rounds to nearest with ties to even.
- `toFloat(bits, mode?)` rounds once from the exact fraction. `toFixed(places)`
  returns decimal text with ties rounded away from zero.

### RationalVector and RationalMatrix

`new RationalMatrix(rows, cols, vector)` copies a row-major
`RationalVector`. Both classes are available in the default build and
the L-functions build. Entries and results are separately owned.

```js
const { Rational, RationalVector, RationalMatrix } = require('./pkg/puremp.js');
const row = new RationalVector();
row.push(new Rational('1'));
row.push(new Rational('2'));
const a = new RationalMatrix(1, 2, row);
row.free();
const p = a.pseudoinverse();
console.log(p.get(1, 0).toString());  // 2/5
const [c, r] = a.rankFactorization();
console.log(c.mul(r).get(0, 1).toString());  // 2
```

- Use `rows`, `cols`, `get(i,j)`, `copy()`, `transpose()`, `add`, `sub`,
  `mul`, `determinant()`, `inverse()`, `rank()` and `rref()`.
- `skeletonIndices()` packs zero-based row and column pairs into a
  `Uint32Array`. `imageBasis()` and `rightKernelBasis()` give column bases.
  `imageAndKernel()` computes the two bases together.
- For a rational eigenvalue `x`, `jordanBlockLengths(x)` returns ascending
  lengths as a `Uint32Array`. `jordanBasis(x)` groups the columns by chain,
  eigenvector first. `spectralProjector(x)` gives the projection onto
  the full generalized eigenspace. See [Jordan chains](../docs/exact_linear_algebra.md#rational-jordan-chains).
- `solveSylvester(B, C)`, `solveStein(B, C)`,
  `solveContinuousLyapunov(Q)` and `solveDiscreteLyapunov(Q)` solve
  [exact matrix equations](../docs/exact_linear_algebra.md#sylvester-stein-and-lyapunov-equations).
  They throw when there is no unique solution.
- `characteristicPolynomial()`, `minimalPolynomial()` and
  `minimalPolynomialOn(B)` give a `RationalVector` starting at the
  constant coefficient. The last method finds the shortest common
  recurrence of the columns of B, AB, A²B, and so on.
- `evaluatePolynomial(p)`, `applyPolynomial(p, B)` and
  `evaluateRationalFunction(p, q)` take coefficients in the same format.
  A singular q(A) throws. Use `polynomialJvp(p, E)` or `polynomialVjp(p, G)`
  for [matrix derivatives](../docs/exact_linear_algebra.md#differentiating-matrix-functions).
  `rationalFunctionJvp(p, q, E)` and `rationalFunctionVjp(p, q, G)`
  give the corresponding derivatives of the quotient.
- `drazinInverse()` inverts a square matrix on its stable image.
  `groupInverse()` requires `drazinIndex()` to be zero or one.
- `solveColumns(b)` requires a unique solution. `solveAffine(b)`
  returns `[p,k]` representing every solution `p.add(k.mul(z))`.
- `leastSquares(b)`, `ridgeLeastSquares(b,lambda)`, `weightedLeastSquares(b,w)`
  and `weightedRidgeLeastSquares(b,w,lambda)` take a matrix of responses.
  The weights are a `RationalVector` and the penalty parameter is a
  `Rational`. See [exact regression](../docs/exact_linear_algebra.md).
- `columnProjector()` and `rowProjector()` give the orthogonal projections.
  `leverageScores()` returns the column projector diagonal as a `RationalVector`.

The same 2²⁰ entry limit as `FloatMatrix` applies to inputs and outputs.

### Float

`new Float(text, bits, mode?)` rounds from the same exact input syntax as Rational.
`Float.fromNumber(value, bits, mode?)` starts from a finite JavaScript number, so
any previously lost digits stay lost. `precision` is measured in binary
bits. See [Constants and π digits](#constants-and-π-digits) for named values.

Arithmetic and mathematical functions take optional precision and rounding
arguments after their operands. Precision defaults to the largest operand
precision. Constructors, conversions, constants and `x.round(bits, mode?)`
accept the same final rounding argument. Use `nearest` for nearest with ties
to even (the default), `zero` for toward zero, `up` for toward positive
infinity, `down` for toward negative infinity or `away` for away from zero.

For example, `x.sqrt(256, 'down')` rounds the square root of the stored
input down to 256 bits. Use `x.add(y, undefined, 'up')` to keep the default
precision while rounding up. `x.round(80)` changes precision to 80 bits.

| Group | Methods |
| --- | --- |
| Arithmetic | `sqrt`, `cbrt`, `rootn(n)`, `recipSqrt`, `pow`, `powi(n)`, `powRatio(n, d)`, `hypot`, `agm`, `fma(multiplier, addend)` with one rounding |
| Exponentials and logarithms | `exp`, `exp2`, `exp10`, `expm1`, `ln`, `log2`, `log10`, `log1p`, `log1mexp`, `logaddexp`, `logsubexp` |
| Shifted functions | `exp2m1`, `exp10m1`, `log2p1`, `log10p1` |
| Exponential ratio and remainders | `exprel` for (exp(x) − 1)/x with value 1 at zero, `expm1mx` for exp(x) − 1 − x, `log1pmx` for ln(1 + x) − x |
| Cosine minus one | `cosm1` (radians), `cospiM1` (half turns) |
| Probability transforms | `sigmoid`, `softplus`, `logSigmoid`, `logit` for inputs strictly between 0 and 1 |
| Cardinal sines | `sinc` for sin(x)/x, `sincpi` for sin(πx)/(πx), both 1 at zero |
| Circular functions in radians | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `y.atan2(x)` |
| Half turns | `sinpi`, `cospi`, `sinCospi`, `tanpi`, `asinpi`, `acospi`, `atanpi`, `y.atan2pi(x)` |
| Hyperbolic functions | `sinh`, `cosh`, `sinhCosh`, `tanh`, `asinh`, `acosh`, `atanh` |
| Hyperbolic difference and ratios | `coshm1` for cosh(x) − 1, `sinhc`, `tanhc` and `asinhc` for the function divided by x, with value 1 at zero |
| Special functions | `erf`, `erfc`, `erfcx`, `dawson`, `erfInv`, `erfcInv`, `gamma`, `lnGamma`, `digamma`, `polygamma(n)` |
| Hypergeometric functions | `x.hypergeometric0F1(b)`, `x.hypergeometric1F1(a, b)`, `x.hypergeometric2F1(a, b, c)` |
| Polynomials of degree n | `legendre(n)`, `laguerre(n)`, `hermite(n)` (physicists’), `chebyshevT(n)`, `chebyshevU(n)` |
| Zeta and polylogarithms | `zeta`, `riemannZeta` (including negative inputs), `s.hurwitzZeta(a)`, `x.polylog(n)` |
| Airy and Bessel | `airyAi`, `airyBi`, `besselJ(n)`, `besselI(n)`, `besselY(n)`, `besselK(n)` |
| Gamma tails | `a.gammaP(x)`, `a.gammaQ(x)`, `a.lowerIncompleteGamma(x)`, `a.upperIncompleteGamma(x)` |
| Beta tails | `a.incompleteBeta(b, x)`, `a.regularizedBeta(b, x)`, `a.regularizedBetaComplement(b, x)` |
| Inverse tails | `a.gammaPInv(q)`, `a.gammaQInv(q)`, `a.regularizedBetaInv(b, q)`, `a.regularizedBetaComplementInv(b, q)` |
| Complete elliptic integrals | `m.ellipticK()`, `m.ellipticE()`, `m.ellipticPi(n)` |
| Incomplete elliptic integrals | `m.ellipticF(phi)`, `m.incompleteEllipticE(phi)`, `m.incompleteEllipticPi(n, phi)` |
| Jacobi elliptic functions | `m.jacobiSn(u)`, `m.jacobiCn(u)`, `m.jacobiDn(u)` |
| Sine and cosine integrals | `si`, `ci`, `cin`, `siCi`, `shi`, `chi`, `shiChi` |
| Exponential and Fresnel integrals | `ei`, `e1`, `fresnelC`, `fresnelS` |
| Real Lambert W branches | `lambertW` (principal), `lambertWm1` (lower) |

`x.addSub(y, bits?, mode?)` returns the sum and difference in that order.
`sinCospi()` and `sinhCosh()` each return a two-entry FloatVector with
the sine or hyperbolic sine first, followed by the corresponding cosine.
For positive x, `x.siCi()` and `x.shiChi()` return the corresponding
integrals in the same order. The individual `ci` and `chi` methods also
require positive inputs. Use `cin` to integrate (1 − cos(t))/t from zero.
The result of `x.frexp()` has a Float `fraction` and a signed integer `exponent`.
`fraction.ldexp(exponent)` restores x. Use `x.fmod(y)` for the remainder
with truncated quotient and `x.remainder(y)` for the nearest integer
quotient. `x.remquo(y)` returns the latter in `remainder` and the signed
low 31 bits of the quotient in `quotientBits`. These result objects and
extracted Float handles have independent lifetimes.

`rootn(n)` takes a positive integer index. Negative values require an odd
index. `recipSqrt()` computes the reciprocal square root with one rounding.

For an exact exponent use `powi(n)` or `powRatio(n, d)`. Both take
a safe integer JavaScript number or a signed 64-bit BigInt for n.
The denominator d must be a positive integer number through 2³²−1.
The fraction is reduced before checking the domain, so a negative
base works whenever the reduced denominator is odd. For example,
`new Float('-8', 80).powRatio(-4n, 6)` gives exactly 1/4.
Both methods accept optional precision and rounding mode and round
only the final result.

For elliptic functions, the parameter `m` is the square of the modulus,
`phi` is the amplitude in radians and `n` is the characteristic. These
arguments are Floats. The Jacobi methods support `0 ≤ m ≤ 1`.

`toString()` returns decimal text for round trips at the same precision.
`toFixed(places)` formats as for Rational. `toRational()` returns the exact
stored dyadic fraction. `toNumber(mode?)` can round, underflow or overflow.

### Constants and π digits

Static `Float` methods take a precision in bits and an optional rounding
mode. Use `Float.pi(bits, mode?)` for automatic selection. The explicit
`Float.piMachin` and `Float.piChudnovsky` methods evaluate independent
[series](../docs/pi_algorithms.md) without a table lookup. Other methods
include `tau`, `sqrtPi`, `invPi`, `goldenRatio`, `apery` (ζ(3)), `glaisher`,
`khinchin`, `e`, `ln2`, `eulerGamma` and `catalan`. Glaisher and Khinchin
have a working precision limit of 32,768 bits.

Use `Float.piDigits(places)` for decimal digits or `Float.piHexDigits(places)`
for lowercase hexadecimal digits. Both methods return a string truncated
after exactly the requested number of fractional places, from 0 through
1,000,000. At zero places they return `"3"`. For a block of hexadecimal
fractional digits, `Float.piHexBlock(offset, count)` starts at zero,
preserves leading zeros and omits the decimal point. Nonempty blocks
allow offsets through 2²⁶ and counts through 4096. The running time grows
with the offset. Use a Web Worker for long computations.

`verifyMachin(denominators, coefficients)` checks the exact equation
a₀ π/4 + Σ aᵢ atan(1/nᵢ) = 0, including the number of full turns.
Pass arrays of safe integer numbers or signed 64-bit BigInts. Each
denominator must be at least 2, and there must be one more coefficient
than denominators. See [Machin identities](../docs/machin.md) for work limits.

```js
const { Float, verifyMachin, bestPi, bestRational } = require('.');
console.log(Float.piDigits(6)); // 3.141592
console.log(Float.piHexBlock(12, 6)); // 08d313
console.log(verifyMachin([5, 239n], [1, -4, 1])); // true
console.log(verifyMachin([5, 239n], [9, -4, 1])); // false
const pi = bestPi(113n);
console.log(pi.toString()); // 355/113
pi.free();
const a = bestRational('golden_ratio', 314);
const value = a.value, lo = a.errorLower, hi = a.errorUpper;
a.free();
console.log(value.toString()); // 377/233
console.log(lo.toFixed(10), hi.toFixed(10));
for (const v of [value, lo, hi]) v.free();
```

`bestPi(maxDenominator)` returns a closest `Rational` to π under a
positive denominator bound. `bestRational(name, maxDenominator)` returns
a `RationalApproximation`. Its properties `value`, `errorLower` and
`errorUpper` each return an independent `Rational`. The bounds enclose
**constant minus value**, so a negative upper bound means the fraction
is too large. Pass a safe integer number, BigInt or `Int` for the bound,
up to 4096 bits. The input `Int` remains usable.

Names follow `Float.eval` spelling, including `pi`, `pi_machin`,
`pi_chudnovsky`, `tau`, `sqrt_pi`, `inv_pi`, `golden_ratio`, `apery`,
`glaisher`, `khinchin`, `e`, `ln2`, `euler_gamma` and `catalan`.

### ComplexValue and ComplexVector

`new ComplexValue(real, imag)` copies two finite Floats. The getters
`real` and `imag` return owned copies. `precision` is the larger component
precision. Use `add`, `sub`, `mul`, `div`, `fma`, `conj` and `abs` for
arithmetic. Except for exact conjugation, they take optional trailing
precision and rounding arguments. Each output component rounds once.

`new ComplexVector()` supports `push`, `get`, `length` and `copy` like a
`FloatVector`. Use `dot(other, bits, mode?)` for a bilinear product and
`innerProduct(other, bits, mode?)` to conjugate the first input.
`sum(bits, mode?)` returns a complex value. `norm` and `squaredNorm` take
the same arguments and return a real Float.

### FloatVector

Use `new FloatVector()` for a sum or dot product with one final rounding.
`push(x)` copies the stored Float so you can free the original immediately.
Use `get(i)` to copy entry i and `length` to count entries. `sum(bits, mode?)` and
`dot(other, bits, mode?)` return new Floats and keep both vectors intact.
Dot products require equal lengths. `weightedSum(weights, bits, mode?)`
uses the same rule. For Euclidean length call `norm(bits, mode?)`.
On a nonempty vector, `mean`, `meanSquare` and `rootMeanSquare` take the
same arguments and round once after averaging.
`logsumexp(bits, mode?)` takes a nonempty vector and returns the logarithm
of the sum of the exponentials. For signed weights in a second vector,
`weightedLogsumexp(weights, bits, mode?)` returns the log of a positive
sum. `signedLogsumexp(weights, bits, mode?)` returns `undefined` for
an exact zero or a `SignedLog` with a numeric `sign` of ±1 and an
independently owned `logAbs` Float. Free each handle after use.

```js
const { Float, FloatVector } = require('.');
const values = new FloatVector();
for (const text of ['1e100', '1.25', '-1e100']) {
    const x = new Float(text, 80);
    values.push(x);
    x.free();
}
const total = values.sum(64);
console.log(total.toString()); // 1.25
total.free();
values.free();
```

### Machine learning

The [machine learning guide](../docs/machine_learning.md) gives the
formulas, limits and rounding guarantees. All functions below are in
both builds. Use `precision` in bits and an optional rounding mode after
the other arguments. Scalar methods default to the input precision.

- `Float` has `silu`, `gelu`, `siluDerivative`, `geluDerivative`,
  `sigmoidDerivative` and `binaryCrossEntropyWithLogits(target, …)`.
- `FloatVector` has `softmax`, `logSoftmax`, `softmaxEntropy`,
  `softmaxKlDivergence(other, …)`, `softmaxCrossEntropy(target, …)` and
  `softmaxCrossEntropyWithGradient(target, …)`. Targets are zero-based
  indices. The combined result exposes independent `loss` and `gradient`
  handles. For nonnegative class weights use `softmaxWeightedCrossEntropy`
  or `softmaxWeightedCrossEntropyWithGradient` with a second vector.
- `sparsemax` and `entmax15` can give exact zero probabilities. Both have
  `Jvp(direction, …)`, `Loss(target, …)` and `LossWithGradient(target, …)`
  variants, for example `entmax15LossWithGradient(0, 80)`. At a support
  boundary `sparsemaxJvp` throws. Use `sparsemaxDirectionalDerivative`
  for the derivative from the right.
- `softmaxEntropyWithGradient` exposes `loss` (entropy) and `gradient`.
  `softmaxKlDivergenceWithGradients(other, …)` and
  `cosineSimilarityWithGradients(other, …)` return `value` and independent
  gradient vectors `dx` and `dy` in input order. For the reverse derivative
  of log probabilities use `logSoftmaxVjp(upstream, …)`.
- Use `cosineSimilarity(other, …)`, `l2Normalize`, `layerNorm(epsilon, …)`
  and `rmsNorm(epsilon, …)` on vectors. For a directional derivative use
  `softmaxJvp`, `logSoftmaxJvp`, `l2NormalizeJvp`, `layerNormJvp` or
  `rmsNormJvp`, passing the direction before any other arguments.

Compare two logit vectors with `softmaxJensenShannonDivergence`,
`softmaxSquaredHellingerDistance`, `softmaxBhattacharyyaDistance`,
`softmaxBhattacharyyaCoefficient`, `softmaxTriangularDiscrimination`
or `softmaxTotalVariationDistance`. Total variation uses the zero
subgradient of the absolute value at equal probabilities.
Pass the second vector, precision and optional rounding mode. Each
method also has a `WithGradients` variant returning a `PairGradients`
object with `value`, `dx` and `dy`.

For repeated queries, `new AttentionPlan(k, v)` copies and aligns
the keys and values once. Use `plan.apply(q, mask, 96)` and
`plan.weights(q, mask, 96)` with the masks below.
`plan.applyWindow(q, offset, width, 96)` takes a positive causal
width including the current key and uses no explicit mask.
`plan.weightsWindow(q, offset, width, 96)` returns `min(width, keyCount)`
columns, ordered from the oldest visible key with zero padding on the right.
Save `plan.keyCount` before calling `plan.append(keys, values)` and use the
saved length as the next causal offset. `plan.slice(start, count)` copies
a nonempty range into a new plan with positions numbered from zero.

Differentiate with `plan.jvp(q, dq, dk, dv, mask, 96)` and
`plan.vjp(q, upstream, mask, 96)`. For `jvpWindow` and `vjpWindow` replace
the mask with `offset, width`. Gradients and directions have the full
input shapes.

For a single attention head, construct `AttentionMask.full()`,
`AttentionMask.causal(offset)` or `AttentionMask.explicit(rows, cols, bytes)`.
The latter takes a row-major `Uint8Array` with 1 for visible and 0 for
hidden. With queries, keys and values stored as rows of `FloatMatrix`,
use the following calls.

```js
const mask = AttentionMask.causal(0);
const y = q.scaledDotProductAttention(k, v, mask, 96);
const weights = q.attentionWeights(k, mask, 96);
const dy = q.scaledDotProductAttentionJvp(k, v, dq, dk, dv, mask, 96);
const grads = q.scaledDotProductAttentionVjp(k, v, upstream, mask, 96);
const dKeys = grads.keys;
grads.free(); // dKeys still owns its entries
```

The gradient result also has `queries` and `values` accessors.

Use `new FloatFormat(name)` with `binary64`, `binary32`, `binary16`,
`bfloat16`, `e5m2`, `e4m3fn`, `e3m2`, `e2m3` or `e2m1`.
`format.encode(x, mode?, policy?)` returns a BigInt bit pattern.
`format.decode(code)` and `format.quantize(x, mode?, policy?)` return
finite floats and throw for nonfinite results. The default overflow
policy is `"native"`. Use `"saturate"` to clamp at the largest magnitude.

`new MxMatrix(format, matrix, mode?)` packs FP4, FP6 or FP8 rows of width
divisible by 32. Supply one scale byte per block with
`MxMatrix.withScales(format, matrix, scales, mode?)`. Use `toBytes()`
and `MxMatrix.fromBytes(format, rows, cols, bytes)` to exchange the
packed representation. `a.matmulTransposed(b, precision, mode?)`
rounds each dot product once. Use `decode()` to inspect the inputs.

For a partial block at the end of each row, use
`MxMatrix.quantizePadded(format, matrix, scales?, mode?)`.
`elements()` and `scales()` return separate row-major `Uint8Array`
buffers. Their logical shapes are `[rows, cols]` and
`[rows, blocksPerRow]`. The [element packing](../docs/machine_learning.md#separate-element-and-scale-tensors)
matches ONNX raw tensor data. Use `elements(false)` for byte codes.
`MxMatrix.fromPlanes(format, rows, cols, elements, scales, packed?)`
takes the same buffers, with `packed` defaulting to true.

### Fourier transforms

Create a `new FftPlan(length, bits)` for repeated transforms. The plan
accepts a `ComplexVector` for `fft` and `ifft`, or a `FloatVector` for
`rfft`, `hilbertTransform` and `analyticSignal`. Pass the nonnegative
frequency bins from `rfft` to `irfft` on a plan with the original signal
length. Results are independent vectors. Free both the plan and each
vector when done.

`FloatVector` supports `dct`, `idct`, `dstI`, `idstI`, `dstII` and
`idstII` with precision in bits. Use `resample(length, bits)` to change
the grid of one period. Plan and resampling lengths can range from zero
through 1,048,576, subject to available WebAssembly memory.

Both vector types support linear `convolve(other, bits)`,
`correlate(other, bits)` and `autocorrelate(bits)`. Transforms use
guard bits and nearest rounding. See the [transform guide](../docs/fft.md)
for scaling, signal boundaries and lag order.

### FloatMatrix

`new FloatMatrix(rows, cols, vector)` copies a `FloatVector` in row-major
order. Use `get(i, j)` for zero-based indexing, `transpose()` for the
transpose, and `rows`, `cols` and `precision` for dimensions and maximum
entry precision. Each dimension and the total number of entries must be
at most 1,048,576. `add`, `sub` and `matmul` take a second matrix and
optional output precision and rounding mode. Each output entry rounds once.

```js
const { Float, FloatVector, FloatMatrix } = require('.');
const data = new FloatVector();
for (const text of ['3', '0', '0', '4']) {
    const entry = new Float(text, 128);
    data.push(entry);
    entry.free();
}
const a = new FloatMatrix(2, 2, data);
data.free();
const factors = a.svd();
const s = factors.singularValues;
factors.free();
const largest = s.get(0);
console.log(largest.toNumber()); // 4
for (const x of [a, s, largest]) x.free();
```

`qr()` returns thin `q` and `r` factors. `svd()` returns `u`,
`singularValues` and `vt`. The result of `eigen()` provides `value(j)`
and `vector(i, j)`, the entry in row i of the associated right eigenvector.
These complex results have `real` and `imag` Float properties. Each component
access creates an independent handle and needs a matching `free()`.

`a.singularValues(bits?, sweeps?)` returns a descending `FloatVector`
without computing the singular vectors. Use `a.leastSquares(b, bits?, sweeps?)`
for a minimum-norm fit or `a.ridgeLeastSquares(b, lambda, bits?, sweeps?)`
to minimize ‖Ax − bⱼ‖² + λ² ‖x‖² per column. Pass a finite nonnegative
`Float` as `lambda`. Zero gives the minimum-norm fit. For m × n input
and m × s observations in a `FloatMatrix`, both methods share one SVD
across the s fits and return an n × s `FloatMatrix`.

Use `a.solveRefined(b, bits?, iterations?)` with a single-column matrix
for b. Its `solution`, `residualBound`, `errorBound` and `iterations`
give the solution column, verified infinity-norm bounds and correction
count. The bounds apply to the stored binary inputs. Matrix functions
`exp`, `log`, `sqrt`, `pow(exponent)`, `solveSylvester(b, c)` and the
factorizations use numerical approximations. `pow` takes a Float exponent.

## Expressions and probability

`Float.eval(expression, precision, mode?)` rounds each literal and operation at
the given precision. It accepts arithmetic, powers, function calls and
the constants `pi`, `ln2`, `e`, `euler_gamma` and `catalan`. For example,
`Float.eval("sqrt(2) * pi", 160)` evaluates at 160 bits.

Use `Distribution.normal(mean, sigma)`, `Distribution.exponential(rate)`,
`Distribution.uniform(low, high)`, `Distribution.studentT(df)`,
`Distribution.chiSquared(df)`, `Distribution.fisherF(df1, df2)`,
`Distribution.gamma(shape, scale)`, `Distribution.beta(alpha, beta)`,
`Distribution.weibull(shape, scale)`, `Distribution.logNormal(mu, sigma)`,
`Distribution.cauchy(location, scale)` or `Distribution.logistic(location, scale)`
with Float arguments. The resulting object provides `pdf`, `cdf`, `sf`,
`logpdf`, `logcdf`, `logsf`, `quantile` and `isf`. Each takes a Float, a precision in bits and an
optional rounding mode. Omit the mode for a fast numerical approximation.
Supplying a mode, including `'nearest'`, requests certified rounding.
For example, `d.cdf(x, 80, 'down')` gives an 80-bit lower bound.
An unresolved rounding decision throws an error. `sf` and `isf` evaluate
upper tails directly to preserve tiny probabilities. Endpoints that would
produce infinity throw an error. Free the distribution when finished.

For counts use `DiscreteDistribution.binomial(n, p)`,
`DiscreteDistribution.poisson(rate)` or
`DiscreteDistribution.negativeBinomial(r, p)`. The last counts failures
before r successes. Pass Float parameters and nonnegative safe JavaScript
integers for n and observed counts. Methods `pmf`, `logpmf`, `cdf`, `logcdf`,
`sf` and `logsf` take a count, a precision and an optional rounding mode
(defaulting to nearest). Pass a Float to `quantile` or `isf` to receive a
BigInt support point. Unbounded results throw an error.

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

### Scalar integration and differential equations

```js
const { Float, integrate, solveIVP } = require('puremp-wasm');
const zero = new Float('0', 96), one = new Float('1', 96);
const tol = new Float('0.0000000001', 96);
const area = integrate(x => x.mul(x), zero, one, 96, tol);
console.log(area.value.toFixed(8)); // 0.33333333
const result = solveIVP((t, y) => y, zero, one, one, 96, tol);
console.log(result.value.toFixed(6)); // 2.718282
```

These functions return an `Estimate` with `value`, `error` and `evaluations`.
The error estimates are empirical. Callbacks are synchronous, receive
independent Float handles and must return a Float. Shared constants and
callback arguments can be reused. Exceptions propagate to the caller.
The final optional argument to `integrate` is the evaluation budget
(default 10,000). For `solveIVP`, the additional arguments after the
absolute tolerance are the method, Jacobian and budget. The default
`"dopri5"` needs no Jacobian. Both `"sdirk2"` and `"bdf2"` require a
function `(t, y) => Float` returning the derivative with respect to y.

For coupled equations, see [vector initial value problems](NUMERICS.md)
for `solveSystem` and its vector and matrix callbacks.

### Fitting distributions

`Distribution.fitMLE(family, samples, precision)` accepts a FloatVector
of independent observations. Use the constructor name as the family
string, one of `normal`, `logNormal`, `uniform`, `exponential`, `gamma`,
`beta`, `weibull`, `logistic`, `cauchy`, `studentT`, `chiSquared`,
`fisherF` or `pareto`. The fitted model has the usual probability methods.
`parameters()` returns a FloatVector in JavaScript constructor order.

```js
const xs = new FloatVector();
xs.push(new Float('1', 100));
xs.push(new Float('3', 100));
const normal = Distribution.fitMLE('normal', xs, 100);
console.log(normal.parameters().get(0).toNumber()); // 2
const counts = new BigUint64Array([0n, 2n]);
const geo = DiscreteDistribution.fitGeometric(counts, 100);
console.log(geo.pmf(0, 100).toNumber()); // 0.5
```

Count data use BigUint64Array. DiscreteDistribution also provides
`fitPoisson(counts, bits)`, `fitBinomial(trials, counts, bits)`,
`fitNegativeBinomial(shape, counts, bits)` and
`fitHypergeometric(population, draws, counts)`. Geometric observations
count failures before the first success. `Multinomial.fitMLE(counts)`
takes one aggregate count per category. Use
`Multinomial.fromWeights(trials, weights)` with a FloatVector to specify
exact proportions. Read `trials` as a bigint, `probabilities(bits)` as a
FloatVector and evaluate `pmf(counts, bits)` or `logpmf(counts, bits)`.
See [sampling, streaming and regression](STATS.md) for JavaScript examples
and the [statistics guide](../docs/stats.md) for convergence limits.

### Additional special functions

`x.hypergeometricPFQ(upper, lower, bits, mode)` takes two FloatVector
parameter lists. Empty lists are valid. The default precision is the
largest input precision. `x.erfi()`, `x.struveH(n)`, `x.struveL(n)`
and `x.sphericalBesselJ(n)`, `Y`, `I` and `K` also accept optional
precision and rounding arguments. See the [special functions guide](../docs/special.md)
for normalization and domains.
