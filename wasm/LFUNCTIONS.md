# L-functions in JavaScript

The optional `lfunctions` feature extends the [base package](README.md).
Use the same compiler, target, wasm-bindgen CLI and Node versions.
From the `wasm/` directory run

```sh
npm run build:lfunctions
npm run test:lfunctions
```

The CommonJS module and TypeScript declarations are under
`pkg/lfunctions/`. For a browser ES module, run
`npm run build:web:lfunctions` and serve `pkg/web/lfunctions/`
as in the [browser instructions](README.md#browser). To exercise
the generated browser module locally, run `npm run test:web:lfunctions`
after building it. The tests run in Node and pass the WebAssembly
bytes in an `application/wasm` response.

Import all handles in an expression from the same package. The base
and optional builds have independent WebAssembly memories. Each object
owns its data. Constructors copy inputs and getters return independent
handles. Use `.free()` on objects you are finished with, especially
inside loops.

## Dirichlet characters

```js
const { DirichletCharacter, Float } = require('./pkg/lfunctions/puremp.js');
const beta = DirichletCharacter.quadratic(-4);
const one = new Float('1', 128);
const value = beta.l(one);
const slope = beta.lDerivative(one);
console.log(value.toFixed(16)); // 0.7853981633974483
console.log(slope.toFixed(16)); // 0.1929013167969124
value.free();
slope.free();
one.free();
beta.free();
```

Use `principal(modulus)` or `quadratic(discriminant)` for the common
cases. To define a general character of modulus q, pass
`fromExponents(order, exponents)` a `Float64Array` of length q indexed
by residues starting at zero. Use −1 for zero and e for
exp(2πi e/order). Entries must be integral. The constructor checks
multiplicativity and normalizes the order. The `exponent(n)` method
returns `undefined` when χ(n) = 0.

```js
const { DirichletCharacter, ComplexValue, Float } = require('./pkg/lfunctions/puremp.js');
const chi = DirichletCharacter.fromExponents(4, Float64Array.of(-1, 0, 1, 3, 2));
const x = new Float('2', 100);
const y = new Float('1.25', 100);
const s = new ComplexValue(x, y);
x.free();
y.free();
const value = chi.complexL(s);
const component = value.real;
console.log(component.toFixed(16)); // 1.0857493889274453
component.free();
value.free();
s.free();
chi.free();
```

- Inspect `modulus`, `order`, `conductor`, `parity`, `isReal()`,
  `isPrincipal()` and `isPrimitive()`. Use `primitive()`, `induce(q)`,
  `conjugate()`, `mul(other)` and `pow(n)` to construct related characters.
- `realValue(n)` returns −1, 0 or 1 for a real character.
  `value(n, bits, mode?)` returns a `ComplexValue` for any character.
- Use a nonnegative `Int` endpoint N for sums from 1 through N.
  For real characters, `summatory(N)` returns an exact `Int`.
  For all characters, `summatoryCoefficients(N)` returns an `IntVector`
  counting each power of exp(2πi/order), including complete periods.
  The method `complexSummatory(N, bits, mode?)` returns a rounded
  `ComplexValue`.
- For an `Int` endpoint N and an integer exponent 0 ≤ k ≤ 512,
  `powerSum(N, k)` returns the exact `Int` sum of χ(n) nᵏ for a real
  character over 1 ≤ n ≤ N. For any character `powerSumCoefficients(N, k)`
  returns the sums of nᵏ grouped by root exponent as an `IntVector`.
  Setting k = 0 gives the unweighted sums. The
  [Rust work limits](../docs/dirichlet_l.md#power-sums) apply.
- `lAtNonpositive(n)` returns the exact rational L(−n, χ) for a real
  character. For any character, `lAtNonpositiveCoefficients(n)` returns
  a `RationalVector` in ascending powers of exp(2πi/order). Use
  `.length` and `.get(i)` with a zero-based index.
- `gaussSum(bits, mode?)`, `gaussSumAt(frequency, bits, mode?)`,
  `jacobiSum(other, bits, mode?)` and `rootNumber(bits, mode?)`
  return complex values. The root number requires a primitive
  character. `jacobiSumCoefficients(other)` returns exact counts in
  a `Uint32Array` indexed by powers of a common root of unity.
- `l(s)`, `lDerivative(s)` and `lLogDerivative(s)` take a `Float` and
  require a real character. `complexL(s)`, `complexLDerivative(s)`,
  `complexLLogDerivative(s)`, `completedL(s)` and `completedLDerivative(s)`
  take and return `ComplexValue` objects. Logarithmic derivatives use
  L′(s,χ)/L(s,χ), with the opposite sign to the weighted sum given by
  `DirichletSeries.logDerivativeCoefficients()`.

### Character families

Use `CharacterFamily.all(q)`, `CharacterFamily.primitive(q)` or
`CharacterFamily.ofConductor(q, f)` for moduli up to 65,536. The last
form requires a positive divisor f of q. Read `modulus`, `count` and
`conductor` directly. The conductor is `undefined` for an unrestricted
family. The methods `orthogonality(a, b)` and
`orthogonalityByParity(a, b)` sum χ(a) conjugate(χ(b)) at unsigned
32-bit indices. Parity pairs always put the even part first.
`countsByParity()` returns a `Uint32Array`, while
`orthogonalityByParity` returns an `Int32Array`.

`twistedSecondMoment(series, n)` sums the squared absolute values of
the twists up to n. It returns an `Int`. To obtain an `IntVector`
containing the two exact parity sums, use the following method.

```js
const { CharacterFamily, DirichletSeries } = require('./pkg/lfunctions/puremp.js');
const family = CharacterFamily.ofConductor(15, 5);
const series = DirichletSeries.zeta(3);
const pair = family.twistedSecondMomentByParity(series, 3);
family.free();
series.free();
const even = pair.get(0);
const odd = pair.get(1);
console.log(even.toString(), odd.toString()); // 0 4
pair.free();
even.free();
odd.free();
```

## Periodic Dirichlet series

Supply `new PeriodicDirichletSeries(row)` a `RationalVector` with a(1)
through a(q), for 1 ≤ q ≤ 65536. Use `fromComplex(real, imag)` with
matching vectors for complex rational coefficients. The static method
`fromCharacter(chi)` accepts real and quartic characters.

```js
const { PeriodicDirichletSeries, Float, ComplexValue, Rational, RationalVector }
    = require('./pkg/lfunctions/puremp.js');
const row = new RationalVector();
for (const text of ['1', '-1']) {
    const a = new Rational(text);
    row.push(a);
    a.free();
}
const eta = new PeriodicDirichletSeries(row);
row.free();
const x = new Float('1', 96);
const y = new Float('0', 96);
const s = new ComplexValue(x, y);
const [v, d] = eta.complexValueAndDerivative(s);
const re = v.real;
console.log(re.toFixed(16)); // 0.6931471805599453
for (const a of [x, y, s, eta, v, d, re]) a.free();
```

- `period` is the least positive period. Use `isReal()` to check for real
  coefficients. `coefficients()` returns an array of two `RationalVector`
  handles, one for the real parts and one for the imaginary parts.
- `coefficient(n)`, `residue` and `valueAtNonpositive(n)` return a single
  `RationalVector` holding the real and imaginary parts of a(n), the
  mean R and F(−n), respectively. A coefficient index must be a positive
  safe integer or an unsigned 64-bit BigInt. The order n in F(−n) is an
  integer from 0 through 512 within the [work limits](../docs/periodic_dirichlet.md).
- `value(s)`, `derivative(s)`, `regularized(s)` and
  `regularizedDerivative(s)` take and return `Float` for real periods.
  Regularization evaluates F(s) − R/(s−1), including its finite part at 1.
  Use `complexValue(s)`, `complexDerivative(s)`, `complexRegularized(s)`
  and `complexRegularizedDerivative(s)` with `ComplexValue` for any period.
- `complexValueAndDerivative(s)` and `complexRegularizedAndDerivative(s)`
  evaluate both results together. Each returns an array of two independent
  `ComplexValue` handles, value first.

## Complex arguments and special functions

Build a `ComplexValue` from two `Float` objects. Its `real` and
`imag` properties each return a `Float`. Numeric L-values and special
functions accept optional precision and rounding mode as their last
two arguments. Precision defaults to the maximum precision of the
floating-point inputs. Rounding defaults to nearest, ties to even.
The other modes are `up`, `down`, `zero` and `away`.

Both `Float` and `ComplexValue` provide `dirichletEta()`,
`dirichletEtaDerivative()`, `dirichletBeta()`, `dirichletBetaDerivative()`,
`riemannZeta()`, `zetaDerivative()`, `zetaLogDerivative()`,
`zetaRegularized()` and `zetaRegularizedDerivative()`.
The logarithmic derivative returns ζ′(s)/ζ(s). Zeros and poles
raise a domain error.
Regularization subtracts 1/(s−1) and includes the finite limit at
s = 1. For a positive `Float` offset a, use `hurwitzZeta(a)`,
`hurwitzZetaDerivative(a)`, `hurwitzZetaRegularized(a)` or
`hurwitzZetaRegularizedDerivative(a)`. Append `Rational` to any
of these four names to pass an exact rational offset.

Both numeric types also provide the entire Riemann `riemannXi()`,
including its values at zero and one. `riemannXiDerivative()` is
purely imaginary on the critical line and vanishes at 1/2.
For a real argument t, `riemannSiegelTheta()` and
`riemannSiegelThetaDerivative()` return the continuous phase θ(t)
and its derivative for |t| ≤ 2³⁰.
Use `hardyZ()` and `hardyZDerivative()` for the real Hardy Z function
and its derivative through |t| ≤ 65536. See
[complex zeta](../docs/complex_zeta.md) for the conventions.

The static method `Float.gramPoint(n, bits, mode?)` solves θ(t) = nπ
on the increasing branch with 9 ≤ t ≤ 2³⁰. It accepts integer indices
from −1 through 3,068,616,521 and precisions from 1 through 8160 bits.

```js
const { Float } = require('./pkg/lfunctions/puremp.js');
const g = Float.gramPoint(0, 96);
console.log(g.toFixed(12)); // 17.845599540411
g.free();
```

Complex arguments also support `gamma()`, `lnGamma()`, `digamma()`,
`polygamma(n)`, `gammaR()`, `gammaC()` and `completedZeta()`.
Use `gammaRDerivative()`, `gammaCDerivative()` and
`completedZetaDerivative()` for the last three derivatives.
See the Rust guides for [Dirichlet characters](../docs/dirichlet_l.md)
and [complex evaluations](../docs/complex_l.md) for the normalization
and work bounds. Invalid inputs, poles and exceeded limits throw
JavaScript errors.

### Critical-line zeros

Use `new Interval(lower, upper)` with two ordered `Float` endpoints.
The interval retains their values and uses the greater precision.
For an exact rational x, `Interval.fromRational(x, bits)` rounds
outward on both sides. Read the endpoints with `lower` and `upper`.
Use `contains(x)`, `containsZero()`, `width()` and `midpoint()` to
inspect the result. The method `uniqueRounding(bits, mode?)` returns
a `Float` if both endpoints round identically, otherwise `undefined`.

On an interval within [−65536, 65536] with up to 8160 bits of precision,
`hardyZ()` and `hardyZDerivative()` enclose the full range of values.
With opposite signs of Z at the endpoints, `hardyZZero(tolerance, budget)`
certifies a zero of ζ(1/2 + it). Its `CertifiedZero` result gives an
`enclosure` of absolute width at most the positive `Float` tolerance.
The `unique` flag certifies uniqueness in that final enclosure.
The `evaluations` count includes calls to both Z and its derivative.

```js
const { Float, Interval } = require('./pkg/lfunctions/puremp.js');
const lo = new Float('14', 128);
const hi = new Float('15', 128);
const tolerance = new Float('1e-22', 128);
const start = new Interval(lo, hi);
const result = start.hardyZZero(tolerance, 96);
const range = result.enclosure;
const t = range.uniqueRounding(53);
console.log(result.unique, t.toNumber()); // true 14.134725141734695
t.free();
range.free();
result.free();
start.free();
tolerance.free();
hi.free();
lo.free();
```

Use `hardyZZeros(tolerance, budget)` to isolate every zero in the
interval, even when the endpoint signs agree. The result is an array
of independently owned `Interval` objects in increasing order. These
intervals are strictly disjoint and each encloses one simple zero
within the requested absolute width. An empty array proves there
are no zeros. The budget covers the entire search and refinement.
An invalid tolerance, insufficient precision or exhausted budget
throws an exception without returning partial results.

```js
const { Float, Interval } = require('./pkg/lfunctions/puremp.js');
const lo = new Float('282', 96);
const hi = new Float('284', 96);
const range = new Interval(lo, hi);
const tolerance = new Float('1e-20', 96);
const roots = range.hardyZZeros(tolerance, 96);
range.free();
console.log(roots.length); // 2
for (const root of roots) root.free();
tolerance.free();
hi.free();
lo.free();
```

### Signed critical lines

On a primitive character, `hardyZ(t, bits?, mode?)`,
`hardyZDerivative(t, bits?, mode?)` and `hardyZAndDerivative(t, bits?, mode?)`
return the real value, its height derivative or both as an array of
two `Float` handles. The pair shares the L-function sum.
`hardyTheta` and `hardyThetaDerivative` take the same arguments and use
the [continuous phase](../docs/dirichlet_l.md#hardy-z-on-the-critical-line).
The height `t` is a `Float` with |t| ≤ 65,536.

For an `Interval` of signed heights, use `hardyZInterval(window)` and
`hardyZDerivativeInterval(window)` for bounds, or
`hardyZZero(window, tolerance, budget)` and
`hardyZZeros(window, tolerance, budget)` to isolate critical-line zeros.
For nonreal characters the zeros can have different positive and
negative heights. An imprimitive character requires an explicit call
to `primitive()` to use its inducing character.

```js
const { DirichletCharacter, Float, Interval } = require('./pkg/lfunctions/puremp.js');
const chi = DirichletCharacter.fromExponents(4, Float64Array.of(-1, 0, 1, 3, 2));
const lo = new Float('-10', 96);
const hi = new Float('10', 96);
const tol = new Float('1e-18', 96);
const window = new Interval(lo, hi);
const roots = chi.hardyZZeros(window, tol, 1024);
console.log(roots.length, chi.criticalStripZeroCount(window, 1024)); // 4 4
for (const x of [...roots, window, lo, hi, tol, chi]) x.free();
```

`criticalStripZeroCount(window, budget)` counts zeros with multiplicity
across the full strip, including any off the line. For zeta alone,
`t.zetaZeroCount(budget)` counts positive ordinates up to 1 ≤ t ≤ 65,536.
A successful count certifies that the horizontal boundaries contain
no zeros. A search or count that exhausts its budget throws.

### Zero tables and von Mangoldt coefficients

Use `ZetaZeroTable.isolate(window, tolerance, budget)` for nonnegative
heights and `DirichletZeroTable.isolate(chi, window, tolerance, budget)`
for signed heights. To verify saved brackets supply a `FloatVector`
with consecutive lower and upper endpoints to
`ZetaZeroTable.fromBrackets(endpoints)` or
`DirichletZeroTable.fromBrackets(chi, endpoints)`. Brackets must be
strictly increasing and disjoint. Both tables have `length`,
`precision` and `get(i)`. A signed table also has a `character` getter.

Use `a.merged(b)` to [combine disjoint verified ranges](../docs/explicit_formula.md#combining-verified-ranges)
for the same function. It returns a new table with the higher precision
and largest certified cutoff. Overlapping brackets throw.

`certifyThrough(t, budget)` compares the stored brackets with the
full-strip count through height t, including negative heights down to
−t for signed tables. It returns a boolean. `completeThrough` is the
highest certified height or `undefined`. A `mangoldtPlan()` takes a
snapshot, so certify the table before creating the plan.

```js
const { Float, Interval, ZetaZeroTable } = require('./pkg/lfunctions/puremp.js');
const lo = new Float('0', 96);
const hi = new Float('128', 96);
const tol = new Float('1e-18', 96);
const range = new Interval(lo, hi);
const table = ZetaZeroTable.isolate(range, tol, 4096);
if (!table.certifyThrough(hi, 512)) throw new Error('incomplete table');
const plan = table.mangoldtPlan();
table.free();
const result = plan.recover(2n, 14);
const c = result.identify();
if (c) {
    console.log(c.source, c.prime, c.power); // spectral 2n 1
    c.free();
}
for (const x of [result, plan, range, lo, hi, tol]) x.free();
```

- `recover(m, order?)` encloses Λ(m) or χ(m)Λ(m) for m ≥ 2. Order
  defaults to `suggestedOrder(m)`, an even integer from 2 through 256.
  `zeroTailBound(m, order?)` bounds the omitted zeros without evaluating
  the sum. The recovery exposes `index`, `pole`, `trivialZeros`, `zeros`,
  `zeroTail` and the final `ComplexInterval` named `value`.
- `identify()` uses the enclosure alone and returns `undefined` when
  inconclusive. `certifiesZero()` gives a sufficient test for vanishing.
  `primePowerCoefficient(p)` divides the box by log p after verifying
  that m is a positive power of the prime p.
- `plan.resolve(m)` falls back to arithmetic when necessary. The free
  function `vonMangoldt(m)` and `chi.vonMangoldt(m)` always use direct
  arithmetic. These three operations accept m ≥ 1. Use a safe integer
  or unsigned 64-bit `bigint` for the coefficient index.
- A `MangoldtCoefficient` has `index` and optional `prime` as `bigint`,
  numeric `power` and a `source` of `'spectral'` or `'arithmetic'`.
  Its value is exp(2πi `exponent` / `order`) times log `prime`.
  When `isZero()` is true, `power` is zero and `prime`, `exponent`
  and `order` are `undefined`. `enclosure(bits)` gives outward bounds.
- `exponentialSum(x)`, `landauSum(m, t)` and
  `landauCoefficients(prime, through, t)` enclose finite sums only.
  `remainingReciprocalMass()` bounds the missing reciprocal mass.
  See the [explicit formula](../docs/explicit_formula.md) and
  [coefficient recovery](../docs/coefficient_recovery.md) guides.

### Stieltjes constants

The coefficients use the expansion
ζ(1+z, a) = 1/z + ∑ γⱼ(a) (−z)ʲ/j!. For the usual constants at
a = 1, use `Float.stieltjes(n, bits, mode?)` or
`Float.stieltjesConstants(n, bits, mode?)`. The plural methods
return a `FloatVector` from order zero through n inclusive.

At a positive `Float` offset a, call
`a.generalizedStieltjes(n, bits?, mode?)` or
`a.generalizedStieltjesConstants(n, bits?, mode?)`.
With a positive `Rational` offset, use
`Float.generalizedStieltjesRational(n, a, bits, mode?)` or
`Float.generalizedStieltjesConstantsRational(n, a, bits, mode?)`.
The largest supported order is 256.

```js
const { Float, Rational } = require('./pkg/lfunctions/puremp.js');
const a = new Rational('1/3');
const values = Float.generalizedStieltjesConstantsRational(4, a, 128);
const second = values.get(2);
console.log(second.toFixed(16)); // 3.6191639096189636
second.free();
values.free();
a.free();
```

## Exact special values

`Rational.bernoulli(n)` uses B₁ = −1/2. The vector from
`Rational.bernoulliNumbers(n)` runs from B₀ through Bₙ.
At a rational x, use `x.bernoulliPolynomial(n)` and
`x.eulerPolynomial(n)`. The signed integer Euler numbers start
with 1, 0, −1, 0, 5 and are available as `Int.eulerNumber(n)`.
For a nonnegative `Int` N, `N.powerSum(k)` sums kth powers
from 1 through N without iterating over that range.

For exact ζ(−n), call `Rational.riemannZetaAtNonpositive(n)`.
For exact ζ(−n, a), use `a.hurwitzZetaAtNonpositive(n)` with a
positive rational offset a. For example, at n = 1 and a = 1/3
the result is 1/36.

## Local factors and exact Dirichlet series

An `EulerFactor` represents 1/P(X) for an integer polynomial with
P(0) = 1. Pass the denominator coefficients as an `IntVector` in
ascending order. The `denominator` getter copies that vector.
The `coefficients(N)` and `powerSums(N)` methods return vectors
indexed from 0 through N. Other constructors include
`fromParameters(vector)`, `fromMatrix(matrix)`,
`hecke(weight, prime, eigenvalue)` and `ramanujan(prime)`.

To recover a factor of degree d from its traces, pass an `IntVector`
containing d followed by the first d power sums to
`EulerFactor.fromPowerSums(vector)`. Newton's identities must yield an
integral denominator of degree d. For instance, [2, 5, 13] corresponds
to the parameters 2 and 3 and the denominator 1 − 5X + 6X².

Use `coefficient(j)` for a single coefficient of the local expansion
or `powerSum(j)` for a single trace. Each returns a new `Int`. The
index can be a nonnegative safe integer or an unsigned 64-bit BigInt.
Large indices use a logarithmic number of polynomial products, subject
to intermediate size limits. For 1/(1−X)² the coefficient at index
10¹² is 1,000,000,000,001 and the trace is 2.

For a partition λ, `schurTrace(rows)` gives the value of the Schur
polynomial on the local parameters as an `Int`. Use `schurFunctor(rows)`
for the full `EulerFactor`. Pass a `Float64Array` of weakly decreasing
integer row lengths from 0 through 2³²−1. Trailing zeros are allowed.
The empty partition gives trace 1 and denominator 1 − X. More positive
rows than parameters give trace 0 and denominator 1. A single trace
can still be computed when the full factor would exceed degree 4096.

For parameters 2 and 3, the partition (2,1) gives weights 12 and 18
and denominator 1 − 30X + 216X².

```js
const { EulerFactor, Int, IntVector } = require('./pkg/lfunctions/puremp.js');
const parameters = new IntVector();
for (const value of ['2', '3']) {
    const x = new Int(value);
    parameters.push(x);
    x.free();
}
const f = EulerFactor.fromParameters(parameters);
parameters.free();
const rows = Float64Array.of(2, 1);
const trace = f.schurTrace(rows);
const hook = f.schurFunctor(rows);
console.log(trace.toString(), hook.degree); // 30 2
hook.free();
trace.free();
f.free();
```

For a positive integer f, `baseChange(f)` raises each parameter
to the fth power and `substitutePower(f)` replaces X by Xᶠ.
The first models unramified base change. With the example above,
`baseChange(2)` gives 1 − 13X + 36X² and `substitutePower(2)`
gives 1 − 5X² + 6X⁴. To replace X by aX, use `scaleParameters(a)`
with an arbitrary-precision `Int`. All three return a new `EulerFactor`.

```js
const { DirichletSeries, EulerFactor, EulerProductPlan, Int, IntVector } =
    require('./pkg/lfunctions/puremp.js');
const denominator = new IntVector();
for (const coefficient of ['1', '-1']) {
    const x = new Int(coefficient);
    denominator.push(x);
    x.free();
}
const local = new EulerFactor(denominator);
denominator.free();
const plan = new EulerProductPlan(100);
const zeta = plan.expand(() => local);
const divisors = zeta.pow(2);
const count = divisors.coefficient(60);
console.log(count.toString()); // 12
count.free();
divisors.free();
zeta.free();
plan.free();
local.free();
```

Both `DirichletSeries.fromEulerProduct(N, callback)` and
`plan.expand(callback)` call the provider synchronously at each
prime in ascending order. Return an `EulerFactor` from the same
module. The provider can return a shared factor. Exceptions propagate
to the caller. A plan reuses the index factorizations across products.

A `DirichletSeries` stores integer coefficients a(1) through a(N).
Use `coefficient(n)` for one-based lookup. A zero or unknown index
gives `undefined`. In the `IntVector` returned by `coefficients()`,
index zero holds a(1). Likewise, `partialSums().get(0)` is the sum
through n = 1. The `twistedSummatory(chi, n)` vector uses character
exponents and also works with nonreal characters.

The `unit`, `zeta`, `fromCharacter`, `divisorSigma` and
`ramanujanTau` constructors generate common series. Use
`convolve`, `inverse`, signed `pow`, `twist` and `truncate`
for arithmetic. Convolution requires equal bounds. Test the full
prefix with `isMultiplicative()` before treating the local
`eulerFactor(p)` values as an Euler product.
See [Euler factors](../docs/euler_factors.md) and
[Dirichlet series](../docs/dirichlet_series.md) for limits and identities.

### Normalized convolution roots

For a nonempty prefix with a(1) = 1, `root(k)` returns the unique
integral convolution root with b(1) = 1. Use `powRatio(p, q)` to
solve bᵠ = aᵖ with the same normalization. Arguments accept safe
integer numbers or 64-bit BigInts, signed for p and unsigned for k
and q. Both k and q must be positive. A nonintegral coefficient
throws a domain error. Only the known prefix is tested, so extra
input terms can invalidate a root.

```js
const { DirichletSeries } = require('./pkg/lfunctions/puremp.js');
const divisors = DirichletSeries.divisorSigma(0, 100);
const zeta = divisors.root(2);
const mu = divisors.powRatio(-1n, 2n);
divisors.free();
const value = mu.coefficient(30);
console.log(value.toString()); // -1
value.free();
mu.free();
zeta.free();
```

### Exact arithmetic sums at large endpoints

The following static methods of `DirichletSeries` take integer JavaScript
numbers and return exact `Int` results. They do not store every coefficient.

| Method | Sum through N | Maximum N |
| --- | --- | --- |
| `divisorCountSummatory(N)` | Number of ordered positive pairs (a,b) with ab ≤ N | 2⁴⁸ |
| `divisorSigmaSummatory(k, N)` | Sum of the kth powers of the divisors of each integer | 2⁴⁸ for k ≤ 1, 2⁴⁰ otherwise |
| `mertens(N)` | Möbius sum M(N) | 2⁴⁰ |
| `eulerPhiSummatory(N)` | Sum of Euler's totient, including φ(1) = 1 | 2⁴⁰ |

The divisor exponent k must be in 0 through 512. For k > 1 the
additional work limit is ⌊√N⌋ (k+1)² ≤ 2²⁸. For repeated Möbius and
totient queries, `new MertensPlan(N)` prepares one sieve. Query
`mertens(n)`, `eulerPhiSummatory(n)` or both with
`mertensAndTotient(n)` for 0 ≤ n ≤ `plan.through`. The joint method
returns an `IntVector` with the Mertens value first.

```js
const { MertensPlan } = require('./pkg/lfunctions/puremp.js');
const plan = new MertensPlan(1_000_000);
const pair = plan.mertensAndTotient(plan.through);
plan.free();
const mu = pair.get(0);
const phi = pair.get(1);
console.log(mu.toString(), phi.toString()); // 212 303963552392
mu.free();
phi.free();
pair.free();
```

### Power-free counts

`DirichletSeries.squarefreeCount(n)` and
`DirichletSeries.powerFreeCount(k, n)` count positive integers through
n divisible by no dᵏ for d > 1, with k = 2 for squares.
Use an integer exponent from 2 through 2³²−1. Pass the inclusive
endpoint as a nonnegative safe JavaScript number or a BigInt through
2⁶⁴−1. A reusable `PowerFreePlan` exposes its `exponent` as a number
and its `through` bound as a BigInt. All counts return owned `Int` values.

```js
const { PowerFreePlan } = require('./pkg/lfunctions/puremp.js');
const cubes = new PowerFreePlan(3, (1n << 64n) - 1n);
const count = cubes.count(cubes.through);
cubes.free();
console.log(count.toString()); // 15345982395028449439
count.free();
```

### Logarithmic derivatives and finite sums

For a multiplicative prefix with a(1) = 1, `logDerivativeCoefficients()`
returns an `IntVector`. Entry n−1 gives the coefficient of −F′/F
divided by log(p) at every n = pʲ with j ≥ 1. Other entries are zero.
Use `DirichletSeries.fromLogDerivativeCoefficients(vector)` to invert
this operation. It checks the support and integrality of the result.
See [Logarithmic derivatives](../docs/log_derivative.md) for details.

To evaluate ∑ a(n) n^(−s) over the stored coefficients, use
`partialSumAtInteger(s)` for an exact `Rational` at a signed 32-bit
integer. For numerical evaluation, use `partialSum(s, precision, mode)`
with a `Float` or `complexPartialSum(s, precision, mode)` with a
`ComplexValue`. Precision and rounding mode are optional. These
methods evaluate the finite sum without estimating the omitted tail.
Use `partialSumDerivative` or `complexPartialSumDerivative` with the
same arguments to compute its first derivative.

```js
const { DirichletSeries } = require('./pkg/lfunctions/puremp.js');
const zeta = DirichletSeries.zeta(3);
const b = zeta.logDerivativeCoefficients();
const copy = DirichletSeries.fromLogDerivativeCoefficients(b);
const value = copy.partialSumAtInteger(1);
console.log(value.toString()); // 11/6
value.free();
copy.free();
b.free();
zeta.free();
```

### Infinite series with a coefficient bound

Supply a rational C and integer k such that |a(n)| ≤ C nᵏ at
**every omitted index**. `encloseSum(s, C, k, precision)` returns a
real `Interval`. `encloseComplexSum(s, C, k, precision)` returns a
`ComplexInterval` with independently owned `real` and `imag` intervals.
The default k is zero and precision defaults to that of s. For C > 0
the real part of s must exceed k + 1. Use C = 0 to enclose only the
known terms. For first derivatives, use `encloseSumDerivative` or
`encloseComplexSumDerivative` with the same coefficient bound.

```js
const { DirichletSeries, Float, Rational } = require('./pkg/lfunctions/puremp.js');
const zeta = DirichletSeries.zeta(100);
const s = new Float('12', 110);
const bound = new Rational('1');
const interval = zeta.encloseSum(s, bound);
const result = interval.uniqueRounding(53);
console.log(result.toNumber()); // 1.000246086553308
result.free();
interval.free();
bound.free();
s.free();
zeta.free();
```

## Quadratic Dedekind zeta functions

Call `new QuadraticZeta(D)` with a fundamental discriminant D other
than 1 and |D| ≤ 65,536. For example, use −4 for ℚ(i) and 8 for
ℚ(√2). The `discriminant` and `character` getters give D and its
primitive quadratic character. The method `eulerFactor(p)` returns
the local `EulerFactor` at a prime p.

The `coefficients(N)` method returns a `DirichletSeries` counting
ideals at each norm through N ≤ 2²⁰. For one exact total, use
`summatory(N)` with a JavaScript integer through 2⁴⁸, returning an
`Int`. For 0 ≤ n ≤ 512, `zetaAtNonpositive(n)` returns ζ_K(−n)
as an exact `Rational`.

```js
const { QuadraticZeta } = require('./pkg/lfunctions/puremp.js');
const field = new QuadraticZeta(-4);
const powers = BigUint64Array.of(2n, 7n, 3n, 2n, 5n, 9n);
const ideals = field.coefficientFromPrimePowers(powers);
console.log(ideals.toString()); // 10 ideals of norm 2^7 * 3^2 * 5^9
ideals.free();
const count = field.summatory(10);
const value = field.zetaAtNonpositive(0);
console.log(count.toString(), value.toString()); // 9 -1/4
value.free();
count.free();
field.free();
```

For one norm, `coefficientFromPrimePowers(powers)` takes a read-only
`BigUint64Array` of alternating primes and exponents, up to 2²⁰ pairs.
Primes must be strictly increasing and exponents positive. Each entry
uses the full unsigned 64-bit range. The empty array represents norm one.
The result is an independent `Int`.

At a real `Float` argument s, use `zeta(s)` and `zetaDerivative(s)`.
With a `ComplexValue`, use `complexZeta(s)`, `complexZetaDerivative(s)`,
`completedZeta(s)` or `xi(s)`. Each takes optional precision and rounding
mode. The ordinary ζ_K has a pole at 1. The completion Λ_K has poles at
0 and 1. The entire function ξ_K(s) = s(s−1)Λ_K(s)/2 includes both
limiting values. Both Λ_K and ξ_K are invariant under s ↦ 1−s.
Their derivatives `completedZetaDerivative(s)` and `xiDerivative(s)`
take and return `ComplexValue` objects. Both change sign under
reflection and are purely imaginary on the critical line.

For the expansion ζ_K(1+h) = R/h + C + O(h), `residue(bits, mode?)`
returns R, `finitePart(bits, mode?)` returns C, and
`eulerKronecker(bits, mode?)` returns C/R. All three return `Float`
objects. See [quadratic zeta](../docs/quadratic_zeta.md) for
normalizations and limits.

For repeated totals through 2⁵⁶, `new QuadraticIdealPlan(field, N)`
copies the needed character sums. The plan exposes the field
`discriminant` as a number and its inclusive `through` bound as a
BigInt. Both N and the argument of `plan.summatory(n)` can be
nonnegative safe JavaScript numbers or BigInts.

```js
const { QuadraticZeta, QuadraticIdealPlan } = require('./pkg/lfunctions/puremp.js');
const field = new QuadraticZeta(-4);
const plan = new QuadraticIdealPlan(field, 1n << 56n);
field.free();
const count = plan.summatory((1n << 48n) + 1n);
plan.free();
console.log(count.toString()); // 221069929749819
count.free();
```

## Exact modular forms

`QExpansion` stores rational coefficients with signed exponents
from `firstExponent` through `through`. Its `coefficient(n)`
accepts negative exponents and returns `undefined` outside this
range. Arithmetic treats lower terms as zero and higher terms as
unknown. Set a window directly with
`new QExpansion(first, rationalVector)`, or use the constructors
`eisenstein(k, N)`, `discriminant(N)`, `jInvariant(N)`,
`partitions(N)` and `thetaSeries(d, N)`.

For `qProduct(pairs, N)` and `etaQuotient(pairs, N)`, supply a
flat `Float64Array` of dilation and power pairs. For example,
`Float64Array.of(1, 24, 2, -24)` specifies η(τ)²⁴/η(2τ)²⁴
in `etaQuotient`. The `qProduct` method omits the leading q shift.
Use `theta()`, `serreDerivative(k)`, `hecke(k, m)`, `uOperator(m)`,
`vOperator(m)` and `twist(chi)` on expansions.
At weights k and l, `f.rankinCohen(g, k, l, n)` gives the order-n
Rankin–Cohen bracket with the same exponent window as `f.mul(g)`.
The two weights and the order each range from zero through 512.
For example, the first bracket of E₄ and E₆ equals −3456Δ.
The standalone `ramanujanTau(n)` returns the single integer τ(n).

```js
const { ModularFormBasis, QExpansion } = require('./pkg/lfunctions/puremp.js');
const basis = new ModularFormBasis(12, 50);
const e12 = QExpansion.eisenstein(12, 50);
const coordinates = basis.decompose(e12);
const c = coordinates.get(1);
console.log(c.toString()); // -432000/691
const t2 = basis.heckeMatrix(2);
const eigenvalue = t2.get(1, 1);
console.log(eigenvalue.toString()); // -24
eigenvalue.free();
t2.free();
c.free();
coordinates.free();
e12.free();
basis.free();
```

`basis.form(j)` starts with qʲ. The columns of `heckeMatrix(m)`
are the coordinates of the images of the basis vectors. Matrix
indices start at zero. `decompose` checks every supplied coefficient,
and `compose` accepts a `RationalVector` of coordinates.
See [classical modular forms](../docs/modular_forms.md) for the
precision requirements and available identities.

### Eisenstein series with two characters

`new EisensteinSeries(k, first, second)` accepts primitive real
`DirichletCharacter` objects with parity sum k modulo two. The weight
is 1 through 512 and `level` is the product of the two conductors.
The positive coefficients are
∑_{d|n} first(n/d) second(d) d^(k−1). The constant is L(1−k,second)/2
when the first character is trivial, L(0,first)/2 when k = 1 and the
second is trivial, and zero otherwise. At weight two with two trivial
characters the series is −E₂/24 and `isQuasimodular()` returns true.

Use `coefficient(n)` at any unsigned 32-bit index including zero.
Use `coefficients(N)` for a `DirichletSeries` through N ≤ 2²⁰ or
`qExpansion(N)` for a `QExpansion` through N ≤ 65,536. The latter
includes `constantTerm()`. A nonzero constant requires the other
conductor times k² to be at most 2²⁵. Both tables have a 2²²-limb
limit. Use `eulerFactor(p)` at a prime, including primes dividing
the level.

```js
const { DirichletCharacter, EisensteinSeries } = require('./pkg/lfunctions/puremp.js');
const one = DirichletCharacter.principal(1);
const beta = DirichletCharacter.quadratic(-4);
const f = new EisensteinSeries(1, one, beta);
one.free();
beta.free();
const c = f.constantTerm();
const a5 = f.coefficient(5);
f.free();
console.log(c.toString(), a5.toString()); // 1/4 2
c.free();
a5.free();
```

### Cusp Hecke operators and local factors

For d = `basis.cuspDimension`, `cuspHeckeMatrix(m)` returns a d × d
`IntMatrix` whose column j acts on `basis.form(j + 1)`. Use
`cuspHeckeTrace(m)` for the `Int` trace and `cuspHeckePolynomial(m)`
for the `IntVector` of coefficients of det(XI−Tₘ) in ascending order.
For a prime p, `cuspEulerFactor(p)` gives the product of all normalized
cusp eigenforms' local factors as an `EulerFactor` of degree 2d.
The methods accept indices from 1 through 65,536. They can generate
additional coefficients beyond the basis precision. On a
`LevelOneCuspForm`, `hecke(m)` returns the image as another cusp form.

```js
const { ModularFormBasis } = require('./pkg/lfunctions/puremp.js');
const b = new ModularFormBasis(24, 2);
const trace = b.cuspHeckeTrace(2);
const local = b.cuspEulerFactor(2);
console.log(trace.toString(), local.degree); // 1080 4
trace.free();
local.free();
b.free();
```

### Traces and normalized eigenforms

`basis.cuspHeckeTraces(N)` returns a `DirichletSeries` with coefficients
Tr(T₁), …, Tr(T_N) for 0 ≤ N ≤ 65,536. The basis can have fewer than N
terms. At weight 24 the first three traces are 2, 1080 and 339480.

`basis.cuspTraceForm()` returns the cusp form with coefficients
Tr(Tₙ). Use `basis.cuspHeckeProductTrace(m, n)` for Tr(Tₘ Tₙ) and
`basis.cuspHeckePowerTraces(m, through)` for the `IntVector` of
Tr(Tₘʲ), starting with the dimension at j = 0.

`basis.cuspEigenforms()` recovers all normalized eigenforms in a
nonempty cusp space. Each root α of `polynomial()` gives one
eigenform. Its nth coefficient is Nₙ(α) / D(α) where D is the
derivative of the characteristic polynomial. The `IntVector` rows
from `coefficientNumerator(n)` and `denominator()` are in ascending
degree order, padded with zeros to the cusp dimension.
`coefficientNumerators()` gives the entire Fourier table as an
`IntMatrix` starting with a zero row. `coordinateNumerators()`
gives the matrix of numerator rows in cusp basis order.

```js
const { ModularFormBasis } = require('./pkg/lfunctions/puremp.js');
const b = new ModularFormBasis(24, 2);
const forms = b.cuspEigenforms();
b.free();
const n3 = forms.coefficientNumerator(3);
forms.free();
const linear = n3.get(1);
console.log(linear.toString()); // 339480
linear.free();
n3.free();
```

Both `coefficientNumerator(n)` and `LevelOneCuspForm.coefficient(n)`
accept indices beyond the stored order. On wasm32, n must be an
integer from 0 through 2³²−1 whose prime divisors are at most 65,536.
See the [exact eigenform guide](../docs/hecke_eigenforms.md) for the
normalization and the proof of the simple-spectrum check.

### Certified real embeddings

`forms.realEmbeddings(bits)` returns a `HeckeEmbeddings` plan with
`weight`, `dimension`, `through` and `precision` getters. Indices begin
at zero and follow increasing exact T₂ eigenvalues. The plan owns its
table and caches the root enclosures. Use `eigenvalue(i, mode?)` for
the ith root, `coefficient(i, n, mode?)` for a single Fourier coefficient,
or `conjugates(n, mode?)` for the `FloatVector` of all d values in T₂
order. The default mode is `"nearest"`. The two directed roundings are
available together as an `Interval` from `coefficientInterval(i, n)`.

```js
const { ModularFormBasis } = require('./pkg/lfunctions/puremp.js');
const b = new ModularFormBasis(24, 2);
const forms = b.cuspEigenforms();
b.free();
const plan = forms.realEmbeddings(96);
forms.free();
const values = plan.conjugates(3);
const range = plan.coefficientInterval(1, 3);
plan.free();
const y = values.get(1);
console.log(y.toFixed(6), range.contains(y)); // -48964.856242 true
y.free();
values.free();
range.free();
```

Precision ranges from 1 through 4096 bits. The root table supports
dimensions through 42. The same Fourier index limits apply as
for the exact table. A rounding that cannot be resolved with 4096
extra bits raises a resource error. See the
[certification details](../docs/hecke_embeddings.md).

## Critical L-values of level-one cusp forms

`LevelOneCuspForm.discriminant()` gives Ramanujan's Δ. More generally,
`basis.cuspForm(expansion)` reconstructs a rational linear combination
of level-one cusp forms. The basis checks every supplied coefficient
and requires a zero constant term. The recovered form determines any
additional coefficients needed for the integral. A matching prefix
alone cannot prove modularity of an unknown series.

```js
const { LevelOneCuspForm } = require('./pkg/lfunctions/puremp.js');
const delta = LevelOneCuspForm.discriminant();
const values = delta.criticalValues(128);
const central = values.get(5); // L(Δ,6)
console.log(central.toFixed(16)); // 0.7921228386460306
central.free();
values.free();
delta.free();
```

For 1 ≤ s < weight, use `l(s, bits, mode?)` or
`completedL(s, bits, mode?)`. The methods
`criticalValues(bits, mode?)` and `completedCriticalValues(bits, mode?)`
return a `FloatVector` with the value for s at index s−1. Use
`rootNumber()` for the functional sign and `qExpansion(N)` to
regenerate the Fourier coefficients. See the
[critical-value guide](../docs/cusp_l.md) for the normalization,
error proof and work limits.

### Exact ratios and period polynomials

For a nonzero rational T₂ eigenform, `criticalPeriods()` verifies
the eigenrelation and solves the augmented Manin equations over
the rationals. The resulting `CriticalPeriods` object provides
`t2Eigenvalue`, `ratio(s)`, `ratios()`, `quotient(s, t)` and
`scaledLQuotient(s, t)`. The normalized polynomials from
`evenPolynomial()` and `oddPolynomial()` are rational vectors
in ascending degree.

```js
const { LevelOneCuspForm } = require('./pkg/lfunctions/puremp.js');
const delta = LevelOneCuspForm.discriminant();
const periods = delta.criticalPeriods();
const ratio = periods.quotient(3, 1);
console.log(ratio.toString()); // 691/1620
ratio.free();
periods.free();
delta.free();
```

The more general `new ManinRelations(k)` accepts even weights from
2 through 128. Its `odd()` and `even()` matrices give integer
relations on completed critical values in ascending order of s
within each parity. The `oddKernel()` and `evenKernel()` methods
return exact rational matrices with one basis vector per row.
See the [period guide](../docs/periods.md) for conventions and proofs.

### Critical values of arbitrary cusp forms

Use `new HeckePeriodRelations(k)` for any positive even weight
through 128. This table works for all rational cusp forms f of
weight k. Its `dimension` is the dimension d of the cusp space.
The d rational entries of `coefficients(s)` express Λ(f,s) as a
linear combination of Λ(T₂ʲ f,r), with j from 0 through d−1.
Here r = 1 for odd s and 2 for even s. Use `matrix()` for all
rows, starting with s = 1, and `t2Matrix()` for the integral
action of T₂ on the cusp space.

The method `referenceForm(f, s)` gives a new form g such that
Λ(g,r) = Λ(f,s). For instance, Δ² is a weight-24 cusp form
whose first coefficient is zero.

```js
const { ModularFormBasis, HeckePeriodRelations } = require('./pkg/lfunctions/puremp.js');
const basis = new ModularFormBasis(24, 2);
const expansion = basis.form(2);
const f = basis.cuspForm(expansion);
const table = new HeckePeriodRelations(24);
const g = table.referenceForm(f, 12);
const left = f.completedL(12, 96);
const right = g.completedL(2, 96);
console.log(left.compare(right)); // 0
for (const x of [right, left, g, table, f, expansion, basis]) x.free();
```

## Polynomial roots

`new SturmSequence(coefficients)` copies a `RationalVector` of up to
129 coefficients in ascending degree order. The constructor checks the
same height budget as Rust's `SturmSequence::checked_from_coefficients`.
Use `realRootCount` for the number of distinct real roots and
`distinctDegree` to include non-real roots. `squarefreePart()` returns
the monic squarefree polynomial as a `RationalVector`, empty for zero.

- `countRealRootsIn(lo, hi)` counts roots in (lo, hi].
  `hasAllRootsIn(lo, hi)` checks that every root is real and belongs to
  [lo, hi]. Both endpoints are `Rational` handles.
- `countRealRootsAtMost(x)` and `countRealRootsGreaterThan(x)` split the
  real roots into r ≤ x and r > x at a `Rational` endpoint.
- `tarskiQuery(q, lo, hi)` sums sign(Q(r)) over distinct real roots in
  (lo, hi]. Supply Q as a `RationalVector` in ascending coefficient order.
  See the [Sturm–Tarski guide](../docs/sturm_bindings.md) for examples
  and the combined storage limit.
- `isolateRealRoots()` gives a flat `RationalVector` of consecutive
  (lo, hi] pairs. `isolateRealRoot(i)` returns just one pair.
- `realRoots(bits, mode?)` gives a `FloatVector` of correctly rounded
  roots using 1 through 4096 bits. `realRoot(i, bits, mode?)` gives a
  single `Float`. Indices run from zero in ascending root order.

The `EulerFactor` method `directSumPower(copies)` repeats a local factor
in a direct sum. Zero copies give the unit denominator.

## Rational local factors

`new EulerRatio(numerator, denominator)` copies two `IntVector` handles
containing ascending coefficients starting with one. `EulerFactor.quotient(g)`
divides one Euler factor by another. `reduced()` cancels their common
polynomial factors. The `numerator` and `denominator` getters each return
an independent integer vector.

Use `coefficients(through)` and `powerSums(through)` for inclusive rows.
The isolated queries `coefficient(index)` and `powerSum(index)` also take
`bigint` indices up to 2⁶⁴−1. To recover a ratio with numerator degree
at most m and denominator degree at most n, call
`EulerRatio.fromCoefficients(row, m, n)` or
`EulerRatio.fromPowerSums(row, m, n)`. The former starts with one,
the latter with the signed rank. See the [guide](../docs/euler_ratios.md)
for limits and examples.

`DirichletSeries.fromEulerRatios(through, provider)` and
`plan.expandRatios(provider)` call the provider once per prime.
The callback can return the same `EulerRatio` handle each time.
The caller retains ownership of that handle.
