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
as in the [browser instructions](README.md#browser).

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
- `lAtNonpositive(n)` returns the exact rational L(−n, χ) for a real
  character. For any character, `lAtNonpositiveCoefficients(n)` returns
  a `RationalVector` in ascending powers of exp(2πi/order). Use
  `.length` and `.get(i)` with a zero-based index.
- `gaussSum(bits, mode?)`, `gaussSumAt(frequency, bits, mode?)`,
  `jacobiSum(other, bits, mode?)` and `rootNumber(bits, mode?)`
  return complex values. The root number requires a primitive
  character. `jacobiSumCoefficients(other)` returns exact counts in
  a `Uint32Array` indexed by powers of a common root of unity.
- `l(s)` and `lDerivative(s)` take a `Float` and require a real
  character. `complexL(s)`, `complexLDerivative(s)` and
  `completedL(s)` take and return `ComplexValue` objects.

## Complex arguments and special functions

Build a `ComplexValue` from two `Float` objects. Its `real` and
`imag` properties each return a `Float`. Numeric L-values and special
functions accept optional precision and rounding mode as their last
two arguments. Precision defaults to the maximum precision of the
floating-point inputs. Rounding defaults to nearest, ties to even.
The other modes are `up`, `down`, `zero` and `away`.

Both `Float` and `ComplexValue` provide `dirichletEta()`,
`dirichletBeta()`, `riemannZeta()`, `zetaDerivative()`,
`zetaRegularized()` and `zetaRegularizedDerivative()`.
Regularization subtracts 1/(s−1) and includes the finite limit at
s = 1. For a positive `Float` offset a, use `hurwitzZeta(a)`,
`hurwitzZetaDerivative(a)`, `hurwitzZetaRegularized(a)` or
`hurwitzZetaRegularizedDerivative(a)`. Append `Rational` to any
of these four names to pass an exact rational offset.

Complex arguments also support `gamma()`, `lnGamma()`, `digamma()`,
`polygamma(n)`, `gammaR()`, `gammaC()` and `completedZeta()`.
See the Rust guides for [Dirichlet characters](../docs/dirichlet_l.md)
and [complex evaluations](../docs/complex_l.md) for the normalization
and work bounds. Invalid inputs, poles and exceeded limits throw
JavaScript errors.
