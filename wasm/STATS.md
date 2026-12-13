# Simulation and inference in JavaScript

Build the package as described in [the Wasm guide](README.md). The examples
use the Node.js entry point from this directory. Browser modules expose
the same methods. Each returned wrapper owns a separate Wasm allocation,
including values returned by getters. Call `.free()` when finished.

## Reproducible samples

`new SeedRng(seed)` accepts a nonnegative safe integer or a BigInt from
0 to 2⁶⁴−1. Reuse the stream for a sequence of draws. `rng.clone()` copies
the current position into an independent stream. The stream is intended
for simulation. To reproduce a draw keep the same seed, model, precision,
and sequence of calls.

| Method | Result |
|---|---|
| `Distribution.sample(rng, bits)` on a continuous model | A `Float` at the requested precision |
| `DiscreteDistribution.sample(rng, bits)` on a count model | A `bigint` count |
| `Multinomial.sample(rng, bits)` on a category-count model | A `BigUint64Array` of counts in category order |

```js
const { Float, Distribution, SeedRng, StreamingStats } = require('.');
const mean = new Float('0', 96), sd = new Float('1', 96);
const normal = Distribution.normal(mean, sd);
mean.free();
sd.free();
const rng = new SeedRng(42n);
let summary = new StreamingStats(96);
for (let i = 0; i < 100; ++i) {
    const draw = normal.sample(rng, 96);
    const next = summary.push(draw);
    draw.free();
    summary.free();
    summary = next;
}
const estimate = summary.mean();
console.log(summary.count, estimate.toString());
estimate.free();
summary.free();
normal.free();
rng.free();
```

## Streaming summaries

Use `new StreamingStats(bits)` for one column and
`new StreamingCovariance(bits)` for pairs. Each call to `push(x)`,
`push(x, y)` or `merge(other)` returns a **new** summary. Merge independent
partitions at the same precision. The `count` property is a BigInt.

* Single columns provide `min()`, `max()`, `mean()`, `variance()`,
  `sampleVariance()`, `stdDev()` and `sampleStdDev()`.
* Pairs provide `covariance()`, `sampleCovariance()` and `correlation()`.
  The `x` and `y` properties return single-column summaries.

Population moments use divisor n. Sample versions require at least two
observations and use divisor n−1. Both variables must vary for correlation.

## Regression and bootstrap

`linearRegression(xs, ys, bits)` takes equal-length `FloatVector` columns
with at least two pairs and a varying predictor. The result has `slope`,
`intercept`, `rSquared` and `residualSumSquares` properties and a
`predict(x, bits)` method.

`bootstrapMeanInterval(xs, confidence, resamples, rng, bits)` computes a
percentile interval for an independent sample mean. Supply a `Float`
confidence strictly between zero and one, and 2 to 1,048,576 resamples.
The `lower` and `upper` properties return `Float` endpoints. The Wasm build
runs synchronously on one thread. Budget memory for one estimate per
resample and a copy of the sample at working precision.

```js
const { Float, FloatVector, SeedRng, linearRegression, bootstrapMeanInterval } = require('.');
const xs = new FloatVector(), ys = new FloatVector();
for (const i of [1, 2, 3]) {
    const x = new Float(String(i), 96), y = new Float(String(2 * i + 1), 96);
    xs.push(x);
    ys.push(y);
    x.free();
    y.free();
}
const line = linearRegression(xs, ys, 96);
const level = new Float('0.95', 96), rng = new SeedRng(13);
const ci = bootstrapMeanInterval(xs, level, 512, rng, 96);
const slope = line.slope, lo = ci.lower, hi = ci.upper;
console.log(slope.toNumber(), lo.toNumber(), hi.toNumber()); // 2 1 3
for (const value of [xs, ys, line, level, rng, ci, slope, lo, hi]) value.free();
```

For parameter conventions, numerical assumptions, and sampling limits,
see the [statistics guide](../docs/stats.md).
