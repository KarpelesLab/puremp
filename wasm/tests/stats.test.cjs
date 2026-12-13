'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const {
    Float, FloatVector, Distribution, DiscreteDistribution, Multinomial, SeedRng,
    StreamingStats, StreamingCovariance, linearRegression, bootstrapMeanInterval,
} = require('..');

const f = x => new Float(String(x), 96);
function vector(...xs) {
    const out = new FloatVector();
    for (const x of xs) {
        const value = f(x);
        out.push(value);
        value.free();
    }
    return out;
}

test('seeded samples reproduce all continuous and count models', () => {
    const rng = new SeedRng(42);
    const first = Distribution.normal(f(0), f(1));
    assert.equal(first.sample(rng, 53).compare(first.sample(new SeedRng(42n), 53)), 0);
    const other = rng.clone();
    const laws = [
        first, Distribution.uniform(f(1), f(2)), Distribution.exponential(f(2)),
        Distribution.studentT(f(3)), Distribution.chiSquared(f(5)),
        Distribution.fisherF(f(3), f(4)), Distribution.gamma(f(2), f(1)),
        Distribution.beta(f(2), f(3)), Distribution.weibull(f(2), f(1)),
        Distribution.logNormal(f(1), f(2)), Distribution.cauchy(f(0), f(1)),
        Distribution.logistic(f(1), f(1)), Distribution.pareto(f(2), f(3)),
    ];
    for (const law of laws) {
        const x = law.sample(rng, 80);
        assert.equal(x.precision, 80);
        assert.equal(x.compare(law.sample(other, 80)), 0);
    }
    for (const law of [
        DiscreteDistribution.binomial(15, f(0.25)), DiscreteDistribution.poisson(f(2)),
        DiscreteDistribution.negativeBinomial(f(2), f(0.75)),
        DiscreteDistribution.geometric(f(0.5)), DiscreteDistribution.hypergeometric(10, 5, 4),
    ]) {
        const k = law.sample(rng, 96);
        assert.equal(typeof k, 'bigint');
        assert.equal(k, law.sample(other, 96));
    }
    const multi = Multinomial.fromWeights(20, vector(1, 0, 2));
    const draws = multi.sample(rng, 96);
    assert.deepEqual(draws, multi.sample(other, 96));
    assert.ok(draws instanceof BigUint64Array);
    assert.equal(draws[1], 0n);
    assert.equal(draws[0] + draws[2], 20n);
    assert.throws(() => first.sample(rng, 0));
    assert.throws(() => multi.sample(rng, 1.25));
    for (const bad of [-1n, 1n << 64n, -2, 2.5, NaN, 2 ** 53, '42']) {
        assert.throws(() => new SeedRng(bad));
    }
    const high = new SeedRng((1n << 64n) - 1n);
    assert.equal(first.sample(high.clone(), 96).compare(first.sample(high, 96)), 0);
});

test('streaming returns independent, mergeable summaries', () => {
    const empty = new StreamingStats(100);
    assert.throws(() => empty.mean());
    assert.throws(() => empty.min());
    const left = empty.push(f(1));
    const right = empty.push(f(3));
    const both = left.merge(right);
    assert.equal(empty.count, 0n);
    assert.equal(left.count, 1n);
    assert.equal(both.count, 2n);
    assert.equal(both.min().toNumber(), 1);
    assert.equal(both.max().toNumber(), 3);
    assert.equal(both.mean().toNumber(), 2);
    assert.equal(both.mean().precision, 100);
    assert.equal(both.variance().toNumber(), 1);
    assert.equal(both.sampleVariance().toNumber(), 2);
    assert.equal(both.stdDev().toNumber(), 1);
    assert.equal(both.sampleStdDev().toNumber(), Math.sqrt(2));
    assert.throws(() => left.sampleVariance());
    assert.throws(() => left.merge(new StreamingStats(53)));
    const pairs = new StreamingCovariance(80);
    const summary = pairs.push(f(1), f(5)).merge(pairs.push(f(3), f(1)));
    assert.equal(summary.count, 2n);
    assert.equal(summary.correlation().toNumber(), -1);
    assert.equal(summary.covariance().toNumber(), -2);
    assert.equal(summary.sampleCovariance().toNumber(), -4);
    const x = summary.x, y = summary.y;
    summary.free();
    assert.equal(x.mean().toNumber(), 2);
    assert.equal(y.mean().toNumber(), 3);
});

test('linear regression and confidence limits own their data', () => {
    const x = vector(1, 2, 3);
    const y = vector(3, 5, 7);
    const model = linearRegression(x, y, 96);
    assert.throws(() => linearRegression(y, vector(1, 2), 96));
    assert.throws(() => linearRegression(vector(3, 3, 3), y, 96));
    const stream = new SeedRng(13);
    const level = f(0.95);
    for (const n of [1, 2.5, 2 ** 32]) {
        assert.throws(() => bootstrapMeanInterval(x, level, n, stream, 96));
    }
    const ci = bootstrapMeanInterval(x, level, 512, stream, 96);
    x.free();
    y.free();
    assert.equal(model.intercept.toNumber(), 1);
    assert.equal(model.slope.toNumber(), 2);
    assert.equal(model.rSquared.toNumber(), 1);
    assert.equal(model.residualSumSquares.toNumber(), 0);
    assert.equal(model.predict(f(4), 96).toNumber(), 9);
    assert.equal(ci.lower.toNumber(), 1);
    assert.equal(ci.upper.toNumber(), 3);
});
