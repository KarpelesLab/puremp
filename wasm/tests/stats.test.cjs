'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const {
    Float, FloatVector, Empirical, Rational, Distribution, DiscreteDistribution, Multinomial, SeedRng,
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

function number(x) {
    const result = x.toNumber();
    x.free();
    return result;
}

function numbers(xs) {
    const result = Array.from({length: xs.length}, (_, i) => number(xs.get(i)));
    xs.free();
    return result;
}

test('one-rounding scalar functions and empirical quantile defaults', () => {
    const a = f(1), b = f(9), q = f(0.5), rat = new Rational('9/4');
    assert.equal(number(a.lerp(b, q)), 5);
    assert.equal(number(a.midpoint(b)), 5);
    assert.equal(number(b.sqrtRatio(a)), 3);
    assert.equal(number(Float.sqrtRational(rat, 100)), 1.5);
    const xs = vector(1, 5, 1, 9), qs = vector(0.5, 0.25, 1);
    assert.deepEqual(numbers(xs.quantiles(qs, 96)), [3, 1, 9]);
    assert.deepEqual(numbers(xs.rankData(96)), [1.5, 3, 1.5, 4]);
    assert.equal(number(xs.quantile(q, 1, 'linear', 'down')), 2);
    assert.equal(number(xs.quantile(q, 96, 'nearest')), 5);
    assert.throws(() => xs.quantile(q, 96, 'unknown'));
    assert.throws(() => xs.rankData(96, 'unknown'));
    assert.throws(() => xs.quantiles(qs, -1));
    const e = new Empirical(xs);
    xs.free();
    assert.equal(number(e.pmf(a, 96)), 0.5);
    assert.equal(number(e.cdf(a, 96)), 0.5);
    assert.equal(number(e.sf(a, 96)), 0.5);
    assert.equal(number(e.quantile(q, 96)), 1);
    assert.equal(number(e.quantile(q, 96, 'linear')), 3);
    assert.equal(number(e.isf(q, 96)), 1);
    assert.deepEqual(numbers(e.quantiles(qs, 96)), [1, 1, 9]);
    assert.deepEqual(numbers(e.values()), [1, 1, 5, 9]);
    assert.equal(number(e.median(96)), 3);
    assert.equal(number(e.interquartileRange(96)), 5);
    assert.equal(number(e.medianAbsoluteDeviation(96)), 2);
    assert.equal(number(e.trimmedMean(1, 96)), 3);
    assert.throws(() => e.trimmedMean(1.5, 96));
    assert.throws(() => e.trimmedMean(2, 96));
    assert.throws(() => e.isf(b, 96));
    const summary = e.fiveNumberSummary(96);
    for (const value of [a, b, q, rat, e, qs]) value.free();
    assert.deepEqual(numbers(summary), [1, 1, 3, 6, 9]);
});

test('tie-aware rank associations and independently owned BigInt counts', () => {
    const x = vector(1, 1, 2, 3), y = vector(4, 4, 2, 1), z = vector(1);
    assert.throws(() => x.kendallCounts(z));
    assert.equal(number(x.spearmanCorrelation(y, 80)), -1);
    assert.equal(number(x.kendallTauB(y, 80)), -1);
    const counts = x.kendallCounts(y);
    x.free();
    y.free();
    z.free();
    assert.deepEqual([counts.concordant, counts.discordant, counts.tiedX, counts.tiedY,
                      counts.tiedBoth], [0n, 5n, 0n, 0n, 1n]);
    assert.equal(number(counts.tauA(2)), -0.75);
    assert.equal(number(counts.tauB(80)), -1);
    assert.equal(number(counts.gamma(80)), -1);
    counts.free();
});
