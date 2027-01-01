'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { Int, Rational, Float, FloatVector, FloatMatrix, Distribution, DiscreteDistribution, version } = require('..');
const { IntVector, IntMatrix, CvpPlan } = require('..');

const z = value => new Int(String(value));
const q = value => new Rational(String(value));
const f = (value, bits = 180) => new Float(String(value), bits);

test('signed multi-limb integer arithmetic agrees with BigInt', () => {
    assert.match(version(), /^\d+\.\d+\.\d+/);
    for (const sign of [-1n, 1n]) {
        const a = sign * ((1n << 500n) + 917374011n);
        const b = (1n << 170n) - 336n;
        const x = z(a), y = z(b);
        assert.equal(x.bitLength, 501);
        assert.equal(x.add(y).toString(), String(a + b));
        assert.equal(x.sub(y).toString(), String(a - b));
        assert.equal(x.mul(y).toString(), String(a * b));
        assert.equal(x.div(y).toString(), String(a / b));
        assert.equal(x.rem(y).toString(), String(a % b));
        assert.equal(x.mod(y).toString(), String((a % b + b) % b));
        assert.equal(x.toString(16), a.toString(16));
        for (const base of [2, 10, 16, 36, 62]) {
            assert.equal(Int.fromRadix(x.toString(base), base).compare(x), 0);
        }
        const product = x.mul(x);
        x.free();
        assert.equal(product.isqrt().toString(), String(a * sign));
        product.free();
    }
});

test('integer powers and modular arithmetic', () => {
    assert.equal(z(3).pow(100).toString(), String(3n ** 100n));
    assert.equal(z(-42).gcd(z(12)).toString(), '6');
    assert.equal(z(-42).lcm(z(12)).toString(), '84');
    assert.equal(z(3).modInverse(z(11)).toString(), '4');
    assert.equal(z(3).modPow(z(-2), z(11)).toString(), '5');
    assert.equal(z(5).modPow(z(999), z(1009)).toString(), String(5n ** 999n % 1009n));
    assert.equal(z(1009).isProbablePrime(), true);
    assert.equal(z(1001).isProbablePrime(), false);
    assert.equal(z(7).toRational().toString(), '7');
});

test('fractions reduce, retain sign and round ties', () => {
    const x = Rational.fromInts(z(300), z(-450));
    assert.equal(x.toString(), '-2/3');
    assert.equal(x.numerator.toString(), '-2');
    assert.equal(x.denominator.toString(), '3');
    assert.equal(x.add(q('1/6')).toString(), '-1/2');
    assert.equal(x.sub(q('.25')).toString(), '-11/12');
    assert.equal(x.mul(q('1.5')).toString(), '-1');
    assert.equal(x.div(q('-2')).toString(), '1/3');
    assert.equal(x.square().toString(), '4/9');
    assert.equal(q('0').square().toString(), '0');
    const wide = q(((1n << 256n) + 1n) + '/7');
    assert.equal(wide.square().compare(wide.mul(wide)), 0);
    assert.equal(x.reciprocal().toString(), '-3/2');
    assert.equal(x.pow(-3).toString(), '-27/8');
    assert.equal(q('1.25e-2').toString(), '1/80');
    assert.equal(q('-1/8').toFixed(2), '-0.13');
    assert.equal(q('5/2').round().toString(), '2');
    assert.equal(q('-7/2').round().toString(), '-4');
    assert.equal(x.floor().toString(), '-1');
    assert.equal(x.ceil().toString(), '0');
    assert.equal(x.trunc().toString(), '0');
});

test('binary precision and round trips beyond native number precision', () => {
    const n = (1n << 140n) + 1n;
    const x = z(n).toFloat(150);
    assert.equal(x.toRational().toString(), String(n));
    assert.equal(x.sub(f(1, 10)).precision, 150);
    assert.equal(x.add(f(1), 220).precision, 220);
    assert.equal(q('1/3').toFloat(200).toFixed(50), '0.' + '3'.repeat(50));
    assert.equal(f('1e-200').toNumber(), 1e-200);
    assert.equal(Float.fromNumber(0.1, 100).toRational().toString(), '3602879701896397/36028797018963968');
    assert.equal(f('0.1', 100).toRational().compare(Float.fromNumber(0.1, 100).toRational()), -1);
    assert.equal(f('-0').toString(), '-0');
    for (const value of [f('3/7', 1), f('-11/3', 130), f('1e-1800'), f('9e2000'), Float.pi(1200)]) {
        assert.equal(f(value.toString(), value.precision).compare(value), 0);
    }
});

test('rounding modes and single-rounding FMA', () => {
    const x = f('1.25', 3);
    assert.equal(x.round(2).toNumber(), 1);
    assert.equal(x.round(2, 'up').toNumber(), 1.5);
    assert.equal(x.neg().round(2, 'down').toNumber(), -1.5);
    assert.equal(x.neg().round(2, 'zero').toNumber(), -1);
    assert.equal(x.round(2, 'away').toNumber(), 1.5);
    const y = f('-1.5', 3);
    assert.equal(x.mul(x).add(y).toNumber(), 0);
    assert.equal(x.fma(x, y).toNumber(), 0.0625);
});

test('single-rounding powers with exact signed integer and rational exponents', () => {
    const a = f(-8, 80);
    assert.equal(a.powi(-2).precision, 80);
    assert.equal(a.powi(-2).toRational().toString(), '1/64');
    assert.equal(a.powRatio(-4n, 6).toRational().toString(), '1/4');
    assert.equal(a.powRatio(1, 3).toNumber(), -2);
    assert.equal(f(0).powi(0).toNumber(), 1);
    assert.equal(f('-0').powRatio(1, 3).toString(), '-0');
    assert.equal(f(-1).powi(Number.MAX_SAFE_INTEGER).toNumber(), -1);
    assert.equal(f(-1).powi(-(1n << 63n)).toNumber(), 1);
    assert.equal(f(-1).powRatio((1n << 63n) - 1n, 3).toNumber(), -1);
    assert.equal(f(2).powRatio(2 ** 32 - 1, 2 ** 32 - 1).toNumber(), 2);
    // mpmath, 75 decimal digits before rounding.
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const p = 117;
        const expected = text => new Float(text, p, mode);
        assert.equal(f(7).powi(-5n, p, mode).compare(
            expected('0.00005949901826619860772297257095257928244183970964479086095')), 0);
        assert.equal(f(-7).powRatio(5, 3, p, mode).compare(
            expected('-25.61513997016080062066651317083585784440972568190326823')), 0);
        assert.equal(f(2).powRatio(1n, 4294967295, p, mode).compare(
            expected('1.000000000161385904247235345169554293607816266011942895')), 0);
    }
});

test('power exponents reject conversion loss, invalid roots and output overflow', () => {
    const x = f(2);
    for (const n of [NaN, Infinity, 2 ** 53, 0.5, -(2 ** 53), '2', false,
                     1n << 63n, -(1n << 63n) - 1n, 1n << 200n]) {
        assert.throws(() => x.powi(n), /safe integer|64-bit BigInt/);
        assert.throws(() => x.powRatio(n, 3), /safe integer|64-bit BigInt/);
    }
    for (const d of [0, -1, 0.5, 2 ** 32, NaN, Infinity]) {
        assert.throws(() => x.powRatio(1, d), /integer/);
    }
    assert.throws(() => f(-2).powRatio(2, 4), /domain/);
    assert.throws(() => f(0).powi(-1), /domain/);
    assert.throws(() => x.powi(2 ** 25), /exponent/);
    assert.throws(() => x.powRatio(2, 3, 0), /precision/);
    assert.throws(() => x.powi(2n, 80, 'other'), /rounding/);
});

test('checked constants, elementary and special functions', () => {
    assert.equal(Float.pi(200).toFixed(48), '3.141592653589793238462643383279502884197169399375');
    assert.equal(f(2).sqrt().toFixed(42), '1.414213562373095048801688724209698078569672');
    assert.equal(f(2).ln().compare(Float.ln2(180)), 0);
    assert.equal(f(1).exp().compare(Float.e(180)), 0);
    assert.equal(f(8).log2().toNumber(), 3);
    assert.equal(f(4).exp2().toNumber(), 16);
    assert.equal(f(81).pow(f('0.25')).toNumber(), 3);
    assert.equal(f(3).hypot(f(4)).toNumber(), 5);
    assert.equal(f('0.5').sinpi().toNumber(), 1);
    assert.equal(f(1).cospi().toNumber(), -1);
    assert.equal(f(1).atan2(f(1)).compare(Float.pi(180).div(f(4))), 0);
    assert.equal(f('1e-200').expm1().log1p().compare(f('1e-200')), 0);
    const tiny = f('1e-600', 96);
    assert.equal(tiny.exp2m1(180).log2p1(96).compare(tiny), 0);
    assert.equal(tiny.exp10m1(180).log10p1(96).compare(tiny), 0);
    assert.equal(f(0).sinc().toNumber(), 1);
    assert.equal(f(3).sincpi().toNumber(), 0);
    assert.throws(() => f(-1).log10p1());
    const x = f(1, 96).ldexp(-2000);
    const leading = f(-1, 96).ldexp(-4001);
    assert.equal(x.cosm1().compare(leading), 0);
    assert.equal(x.log1pmx().compare(leading), 0);
    assert.equal(x.expm1mx().compare(leading.neg()), 0);
    assert.equal(x.exprel(3, 'up').toNumber(), 1.25);
    assert.equal(f(0).exprel().toNumber(), 1);
    assert.equal(f(1).cospiM1().toNumber(), -2);
    assert.equal(f(0).sigmoid().toNumber(), 0.5);
    assert.equal(f(0.5).logit().toNumber(), 0);
    assert.equal(f(1000).logSigmoid().compare(f(-1000).softplus().neg()), 0);
    assert.equal(f(1000).logSigmoid().compare(f(0)), -1);
    assert.throws(() => f(1).logit());
    assert.throws(() => f(0).logit());
    assert.throws(() => f(-1).log1pmx());
    assert.equal(Float.eulerGamma(96).toFixed(8), '0.57721566');
    assert.equal(Float.catalan(96).toFixed(8), '0.91596559');
    assert.equal(f(0).zeta().toNumber(), -0.5);
    assert.equal(f(6).gamma().toNumber(), 120);
    assert.equal(f(6).lnGamma().compare(f(120).ln()), 0);
    assert.equal(f(1).erf().toFixed(20), '0.84270079294971486934');
    assert.equal(f(1).erfc().toFixed(20), '0.15729920705028513066');
    for (const op of ['sin','cos','tan','asin','acos','atan','sinh','cosh','tanh','asinh','acosh','atanh']) {
        const x = op === 'acosh' ? 2 : 0.25;
        assert.ok(Math.abs(f(x)[op]().toNumber() - Math[op](x)) < 1e-15, op);
    }
});

test('invalid inputs throw JS errors and the module remains usable', () => {
    const x = f(3);
    const cases = [
        () => z('broken'), () => z(1).div(z(0)), () => z(-2).isqrt(),
        () => z(1).mod(z(0)), () => z(3).modPow(z(-1), z(6)),
        () => z(1).modInverse(z(0)), () => z(2).pow(2 ** 32),
        () => z(2).pow(-1), () => z(3).toString(1), () => Int.fromRadix('1', 63),
        () => q('1/0'), () => q('0').pow(-1), () => q('1e999999999'),
        () => Rational.fromInts(z(1), z(0)), () => q(1).div(q(0)),
        () => q(1).toFixed(-1), () => f('nan'), () => Float.fromNumber(Infinity, 64),
        () => f(1, 0), () => f(1, 2.25), () => x.sqrt(NaN),
        () => x.add(x, 2 ** 32 + 32), () => x.round(10, 'wrong'),
        () => f(-1).sqrt(), () => x.div(f(0)), () => f(0).ln(),
        () => x.asin(), () => f('1e10').exp()
    ];
    for (const bad of cases) {
        assert.throws(bad, e => e instanceof Error && !(e instanceof WebAssembly.RuntimeError));
        assert.equal(x.mul(x).toNumber(), 9);
    }
});

test('fixed precision expressions and special functions', () => {
    assert.equal(Float.eval('sqrt(2)^2 + sinpi(0.5)', 160).toFixed(30), f(3).toFixed(30));
    assert.throws(() => Float.eval('sqrt(-2)', 120));
    assert.equal(f(-1).riemannZeta().toNumber(), -1/12);
    assert.equal(f('0.5').polylog(-3).toNumber(), 26);
    assert.equal(f(0).besselJ(0).toNumber(), 1);
    assert.throws(() => f(0).besselI(0.5));
    assert.equal(f(1).regularizedBeta(f(2), f('0.5')).toNumber(), 0.75);
    assert.equal(f(1).erfcInv().toNumber(), 0);
    assert.throws(() => f(2).polygamma(-1));
});

test('distributions evaluate tiny tails without passing through Number', () => {
    const d = Distribution.chiSquared(f(2));
    const q = f('1e-400');
    assert.equal(d.sf(d.isf(q, 160), 100).toFixed(420), q.toFixed(420));
    assert.equal(Distribution.studentT(f(1)).cdf(f(-1), 90).toNumber(), 0.25);
    assert.equal(Distribution.fisherF(f(2),f(2)).sf(f(3), 90).toNumber(), 0.25);
    assert.equal(Distribution.normal(f(0), f(1)).cdf(f(0), 80).toNumber(), 0.5);
    assert.throws(() => Distribution.normal(f(1), f(0)));
});

test('directed rounding for conversions, arithmetic and constants', () => {
    assert.equal(new Float('-1.25', 2, 'down').toNumber(), -1.5);
    assert.equal(Float.fromNumber(1.25, 2, 'up').toNumber(), 1.5);
    assert.equal(z(5).toFloat(2, 'up').toNumber(), 6);
    assert.equal(q('5/4').toFloat(2, 'away').toNumber(), 1.5);
    assert.equal(f('9007199254740993').toNumber('up'), 9007199254740994);
    assert.equal(f('9007199254740993').toNumber('down'), 9007199254740992);
    const a = f(1, 2), b = f('0.25', 2);
    assert.equal(a.add(b, undefined, 'up').toNumber(), 1.5);
    assert.equal(a.sub(f('1/8'), 2, 'zero').toNumber(), 0.75);
    assert.equal(a.mul(f('-1.25'), 2, 'away').toNumber(), -1.5);
    assert.equal(a.div(f(3), 2, 'down').toNumber(), 0.25);
    assert.equal(a.fma(a, b, 2, 'up').toNumber(), 1.5);
    assert.equal(Float.eval('1/3', 2, 'up').toNumber(), 0.375);
    assert.equal(Float.pi(2, 'up').toNumber(), 4);
    assert.equal(f(2).sqrt(2, 'down').toNumber(), 1);
    assert.throws(() => new Float('-0', 20, 'invalid'), /rounding mode/);
    assert.throws(() => a.add(b, 20, 'invalid'), /rounding mode/);
    assert.throws(() => a.toNumber('invalid'), /rounding mode/);
});

test('real roots, base ten, mean and single-rounding reductions', () => {
    assert.equal(f(-27).cbrt().toNumber(), -3);
    assert.equal(f(-32).rootn(5).toNumber(), -2);
    assert.equal(f(2).rootn(3, 2, 'up').toNumber(), 1.5);
    assert.equal(f(16).recipSqrt().toNumber(), 0.25);
    assert.equal(f(1000).log10().toNumber(), 3);
    assert.equal(f(4).exp10().toNumber(), 10000);
    assert.equal(f(1).agm(f(2)).toFixed(18), '1.456791031046906869');
    for (const n of [0, -1, 1.5, Infinity, NaN, 2 ** 32 + 1]) {
        assert.throws(() => f(2).rootn(n), /root index/);
    }
    assert.throws(() => f(-2).rootn(2), /domain/);
    assert.throws(() => f(0).recipSqrt());
    const x = new FloatVector(), y = new FloatVector();
    assert.equal(x.sum(32).toNumber(), 0);
    for (const value of ['1e100', '1.25', '-1e100']) {
        const item = f(value);
        x.push(item);
        item.free();
    }
    assert.equal(x.length, 3);
    assert.equal(x.sum(2, 'up').toNumber(), 1.5);
    assert.throws(() => x.dot(y, 8));
    const a = f(1);
    y.push(a);
    y.push(f(2));
    y.push(a);
    assert.equal(x.dot(y, 3).toNumber(), 2.5);
    assert.equal(x.dot(y, 2, 'down').toNumber(), 2);
    assert.equal(x.dot(y, 2, 'up').toNumber(), 3);
    assert.equal(a.toNumber(), 1);
    x.free();
    y.free();
});

test('elliptic integrals, Jacobi functions, real integrals and Lambert branches', () => {
    const m = f(0.5, 72), n = f(0.25, 64), u = f(0.75, 80);
    assert.equal(m.incompleteEllipticPi(n, u).precision, 80);
    // Reference values computed at 40 decimal digits using mpmath.
    for (const [x, method, args, ref] of [
        [m, 'ellipticK', [], '1.85407467730137191843385034719526'],
        [m, 'ellipticE', [], '1.35064388104767550252017473533872'],
        [m, 'ellipticPi', [n], '2.1676193607665559599061575715384'],
        [m, 'ellipticF', [u], '0.78538184163930841504069523120244'],
        [m, 'incompleteEllipticE', [u], '0.71735071607716661660415925895161'],
        [m, 'incompleteEllipticPi', [n, u], '0.82212327500317864287425770538829'],
        [m, 'jacobiSn', [u], '0.65851474412999668079184151472401'],
        [m, 'jacobiCn', [u], '0.75256782535755872031220186685345'],
        [m, 'jacobiDn', [u], '0.88497410463905806932553248087156'],
        [f(1), 'ei', [], '1.89511781635593675546652093433163'],
        [f(1), 'e1', [], '0.21938393439552027367716377546012'],
        [f(1), 'si', [], '0.946083070367183014941353313823179658'],
        [f(1), 'ci', [], '0.33740392290096813466264620388915077'],
        [f(1), 'cin', [], '0.239811742000564725943865886193251661'],
        [f(1), 'shi', [], '1.05725087537572851457184235489587796'],
        [f(1), 'chi', [], '0.83786694098020824089467857943575631'],
        [f(1), 'fresnelC', [], '0.77989340037682282947420641365269'],
        [f(1), 'fresnelS', [], '0.43825914739035476607675669662515'],
        [n.neg(), 'lambertW', [], '-0.35740295618138890306881110405590'],
        [n.neg(), 'lambertWm1', [], '-2.15329236411034964916909915009298']
    ]) {
        for (const mode of ['down', 'up']) {
            assert.equal(x[method](...args, 64, mode).compare(new Float(ref, 64, mode)), 0, method);
        }
    }
    assert.throws(() => f(1).ellipticK(), /domain/);
    assert.throws(() => f(1).lambertWm1(), /domain/);
});

test('gamma and beta inverse tails operate on Float probabilities', () => {
    const a = f(2, 80), b = f(3, 80), p = f(0.125, 80);
    for (const [method, args] of [
        ['gammaP', []], ['gammaQ', []],
        ['regularizedBeta', [b]], ['regularizedBetaComplement', [b]]
    ]) {
        const inverse = a[method + 'Inv'](...args, p, 96, 'up');
        assert.equal(a[method](...args, inverse, 64).compare(p), 0);
    }
    const tiny = f('1e-400', 64);
    const x = f(1, 64).gammaQInv(tiny, 112);
    assert.equal(f(1).gammaQ(x, 64).compare(tiny), 0);
});

test('certified distribution probabilities and inverse tails', () => {
    const x = f(1, 64), p = f(0.125, 64);
    const exp = Distribution.exponential(x);
    assert.equal(exp.cdf(x, 3, 'up').toNumber(), 0.75);
    assert.equal(exp.cdf(x, 3, 'down').toNumber(), 0.625);
    assert.equal(exp.pdf(f(0), 64).toNumber(), 1);
    assert.throws(() => exp.sf(x, 32, 'invalid'), /rounding mode/);
    assert.throws(() => exp.isf(f(0), 32, 'down'));
    const uniform = Distribution.uniform(f(-2), f(3));
    assert.equal(uniform.isf(p, 32).toNumber(), 2.375);
    assert.throws(() => Distribution.uniform(x, x), /domain/);
    assert.throws(() => Distribution.exponential(f(0)), /domain/);
    for (const law of [
        exp, uniform, Distribution.normal(f(0), x), Distribution.chiSquared(f(2)),
        Distribution.studentT(x), Distribution.fisherF(f(2), f(2))
    ]) {
        assert.ok(law.pdf(x, 32, 'down').toNumber() > 0);
        assert.equal(law.cdf(law.quantile(p, 56, 'up'), 32, 'nearest').compare(p), 0);
        assert.equal(law.sf(law.isf(p, 56, 'down'), 32, 'nearest').compare(p), 0);
        law.free();
    }
});

function matrix(rows, cols, data) {
    const v = new FloatVector();
    for (const value of data) {
        const x = f(value);
        v.push(x);
        x.free();
    }
    try {
        return new FloatMatrix(rows, cols, v);
    } finally {
        v.free();
    }
}

test('matrix arithmetic rounds exact dot products and validates shapes', () => {
    const a = matrix(2, 2, [2, 1, 4, 3]);
    const b = matrix(2, 2, [1, 0, 1, 1]);
    assert.equal(a.add(b, 1, 'zero').get(0, 0).toNumber(), 2);
    assert.equal(a.matmul(b, 1, 'up').get(0, 0).toNumber(), 4);
    assert.equal(a.sub(b).transpose().get(0, 1).toNumber(), 3);
    const x = matrix(1, 3, ['1e100', 1, '-1e100']);
    const y = matrix(3, 1, [1, 1, 1]);
    const z = x.matmul(y, 3);
    assert.equal(z.get(0, 0).toNumber(), 1);
    assert.deepEqual([z.rows, z.cols, z.precision], [1, 1, 3]);
    assert.throws(() => matrix(2, 1, [0]));
    assert.throws(() => matrix(2 ** 32, 0, []));
    assert.throws(() => a.matmul(y));
    assert.throws(() => a.get(-1, 0));
    assert.throws(() => x.get(0, 0.5));
    assert.throws(() => z.get(1, 0));
    assert.throws(() => matrix(1 << 20, 0, []).matmul(matrix(0, 10, [])));
    for (const obj of [a, b, x, y, z]) obj.free();
});

test('thin factors, complex eigenpairs, and verified solve have independent lifetimes', () => {
    const a = matrix(2, 2, [3, 0, 0, 4]);
    const b = matrix(2, 1, [6, 12]);
    const { q, r } = a.qr();
    const svd = a.svd();
    const { u, singularValues, vt } = svd;
    const refined = a.solveRefined(b, 96, 3);
    assert.equal(refined.iterations, 0);
    const { solution, residualBound, errorBound } = refined;
    for (const obj of [a, b, svd, refined]) obj.free();
    assert.equal(q.matmul(r).get(0, 0).toNumber(), 3);
    assert.equal(singularValues.get(0).toNumber(), 4);
    assert.equal(singularValues.get(1).toNumber(), 3);
    assert.equal(u.rows, 2);
    assert.equal(vt.cols, 2);
    assert.throws(() => singularValues.get(2));
    assert.equal(solution.get(1, 0).toNumber(), 3);
    assert.equal(residualBound.toNumber(), 0);
    assert.equal(errorBound.toNumber(), 0);
    const eigen = matrix(2, 2, [0, -1, 1, 0]).eigen();
    const value = eigen.value(0);
    const entry = eigen.vector(0, 0);
    assert.throws(() => eigen.vector(0, 2));
    eigen.free();
    assert.equal(Math.abs(value.imag.toNumber()), 1);
    assert.equal(value.real.toNumber(), 0);
    assert.equal(Math.hypot(entry.real.toNumber(), entry.imag.toNumber()), Math.SQRT1_2);
    for (const obj of [q, r, u, vt, singularValues, solution, residualBound, errorBound, value, entry]) {
        obj.free();
    }
});

test('singular values and multiple least-squares fits share matrix conventions', () => {
    const a = matrix(1, 2, [1, 1]);
    const b = matrix(1, 2, [6, 12]);
    const zero = f(0), lambda = f(2, 192), negative = f(-1);
    const values = a.singularValues(112, 0);
    const plain = a.leastSquares(b);
    const unpenalized = a.ridgeLeastSquares(b, zero, 100);
    const ridge = a.ridgeLeastSquares(b, lambda);
    assert.deepEqual([ridge.rows, ridge.cols, ridge.precision], [2, 2, 192]);
    assert.equal(unpenalized.precision, 100);
    const bad = matrix(2, 2, [1, 1, 2, 1]);
    assert.throws(() => bad.singularValues(96, 0));
    assert.throws(() => bad.ridgeLeastSquares(bad, lambda, 96, 0));
    assert.throws(() => bad.leastSquares(b));
    assert.throws(() => a.ridgeLeastSquares(bad, lambda));
    assert.throws(() => a.ridgeLeastSquares(b, negative));
    assert.throws(() => a.ridgeLeastSquares(b, lambda, 64, -1));
    assert.throws(() => a.singularValues(0));
    const empty = matrix(0, 1025, []);
    assert.throws(() => empty.leastSquares(empty));
    assert.throws(() => empty.ridgeLeastSquares(empty, lambda));
    const noColumns = matrix(1, 0, []);
    const emptyFit = a.ridgeLeastSquares(noColumns, lambda);
    assert.deepEqual([emptyFit.rows, emptyFit.cols], [2, 0]);
    for (const obj of [a, b, lambda, negative, zero, bad, empty, noColumns, emptyFit]) obj.free();
    assert.equal(values.length, 1);
    const first = values.get(0);
    assert.equal(first.toNumber(), Math.SQRT2);
    for (const [fit, base] of [[plain, 3], [unpenalized, 3], [ridge, 1]]) {
        for (let i = 0; i < 2; ++i) {
            for (let j = 0; j < 2; ++j) {
                const x = fit.get(i, j);
                assert.equal(x.toNumber(), base * (j + 1));
                x.free();
            }
        }
        fit.free();
    }
    first.free();
    values.free();
});

test('matrix functions obey scalar and Sylvester identities', () => {
    const a = matrix(2, 2, [4, 0, 0, 9]);
    assert.equal(a.sqrt().get(1, 1).toNumber(), 3);
    assert.equal(a.exp().log().get(0, 0).toNumber(), 4);
    assert.equal(a.pow(f('0.5')).get(0, 0).toNumber(), 2);
    assert.equal(a.solveSylvester(a, a.add(a)).get(0, 0).toNumber(), 1);
    assert.throws(() => a.svd(96, -1));
    assert.throws(() => a.solveRefined(a));
    a.free();
});


test('all continuous distributions expose logarithmic tails', () => {
    const zero = f(0), one = f(1), two = f(2);
    for (const d of [
        Distribution.gamma(two, one), Distribution.beta(two, one),
        Distribution.weibull(two, one), Distribution.logNormal(zero, one),
        Distribution.cauchy(zero, one), Distribution.logistic(zero, one),
    ]) {
        const x = f('0.25');
        for (const op of ['pdf', 'cdf', 'sf']) {
            const p = d[op](x, 80, 'nearest');
            const l = d['log' + op](x, 96, 'nearest');
            assert.ok(Math.abs(l.toNumber() - Math.log(p.toNumber())) < 1e-14);
            p.free();
            l.free();
        }
        x.free();
        d.free();
    }
    assert.ok(Distribution.normal(zero, one).logcdf(f(20), 53).toNumber() < 0);
    for (const x of [zero, one, two]) x.free();
});

test('discrete distributions preserve jumps and reject unsafe counts', () => {
    const half = f('0.5');
    const d = DiscreteDistribution.binomial(4, half);
    assert.equal(d.pmf(2, 53).toNumber(), 0.375);
    assert.equal(d.quantile(f('0.6875')), 2n);
    assert.equal(d.isf(f('0.3125')), 2n);
    assert.equal(d.logcdf(1, 96).toNumber(), Math.log(0.3125));
    const g = DiscreteDistribution.negativeBinomial(f(1), half);
    assert.equal(g.isf(f('1/1267650600228229401496703205376')), 99n);
    const p = DiscreteDistribution.poisson(f(2));
    assert.equal(p.logpmf(0, 80).toNumber(), -2);
    assert.ok(Math.abs(p.logsf(1, 80).toNumber() - Math.log1p(-3 * Math.exp(-2))) < 1e-15);
    for (const x of [-1, 1.25, NaN, Infinity, 2 ** 53]) {
        assert.throws(() => d.cdf(x, 53));
        assert.throws(() => DiscreteDistribution.binomial(x, half));
    }
    for (const x of [half, d, g, p]) x.free();
});

test('binary scaling and signed remainders preserve integer parameters', () => {
    const x = f(-12);
    const parts = x.frexp();
    const { fraction, exponent } = parts;
    parts.free();
    assert.equal(fraction.toNumber(), -0.75);
    assert.equal(exponent, 4);
    assert.equal(fraction.ldexp(exponent).compare(x), 0);
    assert.throws(() => fraction.ldexp(0.5));
    const r = f(7).remquo(f(-2));
    assert.equal(r.quotientBits, -4);
    assert.equal(r.remainder.toNumber(), -1);
    assert.equal(f(7).fmod(f(2)).toNumber(), 1);
    assert.equal(f(7).remainder(f(2)).toNumber(), -1);
    for (const obj of [r, fraction, x]) obj.free();
});

test('paired trigonometric integrals preserve order and require positive arguments', () => {
    const x = f(65), zero = f(0);
    for (const [name, sine, cosine] of [['siCi', 'si', 'ci'], ['shiChi', 'shi', 'chi']]) {
        const pair = x[name](97, 'down');
        assert.equal(pair.get(0).compare(x[sine](97, 'down')), 0);
        assert.equal(pair.get(1).compare(x[cosine](97, 'down')), 0);
        assert.throws(() => zero[name](), /domain/);
        pair.free();
    }
    assert.equal(zero.cin().toNumber(), 0);
    x.free();
    zero.free();
});

test('hyperbolic ratios, differences and paired evaluation', () => {
    const x = f(-2), zero = f(0), pair = x.sinhCosh(113);
    assert.equal(pair.get(0).compare(x.sinh(113)), 0);
    assert.equal(pair.get(1).compare(x.cosh(113)), 0);
    for (const op of ['sinhc', 'tanhc', 'asinhc']) {
        assert.equal(zero[op]().toNumber(), 1);
        assert.equal(x[op]().compare(x.neg()[op]()), 0);
    }
    assert.ok(f('1e-80').coshm1().toNumber() > 0);
    for (const obj of [pair, x, zero]) obj.free();
});

test('paired sums and complex arithmetic round once per component', () => {
    const { ComplexValue, ComplexVector } = require('..');
    const objects = [];
    const own = value => { objects.push(value); return value; };
    const z = (a, b, p) => own(new ComplexValue(own(f(a, p)), own(f(b, p))));
    const check = (value, a, b) => {
        own(value);
        assert.deepEqual([own(value.real).toNumber(), own(value.imag).toNumber()], [a, b]);
    };
    const x = z(3, 4, 80), y = z(1, -2, 130), zero = z(0, 0);
    const pair = own(own(x.imag).addSub(own(y.real), 2, 'up'));
    assert.deepEqual([0, 1].map(i => own(pair.get(i)).toNumber()), [6, 3]);
    assert.equal(x.precision, 80);
    assert.equal(own(x.mul(y)).precision, 130);
    check(x.add(y), 4, 2);
    check(x.sub(y), 2, 6);
    check(x.mul(y, 2, 'down'), 8, -2);
    check(x.mul(y, 2, 'up'), 12, -2);
    check(x.div(y), -1, 2);
    check(x.fma(y, z(-11, 2), 2), 0, 0);
    check(x.conj(), 3, -4);
    assert.equal(own(x.abs()).toNumber(), 5);
    assert.throws(() => x.div(zero));
    assert.throws(() => x.mul(y, 0));
    const a = own(new ComplexVector()), b = own(new ComplexVector());
    check(a.sum(80), 0, 0);
    a.push(x);
    assert.throws(() => a.dot(b, 80));
    b.push(y);
    check(a.innerProduct(b, 80), -5, -10);
    check(a.dot(a, 80), -7, 24);
    assert.equal(own(a.norm(80)).toNumber(), 5);
    const copy = own(a.copy());
    a.push(y);
    assert.equal(copy.length, 1);
    check(copy.get(0), 3, 4);
    assert.throws(() => copy.get(1));
    assert.throws(() => a.get(1.5));
    check(a.sum(80), 4, 2);
    assert.equal(own(a.squaredNorm(80)).toNumber(), 30);
    for (const obj of objects) obj.free();
});

test('Fourier plan, periodic operations and linear products', () => {
    const { FftPlan } = require('..');
    const objects = [];
    const own = value => { objects.push(value); return value; };
    const real = (v, i) => own(v.get(i)).toNumber();
    const bin = (v, i) => {
        const z = own(v.get(i));
        return [own(z.real).toNumber(), own(z.imag).toNumber()];
    };
    const check = (v, want) => {
        own(v);
        assert.equal(v.length, want.length);
        want.forEach((n, i) => assert.ok(Math.abs(n - real(v, i)) < 1e-25));
    };
    const x = own(new FloatVector());
    const data = [1, 0, -1, 0];
    for (const v of data) x.push(own(f(v)));
    const plan = own(new FftPlan(4, 128));
    assert.equal(plan.length, 4);
    assert.equal(plan.precision, 128);
    const half = own(plan.rfft(x));
    assert.equal(half.length, 3);
    assert.equal(bin(half, 1)[0], 2);
    check(plan.irfft(half), data);
    check(plan.hilbertTransform(x), [0, 1, 0, -1]);
    const analytic = own(plan.analyticSignal(x));
    assert.equal(bin(analytic, 1)[1], 1);
    const full = own(plan.fft(analytic));
    assert.equal(bin(full, 1)[0], 4);
    assert.equal(bin(own(plan.ifft(full)), 3)[1], -1);
    assert.equal(bin(own(analytic.autocorrelate(128)), 0)[0], 4);
    assert.equal(bin(own(analytic.correlate(analytic, 128)), 3)[0], 4);
    assert.equal(bin(own(analytic.convolve(analytic, 128)), 1)[1], 2);
    check(x.resample(2, 128), [1, -1]);
    check(x.autocorrelate(128), [2, 0, -1, 0]);
    check(x.correlate(x, 128), [0, -1, 0, 2, 0, -1, 0]);
    check(x.convolve(x, 128), [1, 0, -2, 0, 1, 0, 0]);
    for (const [forward, inverse] of [['dct', 'idct'], ['dstI', 'idstI'], ['dstII', 'idstII']]) {
        check(own(x[forward](128))[inverse](128), data);
    }
    for (const n of [-1, 3.5, NaN, 2 ** 21]) {
        assert.throws(() => new FftPlan(n, 128));
        assert.throws(() => x.resample(n, 128));
    }
    assert.throws(() => plan.fft(half));
    assert.throws(() => plan.irfft(analytic));
    assert.throws(() => plan.rfft(own(new FloatVector())));
    for (const obj of objects) obj.free();
});

test('averages require data and round once', () => {
    const v = new FloatVector(), a = f(1), b = f(7);
    for (const name of ['mean', 'meanSquare', 'rootMeanSquare']) {
        assert.throws(() => v[name](80));
    }
    v.push(a);
    v.push(b);
    const values = [v.mean(80), v.meanSquare(80), v.rootMeanSquare(80),
                    v.rootMeanSquare(2, 'down'), v.rootMeanSquare(2, 'up')];
    assert.deepEqual(values.map(x => x.toNumber()), [4, 25, 5, 4, 6]);
    for (const obj of [a, b, v, ...values]) obj.free();
});

test('half turns, stable logarithms, weighted sums and norms', () => {
    const x = f('0.25'), one = f(1);
    const v = x.sinCospi();
    assert.equal(v.get(0).compare(x.sinpi()), 0);
    assert.equal(v.get(1).compare(x.cospi()), 0);
    assert.equal(v.norm(80).toNumber(), 1);
    assert.equal(v.weightedSum(v, 80).toNumber(), 1);
    assert.equal(x.tanpi().toNumber(), 1);
    assert.equal(one.asinpi().toNumber(), 0.5);
    assert.equal(one.acospi().toNumber(), 0);
    assert.equal(one.atanpi().toNumber(), 0.25);
    assert.equal(one.atan2pi(f(-1)).toNumber(), 0.75);
    const u = new FloatVector();
    assert.throws(() => u.logsumexp(80));
    u.push(x);
    u.push(one);
    assert.equal(u.logsumexp(80).compare(x.logaddexp(one, 80)), 0);
    assert.equal(f(0).logsubexp(f(-1), 100).compare(f(-1).log1mexp(100)), 0);
    assert.throws(() => one.logsubexp(one, 80));
    assert.ok(Math.abs(f(-1).log1mexp().toNumber() - Math.log1p(-Math.exp(-1))) < 1e-15);
    for (const obj of [x, one, v, u]) obj.free();
});

test('orthogonal polynomials and hypergeometric identities', () => {
    const x = f('0.5'), z = f(0), a = f(1);
    assert.equal(x.legendre(2).toNumber(), -0.125);
    assert.equal(x.chebyshevT(3).toNumber(), -1);
    assert.equal(x.chebyshevU(2).toNumber(), 0);
    assert.equal(x.hermite(2).toNumber(), -1);
    assert.equal(x.laguerre(1).toNumber(), 0.5);
    assert.equal(z.dawson().toNumber(), 0);
    assert.equal(z.erfcx().toNumber(), 1);
    assert.equal(z.hypergeometric0F1(a).toNumber(), 1);
    assert.equal(x.hypergeometric1F1(a, a).compare(x.exp()), 0);
    assert.equal(x.hypergeometric2F1(a, a, a).toNumber(), 2);
    assert.throws(() => x.hypergeometric0F1(z));
    assert.throws(() => x.hermite(-1));
    for (const obj of [x, z, a]) obj.free();
});

test('scalar integration and ODE solvers preserve handles and callback errors', () => {
    const { integrate, solveIVP } = require('..');
    const a = f(0), b = f(1), tol = f('0.0000000001');
    const seen = [];
    const area = integrate(x => { seen.push(x); return x.mul(x); }, a, b, 140, tol);
    const value = area.value;
    assert.equal(area.evaluations, seen.length);
    assert.ok(area.error.compare(tol) <= 0);
    area.free();
    assert.equal(value.compare(b.div(f(3), 140)), 0);
    assert.ok(seen.every(t => t.toNumber() >= 0));
    const exp = solveIVP((t, y) => y, a, b, b, 90, tol);
    assert.ok(Math.abs(exp.value.toNumber() - Math.E) < 1e-8);
    for (const method of ['bdf2', 'sdirk2']) {
        const answer = solveIVP(() => b, a, b, b, 90, tol, method, () => a);
        assert.equal(answer.value.toNumber(), 2);
    }
    assert.equal(b.toNumber(), 1);
    const error = new Error('stop');
    let calls = 0;
    assert.throws(() => integrate(() => { ++calls; throw error; }, a, b, 90, tol),
        e => e === error);
    assert.equal(calls, 1);
    assert.throws(() => integrate(() => 0, a, b, 90, tol));
    assert.throws(() => solveIVP(() => b, a, b, b, 90, tol, 'bdf2'));
    assert.throws(() => integrate(x => x, a, b, 90, tol, 1.5));
    assert.equal(integrate(x => x, a, b, 90, tol).value.toNumber(), 0.5);
});

function vector(...entries) {
    const out = new FloatVector();
    for (const x of entries) out.push(x);
    return out;
}

test('solveSystem integrates coupled states and copies callback arguments and results', () => {
    const { solveSystem } = require('..');
    const a = f(0), b = f(1), tol = f('0.000000001');
    const initial = vector(a, b);
    const seen = [];
    const result = solveSystem((t, y) => {
        seen.push(y);
        return vector(y.get(1), y.get(0).neg());
    }, a, b, initial, 96, tol);
    assert.equal(result.evaluations, seen.length);
    assert.ok(result.error.compare(tol) <= 0);
    const state = result.value;
    result.value.push(a);
    assert.equal(result.value.length, 2);
    result.free();
    assert.equal(seen[0].get(1).compare(b), 0);
    assert.equal(initial.get(0).compare(a), 0);
    assert.ok(Math.abs(state.get(0).toNumber() - Math.sin(1)) < 1e-8);
    assert.ok(Math.abs(state.get(1).toNumber() - Math.cos(1)) < 1e-8);
    const exact = solveSystem(() => initial, b, a, initial, 160, tol);
    assert.equal(exact.value.get(1).compare(a), 0);
    assert.equal(initial.length, 2);
    const same = solveSystem(() => assert.fail(), a, a, initial, 96, tol);
    assert.equal(same.evaluations, 0);
});

test('solveSystem accepts reusable Jacobian handles and counts derivative pairs', () => {
    const { solveSystem } = require('..');
    const a = f(0), b = f(1), tol = f('0.000000001');
    const initial = vector(b, b), jac = matrix(2, 2, [0, 1, -1, 0]);
    for (const method of ['sdirk2', 'bdf2']) {
        let calls = 0;
        const result = solveSystem((t, y) => vector(y.get(1), t.add(b).sub(y.get(0))),
            a, b, initial, 96, tol, method, () => { ++calls; return jac; });
        assert.equal(result.evaluations, calls);
        assert.equal(result.value.get(0).compare(f(2)), 0);
        assert.equal(result.value.get(1).compare(b), 0);
        assert.equal(jac.get(0, 1).compare(b), 0);
    }
});

test('solveSystem reports bad dimensions, invalid controls and original callback errors', () => {
    const { solveSystem } = require('..');
    const a = f(0), b = f(1), tol = f('0.000000001');
    const initial = vector(a, b);
    const run = (fn, ...args) => solveSystem(fn, a, b, initial, 96, tol, ...args);
    const error = new Error('stop');
    let calls = 0;
    const stop = () => { ++calls; throw error; };
    assert.throws(() => run(stop), e => e === error);
    assert.equal(calls, 1);
    assert.throws(() => run(stop, 'bdf2', stop), e => e === error);
    assert.equal(calls, 2);
    assert.throws(() => run(() => initial, 'sdirk2', stop), e => e === error);
    assert.equal(calls, 3);
    assert.throws(() => run(() => b));
    assert.throws(() => run(() => vector(b)));
    assert.throws(() => run(() => initial, 'bdf2'));
    assert.throws(() => run(() => initial, 'bdf2', () => matrix(1, 1, [0])));
    assert.throws(() => run(() => initial, 'sdirk2', () => initial));
    assert.throws(() => run(() => initial, 'dopri5', undefined, 1.5));
    assert.throws(() => run(() => initial, 'dopri5', undefined, 1));
});

test('generalized series and spherical and Struve functions', () => {
    const v = new FloatVector(), x = f(1, 120);
    assert.equal(x.hypergeometricPFQ(v, v).compare(x.exp()), 0);
    v.push(f(2, 190));
    assert.equal(x.hypergeometricPFQ(v, v).precision, 190);
    assert.equal(x.sphericalBesselJ(0).compare(x.sin()), 0);
    assert.equal(x.sphericalBesselY(0).toNumber(), -Math.cos(1));
    assert.ok(Math.abs(x.sphericalBesselI(0).toNumber() - Math.sinh(1)) < 1e-15);
    assert.ok(Math.abs(x.sphericalBesselK(0).toNumber() - Math.PI / (2 * Math.E)) < 1e-15);
    assert.equal(x.struveH(0).toFixed(8), '0.56865663');
    assert.equal(x.struveL(0).toFixed(8), '0.71024319');
    assert.equal(x.erfi().toFixed(8), '1.65042576');
    for (const n of [-1, 1.5, 65537]) assert.throws(() => x.sphericalBesselJ(n));
});

test('likelihood fits, parameter access and count laws', () => {
    const { Multinomial } = require('..');
    const xs = new FloatVector();
    xs.push(f(1));
    xs.push(f(3));
    const law = Distribution.fitMLE('normal', xs, 100);
    const params = law.parameters();
    law.free();
    assert.equal(params.get(0).toNumber(), 2);
    assert.equal(params.get(1).toNumber(), 1);
    assert.equal(Distribution.fitMLE('pareto', xs, 100).parameters().get(0).toNumber(), 1);
    assert.equal(Distribution.pareto(f(1), f(2)).sf(f(2), 100).toNumber(), 0.25);
    assert.throws(() => Distribution.fitMLE('unknown', xs, 80));
    assert.throws(() => Distribution.fitMLE('normal', new FloatVector(), 80));
    const counts = new BigUint64Array([0n, 2n]);
    const D = DiscreteDistribution;
    assert.equal(D.fitPoisson(counts, 96).parameters().get(0).toNumber(), 1);
    assert.equal(D.fitGeometric(counts, 96).pmf(0, 96).toNumber(), 0.5);
    assert.equal(D.fitBinomial(2, counts, 96).parameters().get(1).toNumber(), 0.5);
    assert.equal(D.fitNegativeBinomial(f(1), counts, 96).parameters().get(1).toNumber(), 0.5);
    assert.equal(D.fitHypergeometric(10, 2, counts).parameters().get(1).toNumber(), 5);
    assert.equal(D.hypergeometric(10, 5, 2).pmf(2, 96).toNumber(), 2/9);
    assert.throws(() => D.fitBinomial(1, counts, 96));
    const m = Multinomial.fitMLE(counts);
    assert.equal(m.trials, 2n);
    assert.equal(m.probabilities(120).get(1).toNumber(), 1);
    assert.equal(m.pmf(counts, 80).toNumber(), 1);
    assert.equal(Multinomial.fromWeights(2, xs).pmf(counts, 96).toNumber(), 0.5625);
});

function intVector(...values) {
    const result = new IntVector();
    for (const n of values) {
        const x = z(n);
        result.push(x);
        x.free();
    }
    return result;
}

function intMatrix(rows, cols, ...values) {
    const data = intVector(...values);
    try {
        return new IntMatrix(rows, cols, data);
    } finally {
        data.free();
    }
}

test('lattice reduction and reusable closest-vector search preserve integer coordinates', () => {
    const basis = intMatrix(3, 2, 3, 0, 3, 5, 0, 10);
    for (const reduced of [basis.lllReduceFp(), basis.bkzReduce(2)]) {
        assert.equal(reduced.rows, 2);
        assert.equal(reduced.cols, 2);
        const x = reduced.get(0, 0);
        reduced.free();
        assert.equal(x.abs().toString(), '3');
    }
    const shortest = basis.shortestVector();
    assert.equal(shortest.length, 2);
    assert.equal(shortest.get(0).abs().toString(), '3');
    assert.equal(shortest.get(1).toString(), '0');
    const target = intVector(4, 8);
    assert.equal(basis.closestVector(target).get(1).toString(), '10');
    const plan = new CvpPlan(basis);
    basis.free();
    assert.equal(plan.closestVector(target).get(0).toString(), '3');
    const huge = 3n << 350n;
    const queries = intMatrix(3, 2, 4, 8, -8, 1, huge + 1n, 17);
    const result = plan.closestVectors(queries);
    plan.free();
    queries.free();
    assert.equal(result.rows, 3);
    assert.equal(result.cols, 2);
    assert.equal(result.get(0, 1).toString(), '10');
    assert.equal(result.get(1, 0).toString(), '-9');
    assert.equal(result.get(2, 0).toString(), String(huge));
    result.free();
});

test('membership and integer coordinates in original and reduced rows', () => {
    function read(obj, ...indices) {
        const v = obj.get(...indices);
        try {
            return BigInt(v.toString());
        } finally {
            v.free();
        }
    }
    function reconstruct(basis, coordinates) {
        assert.equal(coordinates.length, basis.rows);
        const point = Array(basis.cols).fill(0n);
        for (let i = 0; i < basis.rows; i++) {
            const q = read(coordinates, i);
            for (let j = 0; j < basis.cols; j++) point[j] += q * read(basis, i, j);
        }
        return point;
    }
    const basis = intMatrix(3, 3, 6, 0, 0, 9, 0, 0, 1, 7, 0);
    const plan = new CvpPlan(basis);
    const expected = [(3n << 350n) + 2n, 14n, 0n];
    const member = intVector(...expected);
    assert.equal(basis.latticeContains(member), true);
    const original = basis.latticeCoordinates(member);
    assert.deepEqual(reconstruct(basis, original), expected);
    for (const t of [intVector(2, 0, 0), intVector(3, 0, 1)]) {
        assert.equal(basis.latticeContains(t), false);
        assert.equal(basis.latticeCoordinates(t), undefined);
        assert.equal(plan.contains(t), false);
        assert.equal(plan.reducedCoordinates(t), undefined);
        t.free();
    }
    basis.free();
    original.free();
    assert.equal(plan.contains(member), true);
    const coordinates = plan.reducedCoordinates(member);
    const reduced = plan.reducedBasis();
    member.free();
    plan.free();
    assert.equal(reduced.rows, 2);
    assert.deepEqual(reconstruct(reduced, coordinates), expected);
    coordinates.free();
    reduced.free();
});

test('Babai approximation can differ from the exact closest point', () => {
    const basis = intMatrix(2, 2, 4, 0, 2, 4);
    const plan = new CvpPlan(basis);
    const target = intVector(0, 2);
    for (const source of [basis, plan]) {
        const v = source.babaiNearestPlane(target);
        assert.equal(v.get(1).toString(), '4');
        assert.equal(plan.contains(v), true);
        assert.equal(source.closestVector(target).get(1).toString(), '0');
        v.free();
    }
    target.free();
    plan.free();
    basis.free();
});

test('integer lattice dimensions, indices and zero lattices', () => {
    const empty = new IntVector();
    const basis = new IntMatrix(0, 3, empty);
    assert.equal(basis.shortestVector(), undefined);
    assert.equal(basis.lllReduceFp().cols, 3);
    const plan = new CvpPlan(basis);
    assert.equal(plan.reducedBasis().cols, 3);
    const origin = intVector(0, 0, 0);
    assert.equal(plan.contains(origin), true);
    assert.equal(basis.latticeContains(origin), true);
    assert.equal(plan.reducedCoordinates(origin).length, 0);
    assert.equal(basis.latticeCoordinates(origin).length, 0);
    for (const source of [basis, plan]) assert.throws(() => source.babaiNearestPlane(empty));
    assert.throws(() => basis.latticeContains(empty));
    assert.throws(() => basis.latticeCoordinates(empty));
    assert.throws(() => plan.contains(empty));
    assert.throws(() => plan.reducedCoordinates(empty));
    assert.equal(plan.closestVectors(basis).rows, 0);
    assert.throws(() => basis.closestVector(empty));
    assert.throws(() => plan.closestVector(empty));
    assert.throws(() => plan.closestVectors(new IntMatrix(0, 2, empty)));
    assert.throws(() => new IntMatrix(2, 3, empty));
    assert.throws(() => new IntMatrix(0.25, 0, empty));
    assert.throws(() => new IntMatrix(1025, 0, empty).lllReduceFp());
    assert.throws(() => basis.bkzReduce(-1));
    assert.throws(() => basis.bkzReduce(2.5));
    assert.throws(() => basis.get(0, 0));
    const data = new IntVector();
    data.push(z(0));
    const zero = new IntMatrix(1, 1, data);
    assert.equal(zero.shortestVector(), undefined);
    assert.throws(() => zero.get(0, 0.5));
    assert.throws(() => data.get(-1));
    for (let i = 0; i < 2; i++) data.push(z(7));
    assert.equal(plan.closestVector(data).get(2).toString(), '0');
    assert.equal(plan.babaiNearestPlane(data).get(2).toString(), '0');
    assert.equal(basis.babaiNearestPlane(data).get(2).toString(), '0');
});

test('explicit pi series and certified constants in every rounding mode', () => {
    const constants = {
        tau: '6.283185307179586476925286766559',
        sqrtPi: '1.772453850905516027298167483341',
        invPi: '0.318309886183790671537767526745',
        goldenRatio: '1.618033988749894848204586834365',
        apery: '1.202056903159594285399738161511',
        glaisher: '1.282427129100622636875342568869',
        khinchin: '2.685452001065306445309714835481',
    };
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        for (const [name, decimal] of Object.entries(constants)) {
            const x = Float[name](73, mode);
            const expected = new Float(decimal, 73, mode);
            assert.equal(x.precision, 73);
            assert.equal(x.compare(expected), 0, name);
            x.free();
            expected.free();
        }
        const pi = Float.pi(160, mode);
        for (const compute of [Float.piChudnovsky, Float.piMachin]) {
            const x = compute(160, mode);
            assert.equal(x.compare(pi), 0);
            x.free();
        }
        pi.free();
    }
    for (const name of [...Object.keys(constants), 'piChudnovsky', 'piMachin']) {
        assert.throws(() => Float[name](0), /precision/);
        assert.throws(() => Float[name](64, 'unknown'), /rounding/);
    }
    for (const compute of [Float.glaisher, Float.khinchin]) {
        assert.throws(() => compute(32769), /resource limit/);
    }
});

test('pi strings truncate the last digit and preserve zero-prefixed BBP blocks', () => {
    assert.equal(Float.piDigits(0), '3');
    assert.equal(Float.piHexDigits(0), '3');
    assert.equal(Float.piDigits(6), '3.141592');
    assert.equal(Float.piDigits(10000).slice(-32), '56959688159205600101655256375678');
    const hex = Float.piHexDigits(2000);
    assert.equal(hex.slice(0, 26), '3.243f6a8885a308d313198a2e');
    for (const [start, count] of [[0, 0], [12, 12], [32, 24], [128, 25], [1500, 256]]) {
        assert.equal(Float.piHexBlock(start, count), hex.slice(start + 2, start + 2 + count));
    }
    for (const x of [-1, 0.5, NaN, Infinity, 2 ** 32]) {
        for (const compute of [Float.piDigits, Float.piHexDigits]) {
            assert.throws(() => compute(x), /integer/);
        }
        assert.throws(() => Float.piHexBlock(x, 1), /offset/);
        assert.throws(() => Float.piHexBlock(0, x), /count/);
    }
    assert.throws(() => Float.piDigits(1000001), /places/);
    assert.throws(() => Float.piHexDigits(1000001), /places/);
    assert.throws(() => Float.piHexBlock(2 ** 26 + 1, 1), /resource limit/);
    assert.throws(() => Float.piHexBlock(0, 4097), /resource limit/);
});

test('Machin identities require exact winding and checked integer lists', () => {
    const { verifyMachin } = require('..');
    assert.equal(verifyMachin([5, 239], [1, -4, 1]), true);
    assert.equal(verifyMachin([5n, 239], [9, -4n, 1]), false);
    assert.equal(verifyMachin([2, 3], [0, 8, 8]), false);
    assert.equal(verifyMachin([2, 3], [-8, 8, 8]), true);
    assert.equal(verifyMachin([], [0]), true);
    const n = 3000000000n;
    assert.equal(verifyMachin([n, n + 1n, n * n + n + 1n], [0, 1, -1, -1]), true);
    assert.equal(verifyMachin([n, n + 1n, n * n + n + 2n], [0, 1, -1, -1]), false);
    for (const x of [2 ** 53, Infinity, NaN, '5', false, 2.25, 1n << 63n, -(1n << 63n) - 1n]) {
        assert.throws(() => verifyMachin([x], [0, 1]), /integer|BigInt/);
        assert.throws(() => verifyMachin([5], [0, x]), /integer|BigInt/);
    }
    assert.throws(() => verifyMachin([5], [1]), /domain/);
    assert.throws(() => verifyMachin([1], [0, 1]), /domain/);
    assert.throws(() => verifyMachin([], [(1n << 20n) + 1n]), /resource limit/);
});

test('closest fractions own signed error bounds and preserve large denominator inputs', () => {
    const { bestPi, bestRational } = require('..');
    assert.equal(bestPi(7).toString(), '22/7');
    assert.equal(bestPi(112n).toString(), '333/106');
    const limit = z(113);
    const value = bestPi(limit);
    assert.equal(limit.toString(), '113');
    assert.equal(value.toString(), '355/113');
    value.free();
    const result = bestRational('pi', limit);
    limit.free();
    const x = result.value, lower = result.errorLower, upper = result.errorUpper;
    result.free();
    assert.equal(x.toString(), '355/113');
    assert.equal(lower.compare(upper), -1);
    assert.equal(upper.compare(q(0)), -1);
    assert.equal(x.add(lower).compare(Float.pi(180, 'down').toRational()), -1);
    assert.equal(x.add(upper).compare(Float.pi(180, 'up').toRational()), 1);
    for (const v of [x, lower, upper]) v.free();

    const large = (1n << 100n) + 1n;
    const expected = '3295067114621516485591085556500/1048852438223126443433921604719';
    assert.equal(bestPi(large).toString(), expected);
    assert.equal(bestRational('pi_machin', z(large)).value.toString(), expected);
    for (const [name, value] of [['pi_chudnovsky', '355/113'], ['golden_ratio', '377/233'],
        ['khinchin', '572/213'], ['glaisher', '168/131'], ['tau', '710/113'], ['apery', '351/292']]) {
        const r = bestRational(name, 314);
        const fraction = r.value;
        r.free();
        assert.equal(fraction.toString(), value);
        fraction.free();
    }
    for (const n of [0, -1, 0n, -1n, z(-1), 0.25, NaN, 2 ** 53, '17', false, null, 1n << 4096n]) {
        assert.throws(() => bestPi(n), e => e instanceof Error && !(e instanceof WebAssembly.RuntimeError));
    }
    assert.throws(() => bestRational('unknown', 10));
    assert.throws(() => bestRational('sin', 10), /domain/);
});

test('Gaussian and logistic activations and stable categorical gradients', () => {
    assert.equal(f(0).siluDerivative(53).toNumber(), .5);
    assert.equal(f(1).silu(53).toNumber(), f(1).sigmoid(53).toNumber());
    assert.equal(f(1).gelu(53).toNumber(), 0.8413447460685429);
    assert.equal(f(1).geluDerivative(53).toNumber(), 1.0833154705876864);
    assert.equal(f(0).sigmoidDerivative(53).toNumber(), .25);
    assert.ok(f(1000).binaryCrossEntropyWithLogits(f(1), 53).compare(f(0)) > 0);
    assert.throws(() => f(1).binaryCrossEntropyWithLogits(f(2)));
    const x = new FloatVector();
    x.push(f(1000));
    x.push(f(0));
    assert.equal(x.softmax(53).get(0).toNumber(), 1);
    assert.ok(x.logSoftmax(53).get(0).compare(f(0)) < 0);
    const result = x.softmaxCrossEntropyWithGradient(0, 53);
    const g = result.gradient;
    assert.equal(x.softmaxCrossEntropy(0, 53).compare(result.loss), 0);
    result.free();
    assert.ok(g.get(0).compare(f(0)) < 0);
    assert.equal(g.get(0).compare(g.get(1).neg()), 0);
    assert.ok(x.softmaxEntropy(53).compare(f(0)) > 0);
    assert.equal(x.softmaxKlDivergence(x, 53).toNumber(), 0);
    const v = new FloatVector();
    v.push(f(-1));
    v.push(f(0));
    assert.equal(x.logSoftmaxVjp(v, 53).get(0).compare(g.get(0)), 0);
    const h = x.softmaxEntropyWithGradient(53);
    assert.equal(h.loss.compare(x.softmaxEntropy(53)), 0);
    assert.ok(h.gradient.get(0).compare(f(0)) < 0);
    for (const key of ['softmaxJensenShannonDivergence', 'softmaxSquaredHellingerDistance',
                       'softmaxBhattacharyyaDistance', 'softmaxBhattacharyyaCoefficient',
                       'softmaxTriangularDiscrimination', 'softmaxTotalVariationDistance']) {
        const result = x[key + 'WithGradients'](v, 96);
        assert.equal(result.value.compare(v[key](x, 96)), 0);
        assert.equal(x[key](x, 64).toNumber(), key === 'softmaxBhattacharyyaCoefficient' ? 1 : 0);
        const gradient = result.dy;
        result.free();
        assert.equal(gradient.get(0).compare(v[key + 'WithGradients'](x, 96).dx.get(0)), 0);
        gradient.free();
    }
    const d = x.softmaxKlDivergenceWithGradients(v, 53);
    assert.equal(d.value.compare(x.softmaxKlDivergence(v, 53)), 0);
    const dx = d.dx, dy = d.dy;
    d.free();
    assert.ok(dx.get(0).compare(f(0)) > 0);
    assert.ok(dy.get(0).compare(f(0)) < 0);
    v.push(f(3));
    assert.throws(() => x.logSoftmaxVjp(v, 53));
    assert.throws(() => x.softmaxKlDivergenceWithGradients(v, 53));
    assert.throws(() => x.softmaxCrossEntropy(0.5, 53));
    assert.throws(() => x.softmaxCrossEntropy(2, 53));
    assert.throws(() => x.softmax(0));
});

test('sparse predictions, support changes and loss gradients', () => {
    const x = new FloatVector(), v = new FloatVector();
    for (const y of [1, 0, 0]) x.push(f(y));
    for (const y of [0, 1, 0]) v.push(f(y));
    assert.equal(x.sparsemax(80).get(0).toNumber(), 1);
    assert.throws(() => x.sparsemaxJvp(v, 80));
    assert.equal(x.sparsemaxDirectionalDerivative(v, 80).get(0).toNumber(), -.5);
    assert.equal(x.sparsemaxLoss(1, 80).toNumber(), 1);
    assert.equal(x.sparsemaxLossWithGradient(1, 80).gradient.get(1).toNumber(), -1);
    const result = x.entmax15LossWithGradient(0, 80);
    assert.equal(result.loss.compare(x.entmax15Loss(0, 80)), 0);
    const gradient = result.gradient;
    result.free();
    assert.equal(gradient.get(1).compare(x.entmax15(80).get(1)), 0);
    assert.ok(x.entmax15Jvp(v, 80).get(1).toNumber() > 0);
    assert.throws(() => x.entmax15Loss(3, 80));
});

test('normalization and probability Jacobian products', () => {
    const x = new FloatVector(), v = new FloatVector(), same = new FloatVector();
    for (const y of [3, 4]) x.push(f(y));
    for (const y of [1, 0]) v.push(f(y));
    for (const y of [0, 0]) same.push(f(y));
    assert.equal(x.l2Normalize(53).get(0).toNumber(), .6);
    assert.equal(x.cosineSimilarity(v, 53).toNumber(), .6);
    const cos = x.cosineSimilarityWithGradients(v, 53);
    assert.equal(cos.value.toNumber(), .6);
    assert.equal(cos.dx.get(0).toNumber(), .128);
    assert.equal(cos.dy.get(1).toNumber(), .8);
    assert.equal(x.layerNorm(f(0), 53).get(0).toNumber(), -1);
    assert.equal(v.rmsNorm(f(0), 53).get(0).toNumber(), Math.SQRT2);
    assert.equal(x.l2NormalizeJvp(x, 53).norm(53).toNumber(), 0);
    assert.equal(x.layerNormJvp(x, f(0), 53).norm(53).toNumber(), 0);
    assert.equal(x.rmsNormJvp(x, f(0), 53).norm(53).toNumber(), 0);
    assert.equal(same.softmaxJvp(v, 53).get(0).toNumber(), .25);
    const mix = same.softmaxWeightedCrossEntropyWithGradient(x, 53);
    assert.equal(mix.loss.compare(same.softmaxWeightedCrossEntropy(x, 53)), 0);
    assert.equal(mix.gradient.get(0).toNumber(), 1/14);
    assert.throws(() => x.softmaxWeightedCrossEntropy(same, 53));
    assert.equal(same.logSoftmaxJvp(v, 53).get(1).toNumber(), -.5);
    assert.throws(() => same.l2Normalize(53));
    assert.throws(() => x.layerNorm(f(-1), 53));
});

test('masked attention and both differentiation modes', () => {
    const { AttentionMask, AttentionPlan } = require('..');
    const q = matrix(2, 1, [1, 0]), k = matrix(2, 1, [2, 1]), v = matrix(2, 1, [4, 8]);
    const ones = matrix(2, 1, [1, 1]), zero = matrix(2, 1, [0, 0]);
    const causal = AttentionMask.causal(0);
    const visible = AttentionMask.explicit(2, 2, Uint8Array.of(1, 0, 1, 1));
    assert.equal(q.attentionWeights(k, visible, 53).get(0, 1).toNumber(), 0);
    assert.equal(q.attentionWeights(k, AttentionMask.full(), 53).get(0, 0).toNumber(), 0.7310585786300049);
    assert.equal(q.scaledDotProductAttention(k, v, causal, 53).get(1, 0).toNumber(), 6);
    const y = q.scaledDotProductAttentionJvp(k, v, ones, zero, zero, causal, 53);
    const g = q.scaledDotProductAttentionVjp(k, v, ones, visible, 53);
    assert.equal(y.get(1, 0).toNumber(), -1);
    assert.equal(g.queries.get(1, 0).compare(y.get(1, 0)), 0);
    assert.equal(g.keys.get(0, 0).toNumber(), 0);
    const values = g.values;
    g.free();
    assert.equal(values.get(0, 0).toNumber(), 1.5);
    assert.throws(() => AttentionMask.causal(-1));
    assert.throws(() => AttentionMask.explicit(1, 1, Uint8Array.of(2)));
    assert.throws(() => q.attentionWeights(k, AttentionMask.explicit(2, 2, new Uint8Array(4)), 53));
    const plan = new AttentionPlan(k, v);
    k.free();
    v.free();
    assert.equal(plan.weights(q, visible, 64).get(0, 1).toNumber(), 0);
    assert.equal(plan.apply(q, causal, 64).get(1, 0).toNumber(), 6);
    assert.equal(plan.applyWindow(q, 0, 1, 128).get(1, 0).toNumber(), 8);
    const compact = plan.weightsWindow(q, 0, 1, 80);
    assert.equal(compact.cols, 1);
    assert.equal(compact.get(1, 0).toNumber(), 1);
    const wide = plan.weightsWindow(q, 0, 4, 80);
    assert.equal(wide.cols, 2);
    assert.equal(wide.get(0, 1).toNumber(), 0);
    assert.equal(wide.get(1, 0).toNumber(), .5);
    assert.throws(() => plan.weightsWindow(q, 0, 0, 80));
    assert.throws(() => plan.applyWindow(q, 0, 0, 80));
    assert.throws(() => plan.applyWindow(q, -1, 1, 80));
    assert.throws(() => plan.applyWindow(q, 0, 1.5, 80));
    assert.equal(plan.jvp(q, ones, zero, zero, visible, 53).get(1, 0).toNumber(), -1);
    assert.equal(plan.jvpWindow(q, ones, zero, zero, 0, 2, 53).get(1, 0).toNumber(), -1);
    assert.equal(plan.vjp(q, ones, causal, 53).values.get(0, 0).toNumber(), 1.5);
    assert.equal(plan.vjpWindow(q, ones, 0, 2, 53).queries.get(1, 0).toNumber(), -1);
    assert.throws(() => plan.vjpWindow(q, ones, 0, 0, 80));
    assert.equal(plan.keyCount, 2);
    assert.throws(() => plan.append(q, matrix(1, 1, [0])));
    assert.equal(plan.keyCount, 2);
    plan.append(zero, ones);
    assert.equal(plan.keyCount, 4);
    assert.equal(plan.applyWindow(q, 2, 1, 80).get(1, 0).toNumber(), 1);
    const prefix = plan.slice(0, 2);
    assert.equal(prefix.keyCount, 2);
    assert.equal(prefix.apply(q, causal, 64).get(1, 0).toNumber(), 6);
    assert.throws(() => plan.slice(0, 0));
    assert.throws(() => plan.slice(3, 2));
    prefix.free();
    plan.free();
});

test('direct rounding, finite decoding, and packed scaled products', () => {
    const { FloatFormat, MxMatrix } = require('..');
    const fp8 = new FloatFormat('e4m3fn'), fp4 = new FloatFormat('e2m1');
    assert.equal(fp8.bitWidth, 8);
    assert.equal(fp8.precision, 4);
    assert.equal(fp8.encode(f('1.0625')), 0x38n);
    assert.equal(fp8.encode(f('1.062500000000000000001')), 0x39n);
    assert.equal(fp8.decode(0x39).toNumber(), 1.125);
    assert.equal(fp8.quantize(f(700), 'nearest', 'saturate').toNumber(), 448);
    assert.throws(() => fp8.decode(127n));
    assert.throws(() => fp8.decode(256));
    assert.throws(() => fp8.decode(-1n));
    assert.throws(() => fp8.decode(1n << 64n));
    assert.throws(() => fp8.quantize(f(700)));
    assert.throws(() => fp4.encode(f(1), 'zero', 'bad'));
    const full = new FloatFormat('binary64');
    assert.equal(full.decode(full.encode(f(-2))).toNumber(), -2);
    const a = new MxMatrix(fp8, matrix(1, 32, new Array(32).fill(2)));
    const b = MxMatrix.withScales(fp4, matrix(2, 32, new Array(64).fill(1)), Uint8Array.of(127, 127));
    const data = b.toBytes();
    assert.equal(data.length, 34);
    const copy = MxMatrix.fromBytes(b.format, b.rows, b.cols, data);
    b.free();
    assert.equal(copy.decode().get(0, 31).toNumber(), 1);
    assert.equal(a.matmulTransposed(copy, 53, 'up').get(0, 1).toNumber(), 64);
    assert.throws(() => MxMatrix.fromBytes(fp4, 2, 32, data.slice(1)));
    assert.throws(() => new MxMatrix(fp8, matrix(1, 1, [2])));
    const small = MxMatrix.quantizePadded(fp4, matrix(2, 3, [1, 2, 3, 1, 2, 3]),
                                         Uint8Array.of(127, 127));
    assert.equal(small.blocksPerRow, 1);
    assert.deepEqual(small.scales(), Uint8Array.of(127, 127));
    assert.deepEqual(small.elements(false), Uint8Array.of(2, 4, 5, 2, 4, 5));
    assert.deepEqual(small.elements(), Uint8Array.of(0x42, 0x25, 0x54));
    for (const packed of [false, true]) {
        const m = MxMatrix.fromPlanes(fp4, 2, 3, small.elements(packed), small.scales(), packed);
        assert.deepEqual(m.toBytes(), small.toBytes());
    }
    assert.throws(() => MxMatrix.fromPlanes(fp4, 2, 3, small.elements(), Uint8Array.of(127)));
    assert.equal(MxMatrix.quantizePadded(fp8, matrix(1, 1, [1])).cols, 1);
});

test('rational matrices retain exact factors, projections and minimum-norm fits', () => {
    const { RationalMatrix, RationalVector } = require('..');
    const vector = values => {
        const v = new RationalVector();
        for (const x of values) v.push(q(x));
        return v;
    };
    const exact = (m,n,data) => {
        const v = vector(data);
        const a = new RationalMatrix(m,n,v);
        v.free();
        return a;
    };
    const entries = a => Array.from({length:a.rows * a.cols},
        (_, k) => a.get(Math.floor(k / a.cols), k % a.cols).toString());
    const coeffs = v => Array.from({length:v.length}, (_,i) => v.get(i).toString());
    const x = exact(2,2,[1,2,0,1]), e = exact(2,2,[1,0,3,0]);
    const num = vector([0,0,1]), den = vector([0,1]), rhs = exact(2,1,[1,0]);
    const half = exact(1,1,['1/2']), unit = exact(1,1,[1]);
    assert.deepEqual(entries(x.solveSylvester(unit,rhs)), ['1/2','0']);
    assert.deepEqual(entries(x.solveStein(half,rhs)), ['2','0']);
    assert.deepEqual(entries(half.solveContinuousLyapunov(unit)), ['-1']);
    assert.deepEqual(entries(half.solveDiscreteLyapunov(unit)), ['4/3']);
    assert.throws(() => unit.solveDiscreteLyapunov(unit));
    assert.throws(() => x.solveSylvester(unit,unit));
    assert.deepEqual(coeffs(x.characteristicPolynomial()), ['1','-2','1']);
    assert.deepEqual(coeffs(x.minimalPolynomial()), ['1','-2','1']);
    assert.deepEqual(coeffs(x.minimalPolynomialOn(rhs)), ['-1','1']);
    assert.deepEqual(entries(x.evaluatePolynomial(num)), entries(x.mul(x)));
    assert.deepEqual(entries(x.applyPolynomial(num,rhs)), ['1','0']);
    assert.deepEqual(entries(x.evaluateRationalFunction(num,den)), entries(x));
    assert.deepEqual(entries(x.polynomialJvp(num,e)), ['8','2','6','6']);
    assert.deepEqual(entries(x.polynomialVjp(num,e)), ['2','0','8','0']);
    assert.deepEqual(entries(x.rationalFunctionJvp(num,den,e)), entries(e));
    assert.deepEqual(entries(x.rationalFunctionVjp(num,den,e)), entries(e));
    assert.throws(() => exact(0,0,[]).characteristicPolynomial());
    assert.throws(() => rhs.minimalPolynomial());
    assert.throws(() => x.evaluateRationalFunction(num,x.minimalPolynomial()));
    assert.throws(() => x.polynomialJvp(num,rhs));
    assert.throws(() => x.rationalFunctionVjp(num,vector([]),e));
    const a = exact(3,3,[0,0,0, 1,2,1, 2,4,2]);
    const b = exact(3,1,[9,2,4]);
    assert.equal(a.rank(), 1);
    assert.equal(a.determinant().toString(), '0');
    assert.throws(() => a.inverse());
    assert.throws(() => a.solveColumns(b));
    assert.throws(() => a.solveAffine(b));
    assert.deepEqual(Array.from(a.skeletonIndices()), [1,0]);
    const [c,r] = a.rankFactorization();
    assert.deepEqual(entries(c.mul(r)), entries(a));
    assert.deepEqual(entries(c), entries(a.imageBasis()));
    assert.deepEqual(entries(c.solveColumns(a)), entries(r));
    assert.deepEqual(entries(a.rref()), ['1','2','1','0','0','0','0','0','0']);
    const [p,k] = a.solveAffine(a);
    assert.deepEqual(entries(a.mul(p)), entries(a));
    assert.deepEqual(entries(k), entries(a.rightKernelBasis()));
    assert.equal(a.mul(k).rank(), 0);
    const [im,ker] = a.imageAndKernel();
    assert.deepEqual(entries(im), entries(c));
    assert.deepEqual(entries(ker), entries(k));
    const j = exact(3,3,[0,2,0, 0,0,0, 0,0,5]);
    assert.deepEqual(Array.from(j.jordanBlockLengths(q(0))), [2]);
    const basis = j.jordanBasis(q(0));
    assert.deepEqual(entries(j.mul(basis)), entries(basis.mul(exact(2,2,[0,1,0,0]))));
    assert.equal(j.jordanBasis(q(1)).cols, 0);
    const d = j.drazinInverse();
    assert.equal(j.drazinIndex(), 2);
    assert.equal(d.get(2,2).toString(), '1/5');
    assert.deepEqual(entries(j.mul(d)), entries(j.spectralProjector(q(5))));
    assert.throws(() => j.groupInverse());
    assert.equal(d.groupInverse().get(2,2).toString(), '5');
    assert.throws(() => c.drazinInverse());
    assert.throws(() => c.jordanBasis(q(0)));
    assert.throws(() => exact(0,1025,[]).imageAndKernel());
    const pinv = a.pseudoinverse();
    assert.deepEqual(entries(a.mul(pinv)), entries(a.columnProjector()));
    assert.deepEqual(entries(pinv.mul(a)), entries(a.rowProjector()));
    assert.equal(a.leverageScores().get(2).toString(), '4/5');
    assert.deepEqual(entries(a.leastSquares(b)), entries(pinv.mul(b)));
    const w = vector([0,1,0]);
    assert.equal(a.weightedLeastSquares(b,w).get(1,0).toString(), '2/3');
    assert.equal(a.weightedRidgeLeastSquares(b,w,q(2)).get(0,0).toString(), '1/5');
    assert.equal(a.ridgeLeastSquares(b,q(2)).get(0,0).toString(), '5/17');
    assert.throws(() => a.weightedLeastSquares(b,vector([0,-1,1])));
    assert.throws(() => a.leastSquares(c.transpose()));
    assert.throws(() => exact(1.5,2,[1,2,3]));
    assert.throws(() => exact(2,2,[1,2,3]));
    assert.throws(() => exact(0,1025,[]).rightKernelBasis());
    assert.throws(() => exact(1025,0,[]).columnProjector());
    assert.equal(exact(0,2,[]).rightKernelBasis().rank(), 2);
    a.free();
    assert.equal(pinv.get(0,2).toString(), '1/15');
    assert.equal(r.get(0,1).toString(), '2');
});

test('signed weighted log-sum-exp preserves cancellation and independent ownership', () => {
    const v = new FloatVector(), w = new FloatVector();
    assert.equal(v.signedLogsumexp(w, 64), undefined);
    for (const i of [1, -1]) {
        v.push(f(10000));
        w.push(f(i));
    }
    assert.equal(v.signedLogsumexp(w, 64), undefined);
    assert.throws(() => v.weightedLogsumexp(w, 64), /domain/);
    v.push(f(2));
    assert.throws(() => v.signedLogsumexp(w, 64), /domain/);
    w.push(f(-1));
    const r = v.signedLogsumexp(w, 80, 'down');
    assert.equal(r.sign, -1);
    assert.throws(() => v.weightedLogsumexp(w, 80), /domain/);
    v.push(f(2));
    w.push(f(2));
    assert.equal(v.weightedLogsumexp(w, 80).toNumber(), 2);
    v.free();
    w.free();
    const value = r.logAbs;
    r.free();
    assert.equal(value.toNumber(), 2);
    value.free();
});
