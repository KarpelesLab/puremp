'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { Int, Rational, Float, version } = require('..');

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
    const { Distribution } = require('..');
    const d = Distribution.chiSquared(f(2));
    const q = f('1e-400');
    assert.equal(d.sf(d.isf(q, 160), 100).toFixed(420), q.toFixed(420));
    assert.equal(Distribution.studentT(f(1)).cdf(f(-1), 90).toNumber(), 0.25);
    assert.equal(Distribution.fisherF(f(2),f(2)).sf(f(3), 90).toNumber(), 0.25);
    assert.equal(Distribution.normal(f(0), f(1)).cdf(f(0), 80).toNumber(), 0.5);
    assert.throws(() => Distribution.normal(f(1), f(0)));
});
