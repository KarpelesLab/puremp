const assert = require('node:assert/strict');
const test = require('node:test');
const {
    Float, Rational, RationalVector, ComplexValue, DirichletCharacter: Character,
} = require('../pkg/lfunctions/puremp.js');

const f = (x, p = 96) => new Float(String(x), p);
const z = (x, y) => new ComplexValue(f(x), f(y));
const quartic = () => Character.fromExponents(4, Float64Array.of(-1, 0, 1, 3, 2));
const components = w => [w.real.toNumber(), w.imag.toNumber()];
const terms = vector => Array.from({ length: vector.length }, (_, i) => vector.get(i).toString());

test('exact characters and integer arguments', () => {
    const chi = quartic();
    assert.equal(chi.order, 4);
    assert.equal(chi.modulus, 5);
    assert.equal(chi.parity, 1);
    assert.equal(chi.exponent(0), undefined);
    assert.equal(chi.exponent(7), 1);
    assert.deepEqual(components(chi.value(2, 80)), [0, 1]);
    assert.equal(chi.induce(15).conductor, 5);
    assert.equal(chi.induce(15).primitive().isPrimitive(), true);
    assert.equal(chi.isReal(), false);
    assert.equal(chi.mul(chi.conjugate()).isPrincipal(), true);
    assert.equal(chi.pow(2).realValue(2), -1);
    assert.deepEqual(terms(chi.lAtNonpositiveCoefficients(0)), ['3/10', '1/10', '-3/10', '-1/10']);
    const beta = Character.quadratic(-4);
    assert.equal(beta.lAtNonpositive(0).toString(), '1/2');
    assert.equal(Character.principal(1).lAtNonpositive(1).toString(), '-1/12');
    assert.deepEqual(components(beta.gaussSum(48)), [0, 2]);
    assert.deepEqual(components(beta.gaussSumAt(-1, 48)), [0, -2]);
    assert.deepEqual(components(beta.rootNumber(48)), [1, 0]);
    assert.deepEqual(components(chi.jacobiSum(chi, 48)), [-1, -2]);
    assert.deepEqual(chi.jacobiSumCoefficients(chi), Uint32Array.of(0, 0, 1, 2));
});

test('real and complex L values and derivatives in all rounding modes', () => {
    // Native reference cases from tests/complex_l.rs and tests/dirichlet_derivative.rs.
    const chi = quartic();
    const beta = Character.quadratic(-4);
    const one = z(1, 0);
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const p = 72;
        const expected = text => new Float(text, p, mode);
        const value = chi.complexL(z(2, 1.25), p, mode);
        assert.equal(value.real.compare(expected('1.08574938892744530358343594636551554577453')), 0);
        assert.equal(value.imag.compare(expected('0.17943511684140973080423440920964164619139')), 0);
        const slope = chi.complexLDerivative(one, p, mode);
        assert.equal(slope.real.compare(expected('0.15455633174545896654216402988318223319631')), 0);
        assert.equal(slope.imag.compare(expected('-0.04416511200957409045660097689544036344145')), 0);
        assert.equal(beta.lDerivative(f(1), p, mode).compare(
            expected('0.19290131679691242936318976402803278524510')), 0);
        assert.equal(beta.l(f(1), p, mode).compare(f(1).dirichletBeta(p, mode)), 0);
        assert.deepEqual(components(beta.completedL(one, p, mode)), [1, 0]);
    }
    assert.equal(chi.completedL(z(2, 1.25)).imag.toFixed(16), '0.8004551013416213');
});

test('complex components own their values and preserve default precision', () => {
    const x = f(-2.25, 77);
    const y = f(1.5, 113);
    const s = new ComplexValue(x, y);
    x.free();
    y.free();
    const result = s.completedZeta();
    assert.equal(result.real.precision, 113);
    assert.equal(result.real.toFixed(16), '0.0783073886558211');
    assert.equal(s.gammaR().imag.toFixed(16), '1.5768692160965445');
    assert.equal(s.gammaC().real.toFixed(16), '-3.7881173914007883');
    const imag = result.imag;
    result.free();
    assert.equal(imag.toFixed(16), '0.0858676580710013');
});

test('regularized values at the pole and exact rational offsets', () => {
    for (const s of [f(1), z(1, 0)]) {
        const real = value => value instanceof ComplexValue ? value.real : value;
        assert.equal(real(s.zetaRegularized()).toFixed(15), '0.577215664901533');
        assert.equal(real(s.zetaRegularizedDerivative()).toFixed(15), '0.072815845483677');
        assert.equal(real(s.dirichletEta()).toFixed(15), '0.693147180559945');
        const a = new Rational('1/2');
        assert.equal(real(s.hurwitzZetaRegularizedRational(a)).toFixed(15), '1.963510026021423');
        const slope = real(s.hurwitzZetaRegularizedDerivative(f(0.5, 108)));
        assert.equal(slope.precision, 108);
        assert.equal(slope.compare(real(s.hurwitzZetaRegularizedDerivativeRational(a, 108))), 0);
        assert.throws(() => s.zetaDerivative(), /domain/);
    }
    const two = z(2, 0);
    assert.equal(two.hurwitzZetaRational(new Rational('1/2')).real.toFixed(14), '4.93480220054468');
    assert.equal(two.hurwitzZeta(f(1)).real.compare(two.riemannZeta().real), 0);
    assert.equal(two.polygamma(0).real.compare(two.digamma().real), 0);
});

test('invalid periods, offsets, arguments and indices throw', () => {
    const chi = quartic();
    assert.throws(() => chi.l(f(1)), /domain/);
    assert.throws(() => chi.lAtNonpositive(0), /domain/);
    assert.throws(() => chi.induce(15).rootNumber(80), /domain/);
    assert.throws(() => Character.principal(1).l(f(1)), /domain/);
    assert.throws(() => Character.fromExponents(4, Float64Array.of(-1, 0, 1.5)), /integer/);
    assert.throws(() => Character.fromExponents(4, Float64Array.of(-1, 0, 1)), /domain/);
    assert.throws(() => f(2).hurwitzZetaRational(new Rational('0')), /domain/);
    assert.throws(() => z(1, 0).completedZeta(), /domain/);
    assert.throws(() => chi.value(1, 0), /precision/);
    assert.throws(() => chi.value(1, 50, 'bad'), /rounding/);
    assert.throws(() => chi.gaussSumAt(0.9, 50), /integer/);
    const vector = new RationalVector();
    const value = new Rational('1/3');
    vector.push(value);
    value.free();
    assert.equal(vector.get(0).toString(), '1/3');
    assert.throws(() => vector.get(1), /bounds/);
    for (const x of [-1, 0.25, 2 ** 32, NaN, Infinity]) {
        assert.throws(() => chi.exponent(x), /integer/);
        assert.throws(() => vector.get(x), /integer/);
    }
});
