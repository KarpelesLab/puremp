const assert = require('node:assert/strict');
const test = require('node:test');
const {
    CharacterFamily, PeriodicDirichletSeries, PowerFreePlan,
    SturmSequence,
    Float, Interval, CertifiedZero, Rational, RationalVector, ComplexValue,
    DirichletCharacter: Character, QuadraticZeta, QuadraticIdealPlan,
    Int, IntVector, IntMatrix, EulerFactor, EulerRatio, EulerProductPlan, DirichletSeries, MertensPlan,
    QExpansion, ModularFormBasis, LevelOneCuspForm, ManinRelations, HeckePeriodRelations, ramanujanTau,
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

test('logarithmic derivatives round the quotient and reject singularities', () => {
    const chi = quartic();
    const beta = Character.quadratic(-4);
    const zeta = Character.principal(1);
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const p = 87;
        const expected = text => new Float(text, p, mode);
        const d = chi.complexLLogDerivative(z(1, 0), p, mode);
        assert.equal(d.real.compare(expected('0.15786453544818350654908485444466561027808')), 0);
        assert.equal(d.imag.compare(expected('-0.08833613256665016765955933283174271715379')), 0);
        assert.equal(beta.lLogDerivative(f(1), p, mode).compare(
            expected('0.24560958477731417238881662617906251843353')), 0);
        const s = z(1, 1);
        const a = s.zetaLogDerivative(p, mode);
        const b = zeta.complexLLogDerivative(s, p, mode);
        assert.equal(a.real.compare(b.real), 0);
        assert.equal(a.imag.compare(b.imag), 0);
        assert.equal(f(2).zetaLogDerivative(p, mode).compare(
            expected('-0.56996099309453280639986436001973000240348')), 0);
    }
    assert.throws(() => f(1).zetaLogDerivative(), /domain/);
    assert.throws(() => z(-2, 0).zetaLogDerivative(), /domain/);
    assert.throws(() => beta.lLogDerivative(f(-1)), /domain/);
    assert.throws(() => Character.principal(30).complexLLogDerivative(z(0, 0)), /domain/);
    assert.throws(() => chi.lLogDerivative(f(1)), /domain/);
});

function rationals(...entries) {
    const v = new RationalVector();
    for (const entry of entries) {
        const q = new Rational(String(entry));
        v.push(q);
        q.free();
    }
    return v;
}

test('periodic Dirichlet series copy exact rational and quartic data', () => {
    const v = rationals('1/3', '-1/3', '1/3', '-1/3');
    const h = new PeriodicDirichletSeries(v);
    v.free();
    assert.equal(h.period, 2);
    assert.equal(h.isReal(), true);
    assert.deepEqual(terms(h.coefficient((1n << 64n) - 1n)), ['1/3', '0']);
    assert.deepEqual(terms(h.coefficient(2 ** 32)), ['-1/3', '0']);
    assert.deepEqual(terms(h.residue), ['0', '0']);
    assert.deepEqual(terms(h.valueAtNonpositive(0)), ['1/6', '0']);
    const rows = h.coefficients();
    h.free();
    assert.deepEqual(rows.map(terms), [['1/3', '-1/3'], ['0', '0']]);
    const copy = PeriodicDirichletSeries.fromComplex(...rows);
    for (const row of rows) row.free();
    assert.deepEqual(terms(copy.coefficient(4)), ['-1/3', '0']);
    const c = quartic();
    const g = PeriodicDirichletSeries.fromCharacter(c);
    c.free();
    assert.equal(g.period, 5);
    assert.deepEqual(terms(g.valueAtNonpositive(0)), ['3/5', '1/5']);
    assert.deepEqual(terms(g.coefficient(7)), ['0', '1']);
});

test('periodic values and slopes share work and remove the pole at one', () => {
    const h = PeriodicDirichletSeries.fromComplex(rationals(1, -1), rationals(1, 1));
    assert.equal(h.isReal(), false);
    assert.deepEqual(terms(h.residue), ['0', '1']);
    const g = PeriodicDirichletSeries.fromCharacter(Character.quadratic(-4));
    const s = z(1, 0);
    const t = z(2, 1.25);
    const x = f(1);
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const p = 76;
        const equal = (a, b) => {
            assert.equal(a.real.compare(b.real), 0);
            assert.equal(a.imag.compare(b.imag), 0);
            assert.equal(a.real.precision, p);
        };
        const [v, d] = h.complexValueAndDerivative(t, p, mode);
        equal(v, h.complexValue(t, p, mode));
        equal(d, h.complexDerivative(t, p, mode));
        const [a, b] = h.complexRegularizedAndDerivative(s, p, mode);
        equal(a, h.complexRegularized(s, p, mode));
        equal(b, h.complexRegularizedDerivative(s, p, mode));
        assert.equal(a.real.compare(x.dirichletEta(p, mode)), 0);
        assert.equal(b.real.compare(x.dirichletEtaDerivative(p, mode)), 0);
        assert.equal(a.imag.compare(x.zetaRegularized(p, mode)), 0);
        assert.equal(b.imag.compare(x.zetaRegularizedDerivative(p, mode)), 0);
        assert.equal(g.value(x, p, mode).compare(x.dirichletBeta(p, mode)), 0);
        assert.equal(g.derivative(x, p, mode).compare(x.dirichletBetaDerivative(p, mode)), 0);
        assert.equal(g.regularized(x, p, mode).compare(x.dirichletBeta(p, mode)), 0);
        assert.equal(g.regularizedDerivative(x, p, mode).compare(g.derivative(x, p, mode)), 0);
    }
    const [a, b] = h.complexRegularizedAndDerivative(s);
    h.free();
    assert.equal(a.real.precision, 96);
    assert.deepEqual(components(a), [0.6931471805599453, 0.5772156649015329]);
    a.free();
    assert.deepEqual(components(b), [0.15986890374243098, 0.07281584548367673]);
    b.free();
});

test('periodic series validate indices, poles and coefficient types', () => {
    assert.throws(() => new PeriodicDirichletSeries(rationals()), /domain/);
    assert.throws(() => PeriodicDirichletSeries.fromComplex(rationals(2), rationals()), /equal/);
    const q = PeriodicDirichletSeries.fromCharacter(quartic());
    for (const n of [0, -1, 1.5, 2 ** 53, -1n, 1n << 64n]) assert.throws(() => q.coefficient(n));
    assert.throws(() => q.valueAtNonpositive(513), /order/);
    assert.throws(() => q.value(f(1)), /domain/);
    const h = new PeriodicDirichletSeries(rationals(1));
    assert.throws(() => h.value(f(1)), /domain/);
    assert.throws(() => h.complexValueAndDerivative(z(1, 0)), /domain/);
    assert.throws(() => h.complexRegularizedAndDerivative(z(1, 0), 0), /precision/);
    assert.throws(() => h.derivative(f(2), 48, 'bad'), /rounding/);
});

test('archimedean and completed derivatives include removable zeros', () => {
    const one = z(1, 0);
    const t = z(-2, 0);
    assert.deepEqual(components(one.gammaRDerivative()), [-1.5541199559354117, 0]);
    assert.deepEqual(components(one.gammaCDerivative()), [-0.7687478924268658, 0]);
    assert.deepEqual(components(t.completedZetaDerivative()), [0.13754328717772893, 0]);
    assert.deepEqual(components(Character.principal(1).completedLDerivative(t)), [0.13754328717772893, 0]);
    assert.throws(() => t.gammaRDerivative(), /domain/);
    assert.throws(() => one.completedZetaDerivative(), /domain/);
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
        assert.equal(real(s.dirichletEtaDerivative(53)).toNumber(), 0.15986890374243098);
        assert.equal(real(s.dirichletBetaDerivative(53)).toNumber(), 0.19290131679691244);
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

function integers(...entries) {
    const v = new IntVector();
    for (const entry of entries) {
        const x = new Int(String(entry));
        v.push(x);
        x.free();
    }
    return v;
}

test('Euler factors copy inputs and expand in ascending order', () => {
    const v = integers(2, 3);
    const factor = EulerFactor.fromParameters(v);
    v.free();
    assert.equal(factor.degree, 2);
    assert.deepEqual(terms(factor.denominator), ['1', '-5', '6']);
    assert.deepEqual(terms(factor.coefficients(3)), ['1', '5', '19', '65']);
    assert.deepEqual(terms(factor.powerSums(3)), ['2', '5', '13', '35']);
    const matrix = new IntMatrix(2, 2, integers(2, 0, 0, 3));
    assert.deepEqual(terms(EulerFactor.fromMatrix(matrix).denominator), terms(factor.denominator));
    assert.deepEqual(terms(factor.directSumPower(0).denominator), ['1']);
    assert.deepEqual(terms(factor.directSumPower(2).denominator), terms(factor.directSum(factor).denominator));
    assert.throws(() => factor.directSumPower(-1), /integer/);
    const square = factor.symmetricPower(2);
    const wedge = factor.exteriorPower(2);
    assert.deepEqual(terms(wedge.denominator), ['1', '-6']);
    assert.deepEqual(terms(factor.tensor(factor).denominator), terms(square.directSum(wedge).denominator));
    const beta = Character.quadratic(-4);
    assert.deepEqual(terms(beta.eulerFactor(3).denominator), ['1', '1']);
    assert.deepEqual(terms(factor.twist(beta, 2).denominator), ['1']);
    assert.deepEqual(terms(EulerFactor.ramanujan(2).denominator), ['1', '24', '2048']);
});

test('Euler product plans support shared results and propagate exceptions', () => {
    const local = new EulerFactor(integers(1, -1));
    const plan = new EulerProductPlan(12);
    assert.equal(plan.through, 12);
    const seen = [];
    const zeta = plan.expand(p => {
        seen.push(p);
        return local;
    });
    assert.deepEqual(seen, [2, 3, 5, 7, 11]);
    assert.equal(local.degree, 1);
    assert.deepEqual(terms(zeta.coefficients()), Array(12).fill('1'));
    const tau = DirichletSeries.ramanujanTau(12);
    const exact = DirichletSeries.fromEulerProduct(12, p => EulerFactor.hecke(12, p, tau.coefficient(p)));
    assert.deepEqual(terms(exact.coefficients()), terms(tau.coefficients()));
    assert.deepEqual(terms(plan.expand(p => tau.eulerFactor(p)).coefficients()), terms(tau.coefficients()));
    const sentinel = new Error('stop at 5');
    assert.throws(() => plan.expand(p => {
        if (p === 5) throw sentinel;
        return local;
    }), error => error === sentinel);
    assert.throws(() => DirichletSeries.fromEulerProduct(10, () => f(1)), /EulerFactor/);
    assert.deepEqual(terms(plan.expand(() => local).coefficients()), Array(12).fill('1'));
});

test('exact Dirichlet arithmetic, twists and summatory functions', () => {
    const zeta = DirichletSeries.zeta(50);
    const mu = zeta.inverse();
    assert.deepEqual(terms(mu.truncate(6).coefficients()), ['1', '-1', '-1', '0', '-1', '1']);
    assert.deepEqual(terms(mu.coefficients()), terms(zeta.pow(-1).coefficients()));
    assert.deepEqual(terms(zeta.convolve(mu).coefficients()), terms(DirichletSeries.unit(50).coefficients()));
    assert.deepEqual(terms(zeta.pow(2).coefficients()), terms(DirichletSeries.divisorSigma(0, 50).coefficients()));
    const beta = Character.quadratic(-4);
    assert.deepEqual(terms(zeta.twist(beta).coefficients()), terms(DirichletSeries.fromCharacter(beta, 50).coefficients()));
    assert.equal(zeta.summatory(42).toString(), '42');
    assert.equal(zeta.partialSums().get(41).toString(), '42');
    assert.deepEqual(terms(zeta.twistedSummatory(quartic(), 10)), ['2', '2', '2', '2']);
    assert.equal(mu.isMultiplicative(), true);
    assert.equal(mu.through, 50);
    assert.equal(mu.coefficient(0), undefined);
    assert.equal(mu.coefficient(51), undefined);
    const series = new DirichletSeries(integers(1, 2, '18446744073709551617'));
    assert.equal(series.coefficient(3).toString(), '18446744073709551617');
    assert.throws(() => series.convolve(zeta), /domain/);
});

test('exact normalized Dirichlet roots and rational powers', () => {
    const divisors = DirichletSeries.divisorSigma(0, 48);
    const zeta = divisors.root(2);
    const mu = divisors.powRatio(-1n, 2n);
    divisors.free();
    assert.deepEqual(terms(zeta.coefficients()), Array(48).fill('1'));
    const expected = terms(zeta.inverse().coefficients());
    assert.deepEqual(terms(mu.coefficients()), expected);
    assert.deepEqual(terms(zeta.powRatio(-(1n << 63n), 1n << 63n).coefficients()), expected);
    const limit = (1n << 64n) - 1n;
    const short = new DirichletSeries(integers(1, limit));
    assert.deepEqual(terms(short.root(limit).coefficients()), ['1', '1']);
    const a = new DirichletSeries(integers(1, 2, 0, 0));
    assert.deepEqual(terms(a.truncate(3).root(2).coefficients()), ['1', '1', '0']);
    for (const x of [a, zeta, DirichletSeries.unit(0), new DirichletSeries(integers(-1))]) {
        assert.throws(() => x.root(2), /domain/);
        assert.throws(() => x.powRatio(3, 2), /domain/);
    }
    assert.throws(() => zeta.root(0), /domain/);
    assert.throws(() => zeta.powRatio(1, 0n), /domain/);
    for (const q of [-1, -1n, 0.5, Infinity, NaN, 2 ** 53, 1n << 64n]) {
        assert.throws(() => zeta.root(q), /integer|BigInt/);
        assert.throws(() => zeta.powRatio(1, q), /integer|BigInt/);
    }
    for (const p of [1.25, -(2 ** 53), 1n << 63n, -(1n << 63n) - 1n]) {
        assert.throws(() => zeta.powRatio(p, 1), /integer|BigInt/);
    }
    for (const x of [a, short, zeta, mu]) x.free();
});

test('logarithmic derivatives omit log(p) at every positive prime power', () => {
    const sigma = DirichletSeries.divisorSigma(1, 8);
    const b = sigma.logDerivativeCoefficients();
    sigma.free();
    assert.deepEqual(terms(b), ['0', '3', '4', '5', '6', '0', '8', '9']);
    const recovered = DirichletSeries.fromLogDerivativeCoefficients(b);
    b.free();
    assert.deepEqual(terms(recovered.coefficients()), ['1', '3', '4', '7', '6', '12', '8', '15']);
    const bad = new DirichletSeries(integers(1, 1, 1, 1, 1, 0));
    assert.throws(() => bad.logDerivativeCoefficients(), /domain/);
    for (const values of [[], [1], [0, 1, 0, 0], [0, 1, 1, 1, 1, 1]]) {
        assert.throws(() => DirichletSeries.fromLogDerivativeCoefficients(integers(...values)), /domain/);
    }
});

test('finite Dirichlet polynomials at integer, real and complex arguments', () => {
    const series = DirichletSeries.zeta(3);
    assert.equal(series.partialSumAtInteger(-2).toString(), '14');
    assert.equal(series.partialSumAtInteger(0).toString(), '3');
    assert.equal(series.partialSumAtInteger(1).toString(), '11/6');
    for (const k of [-(2 ** 31), 2 ** 31 - 1]) {
        assert.equal(DirichletSeries.unit(3).partialSumAtInteger(k).toString(), '1');
        assert.throws(() => series.partialSumAtInteger(k), /resource/);
    }
    for (const k of [-(2 ** 31) - 1, 2 ** 31, 0.1, Infinity, NaN]) {
        assert.throws(() => series.partialSumAtInteger(k), /integer/);
    }
    const s = new ComplexValue(f(1.25, 71), f(0.75, 101));
    assert.equal(series.partialSum(s.real).precision, 71);
    assert.equal(series.complexPartialSum(s).imag.precision, 101);
    // 1 + 2^(-s) + 3^(-s) evaluated independently at 60 decimal digits.
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const p = 85;
        const expected = text => new Float(text, p, mode);
        const r = series.partialSum(s.real, p, mode);
        assert.equal(r.compare(expected('1.67372676951072145395929198833478922598560828')), 0);
        const c = series.complexPartialSum(s, p, mode);
        assert.equal(c.real.compare(expected('1.53695965436616736451287287177742937981131651')), 0);
        assert.equal(c.imag.compare(expected('-0.39472765177748623951780171306357912072472792')), 0);
        const d = series.partialSumDerivative(s.real, p, mode);
        assert.equal(d.compare(expected('-0.5696874302298380933000627321200784361486246')), 0);
        const dc = series.complexPartialSumDerivative(s, p, mode);
        assert.equal(dc.real.compare(expected('-0.4419553720123572707027962846835877174145002')), 0);
        assert.equal(dc.imag.compare(expected('0.3489666307883491630480639107704532252976740')), 0);
    }
    assert.throws(() => series.partialSum(f(1), 0), /integer/);
    assert.throws(() => series.complexPartialSum(s, 60, 'invalid'), /rounding/);
});

test('formal Laurent windows, Hecke actions and q products', () => {
    const j = QExpansion.jInvariant(20);
    assert.equal(j.firstExponent, -1);
    assert.equal(j.through, 20);
    assert.equal(j.coefficient(-2), undefined);
    assert.deepEqual(terms(j.truncate(1).coefficients()), ['1', '744', '196884']);
    assert.equal(j.hecke(0, 2).coefficient(-2).toString(), '1/2');
    assert.deepEqual(terms(j.vOperator(3).uOperator(3).coefficients()), terms(j.coefficients()));
    const delta = QExpansion.discriminant(50);
    const e2 = QExpansion.eisenstein(2, 50);
    assert.deepEqual(terms(delta.theta().coefficients()), terms(e2.mul(delta).coefficients()));
    assert.equal(delta.hecke(12, 6).coefficient(1).toString(), ramanujanTau(6).toString());
    assert.equal(delta.serreDerivative(12).coefficient(20).toString(), '0');
    const beta = Character.quadratic(-4);
    const twisted = delta.twist(beta).toDirichletSeries();
    assert.equal(twisted.coefficient(3).toString(), '-252');
    const eta = QExpansion.etaQuotient(Float64Array.of(1, 24), 50);
    assert.deepEqual(terms(eta.coefficients()), terms(delta.coefficients()));
    const p = QExpansion.qProduct(Float64Array.of(1, -1), 100);
    assert.deepEqual(terms(p.coefficients()), terms(QExpansion.partitions(100).coefficients()));
    assert.equal(p.coefficient(100).toString(), '190569292');
    assert.equal(QExpansion.thetaSeries(4, 20).coefficient(5).toString(), '48');
    const shifted = new QExpansion(-2, j.coefficients());
    assert.equal(shifted.coefficient(0).toString(), '196884');
    assert.equal(shifted.scale(new Rational('1/3')).coefficient(-2).toString(), '1/3');
});

test('level-one coordinates and exact Hecke matrices', () => {
    const basis = new ModularFormBasis(12, 40);
    assert.equal(basis.dimension, 2);
    assert.equal(basis.weight, 12);
    assert.equal(basis.through, 40);
    const e12 = QExpansion.eisenstein(12, 40);
    const coordinates = basis.decompose(e12);
    assert.deepEqual(terms(coordinates), ['1', '-432000/691']);
    assert.deepEqual(terms(basis.compose(coordinates).coefficients()), terms(e12.coefficients()));
    const delta = basis.form(1);
    assert.equal(delta.coefficient(2).toString(), '-24');
    const matrix = basis.heckeMatrix(2);
    assert.equal(matrix.rows, 2);
    assert.equal(matrix.cols, 2);
    assert.equal(matrix.get(1, 0).toString(), '-1296000');
    assert.equal(matrix.get(1, 1).toString(), '-24');
    assert.throws(() => matrix.get(2, 0), /bounds/);
    assert.throws(() => basis.form(2), /bounds/);
    assert.throws(() => basis.decompose(QExpansion.eisenstein(8, 40)), /domain/);
    assert.throws(() => e12.toDirichletSeries(), /domain/);
});

test('exact series reject invalid bounds and fractional parameters', () => {
    assert.throws(() => new EulerFactor(integers(2, -1)), /domain/);
    assert.throws(() => new EulerProductPlan(2 ** 32), /integer/);
    assert.throws(() => DirichletSeries.zeta(5).pow(-1.5), /integer/);
    assert.throws(() => DirichletSeries.zeta(-1), /integer/);
    assert.throws(() => QExpansion.jInvariant(1).coefficient(-0.5), /integer/);
    assert.throws(() => QExpansion.qProduct(Float64Array.of(1, -2, 3), 10), /pairs/);
    assert.throws(() => QExpansion.qProduct(Float64Array.of(1, -0.5), 10), /integer/);
    assert.throws(() => QExpansion.etaQuotient(Float64Array.of(1, 1), 10), /domain/);
    assert.throws(() => QExpansion.eisenstein(3, 10), /domain/);
    assert.throws(() => new ModularFormBasis(24, 1), /domain/);
    assert.throws(() => ramanujanTau(NaN), /integer/);
});

test('Riemann xi, continuous theta and Hardy Z', () => {
    assert.equal(f(1).riemannXi().toNumber(), 0.5);
    assert.equal(f(0).riemannXi().toNumber(), 0.5);
    assert.equal(f(0.5).riemannXiDerivative().toNumber(), 0);
    assert.equal(f(1).riemannXiDerivative().toFixed(16), '0.0115478544830605');
    const d = z(0.5, 14.125).riemannXiDerivative(97, 'up');
    assert.equal(d.imag.precision, 97);
    assert.equal(d.real.toNumber(), 0);
    assert.equal(d.imag.toFixed(16), '0.0013983605364016');
    const xi = z(-2.25, 1.5).riemannXi();
    const reflected = z(3.25, -1.5).riemannXi();
    assert.equal(xi.real.compare(reflected.real), 0);
    assert.equal(xi.imag.compare(reflected.imag), 0);
    assert.equal(xi.real.toFixed(15), '0.552419667077927');
    assert.equal(xi.imag.toFixed(15), '-0.105665468713040');
    assert.equal(f(64).riemannSiegelTheta().toFixed(15), '41.879818986181328');
    assert.equal(f(14.125).hardyZ().toFixed(15), '-0.007707415454068');
    assert.equal(f(-14.25).hardyZ().toFixed(15), '0.092265103240165');
});

test('exact Bernoulli and Euler polynomials, power sums and zeta', () => {
    assert.equal(Rational.bernoulli(12).toString(), '-691/2730');
    assert.deepEqual(terms(Rational.bernoulliNumbers(4)), ['1', '-1/2', '1/6', '0', '-1/30']);
    const x = new Rational('1/3');
    assert.equal(x.bernoulliPolynomial(2).toString(), '-1/18');
    assert.equal(x.eulerPolynomial(2).toString(), '-2/9');
    assert.equal(x.hurwitzZetaAtNonpositive(1).toString(), '1/36');
    assert.equal(Rational.riemannZetaAtNonpositive(3).toString(), '1/120');
    assert.equal(Int.eulerNumber(8).toString(), '1385');
    const n = 10n ** 40n;
    const sum = new Int(String(n)).powerSum(3);
    assert.equal(sum.toString(), String((n * (n + 1n) / 2n) ** 2n));
    assert.throws(() => new Int('-1').powerSum(1), /domain/);
    assert.throws(() => new Rational('0').hurwitzZetaAtNonpositive(1), /domain/);
    assert.throws(() => Rational.bernoulli(0.5), /integer/);
    assert.throws(() => Int.eulerNumber(-1), /integer/);
});

test('critical L-values share the exact cusp-form model', () => {
    const delta = LevelOneCuspForm.discriminant();
    assert.equal(delta.weight, 12);
    assert.equal(delta.rootNumber(), 1);
    const values = delta.criticalValues(100, 'up');
    assert.equal(values.length, 11);
    assert.equal(values.get(5).compare(delta.l(6, 100, 'up')), 0);
    assert.equal(values.get(5).toFixed(16), '0.7921228386460306');
    const full = delta.completedCriticalValues(80);
    assert.equal(full.get(0).compare(delta.completedL(11, 80)), 0);
    const basis = new ModularFormBasis(18, 10);
    const form = basis.cuspForm(basis.form(1));
    basis.free();
    assert.equal(form.rootNumber(), -1);
    assert.equal(form.qExpansion(50).coefficient(2).toString(), '-528');
    assert.equal(form.l(9, 120).toNumber(), 0);
    assert.equal(form.completedL(8, 71).compare(form.completedL(10, 71).neg()), 0);
    assert.throws(() => new ModularFormBasis(12, 10).cuspForm(QExpansion.eisenstein(12, 10)), /domain/);
    assert.throws(() => delta.l(0, 80), /critical integer/);
    assert.throws(() => delta.completedL(12, 80), /critical integer/);
    assert.throws(() => delta.completedL(0.5, 80), /critical integer/);
    assert.throws(() => delta.criticalValues(0), /precision/);
});

test('critical periods, Manin equations and rational kernels', () => {
    const delta = LevelOneCuspForm.discriminant();
    const p = delta.criticalPeriods();
    delta.free();
    assert.equal(p.weight, 12);
    assert.equal(p.t2Eigenvalue.toString(), '-24');
    assert.equal(p.ratios().length, 11);
    assert.equal(p.ratio(3).toString(), '691/1620');
    assert.equal(p.ratio(12), undefined);
    assert.equal(p.quotient(3, 5).toString(), '14/9');
    assert.equal(p.scaledLQuotient(6, 4).toString(), '1/25');
    assert.equal(p.evenPolynomial().get(8).toString(), '-691/36');
    assert.equal(p.oddPolynomial().get(7).toString(), '-125/2');
    assert.throws(() => p.quotient(2, 3), /domain/);
    assert.throws(() => p.ratio(2.2), /integer/);

    const equations = new ManinRelations(12);
    assert.equal(equations.weight, 12);
    for (const [a, b, d] of [
        [equations.odd(), equations.oddKernel(), 2],
        [equations.even(), equations.evenKernel(), 1],
    ]) {
        assert.equal(a.cols, b.cols);
        assert.equal(b.rows, d);
        for (let i = 0; i < a.rows; i++) {
            let sum = new Rational('0');
            for (let j = 0; j < a.cols; j++) {
                sum = sum.add(a.get(i, j).toRational().mul(b.get(0, j)));
            }
            assert.equal(sum.toString(), '0');
        }
    }
    assert.equal(new ManinRelations(2).evenKernel().cols, 0);
    assert.equal(new ManinRelations(4).evenKernel().rows, 0);
    assert.equal(new ManinRelations(4).evenKernel().cols, 1);
    assert.throws(() => new ManinRelations(3), /domain/);
    const basis = new ModularFormBasis(24, 2);
    assert.throws(() => basis.cuspForm(basis.form(2)).criticalPeriods(), /domain/);
});

test('Stieltjes constants at standard, floating and exact offsets', () => {
    const third = new Rational('1/3');
    const offset = f(0.75, 87);
    const expected = '3.619163909618963629887182216185941703294083351426919807';
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const regular = Float.stieltjesConstants(4, 80, mode);
        assert.equal(regular.length, 5);
        assert.equal(regular.get(0).compare(Float.eulerGamma(80, mode)), 0);
        assert.equal(regular.get(1).compare(Float.stieltjes(1, 80, mode)), 0);
        assert.equal(regular.get(1).toFixed(15), '-0.072815845483677');

        const rational = Float.generalizedStieltjesConstantsRational(3, third, 80, mode);
        assert.equal(rational.length, 4);
        const value = Float.generalizedStieltjesRational(2, third, 80, mode);
        assert.equal(rational.get(2).compare(value), 0);
        assert.equal(value.compare(new Float(expected, 80, mode)), 0);

        const floating = offset.generalizedStieltjesConstants(3, 80, mode);
        assert.equal(floating.get(2).compare(offset.generalizedStieltjes(2, 80, mode)), 0);
    }
    assert.equal(offset.generalizedStieltjes(1).precision, 87);
    assert.equal(offset.generalizedStieltjesConstants(1).get(0).compare(offset.digamma().neg()), 0);
    assert.throws(() => f(0).generalizedStieltjes(0), /domain/);
    assert.throws(() => Float.generalizedStieltjesRational(1, new Rational('-1/2'), 40), /domain/);
    for (const n of [-1, 257, 0.125, Infinity, NaN]) {
        assert.throws(() => Float.stieltjes(n, 40), /order/);
        assert.throws(() => offset.generalizedStieltjesConstants(n), /order/);
    }
});

test('character sums use arbitrary-precision endpoints and retain all period counts', () => {
    const n = 10n ** 40n + 2n;
    const periods = n / 5n;
    const end = new Int(String(n));
    const chi = quartic();
    assert.deepEqual(terms(chi.summatoryCoefficients(end)),
        [periods + 1n, periods + 1n, periods, periods].map(String));
    assert.deepEqual(components(chi.complexSummatory(end, 80)), [1, 1]);
    assert.equal(Character.principal(5).summatory(end).toString(), String(4n * periods + 2n));
    assert.equal(Character.quadratic(-4).summatory(end).toString(), '1');
    assert.deepEqual(terms(chi.summatoryCoefficients(new Int('0'))), ['0', '0', '0', '0']);
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const sum = Character.principal(1).complexSummatory(end, 50, mode);
        assert.equal(sum.real.compare(new Float(String(n), 50, mode)), 0);
        assert.equal(sum.imag.toNumber(), 0);
    }
    assert.throws(() => chi.summatory(end), /domain/);
    const negative = new Int('-1');
    assert.throws(() => Character.principal(1).summatory(negative), /domain/);
    assert.throws(() => chi.summatoryCoefficients(negative), /domain/);
    assert.throws(() => chi.complexSummatory(negative, 80), /domain/);
    assert.throws(() => chi.complexSummatory(end, 0), /precision/);
});

test('character powers preserve exact coefficients at large endpoints', () => {
    const chi = quartic();
    const beta = Character.quadratic(-4);
    const n = 10n ** 100n;
    const end = new Int(String(n));
    const negative = new Int('-1');
    assert.equal(beta.powerSum(end, 2).toString(), String(-n * n / 2n));
    assert.equal(beta.powerSum(end, 0).compare(beta.summatory(end)), 0);
    assert.deepEqual(terms(chi.powerSumCoefficients(end, 0)), terms(chi.summatoryCoefficients(end)));
    assert.throws(() => chi.powerSum(end, 1), /domain/);
    assert.throws(() => beta.powerSum(negative, 1), /domain/);
    assert.throws(() => chi.powerSumCoefficients(negative, 1), /domain/);
    for (const k of [-1, 513, 2 ** 32, NaN, Infinity, 0.25]) {
        assert.throws(() => beta.powerSum(end, k), /exponent/);
        assert.throws(() => chi.powerSumCoefficients(end, k), /exponent/);
    }
    const twelve = new Int('12');
    const values = chi.powerSumCoefficients(twelve, 2);
    for (const x of [chi, beta, end, negative, twelve]) x.free();
    assert.deepEqual(terms(values), ['158', '197', '97', '73']);
    values.free();
});

test('Hardy Z derivatives, interval bounds and certified critical-line zeros', () => {
    const derivative = '0.791887100004178159443849074885161821706059417417913100795404131636669';
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        assert.equal(f(14.125).hardyZDerivative(87, mode).compare(new Float(derivative, 87, mode)), 0);
    }
    assert.equal(f('-0').hardyZDerivative().toString(), '-0');
    const left = f(14, 96);
    const right = f(15, 128);
    const bracket = new Interval(left, right);
    left.free();
    right.free();
    assert.equal(bracket.precision, 128);
    assert.equal(bracket.midpoint().toNumber(), 14.5);
    assert.equal(bracket.uniqueRounding(53), undefined);
    const tolerance = f('1e-22');
    const result = bracket.hardyZZero(tolerance, 96);
    assert.ok(result instanceof CertifiedZero);
    assert.equal(result.unique, true);
    assert.ok(result.evaluations > 2 && result.evaluations <= 96);
    const root = result.enclosure;
    result.free();
    bracket.free();
    const ordinate = '14.134725141734693790457251983562470270784257115699243175685567460149963';
    assert.ok(root.contains(f(ordinate, 210)));
    assert.ok(root.width().compare(tolerance) <= 0);
    assert.equal(root.uniqueRounding(53).compare(f(ordinate, 53)), 0);
    const zRange = root.hardyZ();
    const slope = root.hardyZDerivative();
    assert.equal(zRange.containsZero(), true);
    assert.equal(slope.containsZero(), false);
    for (const t of [root.lower, root.midpoint(), root.upper]) {
        assert.ok(zRange.contains(t.hardyZ(150)));
        assert.ok(slope.contains(t.hardyZDerivative(150)));
    }
    const broad = new Interval(f(14), f(26)).hardyZZero(f(12), 2);
    assert.equal(broad.unique, false);
    assert.equal(broad.evaluations, 2);
});

test('complete Hardy Z searches return independently owned intervals or fail', () => {
    const tol = f('1e-20');
    const empty = new Interval(f(8), f(10));
    assert.deepEqual(empty.hardyZZeros(tol, 96), []);
    empty.free();
    const range = new Interval(f(282), f(284));
    assert.throws(() => range.hardyZZeros(f(0), 96), /domain/);
    assert.throws(() => range.hardyZZeros(tol, 2), /resource/);
    for (const budget of [-1, 1.5, 2 ** 32, Infinity]) {
        assert.throws(() => range.hardyZZeros(tol, budget), /integer/);
    }
    const roots = range.hardyZZeros(tol, 96);
    range.free();
    assert.ok(Array.isArray(roots));
    assert.equal(roots.length, 2);
    assert.ok(roots.every(r => r instanceof Interval && r.width().compare(tol) <= 0));
    assert.ok(roots[0].upper.compare(roots[1].lower) < 0);
    tol.free();
    assert.ok(roots[0].contains(f('282.4651147650520962330272011865010242055068', 136)));
    roots[0].free();
    assert.ok(roots[1].contains(f('283.2111857332338674204938379433289382984557', 136)));
    roots[1].free();
});

test('interval endpoints round outwards and invalid brackets fail', () => {
    const third = Interval.fromRational(new Rational('1/3'), 72);
    assert.ok(third.contains(f('1/3', 140)));
    assert.ok(third.lower.compare(third.upper) < 0);
    assert.equal(third.uniqueRounding(40, 'up').compare(new Float('1/3', 40, 'up')), 0);
    assert.throws(() => new Interval(f(15), f(14)), /domain/);
    assert.throws(() => new Interval(f(13), f(14)).hardyZZero(f('1e-8'), 96), /domain/);
    const bracket = new Interval(f(14), f(15));
    assert.throws(() => bracket.hardyZZero(f(0), 96), /domain/);
    assert.throws(() => bracket.hardyZZero(f('1e-8'), 2.5), /integer/);
    assert.throws(() => bracket.hardyZZero(f('1e-8'), 2), /resource/);
    assert.throws(() => new Interval(f(65536), f(65537)).hardyZDerivative(), /resource/);
});

test('quadratic zeta coefficients, splitting, ideal counts and special values', () => {
    const k = new QuadraticZeta(-4);
    assert.equal(k.discriminant, -4);
    assert.deepEqual(terms(k.eulerFactor(2).denominator), ['1', '-1']);
    assert.deepEqual(terms(k.eulerFactor(3).denominator), ['1', '0', '-1']);
    assert.deepEqual(terms(k.eulerFactor(5).denominator), ['1', '-2', '1']);
    const series = k.coefficients(50);
    const chi = k.character;
    const zeta = DirichletSeries.zeta(50);
    assert.deepEqual(terms(series.coefficients()), terms(zeta.convolve(zeta.twist(chi)).coefficients()));
    assert.equal(k.summatory(0).toString(), '0');
    assert.equal(k.summatory(50).toString(), series.summatory(50).toString());
    // Count lattice points with x > 0 and y ≥ 0 in the Gaussian disk.
    assert.equal(k.summatory(10000000007).toString(), '7853981374');
    assert.equal(k.zetaAtNonpositive(0).toString(), '-1/4');
    assert.equal(new QuadraticZeta(5).zetaAtNonpositive(1).toString(), '1/30');
    for (const d of [1, 2, 4, -12]) assert.throws(() => new QuadraticZeta(d), /domain/);
    assert.throws(() => k.eulerFactor(9), /domain/);
    assert.throws(() => k.coefficients(2 ** 20 + 1), /resource/);
    for (const n of [-1, 2.1, 2 ** 48 + 1, NaN, Infinity]) {
        assert.throws(() => k.summatory(n), /integer/);
    }
    k.free();
    assert.equal(chi.conductor, 4);
    assert.equal(series.coefficient(5).toString(), '2');
});

test('single ideal counts from unsigned 64-bit prime powers', () => {
    const k = new QuadraticZeta(-4);
    const count = (...pairs) => k.coefficientFromPrimePowers(BigUint64Array.of(...pairs));
    assert.equal(count().toString(), '1');
    assert.equal(count(3n, 7n).toString(), '0');
    assert.equal(count(2n, 9n, 3n, 2n, 5n, 4n).toString(), '5');
    assert.throws(() => count(5n), /pairs/);
    assert.throws(() => count(5n, 0n), /domain/);
    assert.throws(() => count(3n, 1n, 9n, 2n), /domain/);
    assert.throws(() => count(5n, 1n, 5n, 2n), /domain/);
    assert.throws(() => count(5n, 1n, 3n, 2n), /domain/);
    assert.throws(() => k.coefficientFromPrimePowers(new BigUint64Array(2 ** 21 + 2)), /pairs/);
    const p = 18446744073709551557n;
    const a = count(p, (1n << 64n) - 1n);
    k.free();
    assert.equal(a.toString(), '18446744073709551616');
    assert.equal(new QuadraticZeta(-7).coefficientFromPrimePowers(BigUint64Array.of(p, 1n)).toString(), '0');
});

test('quadratic Laurent coefficients and zeta derivatives in all rounding modes', () => {
    // Independent reference values from tests/quadratic_analytic.rs.
    const k = new QuadraticZeta(-4);
    const s = z(1.25, 0.75);
    const p = 87;
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const expected = x => new Float(x, p, mode);
        const checks = [
            [k.residue(p, mode), '0.785398163397448309615660845819875721049292349843776455243736'],
            [k.finitePart(p, mode), '0.646245439894813304266473396845792790022012912963157729330386'],
            [k.eulerKronecker(p, mode), '0.822825249678847032995328716261464949475693118894850218393815'],
            [k.zeta(f(2), p, mode), '1.506703009922985030886565048182071395985447701813431030994746'],
            [k.zetaDerivative(f(2), p, mode), '-0.724567011797487292071472570901387669989144139335232307971600'],
            [k.complexZeta(s, p, mode).real, '0.991777130739338810722115154229647920691180849314412054850092'],
            [k.complexZetaDerivative(s, p, mode).imag, '0.728123471423804132973260087130816210140694964898686413353654'],
            [k.completedZeta(s, p, mode).real, '-0.044331265169963332125638391547828004714129278523055950838233'],
            [k.xi(s, p, mode).imag, '0.027685409389311993591133403101467931186269188159226844365922'],
        ];
        for (const [value, reference] of checks) {
            assert.equal(value.precision, p);
            assert.equal(value.compare(expected(reference)), 0);
        }
    }
    assert.equal(k.zeta(f(0, 105)).precision, 105);
    assert.equal(k.zeta(f(0)).toNumber(), -0.25);
    assert.equal(k.complexZeta(new ComplexValue(f(2, 73), f(0, 89))).real.precision, 89);
    assert.throws(() => k.residue(0), /precision/);
    assert.throws(() => k.eulerKronecker(88, 'bad'), /rounding/);
});

test('quadratic reflection, trivial zeros and poles', () => {
    const k = new QuadraticZeta(5);
    for (const name of ['xi', 'completedZeta']) {
        const left = k[name](z(-0.25, -0.75));
        const right = k[name](z(1.25, 0.75));
        assert.equal(left.real.compare(right.real), 0);
        assert.equal(left.imag.compare(right.imag), 0);
    }
    assert.equal(k.zetaDerivative(f(-2)).toNumber(), 0);
    assert.equal(k.completedZetaDerivative(z(-2, 0), 53).real.toNumber(), 0.10092399465555583);
    assert.equal(k.xiDerivative(z(1, 0), 53).real.toNumber(), 0.04878245704131404);
    for (const name of ['xiDerivative', 'completedZetaDerivative']) {
        const slope = k[name](z(0.5, 5), 83, 'down');
        assert.equal(slope.real.toNumber(), 0);
        assert.equal(slope.imag.precision, 83);
        assert.deepEqual(components(k[name](z(0.5, 0))), [0, 0]);
    }
    assert.throws(() => k.completedZetaDerivative(z(0, 0)), /domain/);
    assert.throws(() => k.completedZetaDerivative(z(1, 0)), /domain/);
    assert.equal(k.xi(z(0.5, 5)).imag.toNumber(), 0);
    assert.equal(k.xi(z(0, 0)).real.compare(k.xi(z(1, 0)).real), 0);
    assert.throws(() => k.zeta(f(1)), /domain/);
    assert.throws(() => k.complexZetaDerivative(z(1, 0)), /domain/);
    assert.throws(() => k.completedZeta(z(0, 0)), /domain/);
    assert.throws(() => k.completedZeta(z(1, 0)), /domain/);
});

test('Hecke translates recover exact relations for a general rational cusp form', () => {
    const basis = new ModularFormBasis(24, 4);
    const f = basis.cuspForm(basis.form(2));
    const table = new HeckePeriodRelations(24);
    assert.equal(table.weight, 24);
    assert.equal(table.dimension, 2);
    const rows = table.matrix();
    const coefficients = table.coefficients(12);
    assert.equal(rows.rows, 23);
    assert.equal(rows.cols, 2);
    const t2 = table.t2Matrix();
    const full = basis.heckeMatrix(2);
    for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 2; j++) {
            assert.equal(t2.get(i, j).toString(), full.get(i + 1, j + 1).toString());
        }
    }
    const odd = table.referenceForm(f, 7);
    const even = table.referenceForm(f, 12);
    assert.equal(table.coefficients(0), undefined);
    assert.equal(table.coefficients(24), undefined);
    assert.throws(() => table.coefficients(1.5), /integer/);
    assert.throws(() => table.referenceForm(f, 24), /domain/);
    assert.throws(() => table.referenceForm(LevelOneCuspForm.discriminant(), 7), /domain/);
    table.free();
    basis.free();
    assert.deepEqual(terms(coefficients), ['371437/2511648000', '847/60279552000']);
    assert.equal(rows.get(11, 1).compare(coefficients.get(1)), 0);
    assert.equal(f.completedL(7, 96).compare(odd.completedL(1, 96)), 0);
    assert.equal(f.completedL(12, 96).compare(even.completedL(2, 96)), 0);
    assert.equal(new HeckePeriodRelations(14).coefficients(1).length, 0);
    assert.equal(new HeckePeriodRelations(2).t2Matrix().rows, 0);
    assert.throws(() => new HeckePeriodRelations(3), /domain/);
    assert.throws(() => new HeckePeriodRelations(130), /resource/);
});

test('isolated Euler terms accept exact unsigned 64-bit indices', () => {
    const f = new EulerFactor(integers(1, -2, 1));
    for (const n of [0, 34, Number.MAX_SAFE_INTEGER, 1n << 60n, (1n << 64n) - 1n]) {
        assert.equal(f.coefficient(n).toString(), String(BigInt(n) + 1n));
        assert.equal(f.powerSum(n).toString(), '2');
    }
    const fib = new EulerFactor(integers(1, -1, -1));
    assert.equal(fib.coefficient(99).toString(), '354224848179261915075');
    assert.equal(fib.powerSum(100).toString(), '792070839848372253127');
    for (const method of ['coefficient', 'powerSum']) {
        assert.throws(() => fib[method](1n << 60n), /resource/);
        for (const n of [-1, 1.2, NaN, Infinity, 2 ** 53, -1n, 1n << 64n, '1']) {
            assert.throws(() => f[method](n), /integer|BigInt/);
        }
    }
});

test('local purity and scaled duals', () => {
    const tau = EulerFactor.ramanujan(2);
    const q = tau.determinant();
    const one = new Int('1');
    assert.equal(q.toString(), '2048');
    assert.equal(tau.isPure(q), true);
    assert.equal(tau.isPure(one), false);
    assert.throws(() => tau.isPure(new Int('0')), /domain/);
    const h = tau.realWeilPolynomial(q);
    assert.deepEqual(terms(h), ['24', '1']);
    const f = EulerFactor.fromRealWeilPolynomial(h, q);
    h.free();
    assert.deepEqual(terms(f.denominator), terms(tau.denominator));
    const adj = f.scaledAdjoint(q);
    const line = f.tensor(f.scaledDual(q)).exactQuotient(adj);
    assert.deepEqual(terms(line.denominator), ['1', '-2048']);
    const unit = line.scaleParametersRational(new Rational('1/2048'));
    assert.equal(unit.isPure(one), true);
    assert.throws(() => f.scaledDual(one), /domain/);
    assert.throws(() => f.realWeilPolynomial(one), /domain/);
    assert.throws(() => f.exactQuotient(adj), /domain/);
    assert.throws(() => EulerFactor.fromRealWeilPolynomial(integers(1, 2), q), /domain/);
});

test('recover local factors from traces and transform integral parameters', () => {
    const sums = integers(2, 5, 13);
    const factor = EulerFactor.fromPowerSums(sums);
    sums.free();
    assert.deepEqual(terms(factor.denominator), ['1', '-5', '6']);
    assert.deepEqual(terms(factor.baseChange(2).denominator), ['1', '-13', '36']);
    assert.deepEqual(terms(factor.baseChange(3).denominator), ['1', '-35', '216']);
    assert.deepEqual(terms(factor.substitutePower(2).denominator), ['1', '0', '-5', '0', '6']);
    const a = -(10n ** 40n);
    const scaled = factor.scaleParameters(new Int(String(a)));
    assert.deepEqual(terms(scaled.denominator), [1n, -5n * a, 6n * a * a].map(String));
    const recovered = EulerFactor.fromPowerSums(scaled.powerSums(2));
    assert.deepEqual(terms(recovered.denominator), terms(scaled.denominator));
    assert.equal(factor.scaleParameters(new Int('0')).degree, 0);
    assert.equal(EulerFactor.fromPowerSums(integers(0)).degree, 0);
    assert.deepEqual(terms(factor.denominator), ['1', '-5', '6']);
    for (const invalid of [[], [3, 5, 13], [2, 0, 1], [1, 0]]) {
        assert.throws(() => EulerFactor.fromPowerSums(integers(...invalid)), /domain/);
    }
    for (const method of ['baseChange', 'substitutePower']) {
        assert.throws(() => factor[method](0), /domain/);
        for (const n of [-1, 0.5, 2 ** 32, Infinity, NaN]) {
            assert.throws(() => factor[method](n), /integer/);
        }
    }
});

test('Schur traces and functors preserve repeated tableau weights and empty shapes', () => {
    const f = EulerFactor.fromParameters(integers(2, 2, -3));
    const shape = Float64Array.of(2, 1, 0);
    const trace = f.schurTrace(shape);
    const hook = f.schurFunctor(shape);
    shape.fill(0);
    assert.equal(f.schurTrace(shape).toString(), '1');
    assert.deepEqual(terms(f.schurFunctor(new Float64Array()).denominator), ['1', '-1']);
    const tall = Float64Array.of(1, 1, 1, 1);
    assert.equal(f.schurTrace(tall).toString(), '0');
    assert.equal(f.schurFunctor(tall).degree, 0);
    f.free();
    // The eight semistandard tableaux of shape (2,1) on three letters.
    const expected = EulerFactor.fromParameters(integers(-12, -12, -12, -12, 8, 8, 18, 18));
    assert.ok(trace instanceof Int && hook instanceof EulerFactor);
    assert.equal(trace.toString(), '4');
    assert.deepEqual(terms(hook.denominator), terms(expected.denominator));
});

test('Schur traces can exceed the full factor degree limit and check partition inputs', () => {
    const wide = EulerFactor.fromParameters(integers(...Array(32).fill(1)));
    const hook = Float64Array.of(2, 1);
    assert.equal(wide.schurTrace(hook).toString(), '10912');
    assert.throws(() => wide.schurFunctor(hook), /resource/);
    const f = new EulerFactor(integers(1, -3, -1));
    const max = Float64Array.of(2 ** 32 - 1, 2 ** 32 - 1);
    assert.equal(f.schurTrace(max).toString(), '-1');
    assert.deepEqual(terms(f.schurFunctor(max).denominator), ['1', '1']);
    for (const method of ['schurTrace', 'schurFunctor']) {
        assert.throws(() => f[method](Float64Array.of(2, 0, 1)), /domain/);
        assert.throws(() => f[method](Float64Array.of(1, 2)), /domain/);
        for (const bad of [-1, 1.5, 2 ** 32, NaN, Infinity]) {
            assert.throws(() => f[method](Float64Array.of(bad)), /integer/);
        }
    }
});

test('infinite series with explicit bounds for all omitted coefficients', () => {
    const a = DirichletSeries.zeta(32);
    const bound = new Rational('1');
    const x = f(2);
    const s = z(2, 3);
    const real = a.encloseSum(x, bound);
    assert.equal(real.precision, 96);
    assert.ok(real.contains(x.riemannZeta(115)));
    const box = a.encloseComplexSum(s, bound, 0, 107);
    const re = box.real, im = box.imag;
    box.free();
    assert.equal(re.precision, 107);
    assert.equal(im.precision, 107);
    const expected = s.riemannZeta(145);
    assert.ok(re.contains(expected.real));
    assert.ok(im.contains(expected.imag));
    assert.ok(a.encloseSumDerivative(x, bound).contains(x.zetaDerivative(115)));
    const derivative = a.encloseComplexSumDerivative(s, bound, 0, 107);
    const slope = s.zetaDerivative(145);
    assert.ok(derivative.real.contains(slope.real));
    assert.ok(derivative.imag.contains(slope.imag));
    assert.throws(() => a.encloseSumDerivative(x, bound, 1), /domain/);
    assert.throws(() => a.encloseComplexSumDerivative(s, bound, 0.5), /integer/);
    assert.throws(() => a.encloseSum(x, bound, 1), /domain/);
    assert.throws(() => a.encloseComplexSum(s, new Rational('-1')), /domain/);
    assert.throws(() => a.encloseSum(x, bound, 0.5), /integer/);
    assert.throws(() => a.encloseComplexSum(s, bound, 2 ** 31), /integer/);
    assert.throws(() => a.encloseSum(x, bound, 0, 0), /precision/);
    const finite = DirichletSeries.zeta(4).encloseSum(f(-2), new Rational('0'));
    assert.ok(finite.contains(f(30)));
});

test('theta slopes and increasing-branch Gram points in every rounding mode', () => {
    // mpmath references from tests/gram_points.rs.
    const t = f(-6.25, 71);
    assert.equal(t.riemannSiegelThetaDerivative().precision, 71);
    for (const mode of ['nearest', 'up', 'down', 'zero', 'away']) {
        const p = 89;
        const expected = text => new Float(text, p, mode);
        const slope = t.riemannSiegelThetaDerivative(p, mode);
        assert.equal(slope.compare(t.neg().riemannSiegelThetaDerivative(p, mode)), 0);
        assert.equal(slope.compare(expected('-0.0031835618418342011710596742450640137018712423')), 0);
        for (const [n, value] of [
            [-1, '9.66690805613019214126153552310223221303114248644'],
            [0, '17.8455995404108608168263384125190970356932874337'],
            [3068616521, '1073741823.88544777503566224737598381935104592928'],
        ]) {
            assert.equal(Float.gramPoint(n, p, mode).compare(expected(value)), 0);
        }
    }
    assert.throws(() => Float.gramPoint(-2, 80), /domain/);
    assert.throws(() => Float.gramPoint(3068616522, 80), /resource/);
    for (const n of [1.1, NaN, Infinity, 2 ** 32, -(2 ** 32)]) {
        assert.throws(() => Float.gramPoint(n, 80), /integer/);
    }
    assert.throws(() => Float.gramPoint(1, 0), /precision/);
    assert.throws(() => Float.gramPoint(1, 8161), /resource/);
    assert.throws(() => Float.gramPoint(0, 80, 'none'), /rounding/);
    assert.throws(() => f(2 ** 30 + 1).riemannSiegelThetaDerivative(), /resource/);
});

test('quadratic ideal plans outlive fields and support BigInt endpoints', () => {
    const field = new QuadraticZeta(-4);
    const through = 1n << 56n;
    const plan = new QuadraticIdealPlan(field, through);
    assert.equal(plan.through, through);
    assert.equal(plan.discriminant, -4);
    for (const n of [-1, 0.5, 2 ** 53, -1n, 1n << 64n]) {
        assert.throws(() => new QuadraticIdealPlan(field, n), /integer|BigInt/);
        assert.throws(() => plan.summatory(n), /integer|BigInt/);
    }
    assert.throws(() => new QuadraticIdealPlan(field, through + 1n), /resource/);
    field.free();
    assert.throws(() => plan.summatory(through + 1n), /domain/);
    assert.equal(plan.summatory(0n).toString(), '0');
    assert.equal(plan.summatory(10).toString(), '9');
    const count = plan.summatory((1n << 48n) + 1n);
    plan.free();
    assert.equal(count.toString(), '221069929749819');
    count.free();
});

test('power-free counts preserve unsigned 64-bit bounds', () => {
    const max = (1n << 64n) - 1n;
    assert.equal(DirichletSeries.squarefreeCount(1e12).toString(), '607927102274');
    assert.equal(DirichletSeries.powerFreeCount(3, max).toString(), '15345982395028449439');
    assert.equal(DirichletSeries.powerFreeCount(63, max).toString(), String(max - 1n));
    const all = new PowerFreePlan(2 ** 32 - 1, max);
    assert.equal(all.exponent, 2 ** 32 - 1);
    assert.equal(all.through, max);
    assert.equal(all.count(max).toString(), String(max));
    all.free();
    const squares = new PowerFreePlan(2, 1e12);
    assert.equal(squares.through, 1000000000000n);
    assert.equal(squares.count(0).toString(), '0');
    assert.equal(squares.count(10n).toString(), '7');
    assert.throws(() => squares.count(squares.through + 1n), /domain/);
    const count = squares.count(squares.through);
    squares.free();
    assert.equal(count.toString(), '607927102274');
});

test('power-free endpoints reject Number and BigInt truncation', () => {
    const plan = new PowerFreePlan(3, 100);
    for (const n of [-1, 0.1, NaN, Infinity, 2 ** 53, -1n, 1n << 64n, '100', null]) {
        assert.throws(() => DirichletSeries.squarefreeCount(n), /integer|BigInt/);
        assert.throws(() => DirichletSeries.powerFreeCount(2, n), /integer|BigInt/);
        assert.throws(() => new PowerFreePlan(3, n), /integer|BigInt/);
        assert.throws(() => plan.count(n), /integer|BigInt/);
    }
    for (const k of [-1, 0, 1, 2.5, NaN, Infinity, 2 ** 32]) {
        assert.throws(() => DirichletSeries.powerFreeCount(k, 10), /exponent/);
        assert.throws(() => new PowerFreePlan(k, 10n), /exponent/);
    }
    plan.free();
});

test('character families split orthogonality and exact moments by parity', () => {
    const all = CharacterFamily.all(5);
    assert.equal(all.count, 4);
    assert.equal(all.conductor, undefined);
    assert.deepEqual(all.countsByParity(), Uint32Array.of(2, 2));
    all.free();
    assert.equal(CharacterFamily.primitive(2).count, 0);
    const primitive = CharacterFamily.primitive(65536);
    assert.equal(primitive.orthogonality(2 ** 32 - 1, 32767), -16384);
    primitive.free();
    const f = CharacterFamily.ofConductor(15, 5);
    assert.equal(f.modulus, 15);
    assert.equal(f.conductor, 5);
    assert.equal(f.count, 3);
    assert.deepEqual(f.countsByParity(), Uint32Array.of(1, 2));
    assert.equal(f.orthogonality(1, 6), 0);
    assert.equal(f.orthogonality(1, 11), 3);
    assert.deepEqual(f.orthogonalityByParity(1, 4), Int32Array.of(1, -2));
    const a = DirichletSeries.zeta(3);
    const total = f.twistedSecondMoment(a, 3);
    const pair = f.twistedSecondMomentByParity(a, 3);
    a.free();
    f.free();
    assert.equal(total.toString(), '4');
    assert.deepEqual(terms(pair), ['0', '4']);
});

test('character family constructors and query indices are checked', () => {
    assert.throws(() => CharacterFamily.all(0), /domain/);
    assert.throws(() => CharacterFamily.primitive(65537), /resource/);
    assert.throws(() => CharacterFamily.ofConductor(8, 3), /domain/);
    const f = CharacterFamily.all(8);
    const s = DirichletSeries.zeta(3);
    for (const n of [-1, 1.2, NaN, Infinity, 2 ** 32]) {
        assert.throws(() => CharacterFamily.primitive(n), /integer/);
        assert.throws(() => CharacterFamily.ofConductor(8, n), /integer/);
        assert.throws(() => f.orthogonality(n, 1), /integer/);
        assert.throws(() => f.orthogonalityByParity(1, n), /integer/);
        assert.throws(() => f.twistedSecondMoment(s, n), /integer/);
        assert.throws(() => f.twistedSecondMomentByParity(s, n), /integer/);
    }
    assert.throws(() => f.twistedSecondMoment(s, 4), /domain/);
    assert.throws(() => f.twistedSecondMomentByParity(s, 4), /domain/);
    s.free();
    f.free();
});

test('large exact sums and shared Möbius queries preserve endpoints above 32 bits', () => {
    const s = DirichletSeries;
    assert.equal(s.divisorCountSummatory(2 ** 48).toString(), '9408440707221636');
    assert.equal(s.divisorSigmaSummatory(1, 1e12).toString(), '822467033425357340138978');
    assert.equal(s.divisorSigmaSummatory(2, 1e12).toString(), '400685634387260677698918846901198264');
    for (const k of [0, 2, 7, 512]) {
        const table = s.divisorSigma(k, 16);
        assert.equal(s.divisorSigmaSummatory(k, 16).compare(table.summatory(16)), 0);
    }
    assert.equal(s.mertens(1e6).toString(), '212');
    assert.equal(s.eulerPhiSummatory(1e6).toString(), '303963552392');
    const plan = new MertensPlan(1e10);
    assert.equal(plan.through, 1e10);
    assert.deepEqual(terms(plan.mertensAndTotient(0)), ['0', '0']);
    assert.equal(plan.mertens(1e8).toString(), '1928');
    assert.equal(plan.eulerPhiSummatory(1e8).toString(), '3039635516365908');
    const pair = plan.mertensAndTotient(1e10);
    plan.free();
    assert.ok(pair instanceof IntVector);
    assert.deepEqual(terms(pair), ['-33722', '30396355092886216366']);
});

test('summatory endpoints, exponents and plan ceilings reject invalid input', () => {
    const s = DirichletSeries;
    const plan = new MertensPlan(100);
    for (const n of [-1, 0.5, NaN, Infinity, 2 ** 48 + 1]) {
        assert.throws(() => s.divisorCountSummatory(n), /integer/);
        assert.throws(() => s.divisorSigmaSummatory(1, n), /integer/);
        assert.throws(() => s.mertens(n), /integer/);
        assert.throws(() => s.eulerPhiSummatory(n), /integer/);
        assert.throws(() => new MertensPlan(n), /integer/);
        assert.throws(() => plan.mertensAndTotient(n), /integer/);
    }
    for (const n of [101, 2 ** 32]) {
        assert.throws(() => plan.mertens(n), /domain/);
        assert.throws(() => plan.eulerPhiSummatory(n), /domain/);
        assert.throws(() => plan.mertensAndTotient(n), /domain/);
    }
    const over = 2 ** 40 + 1;
    assert.throws(() => s.divisorSigmaSummatory(2, over), /resource/);
    assert.throws(() => s.divisorSigmaSummatory(512, 2 ** 20), /resource/);
    assert.throws(() => s.divisorSigmaSummatory(513, 0), /integer/);
    assert.throws(() => s.eulerPhiSummatory(over), /resource/);
    assert.throws(() => s.mertens(over), /resource/);
    assert.throws(() => new MertensPlan(over), /resource/);
});

test('Rankin–Cohen brackets, cusp Hecke action and exact local factors', () => {
    const e4 = QExpansion.eisenstein(4, 32);
    const e6 = QExpansion.eisenstein(6, 32);
    const delta = QExpansion.discriminant(32);
    for (const [bracket, multiplier] of [
        [e4.rankinCohen(e6, 4, 6, 1), '-3456'],
        [e4.rankinCohen(e4, 4, 4, 2), '4800'],
    ]) {
        assert.deepEqual(terms(bracket.coefficients()), terms(delta.scale(new Rational(multiplier)).coefficients()));
    }
    assert.throws(() => e4.rankinCohen(e6, 4, 6, 0.5), /integer/);
    assert.throws(() => e4.rankinCohen(e6, 513, 6, 1), /integer/);
    assert.throws(() => e4.rankinCohen(e6, 4, 6, 513), /integer/);
    const b = new ModularFormBasis(24, 2);
    assert.equal(b.cuspDimension, 2);
    const square = b.cuspForm(b.form(2));
    const image = square.hecke(2);
    assert.ok(image instanceof LevelOneCuspForm);
    assert.deepEqual(terms(image.qExpansion(16).coefficients()), terms(square.qExpansion(32).hecke(24, 2).coefficients()));
    assert.equal(b.cuspHeckeTrace(2).toString(), '1080');
    const matrix = b.cuspHeckeMatrix(2);
    const polynomial = b.cuspHeckePolynomial(2);
    const local = b.cuspEulerFactor(2);
    assert.ok(matrix instanceof IntMatrix && polynomial instanceof IntVector && local instanceof EulerFactor);
    for (const m of [0, 65537, 0.25, 2 ** 32]) {
        for (const method of ['cuspHeckeMatrix', 'cuspHeckePolynomial', 'cuspHeckeTrace', 'cuspEulerFactor']) {
            assert.throws(() => b[method](m), /domain|resource|integer/);
        }
        assert.throws(() => square.hecke(m), /domain|resource|integer/);
    }
    assert.throws(() => b.cuspEulerFactor(4), /domain/);
    b.free();
    assert.deepEqual([matrix.rows, matrix.cols], [2, 2]);
    assert.equal(matrix.get(1, 0).toString(), '20736000');
    assert.deepEqual(terms(polynomial), ['-20468736', '-1080', '1']);
    assert.deepEqual(terms(local.denominator), ['1', '-1080', '-3691520', '-9059696640', '70368744177664']);
    const empty = new ModularFormBasis(14, 0);
    assert.equal(empty.cuspDimension, 0);
    assert.equal(empty.cuspHeckeMatrix(3).rows, 0);
    assert.deepEqual(terms(empty.cuspHeckePolynomial(2)), ['1']);
    assert.equal(empty.cuspEulerFactor(2).degree, 0);
});

test('weight-one Eisenstein series own their characters and exact coefficients', () => {
    const { EisensteinSeries } = require('../pkg/lfunctions/puremp.js');
    const one = Character.principal(1);
    const beta = Character.quadratic(-4);
    const f = new EisensteinSeries(1, one, beta);
    const g = new EisensteinSeries(1, beta, one);
    assert.throws(() => new EisensteinSeries(2, one, beta), /domain/);
    assert.throws(() => new EisensteinSeries(1.5, one, beta), /integer/);
    one.free();
    beta.free();
    assert.equal(f.level, 4);
    assert.equal(f.weight, 1);
    assert.equal(f.isQuasimodular(), false);
    assert.equal(f.constantTerm().toString(), '1/4');
    assert.equal(g.coefficient(0).toString(), '1/4');
    assert.equal(f.coefficient(65537).toString(), '2');
    assert.equal(f.coefficient(2 ** 32 - 1).toString(), '0');
    assert.throws(() => f.coefficient(2 ** 32), /integer/);
    assert.throws(() => f.eulerFactor(9), /domain/);
    assert.throws(() => f.qExpansion(65537), /resource/);
    assert.throws(() => f.coefficients(2 ** 20 + 1), /resource/);
    const first = f.firstCharacter;
    const second = f.secondCharacter;
    const q = f.qExpansion(10);
    const a = f.coefficients(5);
    const local = f.eulerFactor(3);
    f.free();
    g.free();
    assert.deepEqual([first.modulus, second.modulus], [1, 4]);
    assert.equal(q.coefficient(5).toString(), '2');
    assert.deepEqual(terms(a.coefficients()), ['1', '1', '0', '1', '2']);
    assert.deepEqual(terms(local.denominator), ['1', '0', '-1']);
    for (const handle of [first, second, q, a, local]) handle.free();
});

test('consecutive Hecke traces form an owned Dirichlet series', () => {
    const b = new ModularFormBasis(24, 2);
    const traces = b.cuspHeckeTraces(3);
    const empty = b.cuspHeckeTraces(0);
    assert.equal(empty.through, 0);
    empty.free();
    for (const n of [-1, 1.5, Infinity, NaN, 2 ** 32]) {
        assert.throws(() => b.cuspHeckeTraces(n), /integer/);
    }
    assert.throws(() => b.cuspHeckeTraces(65537), /resource/);
    b.free();
    assert.ok(traces instanceof DirichletSeries);
    assert.equal(traces.through, 3);
    const coefficients = traces.coefficients();
    traces.free();
    assert.deepEqual(terms(coefficients), ['2', '1080', '339480']);
    coefficients.free();
});

test('trace forms and normalized Hecke eigenforms retain owned polynomial rows', () => {
    const { HeckeEigenforms } = require('../pkg/lfunctions/puremp.js');
    const b = new ModularFormBasis(24, 2);
    const f = b.cuspEigenforms();
    const trace = b.cuspTraceForm();
    assert.ok(f instanceof HeckeEigenforms);
    assert.ok(trace instanceof LevelOneCuspForm);
    assert.equal(b.cuspHeckeProductTrace(2, 2).toString(), '42103872');
    assert.deepEqual(terms(b.cuspHeckePowerTraces(2, 2)), ['2', '1080', '42103872']);
    assert.throws(() => b.cuspHeckeProductTrace(2, 0), /domain/);
    assert.throws(() => b.cuspHeckePowerTraces(2, 65537), /resource/);
    b.free();
    assert.deepEqual([f.weight, f.dimension, f.through], [24, 2, 2]);
    assert.equal(trace.coefficient(3).toString(), '339480');
    assert.deepEqual(terms(f.polynomial()), ['-20468736', '-1080', '1']);
    assert.deepEqual(terms(f.denominator()), ['-1080', '2']);
    assert.deepEqual(terms(f.coefficientNumerator(0)), ['0', '0']);
    assert.deepEqual(terms(f.coefficientNumerator(3)), ['-2176311456', '339480']);
    const coords = f.coordinateNumerators();
    const table = f.coefficientNumerators();
    f.free();
    trace.free();
    assert.deepEqual([coords.rows, coords.cols], [2, 2]);
    assert.deepEqual([table.rows, table.cols], [3, 2]);
    assert.equal(coords.get(1, 0).toString(), '41689152');
    assert.equal(coords.get(1, 1).toString(), '-312');
    assert.equal(table.get(0, 1).toString(), '0');
    assert.equal(table.get(2, 0).toString(), '40937472');
    coords.free();
    table.free();
});

test('real embeddings use exact T_2 order for every coefficient', () => {
    const { HeckeEmbeddings, FloatVector } = require('../pkg/lfunctions/puremp.js');
    const basis = new ModularFormBasis(24, 2);
    const forms = basis.cuspEigenforms();
    basis.free();
    for (const bits of [0, -1, 1.25, NaN, Infinity, 2 ** 32]) {
        assert.throws(() => forms.realEmbeddings(bits), /precision/);
    }
    assert.throws(() => forms.realEmbeddings(4097), /resource/);
    const plan = forms.realEmbeddings(53);
    forms.free();
    assert.ok(plan instanceof HeckeEmbeddings);
    assert.deepEqual([plan.weight, plan.dimension, plan.through, plan.precision], [24, 2, 2, 53]);
    assert.throws(() => plan.eigenvalue(2), /domain/);
    assert.throws(() => plan.coefficient(2, 3), /domain/);
    assert.throws(() => plan.coefficientInterval(2, 1), /domain/);
    assert.throws(() => plan.conjugates(65537), /resource/);
    for (const invalid of [-1, 1.25, NaN, Infinity, 2 ** 32]) {
        assert.throws(() => plan.coefficient(invalid, 1), /integer/);
        assert.throws(() => plan.coefficientInterval(0, invalid), /integer/);
        assert.throws(() => plan.conjugates(invalid), /integer/);
    }
    assert.throws(() => plan.eigenvalue(0, 'bad'), /rounding/);
    assert.throws(() => plan.coefficient(0, 3, 'bad'), /rounding/);
    assert.throws(() => plan.conjugates(3, 'bad'), /rounding/);
    const root = plan.eigenvalue(0);
    const values = plan.conjugates(3);
    const box = plan.coefficientInterval(1, 3);
    const down = plan.coefficient(1, 3, 'down');
    const up = plan.coefficient(1, 3, 'up');
    plan.free();
    assert.equal(root.toNumber(), -4016.351171716245);
    assert.ok(values instanceof FloatVector && values.length === 2);
    const x = values.get(0), y = values.get(1);
    values.free();
    assert.equal(x.toNumber(), 388444.85624237976);
    assert.equal(y.toNumber(), -48964.85624237977);
    assert.ok(box instanceof Interval && box.contains(y));
    const lo = box.lower, hi = box.upper;
    box.free();
    assert.equal(lo.compare(down), 0);
    assert.equal(hi.compare(up), 0);
    assert.equal(lo.compare(hi), -1);
    for (const value of [root, x, y, lo, hi, down, up]) value.free();
});

test('isolated Fourier coefficients respect the wasm32 index range', () => {
    const b = new ModularFormBasis(12, 1);
    const delta = b.cuspTraceForm();
    const f = b.cuspEigenforms();
    const n = 65521 ** 2;
    assert.equal(delta.coefficient(n).toString(), ramanujanTau(n).toString());
    assert.deepEqual(terms(f.coefficientNumerator(n)), [ramanujanTau(n).toString()]);
    assert.equal(delta.coefficient(131072).toString(), '14424036051134190424902598656');
    for (const x of [-1, 1.5, Infinity, 2 ** 32, NaN]) {
        assert.throws(() => delta.coefficient(x), /integer/);
        assert.throws(() => f.coefficientNumerator(x), /integer/);
    }
    assert.throws(() => delta.coefficient(65537), /resource/);
    assert.throws(() => f.coefficientNumerator(65537), /resource/);
    assert.throws(() => new ModularFormBasis(14, 0).cuspEigenforms(), /domain/);
    assert.throws(() => new ModularFormBasis(3, 0).cuspTraceForm(), /domain/);
    delta.free();
    f.free();
    b.free();
});

test('large cusp operators and characteristic polynomial reconstruction on wasm32', () => {
    const small = new ModularFormBasis(24, 2);
    const t = small.cuspHeckeMatrix(8209);
    assert.equal(t.get(0, 0).add(t.get(1, 1)).compare(small.cuspHeckeTrace(8209)), 0);
    const b = new ModularFormBasis(240, 40);
    const polynomial = b.cuspHeckePolynomial(2);
    assert.equal(polynomial.length, b.cuspDimension + 1);
    assert.equal(polynomial.get(20).toString(), '1');
    assert.equal(polynomial.get(19).compare(b.cuspHeckeTrace(2).neg()), 0);
});

test('Sturm half-lines and signed queries include only the right endpoint', () => {
    const p = rationals(1, '-7/2', 2, 2);
    const s = new SturmSequence(p);
    p.free();
    const left = new Rational('-3'), lo = new Rational('-2'), hi = new Rational('1/2');
    assert.equal(s.countRealRootsAtMost(lo), 1);
    assert.equal(s.countRealRootsGreaterThan(lo), 1);
    assert.equal(s.countRealRootsAtMost(hi), 2);
    assert.equal(s.countRealRootsGreaterThan(hi), 0);
    const shared = rationals('1/2', -1);
    const negative = rationals(-2, -1);
    const constant = rationals(-1);
    const zero = rationals();
    assert.equal(s.tarskiQuery(shared, lo, hi), 0);
    assert.equal(s.tarskiQuery(shared, left, hi), 1);
    assert.equal(s.tarskiQuery(shared, hi, left), 0);
    assert.equal(s.tarskiQuery(negative, lo, hi), -1);
    assert.equal(s.tarskiQuery(constant, left, hi), -2);
    assert.equal(s.tarskiQuery(zero, left, hi), 0);
    const tooLong = rationals(...Array(130).fill(0));
    const tooLarge = rationals(1n << 16384n);
    assert.throws(() => s.tarskiQuery(tooLong, lo, hi), /resource/);
    assert.throws(() => s.tarskiQuery(tooLarge, lo, hi), /resource/);
    for (const x of [s, left, lo, hi, shared, negative, constant, zero, tooLong, tooLarge]) x.free();

    const base = rationals(-1, ...Array(127).fill(0), 1);
    const highDegree = new SturmSequence(base);
    base.free();
    const a = new Rational('0'), b = new Rational('2');
    const q = rationals(...Array(23).fill(0), 1);
    assert.equal(highDegree.tarskiQuery(q, a, b), 1);
    q.push(b);
    assert.throws(() => highDegree.tarskiQuery(q, a, b), /resource/);
    for (const x of [highDegree, a, b, q]) x.free();
});

test('Sturm intervals, distinct roots and directed rounding', () => {
    function chain(...cs) {
        const v = new RationalVector();
        for (const c of cs) {
            const q = new Rational(String(c));
            v.push(q);
            q.free();
        }
        try {
            return new SturmSequence(v);
        } finally {
            v.free();
        }
    }
    const p = chain(1, '-7/2', 2, 2);
    const lo = new Rational('-2'), hi = new Rational('1/2');
    assert.equal(p.distinctDegree, 2);
    assert.equal(p.realRootCount, 2);
    assert.equal(p.hasAllRootsIn(lo, hi), true);
    assert.equal(p.countRealRootsIn(lo, hi), 1);
    assert.deepEqual(terms(p.squarefreePart()), ['-1', '3/2', '1']);
    const pairs = p.isolateRealRoots();
    assert.equal(pairs.length, 4);
    for (let i = 0; i < 2; ++i) {
        const b = p.isolateRealRoot(i);
        assert.equal(p.countRealRootsIn(b.get(0), b.get(1)), 1);
        assert.deepEqual(terms(b), terms(pairs).slice(2 * i, 2 * i + 2));
    }
    const roots = p.realRoots(77);
    p.free();
    assert.equal(roots.get(0).toNumber(), -2);
    assert.equal(roots.get(1).toNumber(), 0.5);
    const q = chain(-2, 0, 1);
    for (const mode of ['nearest', 'zero', 'away', 'up', 'down']) {
        assert.equal(q.realRoot(1, 127, mode).compare(f(2).sqrt(127, mode)), 0);
    }
    assert.throws(() => q.realRoot(2, 50), /bounds/);
    assert.throws(() => q.isolateRealRoot(1.25), /integer/);
    assert.throws(() => q.realRoots(4097), /precision/);
    assert.throws(() => q.realRoots(12, 'bad'), /rounding/);
    assert.throws(() => chain(...Array(130).fill(1)), /limit/);
    assert.equal(chain().realRoots(65).length, 0);
    assert.equal(chain(1, 0, 1).hasAllRootsIn(lo, hi), false);
});

test('rational local factors reconstruct exactly and accept full-width indices', () => {
    const z = new EulerFactor(integers(1,-1));
    const series = z.quotient(z.substitutePower(2)).reduced();
    assert.deepEqual(terms(series.numerator), ['1','1']);
    assert.deepEqual(terms(series.denominator), ['1']);
    assert.deepEqual(terms(series.coefficients(3)), ['1','1','0','0']);
    assert.deepEqual(terms(series.powerSums(3)), ['-1','1','-1','1']);
    const r = new EulerRatio(integers(1,1), integers(1,-1));
    const a = EulerRatio.fromCoefficients(r.coefficients(9),1,1);
    const b = EulerRatio.fromPowerSums(r.powerSums(9),1,1);
    assert.equal(a.coefficient((1n << 64n)-1n).toString(), '2');
    assert.equal(b.powerSum((1n << 64n)-1n).toString(), '2');
    assert.equal(a.tensor(b).powerSum(5).toString(), '4');
    assert.equal(a.mul(b).div(b).reduced().coefficient(6).toString(), '2');
    assert.equal(a.baseChange(2).reduced().coefficient(6).toString(), '0');
    assert.equal(series.reciprocal().toEulerFactor().coefficient(3).toString(), '-1');
    assert.equal(r.scaleParameters(new Int('-3')).coefficient(3).toString(), '-54');
    assert.throws(() => EulerRatio.fromCoefficients(integers(1,2,5),1,1), /domain/);
    assert.throws(() => r.powerSum(Number.MAX_SAFE_INTEGER+1));
    assert.throws(() => r.substitutePower(0.5), /integer/);
    assert.throws(() => series.toEulerFactor(), /domain/);
});

test('ratio providers copy results, propagate exceptions and validate types', () => {
    const r = new EulerRatio(integers(1,1),integers(1));
    const plan = new EulerProductPlan(10);
    const seen = [];
    const a = plan.expandRatios(p => { seen.push(p); return r; });
    assert.deepEqual(seen,[2,3,5,7]);
    const b = DirichletSeries.fromEulerRatios(10,() => r);
    const boom = new Error('only this error');
    assert.throws(() => plan.expandRatios(() => { throw boom; }), x => x === boom);
    assert.throws(() => plan.expandRatios(() => EulerFactor.ramanujan(2)), /EulerRatio/);
    r.free();
    plan.free();
    assert.deepEqual(terms(a.coefficients()), terms(b.coefficients()));
    assert.equal(a.summatory(10).toString(), '7');
});

test('primitive Hardy phases, values and signed contour counts', () => {
    const chi = quartic();
    const t = f(0);
    const [z, derivative] = chi.hardyZAndDerivative(t, 53);
    assert.equal(z.toNumber(), 0.793967590477195);
    assert.equal(derivative.toNumber(), 0.0720372801388279);
    const reflected = chi.conjugate();
    for (const mode of ['nearest', 'down', 'up', 'zero', 'away']) {
        const [v, d] = chi.hardyZAndDerivative(f(-4), 82, mode);
        assert.equal(v.compare(chi.hardyZ(f(-4), 82, mode)), 0);
        assert.equal(d.compare(chi.hardyZDerivative(f(-4), 82, mode)), 0);
        assert.equal(v.compare(reflected.hardyZ(f(4), 82, mode)), 0);
        assert.equal(chi.hardyThetaDerivative(f(-4), 82, mode).compare(
            reflected.hardyThetaDerivative(f(4), 82, mode)), 0);
    }
    assert.equal(chi.hardyTheta(f(4)).toNumber(), -reflected.hardyTheta(f(-4)).toNumber());
    const w = new Interval(f(-10), f(10));
    const tol = f('1e-18');
    const roots = chi.hardyZZeros(w, tol, 1024);
    assert.deepEqual(roots.map(r => r.midpoint().toFixed(6)),
        ['-9.442931', '-4.132904', '6.183578', '8.457229']);
    assert.equal(chi.criticalStripZeroCount(w, 1024), roots.length);
    assert.equal(f(30).zetaZeroCount(256), 3);
    for (const r of roots) {
        assert.equal(chi.hardyZInterval(r).containsZero(), true);
        assert.equal(chi.hardyZDerivativeInterval(r).containsZero(), false);
        r.free();
    }
    const root = chi.hardyZZero(new Interval(f(-4.2), f(-4)), tol, 128);
    assert.equal(root.unique, true);
    assert.throws(() => chi.hardyZZeros(w, tol, 1), /resource/);
    assert.throws(() => chi.hardyZZeros(w, tol, 2.25), /budget/);
    assert.throws(() => chi.criticalStripZeroCount(w, -1), /budget/);
    assert.throws(() => chi.induce(15).hardyZ(t), /domain/);
    assert.throws(() => chi.hardyZ(f(-65537)), /resource/);
    assert.throws(() => f(65537).zetaZeroCount(128), /resource/);
    chi.free();
    const r = root.enclosure;
    root.free();
    assert.equal(r.midpoint().toFixed(6), '-4.132904');
});

test('exact Mangoldt values keep BigInt indices and character phases', () => {
    const { vonMangoldt } = require('../pkg/lfunctions/puremp.js');
    const largestPrime = (1n << 64n) - 59n;
    const a = vonMangoldt(largestPrime);
    assert.equal(a.source, 'arithmetic');
    assert.equal(a.index, largestPrime);
    assert.equal(a.prime, largestPrime);
    assert.equal(a.power, 1);
    assert.equal(a.order, 1);
    assert.equal(a.exponent, 0);
    const chi = quartic();
    const b = chi.vonMangoldt(1n << 63n);
    const c = chi.vonMangoldt(25);
    const z = chi.induce(15).vonMangoldt(3);
    chi.free();
    assert.deepEqual([b.prime, b.power, b.exponent, b.order], [2n, 63, 3, 4]);
    const value = b.enclosure(80);
    b.free();
    assert.equal(value.real.containsZero(), true);
    assert.equal(value.imag.contains(f(2).ln().neg()), true);
    for (const zero of [c, z, vonMangoldt(1), vonMangoldt(36)]) {
        assert.equal(zero.isZero(), true);
        assert.equal(zero.power, 0);
        assert.equal(zero.prime, undefined);
        assert.equal(zero.order, undefined);
        assert.equal(zero.exponent, undefined);
        zero.free();
    }
    for (const n of [0, -1, 3.5, 2 ** 53, 1n << 64n, -1n, '3']) {
        assert.throws(() => vonMangoldt(n));
    }
});

test('certified zeta tables, snapshots, finite Landau sums and coefficient decisions', () => {
    const { FloatVector, ZetaZeroTable } = require('../pkg/lfunctions/puremp.js');
    const t = f(128);
    const table = ZetaZeroTable.isolate(new Interval(f(0), t), f('1e-18'), 4096);
    assert.equal(table.precision, 96);
    assert.equal(table.completeThrough, undefined);
    const incomplete = table.mangoldtPlan();
    const loose = incomplete.zeroTailBound(2, 14);
    assert.equal(table.certifyThrough(t, 512), true);
    assert.equal(table.completeThrough.compare(t), 0);
    const row = new FloatVector();
    const first = table.get(0);
    row.push(first.lower);
    assert.throws(() => ZetaZeroTable.fromBrackets(row), /endpoints/);
    row.push(first.upper);
    const partial = ZetaZeroTable.fromBrackets(row);
    assert.equal(partial.length, 1);
    assert.equal(partial.certifyThrough(f(16), 512), true);
    assert.equal(partial.certifyThrough(t, 512), false);
    assert.equal(partial.completeThrough.compare(f(16)), 0);
    const next = ZetaZeroTable.isolate(new Interval(f(16), f(30)), f('1e-18'), 1024);
    const joined = next.merged(partial);
    assert.equal(joined.length, 3);
    assert.equal(joined.completeThrough.compare(f(16)), 0);
    assert.equal(joined.certifyThrough(f(30), 512), true);
    assert.equal(next.completeThrough, undefined);
    assert.throws(() => partial.merged(table), /domain/);
    row.push(first.lower);
    row.push(first.upper);
    assert.throws(() => ZetaZeroTable.fromBrackets(row), /domain/);
    assert.throws(() => table.get(table.length), /bounds/);
    assert.throws(() => table.get(-1), /index/);
    assert.equal(table.exponentialSum(f(0)).real.contains(f(table.length)), true);
    assert.equal(table.remainingReciprocalMass().upper.compare(f(0)), 1);
    assert.equal(table.landauCoefficients(2, 3, t).length, 3);
    const sum = table.landauSum(2n, t);
    const plan = table.mangoldtPlan();
    table.free();
    const tight = plan.zeroTailBound(2, 14);
    assert.equal(tight.compare(loose), -1);
    assert.equal(incomplete.zeroTailBound(2, 14).compare(loose), 0);
    const r = plan.recover(2, 14);
    const ln2 = f(2, 160).ln();
    assert.equal(r.index, 2n);
    assert.equal(r.value.real.contains(ln2), true);
    assert.equal(sum.real.contains(ln2), false);
    assert.equal(r.zeroTail.compare(tight), 0);
    assert.equal(r.zeros.imag.containsZero(), true);
    assert.equal(r.pole.lower.compare(f(0)), 1);
    assert.equal(r.trivialZeros.lower.compare(f(0)), 1);
    assert.equal(r.primePowerCoefficient(2).real.contains(f(1)), true);
    assert.throws(() => r.primePowerCoefficient(4), /domain/);
    const exact = r.identify();
    r.free();
    assert.deepEqual([exact.source, exact.prime, exact.power], ['spectral', 2n, 1]);
    assert.equal(plan.resolve(1).source, 'arithmetic');
    assert.equal(plan.resolve(2).source, 'spectral');
    assert.equal(plan.recover(6, 8).certifiesZero(), true);
    assert.equal(plan.recover(6, 8).identify().isZero(), true);
    assert.equal(plan.recover(3).zeroTail.compare(plan.zeroTailBound(3, plan.suggestedOrder(3))), 0);
    assert.throws(() => plan.recover(2, 3), /domain/);
    assert.throws(() => plan.recover(2, 4.5), /order/);
    assert.throws(() => plan.resolve(1n << 64n), /BigInt/);
    const empty = ZetaZeroTable.isolate(new Interval(f(0), f(1)), f('1e-16'), 64);
    const short = empty.mangoldtPlan();
    empty.free();
    assert.equal(short.recover(2).identify(), undefined);
    assert.equal(short.resolve(2).source, 'arithmetic');
});

test('signed zero tables retain the character and certify nonreal coefficients', () => {
    const { DirichletZeroTable, FloatVector } = require('../pkg/lfunctions/puremp.js');
    const chi = quartic();
    const table = DirichletZeroTable.isolate(chi, new Interval(f(-72), f(72)), f('1e-17'), 8192);
    const row = new FloatVector();
    const first = table.get(0);
    row.push(first.lower);
    row.push(first.upper);
    const single = DirichletZeroTable.fromBrackets(chi, row);
    const next = new FloatVector();
    next.push(table.get(1).lower);
    next.push(table.get(1).upper);
    assert.equal(single.merged(DirichletZeroTable.fromBrackets(chi, next)).length, 2);
    assert.throws(() => single.merged(table), /domain/);
    chi.free();
    assert.equal(single.length, 1);
    assert.equal(single.character.exponent(2), 1);
    assert.equal(table.certifyThrough(f(72), 512), true);
    assert.equal(table.landauCoefficients(2, 3, f(72))[0].imag instanceof Interval, true);
    const plan = table.mangoldtPlan();
    table.free();
    const r = plan.recover(2, 10);
    plan.free();
    const c = r.identify();
    assert.deepEqual([c.source, c.prime, c.exponent, c.order], ['spectral', 2n, 1, 4]);
    assert.equal(r.value.imag.contains(f(2, 160).ln()), true);
});
