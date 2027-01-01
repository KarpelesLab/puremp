// Load the browser-targeted module with its own WebAssembly memory. Supply
// the application/wasm response a browser would receive from the server.
import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import { test } from 'node:test';

const js = await readFile(new URL('../pkg/web/lfunctions/puremp.js', import.meta.url));
const bytes = await readFile(new URL('../pkg/web/lfunctions/puremp_bg.wasm', import.meta.url));
const {
    CharacterFamily, PeriodicDirichletSeries, PowerFreePlan,
    default: init, Float, Int, Rational, ComplexValue, Interval, DirichletCharacter,
    ZetaZeroTable, vonMangoldt,
    DirichletSeries, EulerFactor, EulerRatio, EulerProductPlan, QuadraticZeta, QuadraticIdealPlan, MertensPlan,
    QExpansion, ModularFormBasis, HeckePeriodRelations, EisensteinSeries,
    RationalVector, SturmSequence,
} = await import('data:text/javascript;base64,' + js.toString('base64'));
await init({
    module_or_path: new Response(bytes, { headers: { 'Content-Type': 'application/wasm' } })
});

const f = x => new Float(String(x), 96);

test('web special functions, Gram points and certified critical-line zeros', () => {
    assert.equal(f(-8).powRatio(-4n, 6).toNumber(), 0.25);
    const beta = DirichletCharacter.quadratic(-4);
    const value = beta.l(f(1));
    beta.free();
    assert.equal(value.toFixed(16), '0.7853981633974483');
    const g = Float.gramPoint(0, 96);
    assert.equal(g.toFixed(12), '17.845599540411');
    assert.equal(g.riemannSiegelThetaDerivative().compare(f(0)), 1);
    assert.throws(() => Float.gramPoint(-2, 96), /domain/);
    const bracket = new Interval(f(14), f(15));
    const root = bracket.hardyZZero(f('1e-20'), 96);
    bracket.free();
    assert.equal(root.unique, true);
    const enclosure = root.enclosure;
    root.free();
    assert.equal(enclosure.hardyZ().containsZero(), true);
    assert.equal(enclosure.hardyZDerivative().containsZero(), false);
    const range = new Interval(f(14), f(26));
    const roots = range.hardyZZeros(f('1e-20'), 256);
    range.free();
    assert.deepEqual(roots.map(r => r.midpoint().toFixed(6)), ['14.134725', '21.022040', '25.010858']);
    for (const r of roots) r.free();
});

test('web logarithmic derivatives preserve their sign and own their values', () => {
    const zeta = DirichletCharacter.principal(1);
    const x = f(2);
    const s = new ComplexValue(f(1), f(1));
    const a = zeta.lLogDerivative(x);
    const b = zeta.complexLLogDerivative(s);
    zeta.free();
    assert.equal(a.compare(x.zetaLogDerivative()), 0);
    assert.equal(a.toNumber(), -0.5699609930945329);
    assert.equal(b.real.compare(s.zetaLogDerivative().real), 0);
    assert.equal(b.imag.toNumber(), 0.8258984672396207);
    assert.throws(() => f(-2).zetaLogDerivative(), /domain/);
    for (const v of [a, b, s, x]) v.free();
});

test('web character power sums own their exact result and coefficients', () => {
    const chi = DirichletCharacter.quadratic(-4);
    const end = new Int('12');
    const sum = chi.powerSum(end, 2);
    const row = chi.powerSumCoefficients(end, 2);
    chi.free();
    end.free();
    const plus = row.get(0);
    const minus = row.get(1);
    row.free();
    assert.equal(sum.toString(), '-72');
    assert.equal(plus.toString(), '107');
    assert.equal(minus.toString(), '179');
    for (const x of [sum, plus, minus]) x.free();
});

test('web periodic series and completed slopes own their results', () => {
    const chi = DirichletCharacter.quadratic(-4);
    const h = PeriodicDirichletSeries.fromCharacter(chi);
    const one = new ComplexValue(f(1), f(0));
    const [a, b] = h.complexValueAndDerivative(one);
    const v = h.valueAtNonpositive(0);
    h.free();
    assert.equal(v.get(0).toString(), '1/2');
    assert.equal(a.real.toFixed(16), '0.7853981633974483');
    assert.equal(b.real.compare(chi.lDerivative(f(1))), 0);
    assert.equal(one.gammaRDerivative().real.toNumber(), -1.5541199559354117);
    assert.equal(chi.completedLDerivative(one).imag.toNumber(), 0);
    for (const x of [chi, one, a, b, v]) x.free();
});

test('web normalized Dirichlet roots own their finite coefficients', () => {
    const square = DirichletSeries.divisorSigma(0, 30);
    const zeta = square.root(2n);
    const mu = square.powRatio(-1, 2);
    square.free();
    const x = zeta.coefficient(30);
    const y = mu.coefficient(30);
    assert.throws(() => zeta.root(2), /domain/);
    zeta.free();
    mu.free();
    assert.equal(x.toString(), '1');
    assert.equal(y.toString(), '-1');
    x.free();
    y.free();
});

test('web Euler-product callback, finite sums and coefficient bounds', () => {
    const zeta = DirichletSeries.zeta(3);
    const local = zeta.eulerFactor(2);
    const plan = new EulerProductPlan(100);
    const seen = [];
    const longer = plan.expand(p => {
        seen.push(p);
        return local;
    });
    assert.equal(seen.length, 25);
    assert.equal(seen.at(-1), 97);
    assert.throws(() => plan.expand(() => { throw new Error('bad factor'); }), /bad factor/);
    local.free();
    plan.free();
    const result = longer.encloseSum(f(12), new Rational('1')).uniqueRounding(53);
    assert.equal(result.toNumber(), 1.000246086553308);
    const b = zeta.logDerivativeCoefficients();
    zeta.free();
    const rebuilt = DirichletSeries.fromLogDerivativeCoefficients(b);
    b.free();
    assert.equal(rebuilt.partialSumAtInteger(1).toString(), '11/6');
    assert.equal(rebuilt.partialSum(f(1), 53).toNumber(), 11 / 6);
    const c = rebuilt.complexPartialSum(new ComplexValue(f(1.25), f(0.75)), 53);
    assert.equal(c.imag.toNumber(), -0.39472765177748624);
});

test('web quadratic ideal plan has an independent character prefix', () => {
    const field = new QuadraticZeta(5);
    const plan = new QuadraticIdealPlan(field, 10000000007);
    field.free();
    assert.equal(plan.through, 10000000007n);
    const count = plan.summatory(plan.through);
    plan.free();
    assert.equal(count.toString(), '4304089373');
    count.free();
});

test('web power-free plans and character families retain exact results', () => {
    const max = (1n << 64n) - 1n;
    const plan = new PowerFreePlan(63, max);
    assert.equal(plan.through, max);
    assert.equal(plan.count(plan.through).toString(), String(max - 1n));
    assert.throws(() => plan.count(max + 1n), /BigInt/);
    plan.free();
    assert.equal(DirichletSeries.squarefreeCount(1000000).toString(), '607926');
    const f = CharacterFamily.primitive(5);
    assert.deepEqual(f.orthogonalityByParity(1, 4), Int32Array.of(1, -2));
    const series = DirichletSeries.zeta(2);
    const pair = f.twistedSecondMomentByParity(series, 2);
    series.free();
    f.free();
    assert.equal(pair.get(0).toString(), '0');
    assert.equal(pair.get(1).toString(), '4');
    pair.free();
});

test('web arithmetic sums preserve wide indices and independent integer results', () => {
    assert.equal(DirichletSeries.divisorCountSummatory(1e12).toString(), '27785452449086');
    const plan = new MertensPlan(1e6);
    const pair = plan.mertensAndTotient(plan.through);
    plan.free();
    assert.equal(pair.get(0).toString(), '212');
    assert.equal(pair.get(1).toString(), '303963552392');
    const field = new QuadraticZeta(-4);
    const powers = BigUint64Array.of(2n, 7n, 5n, (1n << 64n) - 1n);
    assert.equal(field.coefficientFromPrimePowers(powers).toString(), '18446744073709551616');
    assert.equal(field.summatory(10000000007).toString(), '7853981374');
    assert.equal(field.xi(new ComplexValue(f(1), f(0))).real.toNumber(), 0.25);
    const traces = field.eulerFactor(5).powerSums(2);
    const scaled = EulerFactor.fromPowerSums(traces).scaleParameters(new Int('2'));
    assert.equal(scaled.coefficient(2n).toString(), '12');
    assert.equal(scaled.powerSum(2).toString(), '8');
    assert.equal(scaled.degree, 2);
    const shape = Float64Array.of(2, 1);
    assert.equal(scaled.schurTrace(shape).toString(), '16');
    assert.equal(scaled.schurFunctor(shape).denominator.get(2).toString(), '64');
});

test('web weight-two character Eisenstein series at good and bad primes', () => {
    const one = DirichletCharacter.principal(1);
    const chi = DirichletCharacter.quadratic(5);
    const f = new EisensteinSeries(2, one, chi);
    const e2 = new EisensteinSeries(2, one, one);
    one.free();
    chi.free();
    assert.equal(e2.isQuasimodular(), true);
    assert.equal(e2.constantTerm().toString(), '-1/24');
    assert.equal(f.isQuasimodular(), false);
    assert.equal(f.qExpansion(0).coefficient(0).toString(), '-1/5');
    assert.equal(f.coefficient(2).toString(), '-1');
    assert.equal(f.eulerFactor(5).degree, 1);
    assert.equal(f.eulerFactor(2).degree, 2);
    f.free();
    e2.free();
});

test('web exact signs on an interval isolating an irrational root', () => {
    const p = new RationalVector(), q = new RationalVector();
    const a = new Rational('-2'), b = new Rational('2'), zero = new Rational('0');
    const one = new Rational('1'), minusOne = new Rational('-1');
    p.push(a);
    p.push(zero);
    p.push(one);
    q.push(one);
    q.push(minusOne);
    const s = new SturmSequence(p);
    p.free();
    assert.equal(s.countRealRootsAtMost(zero), 1);
    assert.equal(s.countRealRootsGreaterThan(zero), 1);
    assert.equal(s.tarskiQuery(q, zero, b), -1);
    assert.equal(s.tarskiQuery(q, a, b), 0);
    const high = new Rational(String(1n << 16379n));
    const combined = new RationalVector();
    combined.push(high);
    combined.push(one);
    assert.throws(() => s.tarskiQuery(combined, zero, b), /resource/);
    for (const x of [s, q, a, b, zero, one, minusOne, high, combined]) x.free();
});

test('web exact normalized eigenforms, trace products and smooth Fourier indices', () => {
    const b = new ModularFormBasis(12, 1);
    const trace = b.cuspTraceForm();
    const family = b.cuspEigenforms();
    const powers = b.cuspHeckePowerTraces(2, 2);
    const traces = b.cuspHeckeTraces(6);
    assert.equal(powers.get(2).compare(b.cuspHeckeProductTrace(2, 2)), 0);
    b.free();
    assert.equal(traces.coefficient(6).toString(), '-6048');
    traces.free();
    const row = family.coefficientNumerator(131072);
    family.free();
    assert.equal(row.get(0).toString(), trace.coefficient(131072).toString());
    assert.equal(row.get(0).toString(), '14424036051134190424902598656');
    trace.free();
    powers.free();
    row.free();
});

test('web certified eigenform coefficients resolve exact midpoint ties', () => {
    const b = new ModularFormBasis(12, 1);
    const forms = b.cuspEigenforms();
    b.free();
    const plan = forms.realEmbeddings(5);
    forms.free();
    const values = plan.conjugates(3);
    const range = plan.coefficientInterval(0, 3);
    const root = plan.eigenvalue(0);
    const expected = { nearest: 256, down: 248, up: 256, zero: 248, away: 256 };
    for (const [mode, x] of Object.entries(expected)) {
        const a = plan.coefficient(0, 3, mode);
        assert.equal(a.toNumber(), x);
        a.free();
    }
    plan.free();
    const nearest = values.get(0), lo = range.lower, hi = range.upper;
    values.free();
    range.free();
    assert.equal(root.toNumber(), -24);
    assert.equal(nearest.toNumber(), 256);
    assert.equal(lo.toNumber(), 248);
    assert.equal(hi.toNumber(), 256);
    for (const x of [root, nearest, lo, hi]) x.free();
});

test('web Rankin–Cohen brackets, Hecke operators and critical periods', () => {
    const e4 = QExpansion.eisenstein(4, 10);
    const e6 = QExpansion.eisenstein(6, 10);
    assert.equal(e4.rankinCohen(e6, 4, 6, 1).coefficient(1).toString(), '-3456');
    const b = new ModularFormBasis(24, 2);
    const square = b.cuspForm(b.form(2));
    assert.equal(square.hecke(2).qExpansion(2).coefficient(2).toString(), '1080');
    assert.equal(b.cuspHeckeMatrix(2).get(1, 0).toString(), '20736000');
    assert.equal(b.cuspHeckeTrace(2).toString(), '1080');
    assert.equal(b.cuspHeckePolynomial(2).get(0).toString(), '-20468736');
    assert.equal(b.cuspEulerFactor(2).degree, 4);
    const table = new HeckePeriodRelations(24);
    assert.equal(table.coefficients(12).get(1).toString(), '847/60279552000');
});

test('web rational Euler products use owned coefficient rows', () => {
    const z = DirichletSeries.zeta(10).eulerFactor(2);
    const r = z.quotient(z.substitutePower(2)).reduced();
    assert.ok(r instanceof EulerRatio);
    const table = DirichletSeries.fromEulerRatios(10, () => r);
    r.free();
    z.free();
    assert.equal(table.summatory(10).toString(), '7');
    table.free();
});

test('web signed Hardy searches return independently owned brackets', () => {
    const chi = DirichletCharacter.quadratic(-4);
    const w = new Interval(f(-7), f(7));
    const zeros = chi.hardyZZeros(w, f('1e-16'), 512);
    assert.equal(chi.criticalStripZeroCount(w, 512), zeros.length);
    const [v, d] = chi.hardyZAndDerivative(f(6));
    chi.free();
    w.free();
    assert.equal(v.toNumber() > 0 && d.toNumber() < 0, true);
    assert.deepEqual(zeros.map(r => r.midpoint().toFixed(6)), ['-6.020949', '6.020949']);
    for (const x of [...zeros, v, d]) x.free();
});

test('web Mangoldt plans and direct coefficients own all returned enclosures', () => {
    const table = ZetaZeroTable.isolate(new Interval(f(0), f(64)), f('1e-16'), 2048);
    assert.equal(table.certifyThrough(f(64), 512), true);
    const plan = table.mangoldtPlan();
    table.free();
    const recovered = plan.recover(2);
    plan.free();
    const c = recovered.identify();
    recovered.free();
    assert.deepEqual([c.prime, c.source], [2n, 'spectral']);
    const value = c.enclosure(72);
    const direct = vonMangoldt(1n << 63n);
    c.free();
    assert.equal(value.real.contains(f(2).ln()), true);
    assert.equal(direct.power, 63);
    direct.free();
    value.free();
});
