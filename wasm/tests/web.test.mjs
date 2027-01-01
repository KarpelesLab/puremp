// Exercise wasm-bindgen's browser ES module under Node. Pass the same
// application/wasm response that the browser fetch would normally supply.
import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import test from 'node:test';

test('web module initializes from a Wasm response and evaluates expressions', async () => {
    const module = await readFile(new URL('../pkg/web/puremp.js', import.meta.url));
    const bytes = await readFile(new URL('../pkg/web/puremp_bg.wasm', import.meta.url));
    const { default: init, Float, FloatVector, ComplexValue, ComplexVector, FftPlan, FloatMatrix, Empirical, Distribution, Int, Rational, integrate,
        IntVector, IntMatrix, RationalVector, RationalMatrix, CvpPlan, verifyMachin, bestPi, bestRational } =
        await import('data:text/javascript;base64,' + module.toString('base64'));
    await init({
        module_or_path: new Response(bytes, { headers: { 'Content-Type': 'application/wasm' } })
    });
    assert.equal(new Int('10').pow(60).toString(), '1' + '0'.repeat(60));
    const row = new RationalVector();
    row.push(new Rational('1'));
    row.push(new Rational('2'));
    const design = new RationalMatrix(1, 2, row);
    row.free();
    assert.equal(design.pseudoinverse().get(1,0).toString(), '2/5');
    design.free();
    const generator = new IntVector();
    generator.push(new Int('5'));
    const basis = new IntMatrix(1, 1, generator);
    const plan = new CvpPlan(basis);
    const target = new IntVector();
    target.push(new Int('7'));
    assert.equal(plan.closestVector(target).get(0).toString(), '5');
    assert.equal(basis.latticeContains(target), false);
    assert.equal(plan.reducedCoordinates(target), undefined);
    const candidate = plan.babaiNearestPlane(target);
    assert.equal(plan.contains(candidate), true);
    assert.equal(basis.latticeCoordinates(candidate).get(0).toString(), '1');
    assert.equal(plan.reducedBasis().rows, 1);
    candidate.free();
    const fraction = new Rational('1.5');
    const squared = fraction.square();
    assert.equal(fraction.toString(), '3/2');
    fraction.free();
    assert.equal(squared.toString(), '9/4');
    squared.free();
    assert.equal(Float.pi(128).toFixed(16), '3.1415926535897932');
    assert.equal(Float.piDigits(6), '3.141592');
    assert.equal(Float.piHexBlock(12, 6), '08d313');
    assert.equal(Float.piHexDigits(18).slice(-6), '08d313');
    assert.equal(Float.piMachin(97).compare(Float.piChudnovsky(97)), 0);
    assert.equal(Float.tau(97).compare(Float.pi(97).ldexp(1)), 0);
    assert.equal(verifyMachin([5, 239n], [1n, -4, 1]), true);
    assert.equal(bestPi(113n).toString(), '355/113');
    const limit = new Int('314');
    const closest = bestRational('golden_ratio', limit);
    limit.free();
    const value = closest.value, lower = closest.errorLower, upper = closest.errorUpper;
    closest.free();
    assert.equal(value.toString(), '377/233');
    assert.equal(lower.compare(upper), -1);
    for (const v of [value, lower, upper]) v.free();
    const base = new Float('-8', 72);
    assert.equal(base.powRatio(-4n, 6).toNumber(), 0.25);
    assert.equal(base.powi(-2).toNumber(), 1 / 64);
    base.free();
    const x = new Float('1', 72);
    assert.equal(integrate(t => t.mul(t), new Float("0", 72), x, 72,
        new Float("0.00000001", 72)).value.toFixed(6), "0.333333");
    const d = Distribution.exponential(x);
    const re = new Float('3', 80), im = new Float('4', 80);
    const z = new ComplexValue(re, im), zs = new ComplexVector();
    zs.push(z);
    z.free();
    const inner = zs.innerProduct(zs, 80), r = inner.real;
    assert.equal(r.toNumber(), 25);
    const sums = re.addSub(im), sum = sums.get(0);
    assert.equal(sum.toNumber(), 7);
    for (const obj of [zs, inner, r, re, im, sums, sum]) obj.free();
    const impulse = new FloatVector();
    for (const text of ['1', '0', '0']) {
        const point = new Float(text, 96);
        impulse.push(point);
        point.free();
    }
    const transform = new FftPlan(3, 96);
    const bins = transform.rfft(impulse), restored = transform.irfft(bins);
    transform.free();
    assert.equal(bins.length, 2);
    const firstSample = restored.get(0);
    assert.equal(firstSample.toNumber(), 1);
    for (const obj of [firstSample, restored, bins, impulse]) obj.free();
    const entries = new FloatVector();
    entries.push(x);
    const a = new FloatMatrix(1, 1, entries);
    assert.equal(a.matmul(a).get(0, 0).toNumber(), 1);
    a.free();
    entries.free();
    const values = new FloatVector();
    values.push(x);
    values.push(x.cbrt());
    assert.equal(values.sum(8).toNumber(), 2);
    assert.equal(x.fresnelC().toFixed(10), '0.7798934004');
    assert.equal(d.cdf(x, 3, 'up').toNumber(), 0.75);
    d.free();
    const empirical = new Empirical(values);
    const ranks = values.rankData(96);
    values.free();
    const middle = empirical.median(96);
    empirical.free();
    const first = ranks.get(0);
    assert.equal(first.toNumber(), 1.5);
    assert.equal(middle.toNumber(), 1);
    for (const v of [first, ranks, middle]) v.free();
    x.free();
    assert.throws(() => new Float('-1', 64).sqrt(), /domain/);
});
