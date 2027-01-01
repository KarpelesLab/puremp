//! Absolute bounds on Z, Z′ and Z″ on [0,1], [1,2], [2,4], …,
//! [32768,65536] and their reflections. The test below proves each row
//! with directed arithmetic on an Euler–Maclaurin expansion.
use crate::{
    Interval,
    complex::certified::{HARDY_BANDS, hardy_band as band},
};

const BOUNDS: [[u64; 3]; HARDY_BANDS] = [
    [4, 19, 106],
    [4, 7, 14],
    [5, 6, 7],
    [4, 4, 5],
    [4, 4, 5],
    [6, 6, 8],
    [8, 10, 15],
    [11, 16, 28],
    [16, 26, 52],
    [23, 43, 97],
    [33, 69, 175],
    [47, 110, 312],
    [66, 174, 546],
    [94, 274, 940],
    [134, 427, 1595],
    [189, 661, 2671],
    [268, 1018, 4425],
];

pub(super) fn bounds(t: &Interval) -> [u64; 3] {
    let (a, b) = (band(t.lower()), band(t.upper()));
    let first = if t.contains_zero() { 0 } else { a.min(b) };
    let mut out = BOUNDS[first];
    for row in &BOUNDS[first..=a.max(b)] {
        for j in 0..3 {
            out[j] = out[j].max(row[j]);
        }
    }
    out
}

// At each t set a = θ′(t) and D = ∂/∂s. Since Z is real,
// |Z^(k)| ≤ |(D+a)^k ζ(1/2+it)| for k=0,1,2. The omitted term
// i θ″ Z in the second derivative has zero real part.
//
// For a rising factorial (s)_m, m ≤ 4, put B=H+4 so |s+j| ≤ B.
// At x ≥ 1, write d=|ln x−a|. By the product rule,
// |(D+a)^k [(s)_m x^(-s)]| ≤ B^m x^(-1/2) (d + m/B)^k.
// For x^(1−s)/(s−1), use √x δ (d+2δ)^k with δ ≥ 1/|s−1|.
//
// Use the expansion at N through B₄. The integral remainder before
// differentiation is −(s)_4/4! ∫_N^∞ B₄({x}) x^(−s−4) dx.
// |B₄| ≤ 1/30. With normalized weight x^(−9/2), ln(x/N) has
// second moment 8/49 < (1/2)². Adding 1/2 to d at N therefore
// bounds the first two moments needed under that integral.
#[test]
fn verify_bounds() -> crate::Result<()> {
    use crate::Float;
    use crate::RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};

    let p = 80;
    let f = |v: u64| Float::from_f64(v as f64, p, Nearest);
    let num = |v| Interval::point(f(v));
    for (i, row) in BOUNDS.iter().enumerate() {
        let h = 1 << i;
        let l = h / 2;
        let n = (h / 4).max(1);
        // The trigamma series gives θ″ > 0 on the positive axis.
        let a = Interval::new(
            f(l).checked_riemann_siegel_theta_derivative(p, Down)?,
            f(h).checked_riemann_siegel_theta_derivative(p, Up)?,
            p,
        );
        let b = num(h + 4);
        let delta = num(2).div(&num((2 * l).max(1)));
        let mut total = [num(0), num(0), num(0)];
        let mut add = |mut weight: Interval, d: Interval| {
            for sum in &mut total {
                *sum = sum.add(&weight);
                weight = weight.mul(&d);
            }
        };
        for j in 1..=n {
            let d = num(j).checked_ln()?.sub(&a).abs();
            // Bound the half-weight final term by a full term.
            add(num(1).div(&num(j).sqrt()), d);
        }
        let d = num(n).checked_ln()?.sub(&a).abs();
        let r = num(n).sqrt();
        add(r.mul(&delta), d.add(&num(2).mul(&delta)));
        add(b.div(&r.mul(&num(12 * n))), d.add(&num(1).div(&b)));
        let cube = b.square().mul(&b);
        let scale = r.mul(&num(n * n * n));
        add(cube.div(&scale.mul(&num(720))), d.add(&num(3).div(&b)));
        add(
            cube.mul(&b).div(&scale.mul(&num(2520))),
            d.add(&num(4).div(&b)).add(&num(1).div(&num(2))),
        );
        for k in 0..3 {
            assert!(total[k].upper() < &f(row[k]), "band {i}, derivative {k}");
        }
    }
    Ok(())
}
