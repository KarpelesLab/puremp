//! Release comparison of one shared continuation with separate Hurwitz calls.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Float, Int, Rational, RoundingMode::Nearest, lfunctions::PeriodicDirichletSeries,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

type C = Complex<Float>;

fn sample(q: usize, dense: bool) -> PeriodicDirichletSeries {
    let mut row = vec![Int::ZERO; q];
    if dense {
        for (j, a) in row.iter_mut().enumerate() {
            let t = (7 * j + 1) % 19 + 1;
            *a = if j % 3 == 0 {
                -Int::from(t)
            } else {
                Int::from(t)
            };
        }
    } else {
        row[q / 2] = Int::from(11);
    }
    let f = PeriodicDirichletSeries::new(row).unwrap();
    assert_eq!(f.period(), q);
    f
}

// Independent composition at 32 extra bits. For these fixed examples
// both components are checked against the certified answer before timing.
fn hurwitz(f: &PeriodicDirichletSeries, s: &C, p: u64) -> (C, C) {
    let w = p + 32;
    let q = Int::from(f.period());
    let real = |x| C::new(x, Float::zero(w));
    let size = Float::from_int(&q, w, Nearest);
    let log = real(size.checked_ln(w, Nearest).unwrap());
    let power = real(size).checked_pow(&s.neg(), w, Nearest).unwrap();
    let mut v = real(Float::zero(w));
    let mut d = v.clone();
    for (j, c) in f.coefficients().iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        let a = Rational::new(Int::from(j + 1), q.clone());
        let z = s.checked_hurwitz_zeta_rational(&a, w, Nearest).unwrap();
        let dz = s
            .checked_hurwitz_zeta_derivative_rational(&a, w, Nearest)
            .unwrap();
        let b = C::new(
            Float::from_rational(&c.re, w, Nearest),
            Float::from_rational(&c.im, w, Nearest),
        );
        v = v.add(&b.mul(&z));
        d = d.add(&b.mul(&dz));
    }
    let finish = |x: &C| {
        let y = power.mul(x);
        C::new(y.re.round(p, Nearest), y.im.round(p, Nearest))
    };
    (finish(&v), finish(&d.sub(&v.mul(&log))))
}

fn measure(f: &dyn Fn() -> (C, C)) -> Duration {
    let start = Instant::now();
    black_box(f());
    start.elapsed()
}

#[test]
#[ignore = "manual release timing"]
fn periodic_timings() {
    println!("period  active  bits     Im(s)   Hurwitz     split    paired     speedup");
    for (q, dense, p, y) in [
        (2, true, 96, 3.25),
        (8, true, 96, 3.25),
        (32, true, 96, 3.25),
        (64, true, 192, 3.25),
        (32, true, 96, 0.),
        (32, true, 96, 256.),
        (4096, false, 96, 3.25),
        (65536, false, 96, 3.25),
    ] {
        let f = sample(q, dense);
        let s = C::new(
            Float::from_f64(0.5, 53, Nearest),
            Float::from_f64(y, 53, Nearest),
        );
        let reference = || hurwitz(&f, &s, p);
        let split = || {
            (
                f.checked_complex_value(&s, p, Nearest).unwrap(),
                f.checked_complex_derivative(&s, p, Nearest).unwrap(),
            )
        };
        let pair = || {
            f.checked_complex_value_and_derivative(&s, p, Nearest)
                .unwrap()
        };
        assert_eq!(reference(), pair());
        assert_eq!(split(), pair());
        let functions: [&dyn Fn() -> (C, C); 3] = [&reference, &split, &pair];
        let mut times: [Vec<Duration>; 3] = Default::default();
        for i in 0..9 {
            for j in 0..3 {
                let k = (i + j) % 3;
                times[k].push(measure(functions[k]));
            }
        }
        let [a, b, c] = times.map(|mut t| {
            t.sort_unstable();
            t[4].as_secs_f64() * 1_000.
        });
        let active = if dense { q } else { 1 };
        println!(
            "{q:>6} {active:>7} {p:>5} {y:>9.2} {a:>9.3} {b:>9.3} {c:>9.3} {:>9.2}x",
            a / c
        );
    }
}
