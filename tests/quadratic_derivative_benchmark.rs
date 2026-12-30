//! Compare completed quadratic derivatives with separate completed functions.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Float,
    RoundingMode::Nearest,
    lfunctions::{QuadraticZeta, checked_completed_zeta, checked_completed_zeta_derivative},
};
use std::{hint::black_box, time::Instant};

type C = Complex<Float>;

// For character parity a, Λ_K(s) = Λ(s) Λ(s,χ) / q^(a/2).
// The same factorization holds with ξ_K and ξ. This reference uses
// 32 guard bits and checks both components before each timing run.
fn separate(k: &QuadraticZeta, s: &C, xi: bool, p: u64) -> C {
    let w = p + 32;
    let chi = k.character();
    let (v, d) = if xi {
        (
            s.checked_riemann_xi(w, Nearest).unwrap(),
            s.checked_riemann_xi_derivative(w, Nearest).unwrap(),
        )
    } else {
        (
            checked_completed_zeta(s, w, Nearest).unwrap(),
            checked_completed_zeta_derivative(s, w, Nearest).unwrap(),
        )
    };
    let l = chi.checked_completed_l(s, w, Nearest).unwrap();
    let dl = chi.checked_completed_l_derivative(s, w, Nearest).unwrap();
    let mut result = d.mul(&l).add(&v.mul(&dl));
    if chi.parity() == 1 {
        let root = Float::from_f64(chi.modulus() as f64, w, Nearest)
            .checked_sqrt(w, Nearest)
            .unwrap();
        result = result.div(&C::new(root, Float::zero(w)));
    }
    C::new(result.re.round(p, Nearest), result.im.round(p, Nearest))
}

#[test]
#[ignore = "manual release timing"]
fn completed_timings() {
    println!("D       bits  Im(s)   kind    split   direct   speedup");
    for (d, p, y) in [
        (-4, 96, 3.25),
        (5, 96, 3.25),
        (-23, 96, 3.25),
        (29, 96, 3.25),
        (5, 192, 3.25),
        (-4, 96, 256.),
    ] {
        let k = QuadraticZeta::new(d).unwrap();
        let s = C::new(
            Float::from_f64(1.25, 53, Nearest),
            Float::from_f64(y, 53, Nearest),
        );
        for xi in [false, true] {
            let split = || separate(&k, &s, xi, p);
            let direct = || {
                if xi {
                    k.checked_xi_derivative(&s, p, Nearest).unwrap()
                } else {
                    k.checked_completed_zeta_derivative(&s, p, Nearest).unwrap()
                }
            };
            assert_eq!(split(), direct());
            let functions: [&dyn Fn() -> C; 2] = [&split, &direct];
            let mut times: [Vec<_>; 2] = Default::default();
            for i in 0..9 {
                for j in 0..2 {
                    let index = (i + j) % 2;
                    let start = Instant::now();
                    black_box(functions[index]());
                    times[index].push(start.elapsed());
                }
            }
            let [a, b] = times.map(|mut samples| {
                samples.sort_unstable();
                samples[4].as_secs_f64() * 1000.
            });
            let kind = if xi { "xi" } else { "lambda" };
            println!(
                "{d:>4} {p:>6} {y:>7.2} {kind:>6} {a:>8.3} {b:>8.3} {:>7.2}x",
                a / b
            );
        }
    }
}
