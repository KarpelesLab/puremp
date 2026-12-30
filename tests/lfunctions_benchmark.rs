//! Manual release-mode timings. Each pair must agree exactly before timing.
#![cfg(feature = "lfunctions")]

use puremp::{
    Int,
    lfunctions::{DirichletSeries, EulerFactor, EulerProductPlan},
};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn timing<T>(f: &impl Fn() -> T) -> Duration {
    let start = Instant::now();
    black_box(f());
    start.elapsed()
}

fn pair<T: PartialEq>(name: &str, reference: impl Fn() -> T, candidate: impl Fn() -> T) {
    assert!(reference() == candidate(), "{name} mismatch");
    let mut a = [Duration::ZERO; 9];
    let mut b = a;
    for i in 0..a.len() {
        if i % 2 == 0 {
            a[i] = timing(&reference);
            b[i] = timing(&candidate);
        } else {
            b[i] = timing(&candidate);
            a[i] = timing(&reference);
        }
    }
    a.sort_unstable();
    b.sort_unstable();
    let x = a[a.len() / 2].as_secs_f64() * 1000.;
    let y = b[b.len() / 2].as_secs_f64() * 1000.;
    println!("{name:<34} {x:8.3} ms   {y:8.3} ms   {:6.2}x", x / y);
}

#[test]
#[ignore = "manual release-mode timing"]
fn dirichlet_arithmetic() {
    let n = 65_536;
    let plan = EulerProductPlan::new(n).unwrap();
    let factor = |p: usize| EulerFactor::new(vec![Int::ONE, -Int::from(p + 1), Int::from(p)]);
    pair(
        "Euler plan",
        || DirichletSeries::from_euler_product(n, factor).unwrap(),
        || plan.expand(factor).unwrap(),
    );
    let zeta = DirichletSeries::zeta(n).unwrap();
    for k in [0, 3, 11] {
        let powers = DirichletSeries::new((1..=n).map(|m| Int::from(m).pow(k)).collect()).unwrap();
        pair(
            &format!("divisor_sigma({k}, {n})"),
            || zeta.convolve(&powers).unwrap(),
            || DirichletSeries::divisor_sigma(k as u32, n).unwrap(),
        );
    }
    pair(
        "zeta power 31",
        || {
            let mut f = zeta.clone();
            for _ in 0..4 {
                f = f.convolve(&f).unwrap().convolve(&zeta).unwrap();
            }
            f
        },
        || zeta.pow(31).unwrap(),
    );
}
