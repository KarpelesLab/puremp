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

// q Δ' = E₂ Δ gives the dense divisor-sum recurrence for τ(n).
fn dense_tau(n: usize) -> DirichletSeries {
    let sigma = DirichletSeries::divisor_sigma(1, n).unwrap();
    let mut tau = vec![Int::ONE];
    for m in 2..=n {
        let mut s = Int::ZERO;
        for (a, b) in sigma.coefficients().iter().zip(tau.iter().rev()) {
            s.addmul(a, b);
        }
        tau.push(-s.mul_u64(24).div_exact(&Int::from(m - 1)));
    }
    DirichletSeries::new(tau).unwrap()
}

fn dense_j(n: usize) -> Vec<Int> {
    use puremp::lfunctions::QExpansion;
    let tau = DirichletSeries::ramanujan_tau(n + 2).unwrap();
    let e4 = QExpansion::eisenstein(4, n + 1).unwrap();
    let e4_cube = e4.mul(&e4).unwrap().mul(&e4).unwrap();
    // Divide E₄³ by Δ/q in ascending order.
    let mut result = Vec::new();
    for x in e4_cube.coefficients() {
        let mut y = x.to_integer().unwrap();
        for (a, b) in tau.coefficients()[1..].iter().zip(result.iter().rev()) {
            y.submul(a, b);
        }
        result.push(y);
    }
    result
}

#[test]
#[ignore = "manual release-mode timing"]
fn modular_coefficients() {
    use puremp::lfunctions::QExpansion;
    pair(
        "tau through 2048",
        || dense_tau(2048),
        || DirichletSeries::ramanujan_tau(2048).unwrap(),
    );
    pair(
        "j through 512",
        || dense_j(512),
        || {
            QExpansion::j_invariant(512)
                .unwrap()
                .coefficients()
                .iter()
                .map(|c| c.to_integer().unwrap())
                .collect()
        },
    );
}

#[test]
#[ignore = "manual check of maximum supported orders"]
fn modular_limits() {
    use puremp::lfunctions::{QExpansion, ramanujan_tau};
    let started = Instant::now();
    let tau = DirichletSeries::ramanujan_tau(65536).unwrap();
    assert_eq!(tau.coefficient(65536), Some(&ramanujan_tau(65536).unwrap()));
    println!("tau through 65536 in {:?}", started.elapsed());
    let started = Instant::now();
    let j = QExpansion::j_invariant(8192).unwrap();
    assert_eq!(j.through(), 8192);
    assert_eq!(
        j.truncate(128).unwrap(),
        QExpansion::j_invariant(128).unwrap()
    );
    println!("j through 8192 in {:?}", started.elapsed());
}
