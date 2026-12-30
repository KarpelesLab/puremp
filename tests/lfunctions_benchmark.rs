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
        pair(
            &format!("Euler product vs sieve σ_{k}"),
            || {
                DirichletSeries::from_euler_product(n, |p| {
                    let x = Int::from(p).pow(k);
                    EulerFactor::new(vec![Int::ONE, -&x - Int::ONE, x])
                })
                .unwrap()
            },
            || DirichletSeries::divisor_sigma(k as u32, n).unwrap(),
        );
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

#[test]
#[ignore = "manual release-mode timing"]
fn cusp_critical_values() {
    use puremp::{
        RoundingMode::Nearest,
        lfunctions::{LevelOneCuspForm, ModularFormBasis},
    };
    let basis = ModularFormBasis::new(24, 2).unwrap();
    let square = basis.cusp_form(&basis.forms()[2]).unwrap();
    for (form, p) in [
        (LevelOneCuspForm::discriminant(), 128),
        (LevelOneCuspForm::discriminant(), 512),
        (square, 128),
    ] {
        let k = form.weight();
        pair(
            &format!("weight {k}, {p} bits, all L values"),
            || {
                (1..k)
                    .map(|s| form.checked_l(s, p, Nearest).unwrap())
                    .collect::<Vec<_>>()
            },
            || form.checked_critical_values(p, Nearest).unwrap(),
        );
    }
}

#[test]
#[ignore = "manual check of high weights and precisions"]
fn cusp_limits() {
    use puremp::{
        RoundingMode::Nearest,
        lfunctions::{LevelOneCuspForm, ModularFormBasis},
    };
    let delta = LevelOneCuspForm::discriminant();
    let start = Instant::now();
    let full = delta
        .checked_completed_critical_values(4096, Nearest)
        .unwrap();
    assert_eq!(full[0], full[10]);
    assert_eq!(full[5].precision(), 4096);
    println!(
        "all completed Δ values at 4096 bits in {:?}",
        start.elapsed()
    );

    let basis = ModularFormBasis::new(512, 42).unwrap();
    let form = basis.cusp_form(&basis.forms()[42]).unwrap();
    let start = Instant::now();
    let full = form.checked_completed_critical_values(80, Nearest).unwrap();
    assert_eq!(full.len(), 511);
    assert_eq!(full[0], full[510]);
    assert!(full[255] > puremp::Float::zero(80));
    println!(
        "all completed weight-512 values at 80 bits in {:?}",
        start.elapsed()
    );
}

#[test]
#[ignore = "manual check of maximum Manin weight"]
fn cusp_periods() {
    use puremp::lfunctions::{LevelOneCuspForm, ManinRelations};
    let start = Instant::now();
    let delta = LevelOneCuspForm::discriminant();
    let ratios = delta.critical_periods().unwrap();
    assert_eq!(ratios.ratios().len(), 11);
    println!("all exact Δ ratios in {:?}", start.elapsed());
    let start = Instant::now();
    let system = ManinRelations::new(128).unwrap();
    assert_eq!(system.odd_kernel().len(), 11);
    assert_eq!(system.even_kernel().len(), 10);
    println!("both weight-128 Manin kernels in {:?}", start.elapsed());
}

#[test]
#[ignore = "manual paired release timings of basis construction"]
fn modular_basis() {
    use puremp::lfunctions::{ModularFormBasis, QExpansion};
    let n = 8192;
    pair(
        "basis weight 12 to 8192",
        || {
            let e4 = QExpansion::eisenstein(4, n).unwrap();
            let cube = e4.mul(&e4).unwrap().mul(&e4).unwrap();
            vec![cube, QExpansion::discriminant(n).unwrap()]
        },
        || ModularFormBasis::new(12, n).unwrap().forms().to_vec(),
    );
    for (k, n, j) in [(64, 2048, 1), (512, 512, 42)] {
        let b = ModularFormBasis::new(k, k as usize / 12).unwrap();
        let form = b.cusp_form(&b.forms()[j]).unwrap();
        pair(
            &format!("weight {k} row {j} to {n}"),
            || ModularFormBasis::new(k, n).unwrap().forms()[j].clone(),
            || form.q_expansion(n).unwrap(),
        );
    }
}

#[test]
#[ignore = "manual release-mode timings of large q products"]
fn modular_q_products() {
    use puremp::lfunctions::QExpansion;
    let n = 8192;
    let factors: Vec<_> = (1..=64)
        .map(|d| (d, if d % 2 == 0 { 1 } else { -1 }))
        .collect();
    pair(
        "64 q factors to 8192",
        || {
            let mut values = QExpansion::q_product(&factors[..1], n).unwrap();
            for &factor in &factors[1..] {
                values = values
                    .mul(&QExpansion::q_product(&[factor], n).unwrap())
                    .unwrap();
            }
            values
        },
        || QExpansion::q_product(&factors, n).unwrap(),
    );
}

#[test]
#[ignore = "manual release-mode comparison with full polynomial products"]
fn modular_convolution() {
    use puremp::{Poly, Rational, lfunctions::QExpansion};
    let n = 65_536;
    let delta = QExpansion::discriminant(n).unwrap();
    let e2 = QExpansion::eisenstein(2, n).unwrap();
    let e4 = QExpansion::eisenstein(4, 8192).unwrap();
    for (name, a, b) in [
        ("E2 Δ through 65536", &e2, &delta),
        ("E4² through 8192", &e4, &e4),
    ] {
        let poly = |f: &QExpansion| {
            Poly::new(
                f.coefficients()
                    .iter()
                    .map(|x| x.to_integer().unwrap())
                    .collect(),
            )
        };
        pair(
            name,
            || {
                let full = poly(a).mul(&poly(b));
                let coefficients = full.coeffs()[..a.coefficients().len()]
                    .iter()
                    .cloned()
                    .map(Rational::from)
                    .collect();
                QExpansion::new(0, coefficients).unwrap()
            },
            || a.mul(b).unwrap(),
        );
    }
}

// Direct convolution identities for logarithmic derivatives, with Ω(n)
// tabulated in advance for the reference paths.
#[test]
#[ignore = "manual paired release timings"]
fn log_derivative() {
    let n = 65_536;
    let f = DirichletSeries::divisor_sigma(1, n).unwrap();
    let b = f.log_derivative_coefficients().unwrap();
    let mut omega = vec![0u64; n + 1];
    for p in 2..=n {
        if omega[p] == 0 {
            for m in (p..=n).step_by(p) {
                let mut d = m;
                while d % p == 0 {
                    d /= p;
                    omega[m] += 1;
                }
            }
        }
    }
    pair(
        "log derivative of sigma_1",
        || {
            let df = f
                .coefficients()
                .iter()
                .zip(&omega[1..])
                .map(|(a, &k)| a.mul_u64(k))
                .collect();
            DirichletSeries::new(df)
                .unwrap()
                .convolve(&f.inverse().unwrap())
                .unwrap()
                .into_coefficients()
        },
        || f.log_derivative_coefficients().unwrap(),
    );
    pair(
        "recover sigma_1",
        || {
            // At each m solve Ω(m)a(m) = (a*b)(m), then scatter.
            let mut a = vec![Int::ZERO; n];
            a[0] = Int::ONE;
            for m in 1..=n {
                let (head, tail) = a.split_at_mut(m);
                let x = &mut head[m - 1];
                if omega[m] > 1 {
                    *x = x.div_exact(&Int::from(omega[m]));
                }
                if m <= n / 2 {
                    for (y, k) in tail[m - 1..].iter_mut().step_by(m).zip(&b[1..]) {
                        if !k.is_zero() {
                            y.addmul(x, k);
                        }
                    }
                }
            }
            DirichletSeries::new(a).unwrap()
        },
        || DirichletSeries::from_log_derivative_coefficients(&b).unwrap(),
    );
}

#[test]
#[ignore = "manual paired release timing of Rankin–Cohen brackets"]
fn modular_brackets() {
    use puremp::{Rational, lfunctions::QExpansion};
    for (k, l, n, through) in [(12, 16, 4, 512), (4, 4, 8, 1024)] {
        let f = QExpansion::eisenstein(k, through).unwrap();
        let g = QExpansion::eisenstein(l, through).unwrap();
        let derivative = |f: &QExpansion, r| (0..r).fold(f.clone(), |x, _| x.theta().unwrap());
        pair(
            &format!("[E{k},E{l}]_{n} to {through}"),
            || {
                let mut sum = QExpansion::new(0, vec![Rational::ZERO; through + 1]).unwrap();
                for r in 0..=n {
                    let a = Int::binomial((k + n - 1) as u64, (n - r) as u64);
                    let b = Int::binomial((l + n - 1) as u64, r as u64);
                    let term = derivative(&f, r)
                        .mul(&derivative(&g, n - r))
                        .unwrap()
                        .scale(&Rational::from(a * b))
                        .unwrap();
                    sum = if r % 2 == 0 {
                        sum.add(&term)
                    } else {
                        sum.sub(&term)
                    }
                    .unwrap();
                }
                sum
            },
            || f.rankin_cohen(&g, k, l, n).unwrap(),
        );
    }
}

#[test]
#[ignore = "manual paired release timing of cusp matrices"]
fn modular_cusp_matrices() {
    use puremp::{Matrix, lfunctions::ModularFormBasis};
    for (k, n, m) in [(24, 96, 6), (128, 96, 2), (512, 84, 2)] {
        let basis = ModularFormBasis::new(k, n).unwrap();
        let d = basis.cusp_dimension();
        pair(
            &format!("weight {k} T_{m} on cusp forms"),
            || {
                let full = basis.hecke_matrix(m).unwrap();
                let mut matrix = Matrix::<Int>::zeros(d, d);
                for i in 0..d {
                    for j in 0..d {
                        matrix.set(i, j, full.get(i + 1, j + 1).to_integer().unwrap());
                    }
                }
                matrix
            },
            || basis.cusp_hecke_matrix(m).unwrap(),
        );
    }
}

#[test]
#[ignore = "manual paired release timing of Hecke characteristic polynomials"]
fn modular_cusp_polynomials() {
    use puremp::{RingMatrix, lfunctions::ModularFormBasis};
    for k in [256, 512] {
        let basis = ModularFormBasis::new(k, 2 * (k as usize / 12)).unwrap();
        pair(
            &format!("weight {k} T_2 polynomial"),
            || basis.cusp_hecke_matrix(2).unwrap().charpoly(),
            || basis.cusp_hecke_polynomial(2).unwrap().coeffs().to_vec(),
        );
    }
}
