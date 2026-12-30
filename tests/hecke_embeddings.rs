//! Certified real values of exact normalized Hecke eigenforms.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Float, Int, Rational, RoundingMode,
    RoundingMode::{
        AwayFromZero, Nearest, TowardNegative as Down, TowardPositive as Up, TowardZero,
    },
    lfunctions::{HeckeEigenforms, HeckeEmbeddings, ModularFormBasis, QExpansion, ramanujan_tau},
};

const MODES: [RoundingMode; 5] = [Nearest, Down, Up, TowardZero, AwayFromZero];

fn family(k: u32, n: usize) -> HeckeEigenforms {
    ModularFormBasis::new(k, n)
        .unwrap()
        .cusp_eigenforms()
        .unwrap()
}

#[test]
fn discriminant_and_exact_rounding_ties() {
    let forms = family(12, 3);
    for p in [1, 2, 5, 53, 128] {
        let plan = forms.real_embeddings(p).unwrap();
        assert_eq!(
            (
                plan.weight(),
                plan.dimension(),
                plan.through(),
                plan.precision()
            ),
            (12, 1, 3, p)
        );
        for n in [0, 1, 2, 3, 6, 12, 31, 131072] {
            let tau = ramanujan_tau(n).unwrap();
            for mode in MODES {
                let expected = Float::from_int(&tau, p, mode);
                assert_eq!(plan.checked_coefficient(0, n, mode).unwrap(), expected);
                assert_eq!(plan.checked_conjugates(n, mode).unwrap(), [expected]);
            }
        }
    }
    // 252 is halfway between 248 and 256 at five bits.
    let plan = forms.real_embeddings(5).unwrap();
    assert_eq!(
        plan.checked_coefficient(0, 3, Nearest).unwrap().to_f64(),
        256.
    );
    assert_eq!(plan.checked_coefficient(0, 3, Down).unwrap().to_f64(), 248.);
}

// Integer-square-root bounds for A+B√144169, independent of any
// polynomial root solver and of the eigenform numerator representation.
fn quadratic(a: &Int, b: &Int, p: u64, mode: RoundingMode) -> Float {
    let bits = p + 192;
    let root = Int::from(144169).mul_2k(2 * bits).isqrt();
    let at = |r: &Int| {
        let y = Rational::new(a.mul_2k(bits) + b.mul(r), Int::ONE.mul_2k(bits));
        Float::from_rational(&y, p, mode)
    };
    let x = at(&root);
    assert_eq!(x, at(&root.add_u64(1)));
    x
}

#[test]
fn both_weight_24_embeddings_match_exact_radical_expansions() {
    // E₄³Δ + (−156 ± 12√144169) Δ².
    let e4 = QExpansion::eisenstein(4, 48).unwrap();
    let delta = QExpansion::discriminant(48).unwrap();
    let x = e4.mul(&e4).unwrap().mul(&e4).unwrap().mul(&delta).unwrap();
    let y = delta.mul(&delta).unwrap();
    let forms = family(24, 8);
    for p in [1, 7, 53, 96, 192] {
        let plan = forms.real_embeddings(p).unwrap();
        for n in [0, 1, 2, 3, 4, 6, 7, 11, 24, 48] {
            let v = y.coefficient(n).unwrap().numerator();
            let a = x.coefficient(n).unwrap().numerator() - v.mul_u64(156);
            let b = v.mul_u64(12);
            for mode in MODES {
                let both = plan.checked_conjugates(n as usize, mode).unwrap();
                assert_eq!(both[0], quadratic(&a, &b.neg(), p, mode));
                assert_eq!(both[1], quadratic(&a, &b, p, mode));
                for (index, expected) in both.iter().enumerate() {
                    assert_eq!(
                        &plan.checked_coefficient(index, n as usize, mode).unwrap(),
                        expected
                    );
                    if n == 2 {
                        assert_eq!(&plan.checked_eigenvalue(index, mode).unwrap(), expected);
                    }
                }
            }
        }
    }
}

fn check_trace(plan: &HeckeEmbeddings, n: usize, trace: &Int) {
    let lower = plan.checked_conjugates(n, Down).unwrap();
    let upper = plan.checked_conjugates(n, Up).unwrap();
    let mut lo = Rational::ZERO;
    let mut hi = Rational::ZERO;
    assert_eq!(lower.len(), plan.dimension());
    for (a, b) in lower.iter().zip(&upper) {
        assert!(a == b || a.next_up() == *b);
        lo += &a.to_rational().unwrap();
        hi += &b.to_rational().unwrap();
    }
    let total = Rational::from(trace.clone());
    assert!(lo <= total && total <= hi, "weight {} n={n}", plan.weight());
}

#[test]
fn conjugate_sums_enclose_exact_trace_tables() {
    for k in [12, 24, 36, 48, 72, 96, 120] {
        let b = ModularFormBasis::new(k, 16).unwrap();
        let traces = b.cusp_hecke_traces(24).unwrap();
        let plan = b.cusp_eigenforms().unwrap().real_embeddings(80).unwrap();
        let roots = plan.checked_conjugates(2, Nearest).unwrap();
        assert!(roots.windows(2).all(|v| v[0] < v[1]));
        for (i, x) in traces.coefficients().iter().enumerate() {
            check_trace(&plan, i + 1, x);
        }
    }
}

#[test]
fn precision_and_domain_checks() {
    let f = family(24, 2);
    assert!(matches!(f.real_embeddings(0), Err(Error::Domain)));
    assert!(matches!(f.real_embeddings(4097), Err(Error::ResourceLimit)));
    assert!(matches!(
        f.real_embeddings(u64::MAX),
        Err(Error::ResourceLimit)
    ));
    let plan = f.real_embeddings(4096).unwrap();
    assert_eq!(plan.checked_eigenvalue(2, Nearest), Err(Error::Domain));
    assert_eq!(
        plan.checked_coefficient(usize::MAX, 0, Down),
        Err(Error::Domain)
    );
    assert_eq!(
        plan.checked_coefficient(0, 65537, Down),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        plan.checked_conjugates(65537, Up),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        plan.checked_eigenvalue(0, Nearest).unwrap(),
        quadratic(&Int::from(540), &Int::from(-12), 4096, Nearest)
    );
    let large = family(360, 30).real_embeddings(32).unwrap();
    assert_eq!(large.dimension(), 30);
    assert_eq!(large.checked_conjugates(2, Nearest).unwrap().len(), 30);
}

#[cfg(feature = "interval")]
#[test]
fn coefficient_intervals_have_tight_directed_endpoints() {
    let plan = family(24, 2).real_embeddings(96).unwrap();
    for n in [0, 1, 2, 3, 7, 4096] {
        for i in 0..2 {
            let interval = plan.coefficient_interval(i, n).unwrap();
            assert_eq!(
                interval.lower(),
                &plan.checked_coefficient(i, n, Down).unwrap()
            );
            assert_eq!(
                interval.upper(),
                &plan.checked_coefficient(i, n, Up).unwrap()
            );
            assert!(
                interval.lower() == interval.upper()
                    || interval.lower().next_up() == *interval.upper()
            );
        }
    }
    assert!(matches!(
        plan.coefficient_interval(2, 0),
        Err(Error::Domain)
    ));
}

#[test]
#[ignore = "release timing of real-root certification and cached embedding queries"]
fn embedding_benchmark() {
    use std::time::Instant;
    for k in [12, 24, 48, 96, 120, 192, 240, 362, 480, 512] {
        let b = ModularFormBasis::new(k, 64).unwrap();
        let f = b.cusp_eigenforms().unwrap();
        let start = Instant::now();
        let plan = f.real_embeddings(128).unwrap();
        let build = start.elapsed();
        let start = Instant::now();
        for n in 1..=64 {
            std::hint::black_box(plan.checked_conjugates(n, Nearest).unwrap());
        }
        let queries = start.elapsed();
        println!(
            "k={k}, d={}, plan {build:?}, 64 rows {queries:?}",
            plan.dimension()
        );
        check_trace(&plan, 47, &b.cusp_hecke_trace(47).unwrap());
    }
}

#[test]
#[ignore = "certify every nonempty level-one space and compare with exact Hecke traces"]
fn all_weights_and_exact_traces() {
    let mut spaces = 0;
    let mut coefficients = 0;
    for k in (12..=512).step_by(2) {
        let basis = ModularFormBasis::new(k, (k / 12) as usize).unwrap();
        if basis.cusp_dimension() == 0 {
            continue;
        }
        let f = basis.cusp_eigenforms().unwrap();
        let plan = f.real_embeddings(96).unwrap();
        assert_eq!(plan.dimension(), basis.cusp_dimension());
        let roots = plan.checked_conjugates(2, Nearest).unwrap();
        assert!(roots.windows(2).all(|w| w[0] < w[1]));
        for n in [1, 2, 3, 4, 5, 7, 13, 17, 24, 30] {
            check_trace(&plan, n, &basis.cusp_hecke_trace(n).unwrap());
            coefficients += plan.dimension();
        }
        spaces += 1;
    }
    assert_eq!(spaces, 250);
    println!("{spaces} spaces, {coefficients} coefficients");
}
