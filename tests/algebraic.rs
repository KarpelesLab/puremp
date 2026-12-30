//! Tests for general real algebraic numbers.
#![cfg(feature = "algebraic")]

use puremp::{Algebraic, Int, Poly, Rational, RoundingMode};

const N: RoundingMode = RoundingMode::Nearest;

fn poly(cs: &[i64]) -> Poly<Rational> {
    Poly::new(cs.iter().map(|&c| Rational::from(c)).collect())
}

// The positive root of x^2 - k, i.e. √k.
fn root_sqrt(k: i64) -> Algebraic {
    Algebraic::new(
        poly(&[-k, 0, 1]),
        Rational::from(0),
        Rational::from(k.max(1)),
    )
}

#[test]
fn sturm_isolation_and_value() {
    let r2 = root_sqrt(2);
    assert!((r2.to_float(60, N).to_f64() - core::f64::consts::SQRT_2).abs() < 1e-15);
    assert_eq!(r2.signum(), 1);
    assert!(!r2.is_rational());

    // rational collapses
    let three = Algebraic::from_int(Int::from(3));
    assert!(three.is_rational());
    assert_eq!(three.to_float(30, N).to_f64(), 3.0);

    // ordering: 1 < √2 < √3 < 2  (cross-"field" comparison, unlike Quadratic)
    assert!(Algebraic::from_int(Int::ONE) < r2);
    assert!(root_sqrt(2) < root_sqrt(3));
    assert!(root_sqrt(3) < Algebraic::from_int(Int::from(2)));
    // equal values compare equal even with different-looking intervals
    assert_eq!(root_sqrt(2), root_sqrt(2));
    assert!(root_sqrt(2).signum() > 0);
    assert_eq!(root_sqrt(2).neg().signum(), -1);
}

#[test]
fn polynomial_signs_at_rational_and_irrational_values() {
    let three_halves = Algebraic::from_rational(Rational::new(3.into(), 2.into()));
    for (x, linear_sign) in [(three_halves, 0), (root_sqrt(2), -1)] {
        assert_eq!(x.sign_of(&Poly::zero()), 0);
        assert_eq!(x.sign_of(&poly(&[-3])), -1);
        assert_eq!(x.sign_of(&poly(&[5])), 1);
        assert_eq!(x.sign_of(&poly(&[-1, 1])), 1);
        assert_eq!(x.sign_of(&poly(&[-2, 1])), -1);
        assert_eq!(x.sign_of(&poly(&[-3, 2])), linear_sign);
    }
}

#[test]
fn field_arithmetic_via_resultants() {
    let r2 = root_sqrt(2);
    let r3 = root_sqrt(3);

    // √2 · √3 = √6
    let prod = r2.mul(&r3);
    assert!((prod.to_float(60, N).to_f64() - 6.0f64.sqrt()).abs() < 1e-14);
    assert_eq!(prod, root_sqrt(6));

    // √2 + √3 ≈ 3.1462; it is a root of x^4 - 10x^2 + 1
    let sum = r2.add(&r3);
    assert!((sum.to_float(50, N).to_f64() - (2.0f64.sqrt() + 3.0f64.sqrt())).abs() < 1e-13);
    assert_eq!(sum.defining_polynomial(), &poly(&[1, 0, -10, 0, 1]).monic());

    // 1/√2 = √2/2  → √2 · (1/√2) = 1
    let inv = r2.recip();
    assert!((inv.to_float(50, N).to_f64() - 1.0 / 2.0f64.sqrt()).abs() < 1e-14);
    assert_eq!(inv.mul(&r2), Algebraic::from_int(Int::ONE));

    // sqrt of an algebraic: √(√2) = 2^(1/4)
    let q = r2.sqrt();
    assert!((q.to_float(50, N).to_f64() - 2.0f64.powf(0.25)).abs() < 1e-13);

    // golden ratio as an algebraic root of x^2 - x - 1
    let phi = Algebraic::new(poly(&[-1, -1, 1]), Rational::from(1), Rational::from(2));
    assert_eq!(phi.mul(&phi), phi.add(&Algebraic::from_int(Int::ONE)));
}

#[test]
fn real_roots_of_polynomial() {
    // x^3 - 2x  = x(x^2 - 2): roots -√2, 0, √2
    let roots = Algebraic::real_roots_of(&poly(&[0, -2, 0, 1]));
    assert_eq!(roots.len(), 3);
    assert_eq!(roots[0].signum(), -1);
    assert_eq!(roots[1].signum(), 0);
    assert_eq!(roots[2].signum(), 1);
    assert!((roots[2].to_float(50, N).to_f64() - 2.0f64.sqrt()).abs() < 1e-13);
    // roots come back sorted
    assert!(roots[0] < roots[1] && roots[1] < roots[2]);
    // no real roots
    assert!(Algebraic::real_roots_of(&poly(&[1, 0, 1])).is_empty());
}

#[test]
fn interval_flip_skips_spurious_excluded_root() {
    // √3 + √3 lives on x³ − 12x with interval (0, 8]: the excluded lower end is
    // the spurious root 0, which negation / negative scaling / reciprocal must
    // not turn into the value (issue #22).
    let s3 = root_sqrt(3);
    let two_s3 = s3.add(&s3);
    let want = -2.0 * 3.0f64.sqrt();
    for v in [
        two_s3.neg(),
        two_s3.mul(&Algebraic::from_int(Int::from(-1))),
        Algebraic::from_int(Int::ZERO).sub(&two_s3),
        -two_s3.clone(),
    ] {
        assert_eq!(v.signum(), -1);
        assert!(!v.is_rational());
        assert!((v.to_f64() - want).abs() < 1e-12);
    }
    // b = (1 + √3) + (1 + √3) keeps the spurious root 2 at its excluded end.
    let one_s3 = s3.add(&Algebraic::from_int(Int::ONE));
    let b = one_s3.add(&one_s3);
    let r = b.recip();
    assert!(!r.is_rational());
    assert!((r.to_f64() - 1.0 / (2.0 + 2.0 * 3.0f64.sqrt())).abs() < 1e-12);
    let d = Algebraic::from_int(Int::ONE).div(&b);
    assert!((d.to_f64() - r.to_f64()).abs() < 1e-15);
}

#[test]
fn rational_detection_is_independent_of_the_leading_coefficient() {
    let d = Int::ONE.mul_2k(999).sub(&Int::ONE);
    for x in [
        Rational::new(Int::from(3), d.clone()),
        Rational::new(Int::from(-5), d),
        Rational::from(7).sub(&Rational::power_of_two(-1100)),
    ] {
        let linear = Poly::new(vec![x.neg(), Rational::ONE]);
        for factor in [
            poly(&[1]),
            poly(&[12, 1]),
            poly(&[1, 0, 1]),
            poly(&[2, 0, 3, 0, 1]),
        ] {
            let p = linear.mul(&factor);
            let root = Algebraic::new(p.neg(), Rational::from(-10), Rational::from(10));
            assert_eq!(root.as_rational(), Some(&x));
            assert_eq!(root.defining_polynomial(), &linear);
        }
    }
}

#[test]
fn checked_selection_and_singletons() {
    let p = poly(&[0, -2, 0, 1]);
    let p = p.mul(&p);
    let roots = Algebraic::real_roots_of(&p);
    for (k, r) in roots.iter().enumerate() {
        assert_eq!(Algebraic::real_root_of(&p, k).as_ref(), Some(r));
        let (lo, hi) = r.interval();
        assert_eq!(
            &Algebraic::checked_new(p.clone(), lo.clone(), hi.clone()).unwrap(),
            r
        );
    }
    assert_eq!(Algebraic::real_root_of(&p, 3), None);
    for (a, b) in [(2, -1), (-2, 2), (1, 1), (2, 3)] {
        assert_eq!(
            Algebraic::checked_new(p.clone(), a.into(), b.into()),
            Err(puremp::Error::Domain)
        );
    }
    for q in [poly(&[]), poly(&[3])] {
        assert_eq!(
            Algebraic::checked_new(q, 0.into(), 0.into()),
            Err(puremp::Error::Domain)
        );
    }
}

#[test]
fn order_and_polynomial_signs_beyond_4096_bisections() {
    let eps = Rational::power_of_two(-4100);
    let root = |c: Rational| {
        Algebraic::new(
            Poly::new(vec![c.neg(), Rational::ZERO, Rational::ONE]),
            Rational::ONE,
            Rational::from(2),
        )
    };
    let a = root(Rational::ONE.add(&eps));
    let b = root(Rational::ONE.add(&eps).add(&eps));
    let one = Algebraic::from(Rational::ONE);
    assert_eq!(one.cmp(&one), core::cmp::Ordering::Equal);
    assert!(one < a && a < b && b > one);
    assert_eq!(a.sign_of(b.defining_polynomial()), -1);
    assert_eq!(b.sign_of(a.defining_polynomial()), 1);
    assert_eq!(a.sign_of(&poly(&[-1, 1])), 1);
    assert!(b.neg() < a.neg());

    // Both roots have a common factor with x(x²−2). One selects
    // the very same root, the other selects a different root.
    let x = Algebraic::new(poly(&[0, -2, 0, 1]), 0.into(), 2.into());
    let y = Algebraic::new(poly(&[-2, 0, 1]).mul(&poly(&[3, 1])), 0.into(), 4.into());
    assert_eq!(x, y);
    assert_eq!(y.sign_of(x.defining_polynomial()), 0);
    let z = Algebraic::new(
        poly(&[-2, 0, 1]).mul(&poly(&[-3, 0, 1])),
        Rational::new(3.into(), 2.into()),
        2.into(),
    );
    assert!(x < z && z > y);
}

#[test]
fn radicals_of_close_roots_and_negative_numbers() {
    let p = poly(&[-2, 0, 1]);
    let q = Poly::new(vec![
        Rational::from(-2).sub(&Rational::power_of_two(-80)),
        Rational::ZERO,
        Rational::ONE,
    ]);
    let x = p.mul(&q).mul(&poly(&[0, 1]));
    let a = Algebraic::real_root_of(&x, 3).unwrap();
    assert_eq!(a, root_sqrt(2));
    let f = a.sqrt();
    assert_eq!(
        f,
        Algebraic::new(poly(&[-2, 0, 0, 0, 1]), 1.into(), 2.into())
    );
    let b = Algebraic::real_root_of(&x, 4).unwrap();
    assert!(f < b.sqrt());

    let minus = a.neg();
    let r = minus.checked_rootn(3).unwrap();
    assert_eq!(
        r,
        Algebraic::new(poly(&[-2, 0, 0, 0, 0, 0, 1]), (-2).into(), (-1).into())
    );
    assert_eq!(minus.checked_rootn(4), Err(puremp::Error::Domain));
    assert_eq!(a.checked_rootn(0), Err(puremp::Error::Domain));
    assert_eq!(a.checked_rootn(1), Ok(a.clone()));
    assert_eq!(a.checked_rootn(u32::MAX), Err(puremp::Error::ResourceLimit));
    let q = Algebraic::from(Rational::new((-27).into(), 125.into()));
    assert_eq!(
        q.checked_rootn(3).unwrap().as_rational(),
        Some(&Rational::new((-3).into(), 5.into()))
    );
    let c = Algebraic::from(Rational::from(-2))
        .checked_rootn(3)
        .unwrap();
    assert!(c < Algebraic::from(Rational::MINUS_ONE));
    assert_eq!(c.mul(&c).mul(&c).as_rational(), Some(&Rational::from(-2)));
}

#[test]
fn adaptive_refinement_and_cancelling_results() {
    let mut x = root_sqrt(2);
    let width = Rational::power_of_two(-4200);
    x.refine_below(&width);
    let (a, b) = x.interval();
    assert!(a < b && b.sub(a) <= width);
    assert!(a.mul(a) < Rational::from(2) && b.mul(b) > Rational::from(2));
    let tiny = Algebraic::from(width.clone());
    let y = root_sqrt(3).mul(&tiny);
    let z = root_sqrt(2).add(&y);
    assert!(x < z);
    // The other sum √2 − 2⁻⁴²⁰⁰√3 is within 2⁻⁴¹⁹⁸.
    assert!(x.add(&tiny) < z);
    assert!(x.add(&tiny).add(&tiny) > z);
}

#[test]
#[should_panic(expected = "nonpositive width")]
fn reject_impossible_width() {
    root_sqrt(2).refine_below(&Rational::ZERO);
}

#[test]
fn cached_algebraic_roots_with_widely_scaled_coefficients() {
    use puremp::SturmSequence;
    for e in [-900, -129, 0, 237, 880] {
        let r = Rational::power_of_two(e);
        let x = r.mul(&Rational::new(5.into(), 3.into()));
        let y = r.mul(&Rational::new((-5).into(), 3.into()));
        let q = Poly::new(vec![
            r.mul(&r).mul(&Rational::from(-2)),
            Rational::ZERO,
            Rational::ONE,
        ]);
        let p = q
            .mul(&Poly::new(vec![x.neg(), Rational::ONE]))
            .mul(&Poly::new(vec![y.neg(), Rational::ONE]));
        let s = SturmSequence::new(&p.neg());
        let roots = s.algebraic_roots();
        assert_eq!(roots.len(), 4);
        assert_eq!(roots[0].as_rational(), Some(&y));
        assert_eq!(roots[3].as_rational(), Some(&x));
        assert!(!roots[1].is_rational() && !roots[2].is_rational());
        assert!(roots.windows(2).all(|w| w[0] < w[1]));
        for (i, a) in roots.iter().enumerate() {
            assert_eq!(s.algebraic_root(i).as_ref(), Some(a));
            assert_eq!(a.to_float(51, N), s.real_root(i, 51, N).unwrap());
        }
        assert!(s.algebraic_root(4).is_none());
    }
}

#[test]
#[ignore = "release timings for exact algebraic operations"]
fn algebraic_timings() {
    use std::{hint::black_box, time::Instant};

    for degree in 2..=8 {
        let root = |c: i64| {
            let mut p = vec![Rational::ZERO; degree + 1];
            p[0] = Rational::from(-c);
            p[1] = Rational::MINUS_ONE;
            p[degree] = Rational::ONE;
            Algebraic::new(Poly::new(p), 1.into(), 3.into())
        };
        let a = root(3);
        let b = root(5);
        let mut times = [Vec::new(), Vec::new()];
        for i in 0..9 {
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                let x = if j == 0 {
                    black_box(&a).add(&b)
                } else {
                    black_box(&a).mul(&b)
                };
                times[j].push(start.elapsed());
                let y = if j == 0 {
                    a.to_f64() + b.to_f64()
                } else {
                    a.to_f64() * b.to_f64()
                };
                assert!((x.to_f64() - y).abs() < 2e-15);
            }
        }
        let [sum, product] = times.map(|mut t| {
            t.sort_unstable();
            t[4]
        });
        println!("degree {degree}, sum {sum:?}, product {product:?}");
    }
}

#[test]
fn powers_and_polynomial_images_stay_in_the_original_field() {
    let zero = Algebraic::from(Rational::ZERO);
    assert_eq!(zero.pow(0), Algebraic::from(Rational::ONE));
    let q = Rational::new((-3).into(), 7.into());
    assert_eq!(
        Algebraic::from(q.clone()).pow(9).as_rational(),
        Some(&q.pow(9))
    );
    let root = root_sqrt(3);
    assert_eq!(
        root.pow(1000).as_rational(),
        Some(&Rational::from(3).pow(500))
    );
    assert_eq!(
        root.pow(11),
        root.mul(&Algebraic::from(Rational::from(243)))
    );
    assert_eq!(root.eval_polynomial(&Poly::zero()), zero);
    assert_eq!(
        root.eval_polynomial(&poly(&[4])),
        Algebraic::from(Rational::from(4))
    );
    assert_eq!(
        root.eval_polynomial(&poly(&[3, -2])),
        Algebraic::from(Rational::from(3)).sub(&root.add(&root))
    );
    assert_eq!(root.eval_polynomial(&poly(&[-3, 0, 1])), zero);

    // X³ − X − 1 gives a³ = a+1. Iterate this relation independently.
    let p = poly(&[-1, -1, 0, 1]);
    let a = Algebraic::real_root_of(&p, 0).unwrap();
    let mut coeffs = [1, 0, 0];
    for n in 0..=30 {
        let value = a.pow(n);
        assert!(value.defining_polynomial().degree().unwrap() <= 3);
        assert_eq!(value, a.eval_polynomial(&poly(&coeffs)));
        let [c, b, d] = coeffs;
        coeffs = [d, c + d, b];
    }
    let mut refined = a.clone();
    refined.refine();
    assert_eq!(a.mul(&a), a.mul(&refined));
    assert_eq!(a.mul(&a.clone()).defining_polynomial().degree(), Some(3));
    assert_eq!(a.mul(&a).defining_polynomial().degree(), Some(3));
}

#[test]
fn polynomial_images_select_by_value_across_all_conjugates() {
    // Both signs of √2 and √5 square to rational singletons. The
    // nonreal roots ±i contribute an extra real image, −1.
    let p = poly(&[-2, 0, 1])
        .mul(&poly(&[-5, 0, 1]))
        .mul(&poly(&[1, 0, 1]));
    let roots = Algebraic::real_roots_of(&p);
    assert_eq!(roots.len(), 4);
    for (x, n) in roots.iter().zip([5, 2, 2, 5]) {
        let a = Algebraic::from(Rational::from(n));
        assert_eq!(x.pow(2), a);
        assert_eq!(x.pow(2).as_rational(), a.as_rational());
        let q = poly(&[-1, 1, -1]);
        let y = x.eval_polynomial(&q);
        assert_eq!(y, x.sub(&Algebraic::from(Rational::from(n + 1))));
        assert_eq!(y.signum(), x.sign_of(&q));
    }
}
