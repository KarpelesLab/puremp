//! Check disk certificates against independently known exact roots.
#![cfg(feature = "roots")]

use puremp::{
    Complex, Error, Float, Int, Poly, Rational,
    RoundingMode::Nearest,
    roots::{isolate_complex_roots, isolate_gaussian_roots},
};

type Z = Complex<Rational>;

fn z(x: i64, y: i64) -> Z {
    Z::new(x.into(), y.into())
}

#[test]
fn gaussian_roots_are_counted_once_with_exact_multiplicity() {
    let expected = [
        (z(0, 0), 3),
        (z(1, 7), 3),
        (z(2, 3), 2),
        (z(1, -4), 2),
        (Z::new(Rational::new(2.into(), 7.into()), Rational::ONE), 1),
    ];
    let mut p = Poly::constant(z(-1, 2));
    for (root, n) in &expected {
        for _ in 0..*n {
            p = p.mul(&Poly::new(vec![root.neg(), z(1, 0)]));
        }
    }
    let disks = isolate_gaussian_roots(&p, 90, 80).unwrap();
    assert_eq!(disks.len(), expected.len());
    for (target, m) in expected {
        let d = disks.iter().find(|d| d.contains(&target)).unwrap();
        assert_eq!(d.multiplicity, m);
        assert!(d.radius <= Rational::power_of_two(-90));
    }
    for (i, a) in disks.iter().enumerate() {
        assert!(disks[..i].iter().all(|b| a.disjoint(b)));
    }
}

#[test]
fn irrational_roots_have_certified_radii() {
    // x² + 2 has roots ±sqrt(2)i. Check containment by squaring
    // intervals at the exact real-axis offset of each center.
    let f = |n: i64| Complex::new(Float::from_int(&Int::from(n), 53, Nearest), Float::zero(53));
    let p = Poly::new(vec![f(2), f(0), f(1)]);
    let disks = isolate_complex_roots(&p, 120, 64).unwrap();
    assert_eq!(disks.len(), 2);
    assert_ne!(disks[0].center.im.signum(), disks[1].center.im.signum());
    for d in disks {
        assert!(d.radius.is_positive());
        assert!(d.radius <= Rational::power_of_two(-120));
        // |c - i sqrt(2)|² ≤ r² iff |c|² + 2 - r² ≤ 2 Im(c) sqrt(2)
        // for the upper half-plane. Use |Im(c)| for the lower half.
        let lhs = d.center.norm_sqr().add(&2.into()).sub(&d.radius.pow(2));
        assert!(lhs.pow(2) <= d.center.im.pow(2).mul(&8.into()));
    }
}

#[test]
fn budgets_and_invalid_inputs_fail_closed() {
    let p = Poly::new(vec![z(1, 0), z(0, 0), z(1, 0)]);
    assert_eq!(isolate_gaussian_roots(&p, 53, 0), Err(Error::NoConvergence));
    assert_eq!(isolate_gaussian_roots(&p, 0, 8), Err(Error::Domain));
    assert_eq!(
        isolate_gaussian_roots(&p, u64::MAX, 8),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        isolate_gaussian_roots(&Poly::new(vec![]), 5, 8),
        Err(Error::Domain)
    );
    assert!(
        isolate_gaussian_roots(&Poly::constant(z(1, 0)), 5, 0)
            .unwrap()
            .is_empty()
    );
    let p = Poly::constant(Complex::new(Float::infinity(64), Float::zero(64)));
    assert_eq!(isolate_complex_roots(&p, 80, 48), Err(Error::Domain));
    let p = Poly::constant(Complex::new(
        Float::from_int_exp(&Int::ONE, 1 << 24, 64, Nearest),
        Float::zero(64),
    ));
    assert_eq!(isolate_complex_roots(&p, 80, 48), Err(Error::ResourceLimit));
}
