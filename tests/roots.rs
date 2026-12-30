//! Cross-check the numerical solver against exact factors.
#![cfg(feature = "roots")]

use puremp::{
    Complex, Error, Float, Int, Poly,
    RoundingMode::Nearest,
    roots::{complex_roots, polynomial_roots},
};

const P: u64 = 130;
type C = Complex<Float>;
fn f(n: i64) -> Float {
    Float::from_int(&Int::from(n), P, Nearest)
}
fn t(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, P, Nearest)
}
fn z(re: i64, im: i64) -> C {
    C::new(f(re), f(im))
}
fn poly(v: &[i64]) -> Poly<Float> {
    Poly::new(v.iter().copied().map(f).collect())
}
fn check(mut roots: Vec<C>, expected: &[C]) {
    assert_eq!(roots.len(), expected.len());
    for target in expected {
        let i = roots
            .iter()
            .position(|x| x.sub(target).abs() < t(-111))
            .expect("expected root");
        let root = roots.swap_remove(i);
        assert_eq!(root.re.precision(), P);
        assert_eq!(root.im.precision(), P);
    }
}

#[test]
fn real_and_nonreal_roots() {
    check(
        polynomial_roots(&poly(&[-6, 11, -6, 1]), P, 50).unwrap(),
        &[z(1, 0), z(2, 0), z(3, 0)],
    );
    check(
        polynomial_roots(&poly(&[-1, 0, 0, 0, 1]), P, 50).unwrap(),
        &[z(-1, 0), z(1, 0), z(0, 1), z(0, -1)],
    );
    for n in [3, 5, 7, 12] {
        let mut coeff = vec![f(0); n + 1];
        coeff[0] = f(-2);
        coeff[n] = f(1);
        let roots = polynomial_roots(&Poly::new(coeff), P, 60).unwrap();
        assert_eq!(roots.len(), n);
        for root in roots {
            let power = (0..n).fold(z(1, 0), |a, _| a.mul(&root));
            assert!(power.sub(&z(2, 0)).abs() < t(-110));
        }
    }
}

#[test]
fn exact_multiplicities_and_zero() {
    let a = poly(&[-2, 1]);
    let b = poly(&[1, 0, 1]);
    let p = a.mul(&a).mul(&a).mul(&b).mul(&b).mul(&poly(&[0, 0, 1]));
    let roots = polynomial_roots(&p, P, 40).unwrap();
    check(
        roots,
        &[
            z(0, 0),
            z(0, 0),
            z(2, 0),
            z(2, 0),
            z(2, 0),
            z(0, 1),
            z(0, 1),
            z(0, -1),
            z(0, -1),
        ],
    );
    assert_eq!(
        polynomial_roots(&poly(&[0, 0, 0, -3]), P, 0).unwrap(),
        vec![z(0, 0); 3]
    );
    assert_eq!(
        polynomial_roots(&poly(&[1, 2, 1]), P, 0).unwrap(),
        vec![z(-1, 0); 2]
    );
}

#[test]
fn complex_coefficients_and_multiplicities() {
    let roots = [z(-1, 1), z(2, 3), z(2, 3), z(3, -2), z(0, 1)];
    let mut poly = Poly::new(vec![z(2, 1)]);
    for r in &roots {
        poly = poly.mul(&Poly::new(vec![r.neg(), z(1, 0)]));
    }
    check(complex_roots(&poly, P, 64).unwrap(), &roots);
}

#[test]
fn widely_separated_and_clustered_roots() {
    let a = Poly::new(vec![f(1), -t(4000), f(1)]);
    let roots = polynomial_roots(&a, P, 48).unwrap();
    assert_eq!(roots[0].re, t(-4000));
    assert_eq!(roots[1].re, t(4000));
    for r in roots {
        assert!(r.im.abs() < &r.re * &t(-110));
    }
    let small = t(-48);
    let a = Poly::new(vec![&f(1) + &small, -(&f(2) + &small), f(1)]);
    check(
        polynomial_roots(&a, P, 100).unwrap(),
        &[z(1, 0), C::new(&f(1) + &small, f(0))],
    );
}

#[test]
fn invalid_and_exhausted() {
    assert!(polynomial_roots(&poly(&[4]), P, 0).unwrap().is_empty());
    assert_eq!(polynomial_roots(&poly(&[]), P, 8), Err(Error::Domain));
    assert_eq!(polynomial_roots(&poly(&[1, 1]), 0, 8), Err(Error::Domain));
    assert_eq!(
        polynomial_roots(&poly(&[1, 0, 1]), P, 0),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        polynomial_roots(&poly(&[1, 0, 1]), P, 1),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        polynomial_roots(&Poly::new(vec![Float::nan(P), f(1)]), P, 8),
        Err(Error::Domain)
    );
    assert_eq!(
        polynomial_roots(&poly(&[1, 1]), u64::MAX, 8),
        Err(Error::Overflow)
    );
    assert_eq!(
        polynomial_roots(&poly(&[1, 1]), 1 << 30, 8),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn linear_complex_root_keeps_small_real_component() {
    // The real numerator after multiplying by the conjugate is exactly
    // (m+1)^2 - m(m+2) = 1, despite the nearly orthogonal coefficients.
    let big = |n| Float::from_int(&(Int::ONE.mul_2k(400) + Int::from(n)), 408, Nearest);
    let p = Poly::new(vec![C::new(-big(1), -big(0)), C::new(big(1), -big(2))]);
    let roots = complex_roots(&p, P, 0).unwrap();
    assert_eq!(roots[0].re, t(-801));
    assert_eq!(roots[0].im, f(1));
}

#[test]
fn certified_real_roots_track_multiplicity_and_error() {
    use puremp::{Rational as R, roots::isolate_real_roots};
    let p = |a: &[i64]| Poly::new(a.iter().copied().map(R::from).collect());
    let x = p(&[0, 1]);
    let q = p(&[-2, 0, 1]);
    let f = q.mul(&q).mul(&x).mul(&x).mul(&x).mul(&p(&[1, 0, 1]));
    let roots = isolate_real_roots(&f, 100, 256).unwrap();
    assert_eq!(roots.len(), 3);
    assert_eq!(
        roots.iter().map(|x| x.multiplicity).collect::<Vec<_>>(),
        [2, 3, 2]
    );
    assert!(roots.windows(2).all(|w| w[0].upper < w[1].lower));
    assert_eq!(roots[1].lower, R::ZERO);
    assert_eq!(roots[1].upper, R::ZERO);
    for r in &roots {
        assert_eq!(r.midpoint.sub(&r.error), r.lower);
        assert_eq!(r.midpoint.add(&r.error), r.upper);
        assert!(r.error <= R::power_of_two(-100));
        if !r.error.is_zero() {
            assert_eq!(q.count_real_roots_in(&r.lower, &r.upper), 1);
            assert_ne!(q.eval(&r.lower).signum(), q.eval(&r.upper).signum());
        }
    }
    let p = p(&[-1, 3]);
    let r = isolate_real_roots(&p.mul(&p), 100, 0).unwrap();
    assert_eq!(r[0].multiplicity, 2);
    assert_eq!(r[0].error, R::ZERO);
    assert_eq!(r[0].midpoint, R::new(Int::ONE, Int::from(3)));
}

#[test]
fn certified_close_roots_have_disjoint_closed_bounds() {
    use puremp::{Rational as R, roots::isolate_float_roots};
    let a = Poly::new(vec![f(0), -t(-210), f(1)]);
    let roots = isolate_float_roots(&a, 4, 220).unwrap();
    assert_eq!(roots.len(), 2);
    assert!(roots[0].upper < roots[1].lower);
    assert_eq!(roots[1].midpoint, R::power_of_two(-210));
    assert_eq!(isolate_float_roots(&a, 4, 200), Err(Error::ResourceLimit));
    assert_eq!(isolate_float_roots(&poly(&[]), 32, 1), Err(Error::Domain));
    assert!(
        isolate_float_roots(&poly(&[1, 0, 1]), 64, 0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        isolate_float_roots(&poly(&[1, 0, -2]), 0, 1),
        Err(Error::Domain)
    );
    assert_eq!(
        isolate_float_roots(&Poly::new(vec![Float::nan(P)]), 32, 1),
        Err(Error::Domain)
    );
    assert_eq!(
        isolate_float_roots(&Poly::new(vec![t(1 << 22)]), 32, 1),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn certified_bisection_grid_and_exact_budget() {
    use puremp::{Rational as R, roots::isolate_real_roots};
    // The initial bracket [-4,4] has width 8. A root with odd
    // numerator and denominator 2^137 first occurs at depth 140.
    let circle = Poly::new(vec![R::ONE, R::ZERO, R::ONE]);
    for sign in [-1, 1] {
        let x = R::ONE.add(&R::power_of_two(-137)).mul(&R::from(sign));
        let p = circle.mul(&Poly::new(vec![x.neg(), R::ONE]));
        assert_eq!(isolate_real_roots(&p, 1024, 139), Err(Error::ResourceLimit));
        let rows = isolate_real_roots(&p, 1024, 140).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].lower, x);
        assert_eq!(rows[0].upper, x);
        assert_eq!(rows[0].error, R::ZERO);
    }
    // Each root of x²−2 needs depth 259, sharing the first split.
    let p = Poly::new(vec![R::from(-2), R::ZERO, R::ONE]);
    assert_eq!(isolate_real_roots(&p, 256, 516), Err(Error::ResourceLimit));
    let rows = isolate_real_roots(&p, 256, 517).unwrap();
    for row in rows {
        assert_eq!(row.error, R::power_of_two(-256));
        assert!(row.lower.mul(&R::power_of_two(255)).is_integer());
        assert_ne!(p.eval(&row.lower).signum(), p.eval(&row.upper).signum());
    }
    // The tighter outer bound must not charge any extra bisections
    // on the negative half when its only root is exactly zero.
    let f = Poly::new(vec![R::ZERO, R::from(-65536), R::ZERO, R::ZERO, R::ONE]);
    let roots = isolate_real_roots(&f, 80, 98).unwrap();
    assert_eq!(roots[0].lower, R::ZERO);
    assert_eq!(roots[0].upper, R::ZERO);
    assert_eq!(isolate_real_roots(&f, 80, 97), Err(Error::ResourceLimit));
}

#[test]
fn bounded_roots_keep_endpoint_multiplicities_and_disjoint_interiors() {
    use puremp::{Rational as R, isolate_real_roots_in};
    let third = R::ONE / R::from(3);
    let a = Poly::new(vec![third.neg(), R::ONE]);
    let b = Poly::new(vec![R::from(-2), R::ZERO, R::ONE]);
    let c = Poly::new(vec![R::from(-2), R::ONE]);
    let p = a.mul(&a).mul(&b).mul(&c).mul(&c).mul(&c);
    let hi = R::from(2);
    let roots = isolate_real_roots_in(&p, &third, &hi, 90, 128).unwrap();
    assert_eq!(
        roots.iter().map(|r| r.multiplicity).collect::<Vec<_>>(),
        [2, 1, 3]
    );
    assert_eq!(roots[0].midpoint, third);
    assert_eq!(roots[2].midpoint, hi);
    assert!(roots[0].error.is_zero() && roots[2].error.is_zero());
    assert!(roots.windows(2).all(|r| r[0].upper < r[1].lower));
    let r = &roots[1];
    assert!(r.error <= R::power_of_two(-90));
    assert!(b.eval(&r.lower).is_negative() && b.eval(&r.upper).is_positive());
    assert_eq!(
        isolate_real_roots_in(&p, &third, &third, 32, 0).unwrap(),
        roots[..1]
    );
    assert!(
        isolate_real_roots_in(&p, &R::ONE, &R::ONE, 32, 0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        isolate_real_roots_in(&p, &hi, &third, 32, 0),
        Err(Error::Domain)
    );
    assert!(
        isolate_real_roots_in(&a, &R::ONE, &hi, 32, 0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        isolate_real_roots_in(&a, &third, &hi, 32, 0).unwrap()[0].midpoint,
        third
    );
}

#[test]
fn bounded_budget_starts_at_the_requested_width() {
    use puremp::{Rational as R, isolate_float_roots_in};
    let q = poly(&[-2, 0, 1]);
    for (lo, hi, splits) in [(1, 2, 159), (0, 2, 160), (-2, -1, 159), (1, 4, 161)] {
        let (lo, hi) = (R::from(lo), R::from(hi));
        let run = |budget| isolate_float_roots_in(&q, &lo, &hi, 160, budget);
        assert_eq!(run(splits - 1), Err(Error::ResourceLimit));
        let r = run(splits).unwrap();
        assert_eq!(r.len(), 1);
        assert!(r[0].lower >= lo && r[0].upper <= hi);
        assert!(r[0].error <= R::power_of_two(-160));
    }
    assert!(
        isolate_float_roots_in(&q, &R::ZERO, &R::ONE, 100, 0)
            .unwrap()
            .is_empty()
    );
}
