//! Exact reference and directed interval checks for certified integration.
#![cfg(feature = "integral")]

use puremp::{
    Error, Float, Int, Interval, Rational,
    RoundingMode::Nearest,
    integral::{CertifiedIntegral, integrate_certified, integrate_simpson_certified},
};

const P: u64 = 96;
fn num(n: i64) -> Float {
    Float::from_int(&Int::from(n), P, Nearest)
}
fn pow(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, P, Nearest)
}
fn frac(n: i64, d: i64) -> Rational {
    Rational::new(Int::from(n), Int::from(d))
}
fn verify(r: &CertifiedIntegral, exact: Rational, tol: &Float) {
    assert!(r.enclosure.lower().to_rational().unwrap() <= exact);
    assert!(r.enclosure.upper().to_rational().unwrap() >= exact);
    assert!((r.value.to_rational().unwrap() - exact).abs() <= r.error.to_rational().unwrap());
    assert!(r.error <= *tol);
    assert_eq!(r.value.precision(), P);
    assert_eq!(r.error.precision(), P);
    assert_eq!(r.enclosure.precision(), P);
}

#[test]
fn range_enclosures_and_orientation() {
    let mut count = 0;
    let tol = pow(-8);
    let s = integrate_certified(
        |x| {
            count += 1;
            x.mul(x)
        },
        &num(0),
        &num(1),
        P,
        &tol,
        1000,
    )
    .unwrap();
    assert_eq!(s.evaluations, count);
    assert!(count > 1);
    verify(&s, frac(1, 3), &tol);
    let r = integrate_certified(|x| x.mul(x), &num(1), &num(0), P, &tol, 1000).unwrap();
    assert_eq!(s.value.neg(), r.value);
    verify(&r, frac(-1, 3), &tol);
    let equal = integrate_certified(
        |_| -> Interval { panic!("zero length") },
        &num(1),
        &num(1),
        P,
        &tol,
        0,
    )
    .unwrap();
    verify(&equal, Rational::ZERO, &tol);
    assert_eq!(equal.evaluations, 0);
}

#[test]
fn midpoint_and_remainder_are_outward() {
    let q = |x: &Interval| {
        let sq = x.mul(x);
        sq.mul(&sq)
    };
    let fourth = |_: &Interval| Interval::point(num(24));
    let tol = pow(-88);
    let r = integrate_simpson_certified(q, fourth, &num(0), &num(1), P, &tol, 4).unwrap();
    verify(&r, frac(1, 5), &tol);
    assert_eq!(r.evaluations, 4);
    // The exact midpoint of these endpoints is not representable at the
    // working precision. Neither the panel length nor the limit may be rounded inward.
    let tiny = pow(-200);
    let t = tiny.to_rational().unwrap();
    let exact = (Rational::ONE - &t * &t) * frac(1, 2);
    let r = integrate_simpson_certified(
        Interval::clone,
        |_| Interval::point(num(0)),
        &tiny,
        &num(1),
        P,
        &tol,
        4,
    )
    .unwrap();
    verify(&r, exact, &tol);
}

#[test]
fn certified_exp_and_checked_callback_errors() {
    let tol = pow(-26);
    let r = integrate_simpson_certified(
        Interval::checked_exp,
        Interval::checked_exp,
        &num(0),
        &num(1),
        P,
        &tol,
        1000,
    )
    .unwrap();
    let exact = &num(1).checked_exp(P, Nearest).unwrap() - &num(1);
    assert!(r.enclosure.contains(&exact));
    assert!(r.evaluations > 4 && r.evaluations <= 1000);
    assert!(r.error <= tol);
    let err = integrate_certified(Interval::checked_ln, &num(-1), &num(1), P, &tol, 10);
    assert_eq!(err.unwrap_err(), Error::Domain);
}

#[test]
fn invalid_input_and_budget() {
    let f = |x: &Interval| x.mul(x);
    assert_eq!(
        integrate_certified(f, &num(0), &num(1), P, &pow(-20), 1).unwrap_err(),
        Error::ResourceLimit
    );
    assert_eq!(
        integrate_simpson_certified(f, f, &num(0), &num(1), P, &pow(-20), 3).unwrap_err(),
        Error::ResourceLimit
    );
    assert_eq!(
        integrate_certified(f, &num(0), &num(1), 0, &num(1), 1).unwrap_err(),
        Error::Domain
    );
    assert_eq!(
        integrate_certified(f, &num(0), &num(1), P, &num(0), 1).unwrap_err(),
        Error::Domain
    );
    for bad in [
        Interval::new(num(1), num(0), P),
        Interval::point(Float::nan(P)),
        Interval::point(Float::infinity(P)),
    ] {
        assert_eq!(
            integrate_certified(|_| bad.clone(), &num(0), &num(1), P, &num(1), 1).unwrap_err(),
            Error::Domain
        );
    }
    assert_eq!(
        integrate_certified(
            |_| Interval::point(num(5)),
            &num(0),
            &num(1),
            2,
            &pow(-10),
            10
        )
        .unwrap_err(),
        Error::NoConvergence
    );
}

#[test]
fn gauss_legendre_nodes_and_signed_sixth_derivative() {
    use puremp::integrate_gauss3_certified;
    let sixth =
        |x: &Interval| Interval::point(Float::from_int(&Int::from(720), x.precision(), Nearest));
    for (a, b, sign) in [(0, 1, 1), (1, 0, -1)] {
        let r = integrate_gauss3_certified(
            |x| x.checked_powi(6),
            sixth,
            &num(a),
            &num(b),
            P,
            &pow(-92),
            4,
        )
        .unwrap();
        assert_eq!(r.evaluations, 4);
        verify(&r, frac(sign, 7), &pow(-92));
    }
    let r = integrate_gauss3_certified(
        |x| x.checked_powi(6),
        sixth,
        &num(0),
        &num(1),
        P,
        &pow(-92),
        3,
    );
    assert!(matches!(r, Err(Error::ResourceLimit)));
    let r = integrate_gauss3_certified(
        |x| x.checked_exp(),
        |x| x.checked_exp(),
        &num(0),
        &num(1),
        P,
        &pow(-40),
        2048,
    )
    .unwrap();
    assert!(r.evaluations > 4);
    assert!(
        r.enclosure
            .contains(&num(1).exp(160, Nearest).sub(&num(1), 150, Nearest))
    );
}
