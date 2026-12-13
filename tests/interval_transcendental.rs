//! Certified interval enclosures across extrema and poles.
#![cfg(feature = "interval")]

use puremp::{Error, Float, Int, Interval, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 80, Nearest)
}
fn interval(a: f64, b: f64) -> Interval {
    Interval::new(f(a), f(b), 80)
}

#[test]
fn monotone_and_unbounded_intervals() {
    let x = interval(0.25, 2.);
    assert_eq!(x.exp().lower(), &x.lower().exp(80, TowardNegative));
    assert_eq!(x.exp().upper(), &x.upper().exp(80, TowardPositive));
    let back = x.exp().ln();
    assert!(back.lower() <= x.lower() && back.upper() >= x.upper());
    let all = interval(f64::NEG_INFINITY, f64::INFINITY);
    assert_eq!(all.exp().lower(), &f(0.));
    assert_eq!(all.exp().upper(), &f(f64::INFINITY));
    for y in [all.sin(), all.cos()] {
        assert_eq!(y.lower(), &f(-1.));
        assert_eq!(y.upper(), &f(1.));
    }
    assert!(matches!(all.checked_tan(), Err(Error::Domain)));
    for x in [
        interval(-1., 1.),
        interval(0., 1.),
        interval(1., 0.),
        interval(f64::NAN, 1.),
    ] {
        assert!(matches!(x.checked_ln(), Err(Error::Domain)));
    }
}

#[test]
fn interior_extrema_and_poles() {
    assert_eq!(interval(1., 2.).sin().upper(), &f(1.));
    assert_eq!(interval(-2., -1.).sin().lower(), &f(-1.));
    assert_eq!(interval(-0.25, 0.25).cos().upper(), &f(1.));
    assert_eq!(interval(3., 4.).cos().lower(), &f(-1.));
    assert_eq!(
        interval(3., 4.).cos().upper(),
        &f(4.).cos(80, TowardPositive)
    );
    for x in [
        interval(1., 2.),
        interval(4., 5.),
        interval(-2., -1.),
        interval(-100., 100.),
    ] {
        assert!(matches!(x.checked_tan(), Err(Error::Domain)));
    }
    let t = interval(2., 4.).tan();
    assert_eq!(t.lower(), &f(2.).tan(80, TowardNegative));
    assert_eq!(t.upper(), &f(4.).tan(80, TowardPositive));
}

#[test]
fn close_to_pi_over_two_and_budget_failure() {
    let two = f(2.);
    let below = Float::pi(240, TowardNegative).div(&two, 240, Nearest);
    let above = Float::pi(240, TowardPositive).div(&two, 240, Nearest);
    let x = Interval::new(below.clone(), above.clone(), 80);
    assert!(matches!(
        x.checked_tan_with_limit(128),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(x.checked_tan(), Err(Error::Domain)));
    assert_eq!(x.sin().upper(), &f(1.));
    assert!(x.cos().contains_zero());
    assert!(Interval::point(below).tan().lower() > &f(0.));
    assert!(Interval::point(above).tan().upper() < &f(0.));
    let huge = Interval::point(Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest));
    assert!(matches!(huge.checked_cos(), Err(Error::ResourceLimit)));
    assert!(matches!(huge.checked_exp(), Err(Error::Overflow)));
}
