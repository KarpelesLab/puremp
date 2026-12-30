//! Tests for interval arithmetic.
#![cfg(feature = "interval")]

use puremp::{Float, Interval, Rational, RoundingMode};

fn iv(lo: f64, hi: f64, p: u64) -> Interval {
    let n = RoundingMode::Nearest;
    Interval::new(Float::from_f64(lo, p, n), Float::from_f64(hi, p, n), p)
}

#[test]
fn enclosure() {
    // [1,2] + [3,4] = [4,6]
    let s = &iv(1.0, 2.0, 53) + &iv(3.0, 4.0, 53);
    assert_eq!(s.lower().to_f64(), 4.0);
    assert_eq!(s.upper().to_f64(), 6.0);

    // [1,2] - [3,4] = [-3, -1]
    let d = &iv(1.0, 2.0, 53) - &iv(3.0, 4.0, 53);
    assert_eq!(d.lower().to_f64(), -3.0);
    assert_eq!(d.upper().to_f64(), -1.0);

    // [-1,2] * [3,4] = [-4, 8]
    let m = &iv(-1.0, 2.0, 53) * &iv(3.0, 4.0, 53);
    assert_eq!(m.lower().to_f64(), -4.0);
    assert_eq!(m.upper().to_f64(), 8.0);

    // [1,2]/[4,8] = [0.125, 0.5]
    let q = &iv(1.0, 2.0, 53) / &iv(4.0, 8.0, 53);
    assert_eq!(q.lower().to_f64(), 0.125);
    assert_eq!(q.upper().to_f64(), 0.5);

    assert!(iv(-1.0, 1.0, 53).contains_zero());
    assert!(!iv(1.0, 2.0, 53).contains_zero());
}

#[test]
fn endpoint_selection_matches_all_four_corners() {
    let shapes = [(-7, -3), (-7, 0), (-7, 5), (0, 0), (0, 5), (3, 5)];
    let modes = [RoundingMode::TowardNegative, RoundingMode::TowardPositive];
    for (a, b) in shapes {
        for (c, d) in shapes {
            let x = iv(a as f64, b as f64, 3);
            let y = iv(c as f64, d as f64, 4);
            let pairs = [(a, c), (a, d), (b, c), (b, d)];
            let mut products = pairs.map(|(a, c)| Rational::from(a * c));
            products.sort();
            let prod = x.mul(&y);
            assert_eq!(
                prod.lower(),
                &Float::from_rational(&products[0], 4, modes[0])
            );
            assert_eq!(
                prod.upper(),
                &Float::from_rational(&products[3], 4, modes[1])
            );
            assert!(prod.contains(&Float::from_rational(&products[1], 4, modes[0])));
            if c <= 0 && 0 <= d {
                assert!(x.checked_div(&y).is_none());
            } else {
                let mut quotients = pairs.map(|(a, c)| Rational::new(a.into(), c.into()));
                quotients.sort();
                let quot = x.checked_div(&y).unwrap();
                assert_eq!(
                    quot.lower(),
                    &Float::from_rational(&quotients[0], 4, modes[0])
                );
                assert_eq!(
                    quot.upper(),
                    &Float::from_rational(&quotients[3], 4, modes[1])
                );
            }
        }
    }
}

#[test]
fn unbounded_products_and_partial_square_roots() {
    let entire = Interval::new(Float::neg_infinity(20), Float::infinity(20), 20);
    let zero = Interval::point(Float::zero(20));
    let prod = entire.mul(&zero);
    assert!(prod.lower().is_zero() && prod.upper().is_zero());

    let nonnegative = Interval::new(Float::zero(20), Float::infinity(20), 20);
    let prod = nonnegative.mul(&nonnegative);
    assert!(prod.lower().is_zero() && prod.upper().is_infinite());

    let root = iv(-4.0, 9.0, 20).sqrt();
    assert!(root.lower().is_zero());
    assert_eq!(root.upper().to_f64(), 3.0);
    assert!(iv(-4.0, -1.0, 20).sqrt().lower().is_nan());
}

#[test]
fn outward_rounding_encloses_third() {
    // 1/3 is not representable; the interval must strictly straddle it.
    let third = Interval::from_rational(&Rational::new(1i64.into(), 3i64.into()), 20);
    // lo < 1/3 < hi
    assert!(third.lower().to_f64() < 1.0 / 3.0);
    assert!(third.upper().to_f64() > 1.0 / 3.0);
    // width is positive but tiny
    assert!(third.width().to_f64() > 0.0);

    // sqrt([2,2]) encloses √2
    let r2 = Interval::point(Float::from_f64(2.0, 60, RoundingMode::Nearest)).sqrt();
    assert!(r2.lower().to_f64() <= core::f64::consts::SQRT_2);
    assert!(r2.upper().to_f64() >= core::f64::consts::SQRT_2);

    // hull and intersect
    let h = iv(1.0, 3.0, 53).hull(&iv(2.0, 5.0, 53));
    assert_eq!(h.lower().to_f64(), 1.0);
    assert_eq!(h.upper().to_f64(), 5.0);
    let i = iv(1.0, 3.0, 53).intersect(&iv(2.0, 5.0, 53)).unwrap();
    assert_eq!(i.lower().to_f64(), 2.0);
    assert_eq!(i.upper().to_f64(), 3.0);
    assert!(iv(1.0, 2.0, 53).intersect(&iv(3.0, 4.0, 53)).is_none());
}

#[test]
fn midpoint_does_not_overflow_on_the_intermediate_sum() {
    let x = Float::from_int_exp(&puremp::Int::ONE, i64::MAX, 1, RoundingMode::Nearest);
    assert_eq!(Interval::new(x.clone(), x.clone(), 1).midpoint(), x);
    assert!(iv(-f64::INFINITY, f64::INFINITY, 53).midpoint().is_nan());
    assert_eq!(iv(0., f64::INFINITY, 53).midpoint(), Float::infinity(53));
}
