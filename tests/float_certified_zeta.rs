//! Directed limits, exact points, the simple pole and independent identities.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};
fn power(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn around_pole() {
    let one = power(0);
    let d = power(-70000);
    let lo = one.sub(&d, 70001, Nearest);
    let hi = one.add(&d, 70001, Nearest);
    let inv = power(70000).round(53, Nearest);
    assert_eq!(hi.checked_zeta(53, TowardNegative), Ok(inv.clone()));
    assert_eq!(hi.checked_zeta(53, TowardPositive), Ok(inv.next_up()));
    assert_eq!(lo.checked_zeta(53, TowardNegative), Ok(inv.neg()));
    assert_eq!(lo.checked_zeta(53, TowardPositive), Ok(inv.neg().next_up()));
    for k in [12, 70, 500] {
        let d = power(-k);
        let y = one.add(&d, k.unsigned_abs() + 1, Nearest);
        let s = y.checked_zeta(k.unsigned_abs() + 53, Nearest).unwrap();
        let correction = s.sub(&power(k), 53, Nearest);
        assert!(correction > power(-1) && correction < one);
    }
}

#[test]
fn endpoints() {
    let half = power(-1).neg().round(53, Nearest);
    let one = power(0).round(53, Nearest);
    let small = power(i64::MIN);
    assert_eq!(small.checked_zeta(53, TowardNegative), Ok(half.next_down()));
    assert_eq!(small.checked_zeta(53, TowardPositive), Ok(half.clone()));
    assert_eq!(Float::neg_zero(1).checked_zeta(53, Nearest), Ok(half));
    assert_eq!(
        power(i64::MAX).checked_zeta(53, TowardPositive),
        Ok(one.next_up())
    );
    for x in [one, Float::infinity(1), power(1).neg()] {
        assert_eq!(x.checked_zeta(53, Nearest), Err(Error::Domain));
    }
    assert_eq!(
        power(-1).checked_zeta_with_limit(53, Nearest, 53),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn zeta_two() {
    let pi = Float::pi(600, Nearest);
    let six = Float::from_int(&Int::from(6), 3, Nearest);
    for p in [1, 2, 53, 113, 512] {
        for mode in [
            Nearest,
            TowardZero,
            TowardPositive,
            TowardNegative,
            AwayFromZero,
        ] {
            assert_eq!(
                power(1).checked_zeta(p, mode),
                Ok(pi.mul(&pi, 600, Nearest).div(&six, p, mode))
            );
        }
    }
}
