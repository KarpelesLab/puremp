//! Certified error functions around zero, across both series and in the tail.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};
fn power(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn directed_extremes() {
    let tiny = power(i64::MIN);
    let huge = power(i64::MAX);
    let one = power(0).round(53, Nearest);
    assert_eq!(tiny.checked_erf(53, Nearest), Err(Error::Overflow));
    assert_eq!(tiny.checked_erfc(53, TowardNegative), Ok(one.next_down()));
    assert_eq!(
        tiny.neg().checked_erfc(53, TowardPositive),
        Ok(one.next_up())
    );
    assert_eq!(huge.checked_erf(53, TowardNegative), Ok(one.next_down()));
    assert_eq!(huge.checked_erfc(53, TowardNegative), Err(Error::Overflow));
    assert_eq!(
        huge.neg().checked_erfc(53, TowardNegative),
        Ok(power(1).round(53, Nearest).next_down())
    );
    assert!(
        power(31)
            .checked_erfc(53, Nearest)
            .unwrap()
            .exponent()
            .unwrap()
            < -(1 << 62)
    );
}

#[test]
fn enclose_both_forms() {
    let one = power(0);
    for n in [1, 4, 7, 8, 9, 12, 16, 53] {
        let x = Float::from_int(&Int::from(n), 16, Nearest);
        let lo = x.checked_erfc(80, TowardNegative).unwrap();
        let hi = x.checked_erfc(80, TowardPositive).unwrap();
        assert_eq!(lo.next_up(), hi);
        let erf = x.checked_erf(160, Nearest).unwrap();
        assert_eq!(erf.add(&lo, 64, Nearest), one);
        assert_eq!(x.neg().checked_erf(160, Nearest), Ok(erf.neg()));
        assert_eq!(
            x.neg().checked_erfc(80, Nearest),
            Ok(one.add(&erf, 80, Nearest))
        );
    }
}

#[test]
fn domains_and_limits() {
    assert!(
        Float::neg_zero(53)
            .checked_erf(53, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert_eq!(
        Float::infinity(8).checked_erfc(53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(Float::neg_infinity(8).erfc(53, Nearest), power(1));
    assert_eq!(
        power(0).checked_erf_with_limit(53, Nearest, 53),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        power(0).checked_erfc_with_limit(53, Nearest, 32),
        Err(Error::ResourceLimit)
    );
}
