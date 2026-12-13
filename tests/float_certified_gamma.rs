//! Pole behavior, cancellation, exact factorials and resource limits.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};
fn power(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn exact_arguments() {
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        for n in [1, 2, 3, 5, 8, 12, 35, 71, 138] {
            let x = Float::from_int(&Int::from_u64(n), 64, Nearest);
            assert_eq!(
                x.checked_gamma_with_limit(5, mode, 5),
                Ok(Float::from_int(&Int::factorial(n - 1), 5, mode))
            );
        }
        assert_eq!(
            power(-1).checked_gamma(53, mode),
            Ok(Float::pi(128, Nearest).sqrt(53, mode))
        );
    }
}

#[test]
fn around_poles() {
    let d = power(-70000);
    let one = power(0).round(53, Nearest);
    let below = one.sub(&d, 70001, Nearest);
    let above = one.add(&d, 70001, Nearest);
    let inverse = power(70000).round(53, Nearest);
    assert_eq!(d.checked_gamma(53, TowardNegative), Ok(inverse.next_down()));
    assert_eq!(
        d.neg().checked_gamma(53, TowardNegative),
        Ok(inverse.neg().next_down())
    );
    assert_eq!(
        below.neg().checked_gamma(53, TowardNegative),
        Ok(inverse.neg().next_down())
    );
    assert_eq!(
        above.neg().checked_gamma(53, TowardNegative),
        Ok(inverse.next_down())
    );
    assert_eq!(above.checked_gamma(53, TowardNegative), Ok(one.next_down()));
    assert_eq!(below.checked_gamma(53, TowardPositive), Ok(one.next_up()));
    assert_eq!(
        above.checked_ln_gamma(53, Nearest),
        Ok(d.mul(&Float::euler_gamma(53, Nearest), 53, Nearest).neg())
    );
    assert_eq!(
        power(i64::MIN).checked_gamma(1, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        power(i64::MIN).checked_gamma(1, TowardNegative),
        Ok(power(i64::MAX))
    );
}

#[test]
fn domain_and_limits() {
    for x in [
        Float::infinity(8),
        Float::zero(53),
        power(0).neg(),
        power(i64::MAX).neg(),
    ] {
        assert_eq!(x.checked_gamma(53, Nearest), Err(Error::Domain));
        assert_eq!(x.checked_ln_gamma(53, Nearest), Err(Error::Domain));
    }
    assert_eq!(power(63).checked_gamma(53, Nearest), Err(Error::Overflow));
    assert_eq!(
        power(i64::MAX).checked_ln_gamma(1, Nearest),
        Err(Error::Overflow)
    );
    assert!(
        power(i64::MAX)
            .checked_ln_gamma(128, Nearest)
            .unwrap()
            .is_finite()
    );
    assert_eq!(
        power(-1).checked_gamma_with_limit(53, Nearest, 53),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        power(-1).checked_ln_gamma_with_limit(53, Nearest, 51),
        Err(Error::ResourceLimit)
    );
}
