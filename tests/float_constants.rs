//! Certified constants at roundoff boundaries and with explicit budgets.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

#[test]
fn explicit_budgets() {
    for checked in [
        Float::checked_pi_with_limit,
        Float::checked_ln2_with_limit,
        Float::checked_e_with_limit,
        Float::checked_euler_gamma_with_limit,
        Float::checked_catalan_with_limit,
    ] {
        assert_eq!(checked(53, Nearest, 52), Err(Error::ResourceLimit));
        assert_eq!(checked(64, TowardNegative, 64), Err(Error::ResourceLimit));
        assert_eq!(
            checked(u64::MAX, Nearest, u64::MAX),
            Err(Error::ResourceLimit)
        );
        let lo = checked(53, TowardNegative, 128).unwrap();
        let hi = checked(53, TowardPositive, 128).unwrap();
        assert_eq!(lo.next_up(), hi);
    }
}

#[test]
fn elementary_identities() {
    let one = Float::from_int(&Int::ONE, 1, Nearest);
    let two = Float::from_int(&Int::from(2), 1, Nearest);
    for p in [1, 2, 53, 189, 512, 8193] {
        for mode in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            assert_eq!(Float::checked_ln2(p, mode), Ok(two.ln(p, mode)));
            assert_eq!(Float::checked_e(p, mode), Ok(one.exp(p, mode)));
            assert_eq!(Float::checked_pi(p, mode), Ok(one.neg().acos(p, mode)));
        }
    }
}
