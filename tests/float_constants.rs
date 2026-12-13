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

#[cfg(feature = "parallel")]
#[test]
fn parallel_constants_match_serial_budgets_and_rounding() {
    type Checked = fn(u64, puremp::RoundingMode, u64) -> puremp::Result<Float>;
    for (serial, parallel, p) in [
        (
            Float::checked_pi_with_limit as Checked,
            Float::checked_pi_parallel_with_limit as Checked,
            65536,
        ),
        (
            Float::checked_ln2_with_limit,
            Float::checked_ln2_parallel_with_limit,
            65536,
        ),
        (
            Float::checked_e_with_limit,
            Float::checked_e_parallel_with_limit,
            262144,
        ),
        (
            Float::checked_catalan_with_limit,
            Float::checked_catalan_parallel_with_limit,
            16384,
        ),
        (
            Float::checked_euler_gamma_with_limit,
            Float::checked_euler_gamma_parallel_with_limit,
            8193,
        ),
    ] {
        assert_eq!(parallel(53, Nearest, 52), Err(Error::ResourceLimit));
        for mode in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            assert_eq!(
                parallel(83, mode, 256).unwrap(),
                serial(83, mode, 256).unwrap()
            );
        }
        // Exercise non-table series and uneven thread budgets.
        let expected = serial(p, TowardPositive, p + 256).unwrap();
        let got = puremp::parallel::with_threads(3, || parallel(p, TowardPositive, p + 256));
        assert_eq!(got.unwrap(), expected);
    }
}
