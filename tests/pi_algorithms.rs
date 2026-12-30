//! Certified π using different convergent series and rounding budgets.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, RoundingMode, RoundingMode::*};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardZero,
    TowardNegative,
    TowardPositive,
    AwayFromZero,
];

#[test]
fn both_algorithms_agree_across_the_table_boundary() {
    // The first attempt uses 24 extra bits with a 65536-bit table.
    for precision in [0, 1, 2, 24, 53, 64, 113, 512, 4097, 65512, 65513] {
        for mode in MODES {
            let machin = Float::checked_pi_machin(precision, mode).unwrap();
            assert_eq!(machin.precision(), precision.max(1));
            assert_eq!(
                Float::checked_pi_chudnovsky(precision, mode).unwrap(),
                machin
            );
            assert_eq!(Float::checked_pi(precision, mode).unwrap(), machin);
        }
    }
    let pi = Float::checked_pi_chudnovsky(53, Nearest).unwrap();
    assert_eq!(pi.to_f64(), core::f64::consts::PI);
    assert_eq!(
        Float::checked_pi_machin(53, TowardPositive).unwrap(),
        pi.next_up()
    );
}

#[test]
fn explicit_limits_and_half_pi_reduction() {
    for checked in [
        Float::checked_pi_chudnovsky_with_limit,
        Float::checked_pi_machin_with_limit,
    ] {
        for (p, limit) in [
            (0, 0),
            (53, 52),
            (64, 64),
            (1 << 30, u64::MAX),
            (u64::MAX, u64::MAX),
        ] {
            assert_eq!(checked(p, Nearest, limit), Err(Error::ResourceLimit));
        }
        let lo = checked(53, TowardNegative, 77).unwrap();
        let hi = checked(53, TowardPositive, 77).unwrap();
        assert_eq!(lo.next_up(), hi);
    }
    let minus_one = Float::from_int(&Int::MINUS_ONE, 1, Nearest);
    assert_eq!(
        minus_one.checked_acos(65536, TowardNegative).unwrap(),
        Float::checked_pi_machin(65536, TowardNegative).unwrap(),
    );
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_splits_have_identical_rounding_and_limits() {
    use puremp::parallel::with_threads;
    type Checked = fn(u64, RoundingMode, u64) -> puremp::Result<Float>;
    for (serial, parallel) in [
        (
            Float::checked_pi_chudnovsky_with_limit as Checked,
            Float::checked_pi_chudnovsky_parallel_with_limit as Checked,
        ),
        (
            Float::checked_pi_machin_with_limit,
            Float::checked_pi_machin_parallel_with_limit,
        ),
    ] {
        for mode in MODES {
            for limit in [52, 53, 58, 63, 77] {
                assert_eq!(serial(53, mode, limit), parallel(53, mode, limit));
            }
        }
    }
    let p = 131072;
    let expected = Float::checked_pi_chudnovsky(p, Nearest).unwrap();
    for threads in [1, 3, 5] {
        with_threads(threads, || {
            assert_eq!(
                Float::checked_pi_chudnovsky_parallel(p, Nearest).unwrap(),
                expected
            );
        });
    }
    with_threads(3, || {
        assert_eq!(
            Float::checked_pi_machin_parallel(p, Nearest).unwrap(),
            expected
        );
        assert_eq!(Float::checked_pi_parallel(p, Nearest).unwrap(), expected);
    });
}
