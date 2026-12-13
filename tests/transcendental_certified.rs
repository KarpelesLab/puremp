//! Regression cases for argument reduction and certified rounding.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, RoundingMode::*};

fn power(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn mpfr_large_quadrants() {
    // Reference fixtures from MPFR, independent of the optional oracle test.
    let x = power(1024);
    assert_eq!(
        x.sin(53, Nearest).to_exact_string(),
        "-8383032957889224p-53@53"
    );
    assert_eq!(
        x.cos(53, TowardNegative).to_exact_string(),
        "6589202331557203p-54@53"
    );
    assert_eq!(
        x.tan(53, TowardPositive).to_exact_string(),
        "-5729650146660812p-51@53"
    );
    let huge = power(8192);
    assert_eq!(huge.checked_sin(53, Nearest), Err(Error::ResourceLimit));
    let value = huge
        .checked_sin_with_limit(53, TowardPositive, 8400)
        .unwrap();
    assert_eq!(value.to_exact_string(), "8026488354155898p-53@53");
    assert_eq!(value, huge.sin(53, TowardPositive));

    // Reduction requires more than the 65536 precomputed bits of π.
    assert_eq!(
        power(65536)
            .checked_cos_with_limit(53, Nearest, 66000)
            .unwrap()
            .to_exact_string(),
        "-7629535249171011p-54@53"
    );
}

#[test]
fn narrow_limits_and_extreme_exponents() {
    let one = power(0);
    assert_eq!(
        one.checked_exp_with_limit(64, Nearest, 63),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        one.checked_sin_with_limit(64, Nearest, 64),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        one.checked_ln_with_limit(64, Nearest, 64),
        Ok(Float::zero(64))
    );
    assert_eq!(
        one.checked_cos(u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );

    let huge = power(i64::MAX);
    for x in [huge.neg(), huge] {
        assert_eq!(x.checked_exp(53, Nearest), Err(Error::Overflow));
        assert_eq!(
            x.checked_sin_with_limit(53, Nearest, u64::MAX),
            Err(Error::ResourceLimit)
        );
        assert_eq!(x.checked_tan(53, Nearest), Err(Error::ResourceLimit));
    }
    // A leading exponent of 62 does not by itself establish overflow.
    assert!(power(62).checked_exp(53, Nearest).unwrap().is_finite());
    let too_big = Float::from_int_exp(&Int::from(3), 61, 2, Nearest);
    assert_eq!(too_big.checked_exp(53, Nearest), Err(Error::Overflow));
    assert_eq!(too_big.neg().checked_exp(53, Nearest), Err(Error::Overflow));
    assert!(power(i64::MAX).checked_ln(53, Nearest).unwrap().is_finite());
    let tiny = power(i64::MIN);
    assert_eq!(tiny.checked_sin(1, Nearest), Ok(tiny.clone()));
    assert_eq!(tiny.checked_sin(1, TowardNegative), Err(Error::Overflow));
    assert_eq!(tiny.checked_tan(1, TowardPositive), Ok(power(i64::MIN + 1)));
    assert_eq!(tiny.checked_cos(1, TowardNegative), Ok(power(-1)));
    assert_eq!(tiny.checked_exp(1, TowardPositive), Ok(power(1)));
    assert!(tiny.checked_ln(53, Nearest).unwrap().is_sign_negative());
}

#[test]
fn signs_and_special_values() {
    for x in [Float::neg_zero(10), Float::zero(10)] {
        assert_eq!(
            x.checked_sin(3, Nearest).unwrap().is_sign_negative(),
            x.is_sign_negative()
        );
        assert_eq!(
            x.checked_tan(3, Nearest).unwrap().is_sign_negative(),
            x.is_sign_negative()
        );
        assert_eq!(x.checked_cos(3, Nearest), Ok(power(0)));
        assert_eq!(x.checked_exp(3, Nearest), Ok(power(0)));
        assert_eq!(x.checked_ln(3, Nearest), Err(Error::Domain));
        assert_eq!(x.ln(3, Nearest), Float::neg_infinity(3));
    }
    for x in [Float::nan(8), Float::infinity(8), Float::neg_infinity(8)] {
        assert_eq!(x.checked_exp(53, Nearest), Err(Error::Domain));
        assert_eq!(x.checked_ln(53, Nearest), Err(Error::Domain));
        assert_eq!(x.checked_cos(53, Nearest), Err(Error::Domain));
        assert!(x.cos(53, Nearest).is_nan());
    }
    assert_eq!(power(0).neg().checked_ln(53, Nearest), Err(Error::Domain));
}

#[test]
fn near_breakpoints_and_cancellation() {
    // For d=2^-16384 the nonlinear correction to ln(1+d) is
    // much smaller than any working unit, but must be rounded down.
    let d = power(-16384);
    let x = power(0).add(&d, 16385, Nearest);
    assert_eq!(x.checked_ln(1, TowardNegative), Ok(power(-16385)));
    assert_eq!(x.checked_ln(1, TowardPositive), Ok(d.clone()));
    // A halfway input between two consecutive two-bit significands.
    let tie = Float::from_int_exp(&Int::from(5), -16386, 3, Nearest);
    assert_eq!(tie.checked_sin(2, Nearest), Ok(d));
    assert_eq!(
        tie.checked_tan(2, Nearest),
        Ok(Float::from_int_exp(&Int::from(3), -16385, 2, Nearest))
    );
}

#[test]
fn reduction_paths_agree_under_directed_rounding() {
    // Compare with a significantly higher precision enclosure, including
    // across the boundaries of prime reduction, AGM and block splitting.
    let x = Float::from_f64(0.7123, 53, Nearest);
    for p in [8, 384, 1024, 1536, 2048, 8192, 9216] {
        for mode in [TowardNegative, TowardPositive] {
            for op in [
                Float::checked_exp,
                Float::checked_ln,
                Float::checked_sin,
                Float::checked_cos,
                Float::checked_tan,
            ] {
                let reference = op(&x, p + 80, mode).unwrap().round(p, mode);
                assert_eq!(op(&x, p, mode), Ok(reference));
            }
        }
    }
}
