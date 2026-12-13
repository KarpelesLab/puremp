//! Checked finite arithmetic and the boundary of the normalized exponent range.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, RoundingMode::*};

#[test]
fn checked_special_values() {
    let one = Float::from_int(&Int::ONE, 1, Nearest);
    for invalid in [Float::nan(53), Float::infinity(53), Float::neg_infinity(53)] {
        assert_eq!(invalid.checked_mul(&one, 64, Nearest), Err(Error::Domain));
        assert_eq!(one.checked_mul(&invalid, 64, Nearest), Err(Error::Domain));
        assert_eq!(invalid.checked_div(&one, 64, Nearest), Err(Error::Domain));
        assert_eq!(one.checked_div(&invalid, 64, Nearest), Err(Error::Domain));
        assert_eq!(invalid.checked_sqrt(64, Nearest), Err(Error::Domain));
    }
    assert_eq!(one.neg().checked_sqrt(64, Nearest), Err(Error::Domain));
    for z in [Float::zero(53), Float::neg_zero(53)] {
        assert_eq!(one.checked_div(&z, 2, Nearest), Err(Error::DivisionByZero));
        assert_eq!(z.checked_div(&z, 2, Nearest), Err(Error::DivisionByZero));
        let neg = z.is_sign_negative();
        for answer in [
            z.checked_mul(&one.neg(), 13, Nearest),
            z.checked_div(&one.neg(), 13, Nearest),
        ] {
            let value = answer.unwrap();
            assert!(value.is_zero());
            assert_eq!(value.precision(), 13);
            assert_eq!(value.is_sign_negative(), !neg);
        }
        assert_eq!(z.checked_sqrt(13, Nearest).unwrap().is_sign_negative(), neg);
        // The ordinary arithmetic API retains IEEE special-value results.
        assert!(one.div(&z, 2, Nearest).is_infinite());
        assert!(z.div(&z, 2, Nearest).is_nan());
    }
}

#[test]
fn checked_rounding_modes() {
    for mode in [
        Nearest,
        TowardZero,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
    ] {
        for precision in [0, 1, 2, 53, 64, 129] {
            let n = Int::from(-31);
            let a = Float::from_int_exp(&n, -3, 70, Nearest);
            let b = Float::from_int(&Int::from(7), 127, Nearest);
            let rounded = Float::checked_from_int_exp(&n, -3, precision, mode).unwrap();
            assert_eq!(rounded.precision(), precision.max(1));
            assert_eq!(rounded, a.round(precision, mode));
            assert_eq!(
                a.checked_mul(&b, precision, mode),
                Ok(a.mul(&b, precision, mode))
            );
            assert_eq!(
                a.checked_div(&b, precision, mode),
                Ok(a.div(&b, precision, mode))
            );
            assert_eq!(b.checked_sqrt(precision, mode), Ok(b.sqrt(precision, mode)));
        }
    }
}

#[test]
fn exponent_range_checked_after_rounding() {
    let one = Float::from_int(&Int::ONE, 1, Nearest);
    let two = Float::from_int(&Int::from(2), 1, Nearest);
    let tiny = Float::checked_from_int_exp(&Int::ONE, i64::MIN, 1, Nearest).unwrap();
    let huge = Float::checked_from_int_exp(&Int::from(2), i64::MAX, 2, Nearest).unwrap();
    // Guard bits, or folding the factor two into the exponent, exceed the
    // i64 range temporarily. Both normalized results are representable.
    assert_eq!(tiny.checked_div(&one, 1, Nearest).unwrap(), tiny);
    assert_eq!(huge.checked_mul(&one, 2, Nearest).unwrap(), huge);
    assert_eq!(tiny.checked_mul(&huge, 1, Nearest).unwrap(), one);
    assert_eq!(
        tiny.checked_sqrt(1, Nearest).unwrap().exponent(),
        Some(i64::MIN / 2)
    );

    assert_eq!(tiny.checked_div(&two, 1, Nearest), Err(Error::Overflow));
    assert_eq!(tiny.checked_mul(&tiny, 1, Nearest), Err(Error::Overflow));
    assert_eq!(huge.checked_mul(&two, 2, Nearest), Err(Error::Overflow));
    assert_eq!(huge.checked_div(&tiny, 2, Nearest), Err(Error::Overflow));
    assert_eq!(
        Float::checked_from_int_exp(&Int::ONE, i64::MIN, 2, Nearest),
        Err(Error::Overflow)
    );
    // Ties-to-even carries into an unrepresentable exponent, truncation fits.
    let halfway = Int::from(3);
    assert_eq!(
        Float::checked_from_int_exp(&halfway, i64::MAX - 1, 1, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        Float::checked_from_int_exp(&halfway, i64::MAX - 1, 1, TowardZero)
            .unwrap()
            .exponent(),
        Some(i64::MAX)
    );
    assert_eq!(one.checked_sqrt(u64::MAX, Nearest), Err(Error::Overflow));
    assert_eq!(
        one.checked_div(&one, u64::MAX, Nearest),
        Err(Error::Overflow)
    );
}
