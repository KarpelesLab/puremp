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

// The square of a midpoint is an exact integer times a power of two. Perturb
// its last bit to exercise the sticky bit even far outside the u128 window.
#[test]
fn small_square_roots_on_both_sides_of_midpoints() {
    use core::cmp::Ordering;
    for p in [1u64, 2, 7, 24, 31, 32, 33, 52, 53, 61, 62, 63, 64] {
        let low = 1u128 << (p - 1);
        for n in [low, low + low / 2, 2 * low - 1] {
            let exponent = 1 - p as i64;
            let down = Float::from_int_exp(&Int::from_u128(n), exponent, p, Nearest);
            let up = Float::from_int_exp(&Int::from_u128(n + 1), exponent, p, Nearest);
            let midpoint_squared = Int::from_u128(2 * n + 1).square();
            for extra in [1, 2, 63, 64, 65, 126, 193, 877] {
                for perturbation in [-1, 0, 1] {
                    let num = midpoint_squared.mul_2k(extra).add(&Int::from(perturbation));
                    let x = Float::from_int_exp(
                        &num,
                        -((2 * p + extra) as i64),
                        u64::from(num.bit_len()),
                        Nearest,
                    );
                    for mode in [
                        Nearest,
                        TowardPositive,
                        TowardNegative,
                        TowardZero,
                        AwayFromZero,
                    ] {
                        let above = match mode {
                            Nearest => perturbation > 0 || (perturbation == 0 && n & 1 != 0),
                            TowardPositive | AwayFromZero => true,
                            TowardNegative | TowardZero => false,
                        };
                        let (actual, direction) = x.sqrt_ternary(p, mode);
                        let expected = if above { &up } else { &down };
                        assert_eq!(
                            &actual, expected,
                            "p={p}, n={n}, extra={extra}, perturbation={perturbation}, mode={mode:?}"
                        );
                        assert_eq!(actual.precision(), p);
                        assert_eq!(
                            direction,
                            if above {
                                Ordering::Greater
                            } else {
                                Ordering::Less
                            }
                        );
                    }
                }
            }
            let square =
                Float::from_int_exp(&Int::from_u128(n).square(), 2 * exponent, 513, Nearest);
            assert_eq!(square.sqrt_ternary(p, Nearest), (down, Ordering::Equal));
        }
    }
}

#[test]
fn separated_addends_match_exact_integer_rounding() {
    // Include powers of two, half-way cases, carry-out and general mantissas.
    for a in [1, 3, 5, 7, 9, 25, 31, 63, 65, 129, 131, 241] {
        for b in [-3, -1, 1, 3] {
            for gap in [2, 3, 4, 7, 17, 180] {
                let lhs = Float::from_int_exp(&Int::from(a), gap, 32, Nearest);
                let rhs = Float::from_int(&Int::from(b), 2, Nearest);
                let exact = Int::from(a).mul_2k(gap as u64).add(&Int::from(b));
                let exact_float = Float::from_int(&exact, 192, Nearest);
                // Exercise inputs with and without trailing precision padding.
                let narrow = Float::from_int_exp(
                    &Int::from(a),
                    gap,
                    u64::from(Int::from(a).bit_len()),
                    Nearest,
                );
                for p in [1, 2, 3, 6, 19, 64] {
                    for mode in [
                        Nearest,
                        TowardNegative,
                        TowardPositive,
                        TowardZero,
                        AwayFromZero,
                    ] {
                        let expected = exact_float.round_ternary(p, mode);
                        assert_eq!(lhs.add_ternary(&rhs, p, mode), expected);
                        assert_eq!(rhs.add_ternary(&narrow, p, mode), expected);
                        assert_eq!(
                            narrow.neg().add_ternary(&rhs.neg(), p, mode),
                            exact_float.neg().round_ternary(p, mode)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn opposite_exponent_limits_keep_the_sticky_bit() {
    use core::cmp::Ordering;
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let below = Float::from_int_exp(&Int::ONE, i64::MAX - 1, 1, Nearest);
    assert_eq!(
        huge.add_ternary(&tiny, 1, Nearest),
        (huge.clone(), Ordering::Less)
    );
    assert_eq!(
        tiny.neg().add_ternary(&huge, 1, Nearest),
        (huge.clone(), Ordering::Greater)
    );
    assert_eq!(
        huge.sub_ternary(&tiny, 1, TowardZero),
        (below, Ordering::Less)
    );
}

#[test]
fn sums_check_the_final_exponent_even_with_extreme_gaps() {
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let zero = Float::zero(53);
    assert_eq!(tiny.checked_round(2, Nearest), Err(Error::Overflow));
    assert_eq!(zero.checked_sub(&tiny, 2, Nearest), Err(Error::Overflow));
    assert_eq!(huge.checked_add(&huge, 1, Nearest), Err(Error::Overflow));
    assert_eq!(
        huge.checked_add(&tiny, 1, TowardPositive),
        Err(Error::Overflow)
    );
    assert_eq!(huge.checked_add(&tiny, 1, Nearest).unwrap(), huge);
    assert_eq!(
        huge.checked_sub(&tiny, 1, TowardNegative).unwrap(),
        Float::from_int_exp(&Int::ONE, i64::MAX - 1, 1, Nearest)
    );
    assert_eq!(
        huge.checked_add(&huge, 2, Nearest).unwrap().exponent(),
        Some(i64::MAX)
    );
    assert_eq!(
        tiny.checked_add(&tiny, 2, Nearest).unwrap().exponent(),
        Some(i64::MIN)
    );
    for invalid in [Float::nan(1), Float::infinity(1), Float::neg_infinity(1)] {
        assert_eq!(invalid.checked_add(&zero, 1, Nearest), Err(Error::Domain));
        assert_eq!(tiny.checked_sub(&invalid, 1, Nearest), Err(Error::Domain));
    }
    for mode in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        let z = huge.checked_sub(&huge, 1, mode).unwrap();
        assert!(z.is_zero());
        assert_eq!(z.is_sign_negative(), mode == TowardNegative);
        assert!(
            Float::neg_zero(1)
                .checked_sub(&zero, 1, mode)
                .unwrap()
                .is_sign_negative()
        );
    }
}
