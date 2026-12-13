//! Regression tests for arithmetic with a single final rounding.
#![cfg(feature = "float")]

use core::cmp::Ordering::{Equal, Greater, Less};
use puremp::{Error, Float, Int, RoundingMode::*};

fn two(exp: i64) -> Float {
    Float::from_int_exp(&Int::ONE, exp, 1, Nearest)
}

#[test]
fn cancellation_and_overflowing_products() {
    let x = Float::from_f64(1.25, 3, Nearest);
    let z = Float::from_f64(-1.5, 3, Nearest);
    assert!(x.mul(&x, 3, Nearest).add(&z, 3, Nearest).is_zero());
    assert_eq!(x.fma_ternary(&x, &z, 3, Nearest), (two(-4), Equal));
    let huge = two(i64::MAX);
    let tiny = two(i64::MIN);
    assert_eq!(
        huge.checked_fma(&two(1), &huge.neg(), 1, Nearest),
        Ok(huge.clone())
    );
    assert_eq!(
        huge.checked_fma(&two(1), &huge, 1, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(tiny.checked_fma(&tiny, &huge, 1, Nearest), Ok(huge.clone()));
    assert_eq!(tiny.fma_ternary(&tiny, &huge, 1, TowardZero), (huge, Less));
    assert_eq!(
        tiny.checked_fma(&two(-1), &tiny, 1, TowardPositive),
        Ok(two(i64::MIN + 1))
    );
}

#[test]
fn norms_avoid_double_rounding_and_oversized_squares() {
    let three = Float::from_int(&Int::from(3), 8, Nearest);
    assert_eq!(
        three.hypot_ternary(&two(2), 3, Nearest),
        (Float::from_int(&Int::from(5), 3, Nearest), Equal)
    );
    let tiny = two(i64::MIN);
    for p in [1, 2, 53, 63, 64, 128] {
        let one = Float::from_int(&Int::ONE, p, Nearest);
        assert_eq!(one.hypot_ternary(&tiny, p, Nearest), (one.clone(), Less));
        assert_eq!(
            tiny.hypot_ternary(&one, p, TowardPositive),
            (one.next_up(), Greater)
        );
    }
    assert_eq!(
        two(i64::MAX).checked_hypot(&tiny, 1, Nearest),
        Ok(two(i64::MAX))
    );
    assert_eq!(
        two(i64::MAX).checked_hypot(&tiny, 1, TowardPositive),
        Err(Error::Overflow)
    );
}

#[test]
fn special_values_and_zero_signs() {
    let z = Float::neg_zero(4);
    let i = Float::infinity(4);
    let one = two(0);
    assert_eq!(z.fma(&one, &z, 4, Nearest).to_exact_string(), "-0@4");
    assert_eq!(
        one.fma(&one, &one.neg(), 4, TowardNegative)
            .to_exact_string(),
        "-0@4"
    );
    assert!(i.fma(&one, &i.neg(), 4, Nearest).is_nan());
    assert!(i.fma(&z, &one, 4, Nearest).is_nan());
    assert_eq!(z.hypot(&z, 4, Nearest).to_exact_string(), "0@4");
    assert_eq!(i.hypot(&Float::nan(2), 4, Nearest), i);
    assert_eq!(z.checked_hypot(&i, 4, Nearest), Err(Error::Domain));
    assert_eq!(z.checked_fma(&one, &i, 4, Nearest), Err(Error::Domain));
}

#[test]
fn binade_transitions_and_exponent_limits() {
    for p in [1, 2, 53, 63, 64, 65, 128] {
        let one = Float::from_int(&Int::ONE, p, Nearest);
        let step = two(1 - p as i64);
        assert_eq!(one.ulp(), step);
        assert_eq!(one.neg().ulp(), step);
        assert_eq!(one.next_up(), one.add(&step, p, Nearest));
        assert_eq!(one.next_down(), one.sub(&two(-(p as i64)), p, Nearest));
        assert_eq!(one.next_down().next_up(), one);
        assert_eq!(one.neg().next_up().next_down(), one.neg());
        let zero = Float::zero(p);
        assert_eq!(zero.next_up(), zero.ulp());
        assert_eq!(zero.next_down(), Float::neg_zero(p).next_down());
        assert!(zero.next_down().next_up().is_sign_negative());
        assert_eq!(zero.next_up().next_down(), zero);
        let inf = Float::infinity(p);
        assert_eq!(inf.next_down().next_up(), inf);
        assert_eq!(inf.neg().next_up().next_down(), inf.neg());
        assert_eq!(inf.next_up(), inf);
        assert_eq!(inf.neg().ulp(), inf);
        assert!(Float::nan(p).next_down().is_nan());
    }
}
