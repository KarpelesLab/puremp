//! Exact scaling and signed remainders, including extreme exponent gaps.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

fn f(x: i32) -> Float {
    Float::from_int(&Int::from(x), 53, Nearest)
}
#[test]
fn scaling_full_range() {
    for e in [i64::MIN, 0, i64::MAX] {
        let x = Float::from_int_exp(&Int::from(7), e, 3, Nearest);
        let (v, k) = x.frexp();
        assert_eq!(v.to_f64(), 0.875);
        assert_eq!(v.checked_ldexp(k).unwrap(), x);
        assert_eq!(x.checked_ldexp(i128::MAX), Err(Error::Overflow));
    }
    assert!(Float::zero(53).neg().ldexp(100).is_sign_negative());
}
#[test]
fn small_quotients_and_signed_zero() {
    for a in -40i32..=40 {
        for b in -11i32..=11 {
            if b == 0 {
                continue;
            }
            let q = (a as f64 / b as f64).round_ties_even() as i32;
            let (r, bits) = f(a).remquo(&f(b), 53, Nearest);
            assert_eq!(bits, q);
            assert_eq!(r, f(a - q * b));
            if r.is_zero() {
                assert_eq!(r.is_sign_negative(), a < 0);
            }
            assert_eq!(f(a).fmod(&f(b), 53, Nearest), f(a % b));
        }
    }
    assert_eq!(
        f(1).checked_fmod(&f(0), 8, Nearest),
        Err(Error::DivisionByZero)
    );
    assert!(f(0).remainder(&f(0), 8, Nearest).is_nan());
}
#[test]
fn modular_gap_and_low_quotient_bits() {
    let a = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let b = Float::from_int_exp(&Int::from(3), i64::MIN, 2, Nearest);
    // 2^(2^64-1) = 2 (mod 3). The nearest quotient rounds up.
    let (r, q) = a.checked_remquo(&b, 1, Nearest).unwrap();
    assert_eq!(
        r,
        Float::from_int_exp(&Int::MINUS_ONE, i64::MIN, 1, Nearest)
    );
    assert_eq!(q, 0x2aaa_aaab);
    assert_eq!(b.checked_remquo(&a, 2, Nearest), Ok((b.clone(), 0)));
    let x = Float::from_int(&Int::ONE.mul_2k(130).add(&Int::from(13)), 131, Nearest);
    assert_eq!(x.remquo(&f(-1), 4, Nearest).1, -13);
}

#[test]
fn signed_in_place_operations() {
    for original in [
        f(17),
        f(-3),
        Float::zero(53),
        Float::neg_zero(53),
        Float::infinity(53),
        Float::neg_infinity(53),
        Float::nan(53),
    ] {
        let mut y = original.clone();
        y.neg_assign();
        if original.is_nan() {
            assert!(y.is_nan());
        } else {
            assert_ne!(y.is_sign_negative(), original.is_sign_negative());
            assert_eq!(y, -original.clone());
        }
        y.neg_assign();
        if original.is_finite() {
            y.checked_ldexp_assign(-90).unwrap();
            assert_eq!(y, original.ldexp(-90));
            assert_eq!(y.is_sign_negative(), original.is_sign_negative());
        } else {
            assert_eq!(y.checked_ldexp_assign(0), Err(Error::Domain));
            assert_eq!(y.round_assign(1, Nearest), Err(Error::Domain));
            assert_eq!(y.to_exact_string(), original.to_exact_string());
        }
    }
    let mut x = f(-1);
    assert_eq!(x.checked_ldexp_assign(i128::MIN), Err(Error::Overflow));
    assert_eq!(x, f(-1));
}
