//! Certified hyperbolic functions across exponent and domain boundaries.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn inverse_roots_and_poles() {
    let one = pow2(0);
    let near = one.add(&pow2(-16385), 16386, Nearest);
    let leading = pow2(-8192).round(53, Nearest);
    assert_eq!(
        near.checked_acosh(53, TowardNegative),
        Ok(leading.next_down())
    );
    assert_eq!(near.checked_acosh(53, TowardPositive), Ok(leading));
    assert_eq!(one.checked_acosh(53, Nearest), Ok(Float::zero(53)));
    assert_eq!(one.checked_atanh(53, Nearest), Err(Error::Domain));
    assert_eq!(one.neg().atanh(53, Nearest), Float::neg_infinity(53));
    assert_eq!(one.neg().checked_acosh(53, Nearest), Err(Error::Domain));
    assert_eq!(pow2(1).checked_atanh(53, Nearest), Err(Error::Domain));
    let below = one.sub(&pow2(-16385), 16386, Nearest);
    let expected =
        Float::ln2(160, Nearest).mul(&Float::from_int(&Int::from(8193), 14, Nearest), 53, Nearest);
    assert_eq!(below.checked_atanh(53, Nearest), Ok(expected));
}

#[test]
fn tiny_and_huge_arguments() {
    let huge = pow2(i64::MAX);
    for op in [Float::checked_sinh, Float::checked_cosh] {
        assert_eq!(op(&huge, 53, Nearest), Err(Error::Overflow));
    }
    assert_eq!(huge.checked_tanh(1, TowardZero), Ok(pow2(-1)));
    assert_eq!(
        huge.checked_acosh(53, Nearest),
        huge.checked_asinh(53, Nearest)
    );
    let tiny = pow2(i64::MIN);
    assert_eq!(tiny.checked_tanh(1, TowardNegative), Err(Error::Overflow));
    assert_eq!(tiny.checked_sinh(1, TowardPositive), Ok(pow2(i64::MIN + 1)));
    assert_eq!(tiny.neg().checked_cosh(1, TowardPositive), Ok(pow2(1)));
    let x = pow2(-4600);
    let p = 9700;
    assert!(x.checked_sinh(p, Nearest).unwrap() > x);
    assert!(x.checked_tanh(p, Nearest).unwrap() < x);
    assert!(x.checked_asinh(p, Nearest).unwrap() < x);
    assert!(x.checked_atanh(p, Nearest).unwrap() > x);
}

#[test]
fn signs_and_resource_limits() {
    let z = Float::neg_zero(3);
    for f in [Float::sinh, Float::tanh, Float::asinh, Float::atanh] {
        let result = f(&z, 53, Nearest);
        assert!(result.is_zero() && result.is_sign_negative());
    }
    let x = pow2(-1);
    for checked in [
        Float::checked_sinh_with_limit,
        Float::checked_cosh_with_limit,
        Float::checked_tanh_with_limit,
        Float::checked_asinh_with_limit,
        Float::checked_atanh_with_limit,
    ] {
        assert_eq!(checked(&x, 53, Nearest, 52), Err(Error::ResourceLimit));
        assert_eq!(
            checked(&Float::infinity(53), 53, Nearest, 64),
            Err(Error::Domain)
        );
    }
}
