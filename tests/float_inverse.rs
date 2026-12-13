//! Inverse trigonometric functions, exact axes and endpoint cancellation.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn signed_axes_and_quadrants() {
    let z = Float::zero(53);
    let n = z.neg();
    let one = pow2(0);
    let pi = Float::pi(53, Nearest);
    let half = pi.div(&pow2(1), 53, Nearest);
    assert_eq!(n.atan2(&n, 53, Nearest), pi.neg());
    assert_eq!(z.atan2(&n, 53, Nearest), pi);
    assert!(n.atan2(&z, 53, Nearest).is_sign_negative());
    assert_eq!(one.neg().atan2(&z, 53, Nearest), half.neg());
    assert_eq!(one.checked_asin(53, Nearest), Ok(half.clone()));
    assert_eq!(z.checked_acos(53, Nearest), Ok(half));
    assert_eq!(one.neg().checked_acos(53, Nearest), Ok(pi));
    assert!(one.acos(53, Nearest).is_zero());
    let inf = Float::infinity(1);
    assert_eq!(inf.atan2(&inf, 53, Nearest), one.atan(53, Nearest));
    assert_eq!(
        inf.atan2(&inf.neg(), 53, Nearest),
        one.atan2(&one.neg(), 53, Nearest)
    );
    assert!(n.asin(53, Nearest).is_sign_negative());
    assert!(n.atan(53, Nearest).is_sign_negative());
}

#[test]
fn endpoints_and_rounding_directions() {
    let one = pow2(0);
    let below = one.sub(&pow2(-16_385), 16_386, Nearest);
    let lead = pow2(-8192).round(53, Nearest);
    assert_eq!(below.checked_acos(53, TowardPositive), Ok(lead.next_up()));
    assert_eq!(below.checked_acos(53, TowardNegative), Ok(lead));
    let tiny = pow2(-16_384);
    let t = tiny.round(53, Nearest);
    assert_eq!(
        tiny.checked_atan2(&one, 53, TowardNegative),
        Ok(t.next_down())
    );
    assert_eq!(tiny.checked_asin(53, TowardPositive), Ok(t.next_up()));
    let huge = pow2(i64::MAX);
    assert_eq!(
        pow2(i64::MIN).checked_atan2(&huge, 53, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        huge.checked_atan(53, Nearest),
        Ok(Float::infinity(53).atan(53, Nearest))
    );
    assert!(format!("{huge:?}").contains("p9223372036854775807"));
}

#[test]
fn invalid_or_inadequate_precision() {
    let x = pow2(1);
    assert_eq!(x.checked_asin(53, Nearest), Err(Error::Domain));
    assert_eq!(x.neg().checked_acos(53, Nearest), Err(Error::Domain));
    assert_eq!(
        x.checked_atan2(&Float::infinity(3), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x.checked_atan_with_limit(53, Nearest, 53),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        pow2(0).checked_acos_with_limit(53, Nearest, 53),
        Ok(Float::zero(53))
    );
}
