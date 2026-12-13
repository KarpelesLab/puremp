//! Exact dyadic powers, signed results and extreme scale cancellation.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

fn x(n: i64, e: i64) -> Float {
    Float::from_int_exp(
        &Int::from_i64(n),
        e,
        64 - n.unsigned_abs().leading_zeros() as u64,
        Nearest,
    )
}

#[test]
fn exact_powers_and_midpoints() {
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(
            x(81, 0).checked_pow_with_limit(&x(3, -2), 4, mode, 4),
            Ok(x(27, 0).round(4, mode))
        );
        assert_eq!(x(81, -4).pow(&x(1, -2), 5, mode), x(3, -1));
        assert_eq!(x(-3, 0).pow(&x(3, 0), 4, mode), x(-27, 0).round(4, mode));
        assert_eq!(
            x(-3, 0).pow(&x(-3, 0), 12, mode),
            x(-1, 0).div(&x(27, 0), 12, mode)
        );
        assert_eq!(x(1, 8).pow(&x(-3, -3), 1, mode), x(1, -3));
    }
}

#[test]
fn wide_scales() {
    let near = x(1, 0).add(&x(1, -70000), 70001, Nearest);
    assert_eq!(
        near.checked_pow(&x(1, 70000), 53, Nearest),
        Float::checked_e(53, Nearest)
    );
    assert_eq!(
        x(3, 0).checked_pow(&x(1, i64::MAX), 53, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        x(1, 1).checked_pow(&x(-1, 63), 1, Nearest),
        Ok(x(1, i64::MIN))
    );
    assert_eq!(
        x(1, 1).checked_pow(&x(1, 63), 2, Nearest),
        Ok(Float::from_int_exp(&Int::from(2), i64::MAX, 2, Nearest))
    );
    assert_eq!(
        x(3, 0).pow(&x(1, i64::MIN), 53, TowardPositive),
        x(1, 0).round(53, Nearest).next_up()
    );
}

#[test]
fn domains_and_budgets() {
    let z = Float::neg_zero(64);
    assert!(z.pow(&x(3, 0), 53, Nearest).is_sign_negative());
    assert_eq!(z.pow(&x(-3, 0), 53, Nearest), Float::neg_infinity(53));
    assert_eq!(z.pow(&z, 53, Nearest), x(1, 0));
    assert_eq!(z.checked_pow(&x(-3, 0), 53, Nearest), Err(Error::Domain));
    assert_eq!(
        x(-1, 0).checked_pow(&x(1, -1), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x(3, 0).checked_pow_with_limit(&x(1, -3), 53, Nearest, 53),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        x(1, 0).checked_pow(&Float::nan(1), 53, Nearest),
        Err(Error::Domain)
    );
}
