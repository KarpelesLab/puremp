//! Exact cases and MPFR regression fixtures for the adaptive kernels.
#![cfg(feature = "float")]

use puremp::{Float, Int, RoundingMode::*};

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn tiny_odd_functions_and_signed_zero() {
    let d = pow2(-200);
    let below = d.sub(&pow2(-253), 53, Nearest);
    let above = d.add(&pow2(-252), 53, Nearest);
    for f in [Float::atan, Float::tanh, Float::asinh] {
        assert_eq!(f(&d, 53, Nearest), d);
        assert_eq!(f(&d, 53, TowardNegative), below);
        assert_eq!(f(&d.neg(), 53, TowardPositive), below.neg());
        assert!(f(&Float::neg_zero(8), 53, Nearest).is_sign_negative());
    }
    for f in [Float::asin, Float::sinh, Float::atanh] {
        assert_eq!(f(&d, 53, Nearest), d);
        assert_eq!(f(&d, 53, TowardPositive), above);
        assert_eq!(f(&d.neg(), 53, TowardNegative), above.neg());
        assert!(f(&Float::neg_zero(8), 53, Nearest).is_sign_negative());
    }
    assert_eq!(
        d.erf(53, Nearest).to_exact_string(),
        "5081767996463981p-252@53"
    );
    assert_eq!(d.erfc(1, TowardNegative), pow2(-1));
    assert_eq!(d.cosh(1, TowardPositive), pow2(1));
}

#[test]
fn near_endpoints_and_singularities() {
    let one = pow2(0);
    let d = pow2(-200);
    let above = one.add(&d, 201, Nearest);
    let below = one.sub(&d, 201, Nearest);
    assert_eq!(
        above.acosh(53, Nearest).to_exact_string(),
        "6369051672525773p-152@53"
    );
    assert_eq!(
        below.acos(53, Nearest).to_exact_string(),
        "6369051672525773p-152@53"
    );
    assert_eq!(
        below.atanh(53, Nearest).to_exact_string(),
        "4901977610942333p-46@53"
    );
    assert!(above.asin(53, Nearest).is_nan());
    assert!(above.atanh(53, Nearest).is_nan());
    assert!(below.acosh(53, Nearest).is_nan());
    assert_eq!(above.zeta(53, Nearest), pow2(200));
    assert_eq!(below.zeta(53, Nearest), pow2(200).neg());
    assert_eq!(
        above.ln_gamma(53, Nearest).to_exact_string(),
        "-5199096506725913p-253@53"
    );
    assert_eq!(
        below.ln_gamma(53, Nearest).to_exact_string(),
        "5199096506725913p-253@53"
    );
    for f in [Float::gamma, Float::digamma] {
        assert_eq!(f(&below.neg(), 53, Nearest), pow2(200).neg());
        assert_eq!(f(&above.neg(), 53, Nearest), pow2(200));
        assert!(f(&pow2(i64::MAX).neg(), 53, Nearest).is_nan());
    }
}

#[test]
fn exact_special_values_in_all_modes() {
    let one = pow2(0);
    let two = pow2(1);
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        for x in [&one, &two] {
            assert_eq!(x.ln_gamma(5, mode), Float::zero(5));
            assert_eq!(x.gamma(5, mode), one);
        }
        let n = Float::from_int(&Int::from(51), 8, Nearest);
        assert_eq!(
            n.gamma(64, mode),
            Float::from_int(&Int::factorial(50), 64, mode)
        );
        assert_eq!(two.pow(&n, 64, mode), pow2(51));
        assert_eq!(two.pow(&n.neg(), 64, mode), pow2(-51));
        assert_eq!(Float::beta(&one, &two, 64, mode), pow2(-1));
        assert_eq!(Float::zero(3).cosh(8, mode), one);
        // Rounding π to p+8 bits first fails at p=189.
        let pos = Float::infinity(1).atan(189, mode);
        assert_eq!(pos, Float::pi(189, mode).div(&two, 189, Nearest));
    }
}

#[test]
fn large_saturating_and_negative_inputs() {
    let huge = pow2(i64::MAX);
    assert_eq!(huge.erf(1, TowardNegative), pow2(-1));
    assert_eq!(huge.atan(53, Nearest), Float::infinity(1).atan(53, Nearest));
    assert!(huge.asinh(53, Nearest).is_finite());
    assert!(huge.gamma(53, Nearest).is_infinite());
    assert_eq!(huge.neg().erfc(1, TowardNegative), pow2(0));
    assert_eq!(huge.tanh(1, TowardNegative), pow2(-1));
    assert_eq!(huge.zeta(1, TowardPositive), pow2(1));
    let x = pow2(200);
    assert_eq!(x.neg().asinh(53, Nearest), x.asinh(53, Nearest).neg());
}
