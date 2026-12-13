//! Axes and exact quarter turns for pi-scaled angles.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}
#[test]
fn tangent_poles_and_integer_signs() {
    for k in -20i32..=20 {
        let x = f(k as f64 * 0.5);
        if k % 2 == 0 {
            let v = x.checked_tanpi(53, Nearest).unwrap();
            assert!(v.is_zero());
            assert_eq!(v.is_sign_negative(), (k < 0) ^ (k % 4 != 0));
        } else {
            assert_eq!(x.checked_tanpi(53, Nearest), Err(Error::Domain));
            let y = x.tanpi(53, Nearest);
            assert!(y.is_infinite());
            assert_eq!(y.is_sign_negative(), k.rem_euclid(4) == 3);
        }
    }
    for x in [-0.75, -0.25, 0.25, 0.75] {
        let expected = f(if x == 0.25 || x == -0.75 { 1. } else { -1. });
        assert_eq!(f(x).tanpi(1, Nearest), expected);
    }
}
#[test]
fn branch_cuts_and_huge_inputs() {
    let z = Float::zero(32);
    let huge = Float::from_int_exp(&Int::ONE, 10000, 1, Nearest);
    for mode in [
        Nearest,
        TowardZero,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
    ] {
        assert_eq!(z.neg().atan2pi(&f(-1.), 53, mode), f(-1.));
        assert_eq!(f(1.).atan2pi(&f(-1.), 53, mode), f(0.75));
        assert_eq!(f(-1.).atanpi(53, mode), f(-0.25));
        assert_eq!(f(1.).asinpi(53, mode), f(0.5));
        assert_eq!(z.acospi(53, mode), f(0.5));
        assert_eq!(huge.sin_cospi(53, mode), (z.clone(), f(1.)));
    }
    assert_eq!(huge.atanpi(53, TowardZero), f(0.5).next_down());
    assert_eq!(
        f(-1.).atan2pi(&huge.neg(), 53, TowardZero),
        f(-1.).next_up()
    );
    assert_eq!(
        Float::eval("atan2pi(1,-1) + tanpi(0.25)", 53, Nearest),
        Ok(f(1.75))
    );
}
