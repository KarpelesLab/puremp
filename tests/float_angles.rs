//! Shared and π-scaled trigonometry, including exact axes.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, RoundingMode::*};

fn power(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn exact_quadrants_and_zero_signs() {
    for k in -16i64..=16 {
        let x = Float::from_int_exp(&Int::from_i64(k), -1, 64, Nearest);
        let (s, c) = x
            .checked_sinpi_with_limit(8, Nearest, 8)
            .map(|s| (s, x.cospi(8, Nearest)))
            .unwrap();
        let q = k.rem_euclid(4) as usize;
        assert_eq!(s.to_f64(), [0., 1., 0., -1.][q]);
        assert_eq!(c.to_f64(), [1., 0., -1., 0.][q]);
        if s.is_zero() {
            assert_eq!(s.is_sign_negative(), k < 0);
        }
        if c.is_zero() {
            assert!(!c.is_sign_negative());
        }
    }
    let huge = power(i64::MAX);
    assert!(huge.neg().sinpi(53, Nearest).is_sign_negative());
    assert_eq!(huge.cospi(53, Nearest), power(0));
    let z = Float::neg_zero(53);
    assert!(z.sinpi(53, Nearest).is_sign_negative());
    assert_eq!(z.cospi(53, Nearest), power(0));
}

#[test]
fn tiny_distance_from_a_half_integer() {
    let d = power(-20_000);
    let x = power(-1).add(&d, 20_001, Nearest);
    let one = power(0).round(53, Nearest);
    assert_eq!(x.checked_sinpi(53, TowardNegative), Ok(one.next_down()));
    assert_eq!(x.checked_sinpi(53, TowardPositive), Ok(one));
    assert_eq!(
        x.checked_cospi(53, Nearest),
        Ok(Float::pi(53, Nearest).mul(&d, 53, Nearest).neg())
    );
    assert_eq!(
        power(i64::MIN).checked_sinpi(2, Nearest),
        Ok(Float::from_int_exp(&Int::from(3), i64::MIN, 2, Nearest))
    );
}

#[test]
fn reduction_windows_and_shared_rounding() {
    for e in [128, 1023, 1024, 8192, 60000] {
        let x = Float::from_int_exp(&Int::from(17), e - 4, 53, Nearest);
        let (s, c) = x.sin_cos(53, Nearest);
        assert_eq!(s, x.sin(53, Nearest));
        assert_eq!(c, x.cos(53, Nearest));
        // Compare the window to a full π reduction at much higher
        // precision near the upper end of the reciprocal table.
        if e == 60000 {
            let (sh, ch) = x.sin_cos(5600, Nearest);
            assert_eq!(s, sh.round(53, Nearest));
            assert_eq!(c, ch.round(53, Nearest));
        }
    }
    assert_eq!(
        power(i64::MAX).checked_sin_cos(53, Nearest),
        Err(Error::ResourceLimit)
    );
    let nan = Float::infinity(1);
    assert!(nan.sin_cos(53, Nearest).0.is_nan());
    assert_eq!(nan.checked_sinpi(53, Nearest), Err(Error::Domain));
    assert_eq!(nan.checked_cospi(53, Nearest), Err(Error::Domain));
}
