//! Exact reference tests for the one-rounding complex division path.
#![cfg(all(feature = "complex", feature = "float"))]

use puremp::{Complex, Error, Float, Int, RoundingMode::*};

fn value(n: i64, exponent: i64, precision: u64) -> Float {
    Float::from_int_exp(&Int::from(n), exponent, precision, Nearest)
}

fn pair(x: Float, y: Float) -> Complex<Float> {
    Complex::new(x, y)
}

#[test]
fn exact_rational_reference() {
    let mut seed = 0xe047_391c_728a_3fd4u64;
    let mut word = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for i in 0..128 {
        let range = if i % 3 == 0 { 2001 } else { 31 };
        let mut x = || {
            value(
                word() as i64,
                (word() % range) as i64 - range as i64 / 2,
                1 + word() % 131,
            )
        };
        let (a, b) = (pair(x(), x()), pair(x(), x()));
        let rational = |z: &Complex<Float>| {
            Complex::new(z.re.to_rational().unwrap(), z.im.to_rational().unwrap())
        };
        let expected = rational(&a).div(&rational(&b));
        for p in [1, 2, 17, 53, 64, 65, 133] {
            for mode in [
                Nearest,
                TowardZero,
                TowardNegative,
                TowardPositive,
                AwayFromZero,
            ] {
                let got = a.checked_div(&b, p, mode).unwrap();
                assert_eq!(got.re, Float::from_rational(&expected.re, p, mode));
                assert_eq!(got.im, Float::from_rational(&expected.im, p, mode));
                assert_eq!((got.re.precision(), got.im.precision()), (p, p));
            }
        }
    }
}

#[test]
fn remote_terms_decide_a_tie() {
    let t = -(1i64 << 60);
    let b = pair(value(1, 0, 1), value(1, t, 1));
    // (5/4 + v*2^(2t)) / (1 + 2^(2t)) compares to 5/4 exactly
    // as v compares to 5/4, including when both tails cancel.
    for (n, shift, expected) in [
        (1, -1000, 1.),
        (1, 0, 1.),
        (5, -2, 1.),
        (3, -1, 1.5),
        (1, 1000, 1.5),
    ] {
        let a = pair(value(5, -2, 3), value(n, t + shift, 3));
        let q = a.div_rounded(&b, 2, Nearest);
        assert_eq!(q.re.to_f64(), expected);
        assert_eq!(q.im.is_zero(), n == 5);
    }
    let a = pair(value(1, 0, 1), Float::zero(3));
    let q = a.div_rounded(&b, 64, TowardZero);
    assert_eq!(q.re, value(1, 0, 64).next_down());
    assert_eq!(q.im, value(-1, t, 64).next_up());
}

#[test]
fn wide_intermediate_exponents_and_errors() {
    let zero = pair(Float::zero(1), Float::neg_zero(1));
    let x = value(1, i64::MAX, 1);
    let y = value(1, i64::MIN, 1);
    for z in [
        pair(x.clone(), x.clone()),
        pair(x.clone(), y.clone()),
        pair(y.clone(), y.clone()),
    ] {
        for mode in [Nearest, TowardNegative] {
            let q = z.checked_div(&z, 53, mode).unwrap();
            assert_eq!(q.re, value(1, 0, 53));
            assert!(q.im.is_zero());
            assert_eq!(q.im.is_sign_negative(), mode == TowardNegative);
        }
        assert_eq!(z.checked_div(&zero, 1, Nearest), Err(Error::DivisionByZero));
        assert_eq!(
            pair(Float::infinity(2), x.clone()).checked_div(&z, 1, Nearest),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        pair(x, Float::zero(1)).checked_div(&pair(y, Float::zero(1)), 1, Nearest),
        Err(Error::Overflow)
    );
}
