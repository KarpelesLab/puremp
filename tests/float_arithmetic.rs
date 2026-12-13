//! Rounding boundaries for the arbitrary-precision binary arithmetic layer.
#![cfg(feature = "float")]

use core::cmp::Ordering;
use puremp::RoundingMode::*;
use puremp::{Float, Int, Rational, RoundingMode};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardZero,
    TowardNegative,
    TowardPositive,
    AwayFromZero,
];

fn rounded(r: &Rational, mode: RoundingMode) -> Int {
    match mode {
        Nearest => r.round(),
        TowardZero => r.trunc(),
        TowardNegative => r.floor(),
        TowardPositive => r.ceil(),
        AwayFromZero if r.is_negative() => r.floor(),
        AwayFromZero => r.ceil(),
    }
}

#[test]
fn integer_and_precision_rounding_agree_with_exact_rationals() {
    // Place the halfway bit on both sides of limb boundaries, with an
    // optional sticky bit far away from it. The leading bits are 10 or 11.
    for drop in [2, 63, 64, 65, 127, 128, 129, 513] {
        for leading in [-7, -5, 5, 7] {
            for delta in [-1, 0, 1] {
                let n = Int::from(leading).mul_2k(drop - 1).add(&Int::from(delta));
                let r = Rational::new(n, Int::ONE.mul_2k(drop));
                let x = Float::from_rational(&r, drop + 2, Nearest);
                for mode in MODES {
                    let want = rounded(&r, mode);
                    assert_eq!(x.to_int(mode).as_ref(), Some(&want));
                    let (y, flag) = x.round_ternary(2, mode);
                    let exact = Rational::from_integer(want);
                    assert_eq!(flag, exact.cmp(&r));
                    assert_eq!(y.to_rational(), Some(exact));
                    assert_eq!(y.precision(), 2);
                }
            }
        }
    }
}

#[test]
fn exact_rounding_and_special_values() {
    for mode in MODES {
        for x in [Float::nan(53), Float::infinity(53), Float::neg_infinity(53)] {
            assert!(x.to_int(mode).is_none());
            assert_eq!(x.round_ternary(4, mode).1, Ordering::Equal);
        }
        let zero = Float::neg_zero(1);
        assert_eq!(zero.to_int(mode), Some(Int::ZERO));
        assert!(zero.round_ternary(5, mode).0.is_sign_negative());
        let n = Int::from(-3).mul_2k(400);
        let x = Float::from_int(&n, 2, Nearest);
        assert_eq!(x.to_int(mode), Some(n));
        let (y, flag) = x.round_ternary(513, mode);
        assert_eq!(y, x);
        assert_eq!(flag, Ordering::Equal);
        assert_eq!(y.round_ternary(2, mode), (x, Ordering::Equal));
    }
}

#[test]
fn extreme_exponents_use_only_significant_bits() {
    let tiny = Float::from_exact_string("1p-9223372036854775808@1").unwrap();
    let huge = Float::from_exact_string("1p9223372036854775807@1").unwrap();
    assert!(tiny < huge);
    assert!(tiny.neg() > huge.neg());
    assert_eq!(tiny.round_to_int(), Some(Int::ZERO));
    assert_eq!(tiny.ceil(), Some(Int::ONE));
    assert_eq!(tiny.neg().floor(), Some(Int::MINUS_ONE));
    assert_eq!(tiny.neg().trunc(), Some(Int::ZERO));

    // One has a smaller spacing immediately below it than immediately above.
    let tiny = Float::from_int_exp(&Int::ONE, -4096, 1, Nearest);
    let one = Float::from_int(&Int::ONE, 1, Nearest);
    let lower = Float::from_f64(0.875, 3, Nearest);
    let upper = Float::from_f64(1.25, 3, Nearest);
    for mode in MODES {
        let (up, above) = if matches!(mode, TowardPositive | AwayFromZero) {
            (&upper, Ordering::Greater)
        } else {
            (&one, Ordering::Less)
        };
        let (down, below) = if matches!(mode, TowardNegative | TowardZero) {
            (&lower, Ordering::Less)
        } else {
            (&one, Ordering::Greater)
        };
        assert_eq!(tiny.add_ternary(&one, 3, mode), (up.clone(), above));
        assert_eq!(one.sub_ternary(&tiny, 3, mode), (down.clone(), below));
    }

    // An arbitrarily small perturbation still resolves a halfway case.
    let mid = Float::from_f64(1.125, 4, Nearest);
    assert_eq!(
        mid.add_ternary(&tiny, 3, Nearest),
        (upper, Ordering::Greater)
    );
    assert_eq!(mid.sub_ternary(&tiny, 3, Nearest), (one, Ordering::Less));
}

#[test]
fn division_and_sqrt_keep_low_bits_that_break_ties() {
    // x spans exact integers and halfway points in [2^(p-1), 2^p), where
    // rounding to p bits is rounding to an integer. Perturb the radicand
    // or dividend far below the working bits to distinguish either side.
    let d = Int::ONE.mul_2k(80).add(&Int::from(3));
    let divisor = Float::from_int(&d, 81, Nearest);
    for p in [1, 2, 53, 64, 127] {
        for offset in 1..=if p == 1 { 1 } else { 3 } {
            let twice_x = Int::ONE.mul_2k(p).add(&Int::from(offset));
            let x = Rational::new(twice_x.clone(), Int::from(2));
            for delta in [-1, 0, 1] {
                let perturb = |n: Int, bits: u64| {
                    let n = n.mul_2k(513 - bits).add(&Int::from(delta));
                    Float::from_int_exp(&n, -513, 851, Nearest)
                };
                let dividend = perturb(twice_x.mul(&d), 1).neg();
                let radicand = perturb(twice_x.mul(&twice_x), 2);
                let square = radicand.to_rational().unwrap();
                let quotient = dividend
                    .to_rational()
                    .unwrap()
                    .div(&Rational::from_integer(d.clone()));
                // sqrt(x² + ε) and x + ε are on the same side of x.
                let root_side = x.add(&Rational::new(Int::from(delta), Int::ONE.mul_2k(513)));
                for mode in MODES {
                    let (q, flag) = dividend.div_ternary(&divisor, p, mode);
                    let want = Rational::from_integer(rounded(&quotient, mode));
                    assert_eq!(flag, want.cmp(&quotient));
                    assert_eq!(q.to_rational(), Some(want));

                    let (r, flag) = radicand.sqrt_ternary(p, mode);
                    let want = Rational::from_integer(rounded(&root_side, mode));
                    assert_eq!(flag, want.mul(&want).cmp(&square));
                    assert_eq!(r.to_rational(), Some(want));
                }
            }
        }
    }
}

#[test]
fn normalization_checks_only_the_final_exponent() {
    let tiny = Float::from_exact_string("1p-9223372036854775808@1").unwrap();
    let huge = Float::from_exact_string("2p9223372036854775807@2").unwrap();
    let one = Float::from_int(&Int::ONE, 1, Nearest);
    // The guard bits and stripped trailing zeros temporarily exceed i64.
    assert!(tiny.div(&one, 1, Nearest) == tiny);
    assert!(huge.mul(&one, 2, Nearest) == huge);
    assert_eq!(tiny.mul(&huge, 1, Nearest), one);
    for s in ["1p-9223372036854775808@2", "3p9223372036854775806@1"] {
        assert!(matches!(
            Float::from_exact_string(s),
            Err(puremp::Error::Overflow)
        ));
    }
}

#[test]
fn native_round_trips_are_independent_of_working_precision() {
    for x in [
        0.0,
        -0.0,
        1.0,
        -0.1,
        f64::from_bits(1),
        f64::from_bits(3),
        f64::MIN_POSITIVE.next_down(),
        f64::MIN_POSITIVE,
        -f64::MAX,
        f64::INFINITY,
    ] {
        for p in [53, 64, 1075, 4096] {
            let f = Float::from_f64(x, p, Nearest);
            assert_eq!(f.to_f64().to_bits(), x.to_bits(), "x={x:e}, p={p}");
            assert_eq!(f.to_f32().to_bits(), (x as f32).to_bits());
        }
    }
    assert!(Float::nan(1).to_f32().is_nan());
    for field in 0..255 {
        let x = f32::from_bits((field << 23) | 0x0054_3210);
        assert_eq!(puremp::FixedFloat::from_f32(-x, 1536, Nearest).to_f32(), -x);
    }
}

#[test]
fn directed_native_rounding_at_range_limits() {
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    for mode in MODES {
        let up = matches!(mode, AwayFromZero | TowardPositive);
        let down = matches!(mode, AwayFromZero | TowardNegative);
        assert_eq!(tiny.to_f64_round(mode).to_bits(), u64::from(up));
        assert_eq!(
            tiny.neg().to_f32_round(mode).to_bits(),
            (1 << 31) | u32::from(down)
        );
        assert_eq!(
            huge.to_f64_round(mode),
            if up || mode == Nearest {
                f64::INFINITY
            } else {
                f64::MAX
            }
        );
        assert_eq!(
            huge.neg().to_f32_round(mode),
            if down || mode == Nearest {
                f32::NEG_INFINITY
            } else {
                -f32::MAX
            }
        );
    }
    let half = Float::from_int_exp(&Int::ONE, -1075, 1, Nearest);
    assert_eq!(half.to_f64().to_bits(), 0);
    assert_eq!(half.to_f64_round(TowardPositive).to_bits(), 1);
    let seam = Float::from_int_exp(&Int::ONE.mul_2k(53).sub(&Int::ONE), -1075, 53, Nearest);
    assert_eq!(seam.to_f64(), f64::MIN_POSITIVE);
    assert_eq!(seam.to_f64_round(TowardZero), f64::MIN_POSITIVE.next_down());
}

#[test]
fn direct_f32_rounding_retains_a_distant_sticky_bit() {
    // 1 + 2^-24 + 2^-200 is barely above the halfway point.
    let num = Int::ONE
        .mul_2k(200)
        .add(&Int::ONE.mul_2k(176))
        .add(&Int::ONE);
    let x = Float::from_int_exp(&num, -200, 201, Nearest);
    assert_eq!(x.to_f64() as f32, 1.0);
    assert_eq!(x.to_f32(), 1.0f32.next_up());
    assert_eq!(x.to_f32_round(TowardNegative), 1.0);
    assert_eq!(x.neg().to_f32_round(TowardPositive), -1.0);
}

#[test]
fn mixed_owned_and_borrowed_operators() {
    let a = Float::from_f64(3.5, 100, Nearest);
    let b = Float::from_f64(1.25, 15, Nearest);
    assert_eq!(&a + b.clone(), a.clone() + &b);
    assert_eq!(a.clone() - &b, &a - b.clone());
    assert_eq!(a.clone() * &b, &a * b.clone());
    assert_eq!(&b / a.clone(), b.clone() / &a);
    assert_eq!((&b / a).precision(), 100);
}
