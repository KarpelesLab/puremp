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

const MODES: [puremp::RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

#[test]
fn ratios_pair_and_difference_at_zero_and_nonfinite() {
    for mode in MODES {
        for z in [Float::zero(5), Float::neg_zero(5)] {
            let d = z.coshm1(0, mode);
            assert!(d.is_zero() && !d.is_sign_negative());
            assert_eq!(d.precision(), 1);
            for f in [Float::sinhc, Float::tanhc, Float::asinhc] {
                assert_eq!(f(&z, 0, mode), pow2(0));
            }
            let (s, c) = z.sinh_cosh(0, mode);
            assert!(s.is_zero() && s.is_sign_negative() == z.is_sign_negative());
            assert_eq!(c, pow2(0));
            assert_eq!((s.precision(), c.precision()), (1, 1));
        }
    }
    for x in [Float::infinity(3), Float::neg_infinity(3)] {
        assert_eq!(x.coshm1(53, Nearest), Float::infinity(53));
        assert_eq!(x.sinhc(53, Nearest), Float::infinity(53));
        for r in [x.tanhc(53, Nearest), x.asinhc(53, Nearest)] {
            assert!(r.is_zero() && !r.is_sign_negative());
        }
        let (s, c) = x.sinh_cosh(53, Nearest);
        assert_eq!(s, x);
        assert_eq!(c, Float::infinity(53));
    }
    let x = Float::nan(53);
    let (s, c) = x.sinh_cosh(53, Nearest);
    assert!(s.is_nan() && c.is_nan());
    for f in [Float::coshm1, Float::sinhc, Float::tanhc, Float::asinhc] {
        assert!(f(&x, 53, Nearest).is_nan());
    }
    for (x, p, limit, error) in [
        (x, 53, 80, Error::Domain),
        (Float::neg_infinity(3), 53, 80, Error::Domain),
        (pow2(0), 53, 52, Error::ResourceLimit),
        (pow2(0), 53, 53, Error::ResourceLimit),
        (pow2(0), u64::MAX, u64::MAX, Error::ResourceLimit),
    ] {
        for f in [
            Float::checked_coshm1_with_limit,
            Float::checked_sinhc_with_limit,
            Float::checked_tanhc_with_limit,
            Float::checked_asinhc_with_limit,
        ] {
            assert_eq!(f(&x, p, Nearest, limit), Err(error));
        }
        assert_eq!(
            x.checked_sinh_cosh_with_limit(p, Nearest, limit),
            Err(error)
        );
    }
}

#[test]
fn tiny_ratios_and_half_square_control_directed_rounding() {
    for p in [1, 2, 53, 113, 512] {
        let one = pow2(0).round(p, Nearest);
        let leading = pow2(-40_001).round(p, Nearest);
        for mode in MODES {
            let up = matches!(mode, TowardPositive | AwayFromZero);
            let down = matches!(mode, TowardNegative | TowardZero);
            for x in [pow2(-20_000), pow2(-20_000).neg()] {
                assert_eq!(
                    x.checked_coshm1_with_limit(p, mode, p).unwrap(),
                    if up {
                        leading.next_up()
                    } else {
                        leading.clone()
                    }
                );
                assert_eq!(
                    x.checked_sinhc_with_limit(p, mode, p).unwrap(),
                    if up { one.next_up() } else { one.clone() }
                );
                for f in [
                    Float::checked_tanhc_with_limit,
                    Float::checked_asinhc_with_limit,
                ] {
                    assert_eq!(
                        f(&x, p, mode, p).unwrap(),
                        if down { one.next_down() } else { one.clone() }
                    );
                }
                assert_eq!(
                    x.checked_sinh_cosh_with_limit(p, mode, p).unwrap(),
                    (x.sinh(p, mode), x.cosh(p, mode))
                );
            }
        }
    }
    // x²/2 is a midpoint at three bits. The positive correction
    // rounds the result to the larger neighbour.
    let x = Float::from_int_exp(&Int::from(3), -20_000, 2, Nearest);
    assert_eq!(
        x.coshm1(3, Nearest),
        Float::from_int_exp(&Int::from(10), -40_001, 3, Nearest)
    );
}

#[test]
fn exponent_limits_apply_to_the_final_result() {
    let huge = pow2(i64::MAX);
    for f in [Float::checked_sinhc, Float::checked_coshm1] {
        assert_eq!(f(&huge, 53, Nearest), Err(Error::Overflow));
    }
    assert_eq!(huge.checked_sinh_cosh(53, Nearest), Err(Error::Overflow));
    let tiny = pow2(i64::MIN);
    assert_eq!(huge.tanhc(1, TowardZero), tiny);
    assert_eq!(huge.tanhc(2, Nearest), pow2(-i64::MAX));
    assert_eq!(huge.checked_tanhc(2, TowardZero), Err(Error::Overflow));
    assert_eq!(tiny.checked_coshm1(1, Nearest), Err(Error::Overflow));
    for f in [Float::sinhc, Float::tanhc, Float::asinhc] {
        assert_eq!(f(&tiny, 53, Nearest), pow2(0));
    }
    assert_eq!(
        pow2(i64::MIN / 2 + 1).coshm1(2, Nearest),
        pow2(i64::MIN + 1)
    );
    let three = Float::from_int_exp(&Int::from(3), 20_000, 2, Nearest);
    for mode in MODES {
        assert_eq!(three.neg().tanhc(53, mode), pow2(0).div(&three, 53, mode));
        let lo = huge.asinh(256, TowardNegative).div(&huge, 53, mode);
        let hi = huge.asinh(256, TowardPositive).div(&huge, 53, mode);
        assert_eq!(lo, hi);
        assert_eq!(huge.asinhc(53, mode), lo);
    }

    // The hyperbolic sine overflows at one bit, but sinh(x)/x fits.
    let x = pow2(63)
        .add(&pow2(5), 64, Nearest)
        .mul(&Float::ln2(256, Nearest), 256, Nearest);
    assert_eq!(x.checked_sinh(1, Nearest), Err(Error::Overflow));
    for mode in MODES {
        let lo = x.sinh(512, TowardNegative).div(&x, 1, mode);
        let hi = x.sinh(512, TowardPositive).div(&x, 1, mode);
        assert_eq!(lo, hi);
        assert_eq!(x.sinhc(1, mode), lo);
    }
}

#[test]
fn higher_precision_bounds_cover_series_crossovers_and_saturation() {
    let w = 2432;
    for a in [
        pow2(-33),
        pow2(-17),
        Float::from_int_exp(&Int::from(37), -22, 6, Nearest),
        pow2(-16),
        pow2(-3),
        pow2(-2),
        pow2(-1).round(192, Nearest).next_down(),
        pow2(-1),
        pow2(0),
        pow2(6),
        pow2(7).round(180, Nearest).next_up(),
    ] {
        let bounds = |mode| {
            [
                a.cosh(w, mode).sub(&pow2(0), w, mode),
                a.sinh(w, mode).div(&a, w, mode),
                a.tanh(w, mode).div(&a, w, mode),
                a.asinh(w, mode).div(&a, w, mode),
            ]
        };
        let lo = bounds(TowardNegative);
        let hi = bounds(TowardPositive);
        for p in [1, 2, 53, 102, 103, 191, 192, 512, 1024, 1127, 1128, 2048] {
            for m in MODES {
                for x in [&a, &a.neg()] {
                    for (i, f) in [Float::coshm1, Float::sinhc, Float::tanhc, Float::asinhc]
                        .iter()
                        .enumerate()
                    {
                        let expected = lo[i].round(p, m);
                        assert_eq!(expected, hi[i].round(p, m));
                        assert_eq!(f(x, p, m), expected);
                    }
                    assert_eq!(x.sinh_cosh(p, m), (x.sinh(p, m), x.cosh(p, m)));
                }
            }
        }
    }
}

#[test]
fn small_inverse_series_agree_with_directed_logarithms() {
    let one = pow2(0);
    for (p, e) in [
        (53, -2_i64),
        (102, -16),
        (103, -17),
        (512, -33),
        (999, -17),
        (1000, -17),
        (2048, -64),
        (4096, -256),
        (8192, -4000),
    ] {
        let a = Float::pi(p + 17, Nearest).ldexp(e - 1);
        // Reserve enough extra precision for the leading 1 in both
        // logarithms even when the argument is thousands of bits smaller.
        let w = p + e.unsigned_abs() + 128;
        let bound = |d, opposite| {
            let root = one.add(&a.mul(&a, w, d), w, d).sqrt(w, d);
            let asinh = a.add(&root, w, d).ln(w, d);
            let asinhc = asinh.div(&a, w, d);
            let atanh = one
                .add(&a, w, d)
                .div(&one.sub(&a, w, opposite), w, d)
                .ln(w, d)
                .ldexp(-1);
            [asinh, asinhc, atanh]
        };
        let lo = bound(TowardNegative, TowardPositive);
        let hi = bound(TowardPositive, TowardNegative);
        for mode in MODES {
            for x in [&a, &a.neg()] {
                for (i, f) in [Float::asinh, Float::asinhc, Float::atanh]
                    .iter()
                    .enumerate()
                {
                    let signed = |v: &Float| {
                        if i != 1 && x.is_sign_negative() {
                            v.neg()
                        } else {
                            v.clone()
                        }
                    };
                    let expected = signed(&lo[i]).round(p, mode);
                    assert_eq!(expected, signed(&hi[i]).round(p, mode));
                    assert_eq!(f(x, p, mode), expected);
                }
            }
        }
    }
}

#[test]
fn two_exact_terms_and_strictly_positive_next_term() {
    // Here the cubic truncation is exactly representable and the next
    // term is more than 7,000 bits below the result precision.
    let p = 8192;
    let x = Float::from_int_exp(&Int::from(3), -4001, 2, Nearest);
    let one = pow2(0);
    let third = Float::from_int_exp(&Int::from(3), -8002, 2, Nearest);
    let sixth = third.ldexp(-1);
    let half = x.mul(&x, p, Nearest).ldexp(-1);
    let twelfth = sixth.ldexp(-1);
    let sinhc = one.add(&sixth, p, Nearest);
    let asinhc = one.sub(&sixth, p, Nearest);
    let tanhc = one.sub(&third, p, Nearest);
    let sinh = x.mul(&sinhc, p, Nearest);
    let cosh = one.add(&half, p, Nearest);
    let coshm1 = half.mul(&one.add(&twelfth, p, Nearest), p, Nearest);
    let sin = x.mul(&asinhc, p, Nearest);
    let cos = one.sub(&half, p, Nearest);
    let cosm1 = half.mul(&one.sub(&twelfth, p, Nearest), p, Nearest).neg();
    let tan = x.mul(&one.add(&third, p, Nearest), p, Nearest);
    let tanh = x.mul(&tanhc, p, Nearest);
    let quarter_sixth = sixth.ldexp(-2);
    let acos = x.mul(&one.add(&quarter_sixth, p, Nearest), p, Nearest);
    let acosh = x.mul(&one.sub(&quarter_sixth, p, Nearest), p, Nearest);
    for m in MODES {
        let upward = |a: &Float| {
            if matches!(m, TowardPositive | AwayFromZero) {
                a.next_up()
            } else {
                a.clone()
            }
        };
        type Limited = fn(&Float, u64, puremp::RoundingMode, u64) -> puremp::Result<Float>;
        for (f, leading) in [
            (Float::checked_atan_with_limit as Limited, &tanh),
            (Float::checked_atanh_with_limit, &tan),
            (Float::checked_asinh_with_limit, &sin),
            (Float::checked_asinhc_with_limit, &asinhc),
            (Float::checked_sinh_with_limit, &sinh),
            (Float::checked_cosh_with_limit, &cosh),
            (Float::checked_tanh_with_limit, &tanh),
            (Float::checked_sinhc_with_limit, &sinhc),
            (Float::checked_tanhc_with_limit, &tanhc),
            (Float::checked_coshm1_with_limit, &coshm1),
            (Float::checked_asin_with_limit, &sinh),
            (Float::checked_sin_with_limit, &sin),
            (Float::checked_cos_with_limit, &cos),
            (Float::checked_tan_with_limit, &tan),
            (Float::checked_sinc_with_limit, &asinhc),
        ] {
            assert_eq!(f(&x, p, m, p), Ok(upward(leading)));
        }
        let expected = if matches!(m, TowardNegative | AwayFromZero) {
            cosm1.next_down()
        } else {
            cosm1.clone()
        };
        assert_eq!(x.checked_cosm1_with_limit(p, m, p), Ok(expected));
        assert_eq!(
            x.checked_sin_cos_with_limit(p, m, p),
            Ok((upward(&sin), upward(&cos)))
        );
        assert_eq!(
            x.checked_sinh_cosh_with_limit(p, m, p),
            Ok((upward(&sinh), upward(&cosh)))
        );
        assert_eq!(
            one.sub(&half, p, Nearest).checked_acos_with_limit(p, m, p),
            Ok(upward(&acos))
        );
        assert_eq!(
            one.add(&half, p, Nearest).checked_acosh_with_limit(p, m, p),
            Ok(upward(&acosh))
        );
    }
}
