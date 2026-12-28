//! Correct rounding of shifted powers and logarithms in bases two and ten.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, RoundingMode, RoundingMode::*};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn domains_signed_zeros_and_limits() {
    for z in [Float::zero(3), Float::neg_zero(3)] {
        for mode in MODES {
            for f in [Float::exp2m1, Float::exp10m1, Float::log2p1, Float::log10p1] {
                let r = f(&z, 0, mode);
                assert_eq!(r.precision(), 1);
                assert!(r.is_zero());
                assert_eq!(r.is_sign_negative(), z.is_sign_negative());
                assert!(f(&Float::nan(1), 5, mode).is_nan());
                assert_eq!(f(&Float::infinity(1), 5, mode), Float::infinity(5));
            }
        }
    }
    let minus_one = pow2(0).neg();
    for f in [Float::exp2m1, Float::exp10m1] {
        assert_eq!(f(&Float::neg_infinity(1), 8, Nearest), minus_one);
    }
    for f in [Float::log2p1, Float::log10p1] {
        assert_eq!(f(&minus_one, 8, Nearest), Float::neg_infinity(8));
        assert!(f(&minus_one.next_down(), 8, Nearest).is_nan());
        assert!(f(&Float::neg_infinity(1), 8, Nearest).is_nan());
    }
    for f in [Float::checked_log2p1, Float::checked_log10p1] {
        assert_eq!(f(&minus_one, 8, Nearest), Err(Error::Domain));
        assert_eq!(f(&minus_one.next_down(), 8, Nearest), Err(Error::Domain));
    }
    for f in [
        Float::checked_exp2m1_with_limit,
        Float::checked_exp10m1_with_limit,
        Float::checked_log2p1_with_limit,
        Float::checked_log10p1_with_limit,
    ] {
        for x in [Float::nan(3), Float::infinity(3), Float::neg_infinity(3)] {
            assert_eq!(f(&x, 64, Nearest, 128), Err(Error::Domain));
        }
        assert_eq!(f(&pow2(-2), 32, Nearest, 31), Err(Error::ResourceLimit));
        assert_eq!(
            f(&pow2(-2), u64::MAX, Nearest, u64::MAX),
            Err(Error::ResourceLimit)
        );
    }
}

#[test]
fn exact_powers_and_midpoints() {
    for k in [1, 2, 3, 5, 17, 53, 64, 127, 257, 4096] {
        let n = Int::from(k);
        let x = Float::from_int(&n, 32, Nearest);
        let ones = Int::ONE.mul_2k(k as u64).sub_u64(1);
        let nines = Int::pow10(k as u64).sub_u64(1);
        let shifted = Float::from_int(&nines, u64::from(nines.bit_len()), Nearest);
        let below_one = Float::from_int_exp(&ones.neg(), -k, k as u64, Nearest);
        for p in [1, 2, 5, 8, 53, 63, 128, u64::from(nines.bit_len())] {
            for mode in MODES {
                let value = Float::from_int(&ones, p, mode);
                assert_eq!(x.checked_exp2m1_with_limit(p, mode, p), Ok(value));
                assert_eq!(
                    x.neg().exp2m1(p, mode),
                    Float::from_int_exp(&ones.neg(), -k, p, mode)
                );
                assert_eq!(x.exp10m1(p, mode), Float::from_int(&nines, p, mode));
                assert_eq!(
                    shifted.checked_log10p1_with_limit(p, mode, p),
                    Ok(x.round(p, mode))
                );
                assert_eq!(
                    below_one.checked_log2p1_with_limit(p, mode, p),
                    Ok(x.neg().round(p, mode))
                );
                let positive = Float::from_int(&ones, k as u64, Nearest);
                assert_eq!(
                    positive.checked_log2p1_with_limit(p, mode, p),
                    Ok(x.round(p, mode))
                );
            }
        }
    }
}

#[test]
fn tiny_arguments_do_not_lose_their_scale() {
    let ln2 = Float::ln2(384, Nearest);
    let ln10 = Float::from_int(&Int::from(10), 4, Nearest).ln(384, Nearest);
    for x in [pow2(-20_000), pow2(-20_000).neg()] {
        for p in [1, 53, 113, 256] {
            for mode in MODES {
                // The nonlinear correction is smaller than 2^-19996
                // relative to the first term for these inputs.
                assert_eq!(x.exp2m1(p, mode), x.mul(&ln2, p, mode));
                assert_eq!(x.exp10m1(p, mode), x.mul(&ln10, p, mode));
                assert_eq!(x.log2p1(p, mode), x.div(&ln2, p, mode));
                assert_eq!(x.log10p1(p, mode), x.div(&ln10, p, mode));
            }
        }
    }
}

#[test]
fn extreme_exponents_and_directed_rounding() {
    let tiny = pow2(i64::MIN);
    assert_eq!(tiny.checked_exp2m1(1, Nearest), Err(Error::Overflow));
    assert_eq!(tiny.checked_exp2m1(1, TowardPositive), Ok(tiny.clone()));
    assert_eq!(tiny.checked_log2p1(1, Nearest), Ok(tiny.clone()));
    assert_eq!(tiny.checked_log10p1(1, Nearest), Err(Error::Overflow));
    assert_eq!(tiny.checked_exp10m1(1, Nearest), Ok(pow2(i64::MIN + 1)));

    let large = pow2(i64::MAX);
    let e = Float::from_int(&Int::from(i64::MAX), 64, Nearest);
    assert_eq!(large.log2p1(64, TowardNegative), e);
    assert_eq!(large.log2p1(64, TowardPositive), e.next_up());
    let over = pow2(63);
    assert_eq!(over.checked_exp2m1(1, TowardZero), Ok(large.clone()));
    assert_eq!(over.checked_exp2m1(1, Nearest), Err(Error::Overflow));
    assert_eq!(over.checked_exp10m1(1, Nearest), Err(Error::Overflow));
    for f in [Float::checked_exp2m1, Float::checked_exp10m1] {
        let minus_one = pow2(0).neg().round(53, Nearest);
        assert_eq!(f(&large.neg(), 53, TowardPositive), Ok(minus_one.next_up()));
        assert_eq!(f(&large.neg(), 53, Nearest), Ok(minus_one));
        assert_eq!(f(&large, 53, TowardNegative), Err(Error::Overflow));
    }
    let ten = Float::from_int(&Int::pow10(4096), 14000, Nearest);
    let k = pow2(12).round(53, Nearest);
    assert_eq!(ten.log10p1(53, TowardZero), k);
    assert_eq!(ten.log10p1(53, TowardPositive), k.next_up());
}

#[test]
fn scaled_and_ordinary_series_agree_with_independent_bounds() {
    type Op = fn(&Float, u64, RoundingMode) -> Float;
    let one = pow2(0);
    for x in [
        pow2(-33),
        pow2(-32),
        pow2(-31),
        Float::from_f64(0.8125, 53, Nearest),
    ] {
        for x in [&x, &x.neg()] {
            for (shifted, plain, log) in [
                (Float::exp2m1 as Op, Float::exp2 as Op, false),
                (Float::exp10m1, Float::exp10, false),
                (Float::log2p1, Float::log2, true),
                (Float::log10p1, Float::log10, true),
            ] {
                let reference = |mode| {
                    if log {
                        plain(&one.add(x, 512, Nearest), 512, mode)
                    } else {
                        plain(x, 512, mode).sub(&one, 512, mode)
                    }
                };
                let lo = reference(TowardNegative);
                let hi = reference(TowardPositive);
                for p in [1, 31, 53, 128, 256] {
                    for mode in MODES {
                        let want = lo.round(p, mode);
                        assert_eq!(want, hi.round(p, mode));
                        assert_eq!(shifted(x, p, mode), want);
                    }
                }
            }
        }
    }
}
