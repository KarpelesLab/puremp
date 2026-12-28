//! Cancellation-safe differences from the maximum of the cosine.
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
fn signed_zero_nonfinite_and_limits() {
    for f in [Float::cosm1, Float::cospi_m1] {
        for mode in MODES {
            for z in [Float::zero(1), Float::neg_zero(1)] {
                let y = f(&z, 0, mode);
                assert_eq!(y.precision(), 1);
                assert!(y.is_zero() && !y.is_sign_negative());
            }
            for x in [Float::nan(1), Float::infinity(1), Float::neg_infinity(1)] {
                assert!(f(&x, 53, mode).is_nan());
            }
        }
    }
    for f in [
        Float::checked_cosm1_with_limit,
        Float::checked_cospi_m1_with_limit,
    ] {
        for x in [Float::nan(1), Float::infinity(1), Float::neg_infinity(1)] {
            assert_eq!(f(&x, 53, Nearest, 128), Err(Error::Domain));
        }
        assert_eq!(f(&pow2(0), 53, Nearest, 52), Err(Error::ResourceLimit));
        assert_eq!(
            f(&pow2(0), u64::MAX, Nearest, u64::MAX),
            Err(Error::ResourceLimit)
        );
        assert_eq!(f(&pow2(i64::MIN), 53, Nearest, 128), Err(Error::Overflow));
    }
    assert_eq!(
        pow2(2048).checked_cosm1_with_limit(53, Nearest, 128),
        Err(Error::ResourceLimit)
    );
    assert!(
        pow2(i64::MAX)
            .checked_cospi_m1_with_limit(53, Nearest, 53)
            .unwrap()
            .is_zero()
    );
}

#[test]
fn leading_square_and_strictly_positive_correction() {
    let h = pow2(-20_000);
    for p in [1, 2, 53, 113, 256] {
        let term = pow2(-40_001).neg().round(p, Nearest);
        for mode in MODES {
            let want = if matches!(mode, TowardPositive | TowardZero) {
                term.next_up()
            } else {
                term.clone()
            };
            for x in [&h, &h.neg()] {
                assert_eq!(x.checked_cosm1_with_limit(p, mode, p).unwrap(), want);
            }
        }
    }
    let x = Float::from_int_exp(&Int::from(3), -20_000, 2, Nearest);
    assert_eq!(x.cosm1(3, Nearest), pow2(-39_998).neg());
    let x = pow2(i64::MIN / 2 + 1);
    assert_eq!(x.cosm1(2, Nearest), pow2(i64::MIN + 1).neg());
    assert_eq!(x.checked_cosm1(2, TowardPositive), Err(Error::Overflow));
}

#[test]
fn exact_axes_and_their_distant_neighbours() {
    let h = pow2(-20_000);
    let one = pow2(0).round(113, Nearest);
    let two = pow2(1).round(113, Nearest);
    let half = pow2(-1);
    for k in -8..=8 {
        let x = Float::from_int_exp(&Int::from(k), -1, 8, Nearest);
        let y = match k % 4 {
            0 => Float::zero(1),
            2 | -2 => two.neg(),
            _ => one.neg(),
        };
        for mode in MODES {
            let r = x.checked_cospi_m1_with_limit(1, mode, 1).unwrap();
            assert_eq!(r, y);
            if r.is_zero() {
                assert!(!r.is_sign_negative());
            }
        }
    }

    for delta in [&h, &h.neg()] {
        let root = two.add(delta, 20_002, Nearest);
        let min = one.add(delta, 20_002, Nearest);
        let mid = half.add(delta, 20_002, Nearest);
        for mode in MODES {
            let want = h.cospi_m1(113, mode);
            assert!(want.is_sign_negative() && !want.is_zero());
            assert_eq!(root.cospi_m1(113, mode), want);
            let toward_zero = matches!(mode, TowardPositive | TowardZero);
            let away = matches!(mode, TowardNegative | AwayFromZero);
            let r = min.checked_cospi_m1_with_limit(113, mode, 113).unwrap();
            assert_eq!(
                r,
                if toward_zero {
                    two.neg().next_up()
                } else {
                    two.neg()
                }
            );
            let r = mid.checked_cospi_m1_with_limit(113, mode, 113).unwrap();
            let want = if delta.is_sign_negative() && toward_zero {
                one.neg().next_up()
            } else if !delta.is_sign_negative() && away {
                one.neg().next_down()
            } else {
                one.neg()
            };
            assert_eq!(r, want);
        }
    }
}

#[test]
fn independently_rounded_cosine_bounds_agree() {
    let w = 2550;
    let one = pow2(0);
    let pi = Float::pi(320, Nearest);
    for x in [
        pow2(-33),
        pow2(-17),
        pow2(-16),
        pow2(-3),
        pow2(-2),
        Float::from_f64(0.375, 53, Nearest),
        Float::from_f64(1.875, 53, Nearest),
        Float::from_f64(3.125, 53, Nearest),
        pi.clone(),
        pi.ldexp(1),
        pi.ldexp(-1),
        pow2(512),
    ] {
        for scaled in [false, true] {
            let f = if scaled {
                Float::cospi_m1
            } else {
                Float::cosm1
            };
            let bound = |m| {
                let c = if scaled { x.cospi(w, m) } else { x.cos(w, m) };
                c.sub(&one, w, m)
            };
            let (lo, hi) = (bound(TowardNegative), bound(TowardPositive));
            for p in [1, 2, 53, 102, 103, 191, 192, 512, 1152] {
                for mode in MODES {
                    let want = lo.round(p, mode);
                    assert_eq!(want, hi.round(p, mode));
                    assert_eq!(f(&x, p, mode), want);
                    assert_eq!(f(&x.neg(), p, mode), want);
                }
            }
        }
    }
}
