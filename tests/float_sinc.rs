//! Correct rounding of the two cardinal sine conventions.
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
fn zero_domain_and_limits() {
    for f in [Float::sinc, Float::sincpi] {
        for mode in MODES {
            for z in [Float::zero(3), Float::neg_zero(3)] {
                let r = f(&z, 0, mode);
                assert_eq!(r.precision(), 1);
                assert_eq!(r, pow2(0));
            }
            for x in [Float::nan(3), Float::infinity(3), Float::neg_infinity(3)] {
                assert!(f(&x, 8, mode).is_nan());
            }
        }
    }
    for f in [
        Float::checked_sinc_with_limit,
        Float::checked_sincpi_with_limit,
    ] {
        for x in [Float::nan(3), Float::infinity(3), Float::neg_infinity(3)] {
            assert_eq!(f(&x, 8, Nearest, 64), Err(Error::Domain));
        }
        assert_eq!(f(&pow2(0), 32, Nearest, 31), Err(Error::ResourceLimit));
        assert_eq!(
            f(&pow2(0), u64::MAX, Nearest, u64::MAX),
            Err(Error::ResourceLimit)
        );
    }
    assert_eq!(
        pow2(1_000).checked_sinc_with_limit(53, Nearest, 128),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn tiny_nonzero_values_round_just_below_one() {
    for x in [pow2(i64::MIN), pow2(-20_000)] {
        for p in [1, 2, 53, 128, 256] {
            let one = pow2(0).round(p, Nearest);
            for mode in MODES {
                let expected = if matches!(mode, TowardNegative | TowardZero) {
                    one.next_down()
                } else {
                    one.clone()
                };
                for f in [
                    Float::checked_sinc_with_limit,
                    Float::checked_sincpi_with_limit,
                ] {
                    assert_eq!(f(&x, p, mode, p).unwrap(), expected);
                    assert_eq!(f(&x.neg(), p, mode, p).unwrap(), expected);
                }
            }
        }
    }
}

#[test]
fn integers_and_offsets_far_below_working_precision() {
    for x in [pow2(i64::MAX), pow2(0), Float::from_f64(3., 53, Nearest)] {
        for mode in MODES {
            for x in [&x, &x.neg()] {
                let r = x.checked_sincpi_with_limit(53, mode, 53).unwrap();
                assert!(r.is_zero() && !r.is_sign_negative());
            }
        }
    }

    // With h=2^-20000 the offset causes a relative change of order h
    // in the denominator, while the numerator correction is O(h²).
    let h = pow2(-20_000);
    for delta in [&h, &h.neg()] {
        let x = pow2(0).add(delta, 20_001, Nearest);
        for mode in MODES {
            let want = delta.neg().div(&x, 113, mode);
            assert_eq!(x.checked_sincpi_with_limit(113, mode, 113).unwrap(), want);
            assert_eq!(x.neg().sincpi(113, mode), want);
        }
    }
}

#[test]
fn direct_series_and_reduced_arguments_agree_with_quotient_bounds() {
    // Inputs on both sides of the series crossover, near a small
    // residual, on a half turn and far outside the first lobe.
    let w = 2304;
    for x in [
        pow2(-33),
        pow2(-3).round(64, Nearest).next_down(),
        pow2(-3),
        pow2(-1),
        pow2(0).round(256, Nearest).next_up(),
        Float::from_f64(1.25, 53, Nearest),
        Float::from_f64(1000.125, 53, Nearest),
    ] {
        for scaled in [false, true] {
            let f = if scaled { Float::sincpi } else { Float::sinc };
            let bounds = |mode| {
                if !scaled {
                    return x.sin(w, mode).div(&x, w, mode);
                }
                let r = x.sinpi(w, mode).div(&x, w, mode);
                let up = (mode == TowardPositive) == r.is_sign_negative();
                let pi = Float::pi(w, if up { TowardPositive } else { TowardNegative });
                r.div(&pi, w, mode)
            };
            let (lo, hi) = (bounds(TowardNegative), bounds(TowardPositive));
            for p in [1, 2, 53, 102, 103, 113, 512, 1127, 1128, 2048] {
                for mode in MODES {
                    let expected = lo.round(p, mode);
                    assert_eq!(expected, hi.round(p, mode));
                    assert_eq!(f(&x, p, mode), expected);
                    assert_eq!(f(&x.neg(), p, mode), expected);
                }
            }
        }
    }
}
