//! Correct rounding where subtracting or dividing the leading term
//! would lose the information needed for a one-sided rounding decision.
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
fn domains_and_working_precision() {
    let one = pow2(0);
    for mode in MODES {
        for z in [Float::zero(3), Float::neg_zero(3)] {
            let r = z.log1pmx(0, mode);
            assert!(r.is_zero() && !r.is_sign_negative());
            assert_eq!(r.precision(), 1);
            assert_eq!(z.exprel(0, mode), one);
            let r = z.expm1mx(0, mode);
            assert!(r.is_zero() && !r.is_sign_negative());
        }
    }
    assert_eq!(Float::neg_infinity(1).exprel(8, Nearest), Float::zero(8));
    assert_eq!(Float::infinity(1).exprel(8, Nearest), Float::infinity(8));
    assert!(Float::nan(1).exprel(8, Nearest).is_nan());
    for x in [one.neg(), Float::infinity(3)] {
        assert_eq!(x.log1pmx(8, Nearest), Float::neg_infinity(8));
        assert_eq!(x.checked_log1pmx(8, Nearest), Err(Error::Domain));
    }
    for x in [one.neg().next_down(), Float::neg_infinity(1), Float::nan(1)] {
        assert!(x.log1pmx(8, Nearest).is_nan());
        assert_eq!(x.checked_log1pmx(8, Nearest), Err(Error::Domain));
    }
    for f in [
        Float::checked_exprel_with_limit,
        Float::checked_expm1mx_with_limit,
        Float::checked_log1pmx_with_limit,
    ] {
        for x in [Float::nan(1), Float::infinity(1), Float::neg_infinity(1)] {
            assert_eq!(f(&x, 53, Nearest, 128), Err(Error::Domain));
        }
        assert_eq!(f(&one, 53, Nearest, 52), Err(Error::ResourceLimit));
        assert_eq!(f(&one, 53, Nearest, 53), Err(Error::ResourceLimit));
        assert_eq!(
            f(&one, u64::MAX, Nearest, u64::MAX),
            Err(Error::ResourceLimit)
        );
    }
}

#[test]
fn first_correction_controls_ties_and_directed_rounding() {
    let tiny = pow2(-20_000);
    for p in [1, 2, 53, 113, 512] {
        let one = pow2(0).round(p, Nearest);
        let half_square = pow2(-40_001).neg().round(p, Nearest);
        for mode in MODES {
            let up = matches!(mode, TowardPositive | AwayFromZero);
            let down = matches!(mode, TowardNegative | TowardZero);
            let exprel = |x: &Float| x.checked_exprel_with_limit(p, mode, p).unwrap();
            let rem = |x: &Float| x.checked_expm1mx_with_limit(p, mode, p).unwrap();
            let h = half_square.neg();
            assert_eq!(rem(&tiny), if up { h.next_up() } else { h.clone() });
            assert_eq!(rem(&tiny.neg()), if down { h.next_down() } else { h });
            let log1pmx = |x: &Float| x.checked_log1pmx_with_limit(p, mode, p).unwrap();
            assert_eq!(exprel(&tiny), if up { one.next_up() } else { one.clone() });
            assert_eq!(
                exprel(&tiny.neg()),
                if down { one.next_down() } else { one.clone() }
            );
            assert_eq!(
                log1pmx(&tiny),
                if matches!(mode, TowardPositive | TowardZero) {
                    half_square.next_up()
                } else {
                    half_square.clone()
                }
            );
            assert_eq!(
                log1pmx(&tiny.neg()),
                if matches!(mode, TowardNegative | AwayFromZero) {
                    half_square.next_down()
                } else {
                    half_square.clone()
                }
            );
        }
    }
    // The first term −9·2^−40001 is a midpoint at three bits.
    let x = Float::from_int_exp(&Int::from(3), -20_000, 2, Nearest);
    for (x, k) in [(&x, -8), (&x.neg(), -10)] {
        assert_eq!(
            x.log1pmx(3, Nearest),
            Float::from_int_exp(&Int::from(k), -40_001, 3, Nearest)
        );
    }
}

#[test]
fn extreme_exponents_only_check_the_final_result() {
    let huge = pow2(i64::MAX);
    let tiny = pow2(i64::MIN);
    assert_eq!(tiny.checked_expm1mx(1, Nearest), Err(Error::Overflow));
    assert_eq!(huge.checked_expm1mx(1, Nearest), Err(Error::Overflow));
    assert_eq!(huge.neg().expm1mx(1, Nearest), huge);
    assert_eq!(huge.neg().expm1mx(1, TowardZero), huge.next_down());
    assert_eq!(tiny.exprel(1, Nearest), pow2(0));
    assert_eq!(tiny.checked_log1pmx(1, Nearest), Err(Error::Overflow));
    assert_eq!(huge.checked_exprel(1, TowardZero), Err(Error::Overflow));
    assert_eq!(huge.neg().exprel(1, TowardZero), tiny);
    assert_eq!(huge.neg().exprel(2, Nearest), pow2(-i64::MAX));
    assert_eq!(
        huge.neg().checked_exprel(2, TowardZero),
        Err(Error::Overflow)
    );
    let beyond = Float::from_int_exp(&Int::from(2), i64::MAX, 2, Nearest);
    assert_eq!(beyond.neg().exprel(1, Nearest), tiny);
    assert_eq!(beyond.log1pmx(1, TowardZero), huge.neg());
    assert_eq!(beyond.checked_log1pmx(1, Nearest), Err(Error::Overflow));
    let x = pow2(i64::MIN / 2 + 1);
    assert_eq!(x.log1pmx(2, Nearest), pow2(i64::MIN + 1).neg());
    assert_eq!(x.checked_log1pmx(2, TowardPositive), Err(Error::Overflow));

    let three = Float::from_int_exp(&Int::from(3), 20_000, 2, Nearest);
    for mode in MODES {
        assert_eq!(three.neg().exprel(53, mode), pow2(0).div(&three, 53, mode));
    }

    // exp(x) itself overflows at one bit. Dividing first by x saves
    // enough exponent range for exprel(x) to remain representable.
    let x = pow2(63)
        .add(&pow2(5), 64, Nearest)
        .mul(&Float::ln2(256, Nearest), 256, Nearest);
    assert_eq!(x.checked_exp(1, Nearest), Err(Error::Overflow));
    for mode in MODES {
        let lo = x.expm1(512, TowardNegative).div(&x, 1, mode);
        let hi = x.expm1(512, TowardPositive).div(&x, 1, mode);
        assert_eq!(lo, hi);
        assert_eq!(x.exprel(1, mode), lo);
    }
}

#[test]
fn independent_bounds_across_series_crossovers() {
    let w = 1408;
    for x in [
        pow2(-33),
        pow2(-32),
        pow2(-5),
        pow2(-3),
        pow2(-2),
        pow2(0).round(160, Nearest).next_down(),
        pow2(0),
        pow2(7),
    ] {
        for x in [&x, &x.neg()] {
            let a = x.expm1(w, TowardNegative).sub(x, w, TowardNegative);
            let b = x.expm1(w, TowardPositive).sub(x, w, TowardPositive);
            for p in [1, 2, 53, 102, 103, 191, 192, 512, 1024] {
                for m in MODES {
                    assert_eq!(a.round(p, m), b.round(p, m));
                    assert_eq!(x.checked_expm1mx(p, m).unwrap(), a.round(p, m));
                }
            }
            for log in [false, true] {
                if log && x <= &pow2(0).neg() {
                    continue;
                }
                let bound = |d| {
                    if log {
                        x.log1p(w, d).sub(x, w, d)
                    } else {
                        let up = (d == TowardPositive) != x.is_sign_negative();
                        x.expm1(w, if up { TowardPositive } else { TowardNegative })
                            .div(x, w, d)
                    }
                };
                let (lo, hi) = (bound(TowardNegative), bound(TowardPositive));
                for p in [1, 2, 53, 102, 103, 191, 192, 512, 1024] {
                    for m in MODES {
                        let want = lo.round(p, m);
                        assert_eq!(want, hi.round(p, m));
                        let got = if log { x.log1pmx(p, m) } else { x.exprel(p, m) };
                        assert_eq!(got, want);
                    }
                }
            }
        }
    }
}
