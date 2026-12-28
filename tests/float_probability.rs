//! Logistic probability, inverse log odds and log-domain tails.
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

fn opposite(m: RoundingMode) -> RoundingMode {
    match m {
        TowardNegative => TowardPositive,
        TowardPositive => TowardNegative,
        _ => m,
    }
}

#[test]
fn special_values_domains_and_limits() {
    let (half, one) = (pow2(-1), pow2(0));
    let (inf, neg_inf) = (Float::infinity(64), Float::neg_infinity(64));
    for mode in MODES {
        for z in [Float::zero(3), Float::neg_zero(3)] {
            assert_eq!(z.sigmoid(0, mode), half);
            assert_eq!(z.sigmoid(0, mode).precision(), 1);
            assert_eq!(z.softplus(64, mode), Float::ln2(64, mode));
            assert_eq!(
                z.log_sigmoid(64, mode),
                Float::ln2(64, opposite(mode)).neg()
            );
            assert_eq!(z.logit(64, mode), neg_inf);
            assert_eq!(z.checked_logit(64, mode), Err(Error::Domain));
        }
        let z = half.checked_logit_with_limit(64, mode, 64).unwrap();
        assert!(z.is_zero() && !z.is_sign_negative());
        assert_eq!(one.logit(64, mode), inf);
        assert_eq!(one.checked_logit(64, mode), Err(Error::Domain));
        assert_eq!(inf.sigmoid(64, mode), one);
        assert_eq!(inf.softplus(64, mode), inf);
        assert_eq!(neg_inf.log_sigmoid(64, mode), neg_inf);
        let z = inf.log_sigmoid(64, mode);
        assert!(z.is_zero() && z.is_sign_negative());
        for z in [neg_inf.sigmoid(64, mode), neg_inf.softplus(64, mode)] {
            assert!(z.is_zero() && !z.is_sign_negative());
        }
    }
    for x in [half.neg(), one.next_up(), inf.clone(), neg_inf.clone()] {
        assert!(x.logit(53, Nearest).is_nan());
        assert_eq!(x.checked_logit(53, Nearest), Err(Error::Domain));
    }
    for f in [
        Float::sigmoid,
        Float::softplus,
        Float::log_sigmoid,
        Float::logit,
    ] {
        assert!(f(&Float::nan(1), 53, Nearest).is_nan());
    }
    for f in [
        Float::checked_sigmoid_with_limit,
        Float::checked_softplus_with_limit,
        Float::checked_log_sigmoid_with_limit,
        Float::checked_logit_with_limit,
    ] {
        for x in [Float::nan(1), inf.clone(), neg_inf.clone()] {
            assert_eq!(f(&x, 53, Nearest, 128), Err(Error::Domain));
        }
        assert_eq!(f(&half, 53, Nearest, 52), Err(Error::ResourceLimit));
        assert_eq!(f(&pow2(-2), 53, Nearest, 53), Err(Error::ResourceLimit));
        assert_eq!(
            f(&half, u64::MAX, Nearest, u64::MAX),
            Err(Error::ResourceLimit)
        );
    }
}

#[test]
fn rounding_at_the_centre() {
    let h = pow2(-20_000);
    for p in [8, 53, 113, 512, 8192] {
        let half = pow2(-1).round(p, Nearest);
        // The linear term lands precisely on a midpoint. The cubic
        // correction always moves the sigmoid toward one half.
        for x in [pow2(1 - p as i64), pow2(-(p as i64)).neg()] {
            assert_eq!(x.checked_sigmoid_with_limit(p, Nearest, p).unwrap(), half);
        }
        for mode in MODES {
            let up = matches!(mode, TowardPositive | AwayFromZero);
            let down = matches!(mode, TowardNegative | TowardZero);
            assert_eq!(
                h.sigmoid(p, mode),
                if up { half.next_up() } else { half.clone() }
            );
            assert_eq!(
                h.neg().sigmoid(p, mode),
                if down { half.next_down() } else { half.clone() }
            );
            let linear = h.ldexp(2).round(p, Nearest);
            for delta in [&h, &h.neg()] {
                let x = half.add(delta, 20_001, Nearest);
                let away = if delta.is_sign_negative() {
                    matches!(mode, TowardNegative | AwayFromZero)
                } else {
                    up
                };
                let expected = if away {
                    linear.next_up()
                } else {
                    linear.clone()
                };
                assert_eq!(
                    x.checked_logit_with_limit(p, mode, p).unwrap(),
                    if delta.is_sign_negative() {
                        expected.neg()
                    } else {
                        expected
                    }
                );
            }
        }
    }
}

#[test]
fn saturation_underflow_and_extreme_exponents() {
    let huge = pow2(i64::MAX);
    let tiny = pow2(i64::MIN);
    let one = pow2(0).round(113, Nearest);
    assert_eq!(huge.sigmoid(113, TowardZero), one.next_down());
    assert_eq!(huge.sigmoid(113, Nearest), one);
    assert_eq!(huge.softplus(1, Nearest), huge);
    assert_eq!(huge.neg().log_sigmoid(1, Nearest), huge.neg());
    assert_eq!(
        huge.checked_softplus(1, TowardPositive),
        Err(Error::Overflow)
    );
    assert_eq!(
        huge.neg().checked_log_sigmoid(1, TowardNegative),
        Err(Error::Overflow)
    );
    assert_eq!(huge.checked_log_sigmoid(1, Nearest), Err(Error::Overflow));
    assert_eq!(huge.neg().checked_sigmoid(1, Nearest), Err(Error::Overflow));
    assert_eq!(
        huge.neg().checked_softplus(1, Nearest),
        Err(Error::Overflow)
    );
    for mode in MODES {
        assert_eq!(tiny.softplus(113, mode), Float::ln2(113, mode));
        assert_eq!(
            tiny.log_sigmoid(113, mode),
            Float::ln2(113, opposite(mode)).neg()
        );
        assert_eq!(tiny.logit(113, mode), tiny.ln(113, mode));
        for a in [pow2(15), pow2(62)] {
            let lo = a.neg().exp(256, TowardNegative).round(113, mode);
            let hi = a.neg().exp(256, TowardPositive).round(113, mode);
            assert_eq!(lo, hi);
            assert_eq!(a.neg().sigmoid(113, mode), lo);
            assert_eq!(a.neg().softplus(113, mode), lo);
            assert_eq!(a.log_sigmoid(113, opposite(mode)), lo.neg());
        }
    }
}

#[test]
fn transforms_follow_independent_directed_bounds() {
    let one = pow2(0);
    let w = 1280;
    for x in [
        pow2(-70),
        pow2(-4),
        Float::from_f64(0.375, 53, Nearest),
        one.round(161, Nearest).next_down(),
        pow2(0),
        pow2(4),
        pow2(5),
        pow2(7),
    ] {
        for x in [&x, &x.neg()] {
            let bounds = |mode| {
                let d = opposite(mode);
                let den = one.add(&x.neg().exp(w, d), w, d);
                let sigmoid = one.div(&den, w, mode);
                let softplus = x.exp(w, mode).log1p(w, mode);
                let log_sigmoid = x.neg().exp(w, d).log1p(w, d).neg();
                let logit = (!x.is_sign_negative() && x < &one)
                    .then(|| x.div(&one.sub(x, w, d), w, mode).ln(w, mode));
                (sigmoid, softplus, log_sigmoid, logit)
            };
            let lo = bounds(TowardNegative);
            let hi = bounds(TowardPositive);
            for p in [1, 2, 53, 102, 103, 128, 512] {
                for mode in MODES {
                    let expected = |a: &Float, b: &Float| {
                        let y = a.round(p, mode);
                        assert_eq!(y, b.round(p, mode));
                        y
                    };
                    assert_eq!(x.sigmoid(p, mode), expected(&lo.0, &hi.0));
                    assert_eq!(x.softplus(p, mode), expected(&lo.1, &hi.1));
                    assert_eq!(x.log_sigmoid(p, mode), expected(&lo.2, &hi.2));
                    if let (Some(a), Some(b)) = (&lo.3, &hi.3) {
                        assert_eq!(x.logit(p, mode), expected(a, b));
                    }
                }
            }
        }
    }
}
