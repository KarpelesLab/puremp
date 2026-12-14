//! Certified functions that remain accurate close to zero and one.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, RoundingMode::*};

fn power(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

#[test]
fn cancellation_and_direction() {
    let one = power(0);
    for x in [power(-20_000), power(-20_000).neg()] {
        let y = x.round(53, Nearest);
        assert_eq!(x.checked_expm1(53, TowardNegative), Ok(y.clone()));
        assert_eq!(x.checked_expm1(53, TowardPositive), Ok(y.next_up()));
        assert_eq!(x.checked_log1p(53, TowardNegative), Ok(y.next_down()));
        assert_eq!(x.checked_log1p(53, TowardPositive), Ok(y.clone()));
        let near = one.add(&x, 20_001, Nearest);
        assert_eq!(near.checked_ln(53, TowardNegative), Ok(y.next_down()));
        assert_eq!(
            near.checked_log2(53, Nearest),
            Ok(x.div(&Float::ln2(128, Nearest), 53, Nearest))
        );
    }
    for k in [63, 128, 256, 1024] {
        let x = power(-k);
        let p = 2 * k as u64 + 40;
        let y = x.expm1(p, Nearest);
        assert!(y > x);
        assert_eq!(y.log1p(80, Nearest), x);
    }
}

#[test]
fn powers_of_two_and_exponent_boundaries() {
    for e in [i64::MIN, -3, 0, 3, i64::MAX] {
        let t = Float::from_int(&Int::from_i64(e), 64, Nearest);
        for mode in [
            Nearest,
            TowardPositive,
            TowardNegative,
            TowardZero,
            AwayFromZero,
        ] {
            assert_eq!(
                power(e).checked_log2_with_limit(64, mode, 64),
                Ok(t.clone())
            );
            assert_eq!(t.checked_exp2_with_limit(1, mode, 1), Ok(power(e)));
        }
    }
    let large = power(63);
    assert_eq!(large.checked_exp2(1, Nearest), Err(Error::Overflow));
    assert_eq!(
        large.checked_exp2(2, Nearest).unwrap().exponent(),
        Some(i64::MAX)
    );
    assert_eq!(large.neg().checked_exp2(2, Nearest), Err(Error::Overflow));
    assert_eq!(
        power(i64::MAX).neg().expm1(2, TowardPositive),
        power(0).neg().round(2, Nearest).next_up()
    );
    assert_eq!(
        power(i64::MIN).checked_log1p(1, TowardNegative),
        Err(Error::Overflow)
    );
}

#[test]
fn special_values_domains_and_limits() {
    for z in [Float::neg_zero(3), Float::zero(3)] {
        assert_eq!(z.log1p(5, Nearest).is_sign_negative(), z.is_sign_negative());
        assert_eq!(z.expm1(5, Nearest).is_sign_negative(), z.is_sign_negative());
        assert_eq!(z.exp2(5, Nearest), power(0));
        assert_eq!(z.log2(5, Nearest), Float::neg_infinity(5));
        assert_eq!(z.checked_log2(5, Nearest), Err(Error::Domain));
    }
    let min_one = power(0).neg();
    assert_eq!(min_one.log1p(8, Nearest), Float::neg_infinity(8));
    assert_eq!(min_one.checked_log1p(8, Nearest), Err(Error::Domain));
    assert!(power(1).neg().log1p(8, Nearest).is_nan());
    assert_eq!(Float::neg_infinity(8).expm1(8, Nearest), min_one);
    assert!(Float::neg_infinity(8).exp2(8, Nearest).is_zero());
    assert_eq!(
        Float::infinity(8).checked_exp2(8, Nearest),
        Err(Error::Domain)
    );
    let x = Float::from_f64(0.75, 12, Nearest);
    for op in [
        Float::checked_exp2_with_limit,
        Float::checked_expm1_with_limit,
        Float::checked_log1p_with_limit,
        Float::checked_log2_with_limit,
    ] {
        assert_eq!(op(&x, 64, Nearest, 12), Err(Error::ResourceLimit));
    }
}

#[test]
fn reduction_transitions_match_directed_enclosures() {
    // The first attempt uses 24 guard bits. At p=103 and p=360 the
    // exponential changes reductions, and at p=744 the logarithm does.
    for v in [0.21875, 0.25, 0.5, 1.0, 1.875, 2.0] {
        let x = Float::from_f64(v, 53, Nearest);
        for (input, f) in [
            (
                &x,
                Float::exp as fn(&Float, u64, puremp::RoundingMode) -> Float,
            ),
            (&x.neg(), Float::exp),
            (&x, Float::ln),
        ] {
            let lo = f(input, 2304, TowardNegative);
            let hi = f(input, 2304, TowardPositive);
            for p in [102, 103, 256, 359, 360, 743, 744, 1024, 1536] {
                for mode in [
                    Nearest,
                    TowardNegative,
                    TowardPositive,
                    TowardZero,
                    AwayFromZero,
                ] {
                    let want = lo.round(p, mode);
                    assert_eq!(want, hi.round(p, mode));
                    assert_eq!(
                        f(input, p, mode),
                        want,
                        "{input:?} at {p} bits with {mode:?}"
                    );
                }
            }
        }
    }
}
