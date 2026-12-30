//! Whole-limb and partial-limb square roots, including the trial quotient path.
#![cfg(feature = "float")]

use core::cmp::Ordering::{Equal, Greater, Less};
use puremp::{Float, FloatScratch, Int, RoundingMode, RoundingMode::*, Sign};
use puremp::{Nat, SeedRng};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

#[test]
fn squares_midpoints_and_carries() {
    for p in [
        64, 65, 127, 128, 449, 511, 512, 513, 1024, 2048, 2049, 4095, 4096, 6143, 6144, 6145,
    ] {
        let low = Int::ONE.mul_2k(p - 1);
        let high = Int::ONE.mul_2k(p).sub_u64(1);
        for s in [low.clone(), low.add_u64(1), high] {
            let a = Float::from_int(&s, p, Nearest);
            let b = Float::from_int(&s.add_u64(1), p, Nearest);
            // The two integers on either side of (s + 1/2)^2 distinguish
            // a remainder exactly s from s+1. The dyadic midpoint itself
            // additionally exercises tie-to-even and the wider fallback.
            let square = s.square();
            let below = square.add(&s);
            let tie = below.mul_2k(2).add_u64(1);
            let above = below.add_u64(1);
            for (rad, exp, nearest) in [
                (&square, 0, None),
                (&below, 0, Some(false)),
                (&tie, -2, Some(s.is_odd())),
                (&above, 0, Some(true)),
            ] {
                let x = Float::from_int_exp(rad, exp, rad.bit_len().into(), Nearest);
                for m in MODES {
                    let (want, flag) = match nearest {
                        None => (&a, Equal),
                        Some(up)
                            if (m == Nearest && up)
                                || matches!(m, AwayFromZero | TowardPositive) =>
                        {
                            (&b, Greater)
                        }
                        _ => (&a, Less),
                    };
                    let got = x.sqrt_ternary(p, m);
                    assert_eq!(
                        (&got.0, got.1),
                        (want, flag),
                        "p={p}, mode={m:?}, nearest={nearest:?}"
                    );
                    assert_eq!(got.0.precision(), p);
                }
            }
        }
    }
}

#[test]
fn dense_trial_roots_on_either_side_of_a_midpoint() {
    let mut rng = SeedRng::new(73001);
    let mut scratch = FloatScratch::new();
    // Exercise both sides of the deferred division and stack cutoffs.
    for limbs in (7..=97).chain([128, 193, 256]) {
        let p = 64 * limbs;
        let s = Int::from(Nat::random_bits(p - 1, &mut rng)).add(&Int::ONE.mul_2k(p - 1));
        let lo = Float::from_int(&s, p, Nearest);
        let hi = Float::from_int(&s.add_u64(1), p, Nearest);
        let square = s.square();
        let midpoint = square.add(&s);
        let tie = midpoint.mul_2k(2).add_u64(1);
        let mut out = Float::zero(p);
        for (rad, exp, up) in [
            (square, 0, None),
            (midpoint.clone(), 0, Some(false)),
            (midpoint.add_u64(1), 0, Some(true)),
            (tie.clone(), -2, Some(s.is_odd())),
            (tie.mul_2k(1).add_u64(1), -3, Some(true)),
        ] {
            let x = Float::from_int_exp(&rad, exp, rad.bit_len().into(), Nearest);
            for mode in MODES {
                let want = match up {
                    None => (&lo, Equal),
                    Some(round_up)
                        if (mode == Nearest && round_up)
                            || matches!(mode, AwayFromZero | TowardPositive) =>
                    {
                        (&hi, Greater)
                    }
                    _ => (&lo, Less),
                };
                let (root, direction) = x.sqrt_ternary(p, mode);
                assert_eq!((&root, direction), want, "p={p}, mode={mode:?}");
                let flag = scratch.sqrt_into(&mut out, &x, mode).unwrap();
                assert_eq!((&out, flag), want, "scratch p={p}, mode={mode:?}");
            }
        }
    }
}

#[test]
fn dense_roots_match_full_remainder() {
    let mut seed = 23u64;
    let mut scratch = FloatScratch::new();
    for limbs in 1..=97 {
        let mut words = Vec::new();
        for _ in 0..limbs {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            words.push(seed);
        }
        let a = Int::from_limb_vec(Sign::Positive, words);
        for (p, exp) in [
            (64 * limbs, 13),
            (64 * limbs - 1, -12),
            (64 * limbs - 45, i64::MIN),
            (64 * limbs, i64::MAX),
        ] {
            let x = Float::from_int_exp(&a, exp, a.bit_len().into(), Nearest);
            let mut out = Float::zero(p);
            for mode in MODES {
                let flag = scratch.sqrt_into(&mut out, &x, mode).unwrap();
                let (got, dir) = x.sqrt_ternary(p, mode);
                assert_eq!((&got, dir), (&out, flag), "p={p}, exp={exp}, mode={mode:?}");
            }
        }
    }
}

#[test]
fn ratio_at_squared_midpoints_with_extremely_small_offsets() {
    use puremp::Rational;
    // The odd denominator puts the exact radicand on or barely to
    // either side of a midpoint squared, beyond a fixed guard budget.
    let d = Int::ONE.mul_2k(4700).add_u64(3);
    for p in [1, 2, 3, 53, 63, 64, 65, 127, 128, 255, 256, 1024] {
        for s in [Int::ONE.mul_2k(p - 1), Int::ONE.mul_2k(p).sub_u64(1)] {
            let lo = Float::from_int(&s, p, Nearest);
            let hi = lo.next_up();
            let square = s.mul_2k(1).add_u64(1).square().mul(&d);
            for j in -1i64..=1 {
                let a = square.add(&Int::from(j));
                let x = Float::from_int_exp(&a, -2, a.bit_len().into(), Nearest);
                let y = Float::from_int(&d, d.bit_len().into(), Nearest);
                let r = Rational::new(a, d.mul_2k(2));
                for mode in MODES {
                    let up = match mode {
                        Nearest => j > 0 || (j == 0 && s.is_odd()),
                        TowardPositive | AwayFromZero => true,
                        TowardNegative | TowardZero => false,
                    };
                    let expected = if up { &hi } else { &lo };
                    assert_eq!(&x.checked_sqrt_ratio(&y, p, mode).unwrap(), expected);
                    assert_eq!(
                        &Float::checked_sqrt_rational(&r, p, mode).unwrap(),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn ratio_domain_sign_and_intermediate_overflow() {
    use puremp::{Error, Rational};
    let hi = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN + 1, 1, Nearest);
    assert_eq!(hi.checked_div(&tiny, 1, Nearest), Err(Error::Overflow));
    assert_eq!(hi.checked_sqrt_ratio(&tiny, 1, Nearest).unwrap(), hi);
    assert_eq!(
        tiny.neg()
            .checked_sqrt_ratio(&hi.neg(), 1, Nearest)
            .unwrap(),
        tiny
    );
    let z = Float::zero(13);
    assert!(
        z.checked_sqrt_ratio(&hi.neg(), 4, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert_eq!(
        hi.checked_sqrt_ratio(&z, 1, Nearest),
        Err(Error::DivisionByZero)
    );
    assert_eq!(
        hi.checked_sqrt_ratio(&tiny.neg(), 1, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        Float::nan(4).checked_sqrt_ratio(&tiny, 3, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        z.checked_sqrt_ratio(&Float::infinity(1), 1, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        Float::checked_sqrt_rational(&Rational::from(-1), 1, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        Float::checked_sqrt_rational(&Rational::ZERO, 1, Nearest).unwrap(),
        z
    );
    assert_eq!(
        Float::eval("sqrt_ratio(-9,-4)", 50, Nearest)
            .unwrap()
            .to_f64(),
        1.5
    );
}
