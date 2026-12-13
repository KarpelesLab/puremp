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
fn one_word_rounding_handles_ties_carries_and_tiny_addends() {
    for p in [1, 53, 63, 64] {
        let high = Int::ONE.mul_2k(p).sub(&Int::ONE);
        for drop in [1, 63, 64, 65, 129, 971] {
            let half = Int::ONE.mul_2k(drop - 1);
            for low in [Int::ZERO, half.clone(), half.add(&Int::ONE)] {
                let n = high.mul_2k(drop).add(&low);
                let x = Float::from_int_exp(&n, -(drop as i64), p + drop + 1, Nearest);
                let tiny = Float::from_int_exp(&Int::ONE, -2048, 1, Nearest);
                for x in [&x, &x.neg()] {
                    let r = x.to_rational().unwrap();
                    for mode in MODES {
                        let want = Float::from_rational_ternary(&r, p, mode);
                        assert_eq!(x.round_ternary(p, mode), want);
                        for y in [&tiny, &tiny.neg()] {
                            let sum = r.add(&y.to_rational().unwrap());
                            let want = Float::from_rational_ternary(&sum, p, mode);
                            assert_eq!(x.add_ternary(y, p, mode), want);
                        }
                    }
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

#[test]
fn short_sums_and_products_match_exact_integer_rounding() {
    for a in [1, 3, (1u64 << 52) + 3, 1 << 63, u64::MAX] {
        for b in [1, 7, 1 << 63, u64::MAX - 1, u64::MAX] {
            let (a, b) = (Int::from(a), Int::from(b));
            for sign in [1, -1] {
                let a = a.mul(&Int::from(sign));
                let b = b.mul(&Int::from(sign));
                let x = Float::from_int(&a, u64::from(a.bit_len()), Nearest);
                let y = Float::from_int(&b, u64::from(b.bit_len()), Nearest);
                for p in [0, 1, 2, 17, 53, 63, 64] {
                    for mode in MODES {
                        assert_eq!(
                            x.add_ternary(&y, p, mode),
                            Float::from_int_ternary(&a.add(&b), p, mode)
                        );
                        assert_eq!(
                            x.mul_ternary(&y.neg(), p, mode),
                            Float::from_int_ternary(&a.mul(&b.neg()), p, mode)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn quotient_sticky_bit_distinguishes_exact_multiples_and_neighbors() {
    for bits in [65, 128, 251, 1024, 4096] {
        let d = Int::ONE.mul_2k(bits - 1).add_u64(137);
        let y = Float::from_int(&d, bits, Nearest);
        let multiple = d.mul_u64(17);
        for (n, expected) in [
            (multiple.sub_u64(1), Ordering::Greater),
            (multiple.clone(), Ordering::Equal),
            (multiple.add_u64(1), Ordering::Less),
        ] {
            let x = Float::from_int(&n, u64::from(n.bit_len()), Nearest);
            for p in [5, 53, bits - 2] {
                let (q, direction) = x.div_ternary(&y, p, Nearest);
                assert_eq!(q, Float::from_int(&17.into(), p, Nearest));
                assert_eq!(direction, expected);
                for mode in MODES {
                    let (q, flag) = x.div_ternary(&y, p, mode);
                    let product = q
                        .to_rational()
                        .unwrap()
                        .mul(&Rational::from_integer(d.clone()));
                    assert_eq!(flag, product.cmp(&Rational::from_integer(n.clone())));
                }
            }
        }
    }
}

#[test]
fn large_products_and_aligned_quotients_round_once() {
    // Changing only the input precision leaves the mathematical quotient
    // alone and forces the general division path. For products compare
    // directly with the exact integer result, including the ternary flag.
    let mut seed = 0xaa37_2f6a_bec9_2187u64;
    for n in [2, 3, 4, 11, 12, 13, 16, 17, 31, 64, 96, 97, 160] {
        let mut dense = || {
            let mut limbs: Vec<_> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                })
                .collect();
            limbs[0] |= 1;
            limbs[n - 1] |= 1 << 63;
            Int::from_limbs(puremp::Sign::Positive, &limbs)
        };
        let p = 64 * n as u64;
        let top = Int::ONE.mul_2k(p).sub(&Int::ONE);
        let low = Int::ONE.mul_2k(p - 1).add(&Int::ONE);
        for (a, b) in [
            (dense(), dense()),
            (dense().neg(), dense()),
            (top.clone(), top.clone()),
            (top.clone(), low.clone()),
            (low, top.neg()),
            (top.sub(&Int::ONE), top),
        ] {
            let x = Float::from_int(&a, p, Nearest);
            let y = Float::from_int(&b, p, Nearest);
            let wider = Float::from_int(&a, p + 1, Nearest);
            let product = a.mul(&b);
            for mode in MODES {
                assert_eq!(x.div_ternary(&y, p, mode), wider.div_ternary(&y, p, mode));
                for bits in [1, p - 13, p, p + 1] {
                    assert_eq!(
                        x.mul_ternary(&y, bits, mode),
                        Float::from_int_ternary(&product, bits, mode)
                    );
                }
            }
        }
    }
}

#[test]
fn signed_sums_across_limb_boundaries() {
    let a = Int::from(u64::MAX);
    for shift in [0, 1, 63, 64, 65, 128, 1024] {
        let b = a.mul_2k(shift);
        for (left, right) in [(&a, &b), (&b, &a)] {
            let x = Float::from_int(left, 64, Nearest);
            let y = Float::from_int(right, 64, Nearest);
            for p in [0, 53, 64, 65, 128] {
                for mode in MODES {
                    assert_eq!(
                        x.add_ternary(&y, p, mode),
                        Float::from_int_ternary(&left.add(right), p, mode)
                    );
                    let got = x.sub_ternary(&y, p, mode);
                    assert_eq!(got, Float::from_int_ternary(&left.sub(right), p, mode));
                    if got.0.is_zero() {
                        assert_eq!(got.0.is_sign_negative(), mode == TowardNegative);
                    }
                }
            }
        }
    }
}

#[test]
fn division_with_exact_and_inexact_shifted_even_significands() {
    let mut scratch = puremp::FloatScratch::new();
    for width in [1, 65, 129] {
        for zeros in [1, 2, 31, 63, 64, 65] {
            let d = Int::ONE.mul_2k(width - 1).add_u64(2).mul_2k(zeros);
            let y = Float::from_int(&d, u64::from(d.bit_len()), Nearest);
            let multiple = d.mul_u64(17).mul_2k(97);
            for n in [multiple.sub_u64(2), multiple.clone(), multiple.add_u64(2)] {
                let x = Float::from_int(&n, u64::from(n.bit_len()), Nearest);
                for p in [3, 5, 64, 127, 256] {
                    for mode in MODES {
                        let mut out = Float::zero(p);
                        let flag = scratch.div_into(&mut out, &x, &y, mode).unwrap();
                        assert_eq!(x.div_ternary(&y, p, mode), (out, flag));
                    }
                }
            }
        }
    }
}

#[test]
fn exact_negative_powers_strip_partial_limbs() {
    let x = Float::from_int_exp(&Int::from(2), -8, 2, Nearest);
    let y = Float::from_int(&Int::from(-15), 405, Nearest);
    let expected = Float::from_int_exp(&Int::ONE, 105, 512, Nearest);
    for mode in MODES {
        assert_eq!(x.checked_pow(&y, 512, mode).unwrap(), expected);
    }
}
