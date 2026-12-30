//! Reuse and failure atomicity across a sequence of changing inputs.
#![cfg(feature = "float")]
use puremp::{Error, Float, FloatScratch, Int, RoundingMode::*};
#[test]
fn shared_workspace_matches_scalar_rounding() {
    let mut ws = FloatScratch::new();
    for p in [1, 2, 53, 64, 65, 128, 257, 1024, 4096] {
        let mut out = Float::zero(p);
        let x = Float::from_int(&Int::ONE.mul_2k(p).sub(&Int::ONE), p, Nearest);
        let y = Float::from_int(
            &Int::ONE.mul_2k(p - 1).add(&Int::from(i32::from(p > 1) * 2)),
            p,
            Nearest,
        );
        for a in [&x, &y, &-x.clone(), &Float::neg_zero(p)] {
            for b in [
                &y,
                &-x.clone(),
                &Float::from_int_exp(&Int::from(13), -8, 117, Nearest),
                &Float::from_int_exp(&Int::ONE, -15000, 1, Nearest),
            ] {
                for m in [
                    Nearest,
                    TowardZero,
                    TowardPositive,
                    TowardNegative,
                    AwayFromZero,
                ] {
                    macro_rules! check {
                        ($op:ident,$into:ident,$assign:ident) => {{
                            let want = a.$op(b, p, m);
                            let flag = ws.$into(&mut out, a, b, m).unwrap();
                            assert_eq!((&out, flag), (&want.0, want.1));
                            assert_eq!(out.is_sign_negative(), want.0.is_sign_negative());
                            let mut z = a.clone();
                            assert_eq!(z.$assign(b, m).unwrap(), want.1);
                            assert_eq!(z.to_exact_string(), want.0.to_exact_string());
                        }};
                    }
                    check!(add_ternary, add_into, add_assign_round);
                    check!(sub_ternary, sub_into, sub_assign_round);
                    check!(mul_ternary, mul_into, mul_assign_round);
                    check!(hypot_ternary, hypot_into, hypot_assign_round);
                    let (expected, flag) = a.mul_ternary(a, p, m);
                    assert_eq!(ws.square_into(&mut out, a, m), Ok(flag));
                    assert_eq!(out, expected);
                    assert!(!out.is_sign_negative());
                    let mut squared = a.clone();
                    assert_eq!(squared.square_assign_round(m), Ok(flag));
                    assert_eq!(squared.to_exact_string(), expected.to_exact_string());
                    check!(div_ternary, div_into, div_assign_round);
                    let u = a.abs();
                    let flag = ws.sqrt_into(&mut out, &u, m).unwrap();
                    assert_eq!((out.clone(), flag), u.sqrt_ternary(p, m));
                    let mut z = u.clone();
                    assert_eq!(z.sqrt_assign_round(m).unwrap(), flag);
                    assert_eq!(z, out);
                    let mut z = a.clone();
                    let flag = z.fma_assign_round(b, &u, m).unwrap();
                    let (expected, direction) = a.fma_ternary(b, &u, p, m);
                    assert_eq!((&z, flag), (&expected, direction));
                    assert_eq!(ws.fma_into(&mut out, a, b, &u, m), Ok(direction));
                    assert_eq!(out, expected);
                    assert_eq!(out.is_sign_negative(), expected.is_sign_negative());
                }
            }
        }
    }
    ws.release();
}
#[test]
fn failed_writes_preserve_output() {
    let x = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let mut out = Float::from_f64(1., 1, Nearest);
    let mut ws = FloatScratch::new();
    assert_eq!(ws.mul_into(&mut out, &x, &x, Nearest), Err(Error::Overflow));
    assert_eq!(
        ws.div_into(&mut out, &x, &Float::zero(53), Nearest),
        Err(Error::DivisionByZero)
    );
    assert_eq!(
        ws.sqrt_into(&mut out, &x.neg(), Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        ws.fma_into(&mut out, &x, &x, &x, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        ws.fma_into(&mut out, &x, &Float::nan(1), &x, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(ws.square_into(&mut out, &x, Nearest), Err(Error::Overflow));
    assert_eq!(
        ws.square_into(&mut out, &Float::nan(11), Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        ws.hypot_into(&mut out, &x, &x, TowardPositive),
        Err(Error::Overflow)
    );
    assert_eq!(
        ws.hypot_into(&mut out, &x, &Float::infinity(11), Nearest),
        Err(Error::Domain)
    );
    assert_eq!(out.to_f64(), 1.);
    let mut a = x.clone();
    assert_eq!(a.add_assign_round(&x, Nearest), Err(Error::Overflow));
    assert_eq!(a, x);
    assert_eq!(a.square_assign_round(Nearest), Err(Error::Overflow));
    assert_eq!(a, x);
    assert_eq!(
        a.hypot_assign_round(&x, TowardPositive),
        Err(Error::Overflow)
    );
    assert_eq!(a, x);
}

#[test]
fn in_place_precision_matches_borrowed_rounding() {
    for p in [2, 53, 64, 65, 128, 257, 1024] {
        let ones = Int::ONE.mul_2k(p).sub(&Int::ONE);
        let x = Float::from_int_exp(&ones, -19, p, Nearest);
        for original in [&x, &-x.clone(), &Float::neg_zero(p)] {
            for bits in [0, 1, 2, 53, 64, 65, p - 1, p, p + 1] {
                for mode in [
                    Nearest,
                    TowardZero,
                    TowardPositive,
                    TowardNegative,
                    AwayFromZero,
                ] {
                    let (expected, flag) = original.round_ternary(bits, mode);
                    let mut value = original.clone();
                    assert_eq!(value.round_assign(bits, mode), Ok(flag));
                    assert_eq!(value.to_exact_string(), expected.to_exact_string());
                }
            }
        }
    }
}

#[test]
fn in_place_precision_preserves_input_on_failure() {
    let mut x = Float::from_int_exp(&Int::from(7), i64::MAX - 1, 3, Nearest);
    let before = x.to_exact_string();
    assert_eq!(x.round_assign(2, Nearest), Err(Error::Overflow));
    assert_eq!(x.to_exact_string(), before);
    let expected = x.round_ternary(2, TowardZero);
    assert_eq!(x.round_assign(2, TowardZero), Ok(expected.1));
    assert_eq!(x, expected.0);
    let mut y = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let before = y.to_exact_string();
    assert_eq!(y.round_assign(2, Nearest), Err(Error::Overflow));
    assert_eq!(y.to_exact_string(), before);
}

#[test]
fn roots_reuse_storage_across_limb_boundaries() {
    let mut scratch = FloatScratch::new();
    let mut out = Float::zero(129);
    for p in [127, 128, 512, 1025, 6144, 6145, 64, 53, 1] {
        out.round_assign(p, Nearest).unwrap();
        for bits in [p, 2 * p, 2 * p + 11] {
            let a = Int::ONE.mul_2k(bits).sub(&Int::ONE);
            for scale in [-101, 42] {
                let x = Float::from_int_exp(&a, scale, bits, Nearest);
                for mode in [Nearest, TowardPositive, TowardNegative] {
                    let (want, flag) = x.sqrt_ternary(p, mode);
                    assert_eq!(scratch.sqrt_into(&mut out, &x, mode), Ok(flag));
                    assert_eq!(out, want);
                }
            }
        }
    }
}

#[test]
fn fused_workspace_aligns_wide_exponents_and_preserves_zero_signs() {
    use core::cmp::Ordering::{Equal, Less};
    let two = |e| Float::from_int_exp(&Int::ONE, e, 1, Nearest);
    let huge = two(i64::MAX);
    let tiny = two(i64::MIN);
    let mut ws = FloatScratch::new();
    let mut out = Float::zero(1);
    // Unrepresentable intermediate exponents, representable final values.
    assert_eq!(
        ws.fma_into(&mut out, &huge, &two(1), &huge.neg(), Nearest),
        Ok(Equal)
    );
    assert_eq!(out, huge);
    assert_eq!(
        ws.fma_into(&mut out, &tiny, &tiny, &huge, TowardZero),
        Ok(Less)
    );
    assert_eq!(out, huge);
    for m in [
        Nearest,
        TowardPositive,
        TowardNegative,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(
            ws.fma_into(&mut out, &two(3), &two(-3), &two(0).neg(), m),
            Ok(Equal)
        );
        assert!(out.is_zero());
        assert_eq!(out.is_sign_negative(), m == TowardNegative);
        assert_eq!(
            ws.fma_into(
                &mut out,
                &Float::neg_zero(7),
                &two(0),
                &Float::neg_zero(2),
                m
            ),
            Ok(Equal)
        );
        assert!(out.is_zero() && out.is_sign_negative());
    }
}

#[test]
fn workspace_hypot_keeps_wide_scales_and_signed_axes() {
    use core::cmp::Ordering::{Equal, Greater, Less};
    let mut ws = FloatScratch::new();
    let mut out = Float::zero(1);
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    assert_eq!(ws.hypot_into(&mut out, &huge, &tiny, Nearest), Ok(Less));
    assert_eq!(out, huge);
    assert_eq!(
        ws.hypot_into(&mut out, &tiny, &tiny, TowardPositive),
        Ok(Greater)
    );
    assert_eq!(out, tiny.next_up());
    let z = Float::neg_zero(4);
    assert_eq!(ws.hypot_into(&mut out, &z, &z, TowardNegative), Ok(Equal));
    assert!(out.is_zero() && !out.is_sign_negative());
    // A short result and much wider inputs exercise the shifted
    // integer-root fallback, including exact and inexact squares.
    for p in [3, 64, 127, 257] {
        out.round_assign(p, Nearest).unwrap();
        let a = Float::from_f64(-3., 1024, Nearest);
        let b = Float::from_f64(4., 1024, Nearest);
        assert_eq!(ws.hypot_into(&mut out, &a, &b, Nearest), Ok(Equal));
        let five = Float::from_f64(5., p, Nearest);
        assert_eq!(out, five);
        assert_eq!(
            ws.hypot_into(&mut out, &a, &b.next_up(), TowardPositive),
            Ok(Greater)
        );
        assert_eq!(out, five.next_up());
    }
}

#[test]
fn reductions_reuse_one_workspace_across_widths_and_signs() {
    let mut ws = FloatScratch::new();
    let mut out = Float::zero(17);
    for width in [53, 64, 65, 127, 128, 129, 512, 4096, 1] {
        let n = Int::ONE.mul_2k(width).sub(&Int::ONE);
        let big = n.mul_2k(193);
        // The outer pair cancels from both the sum and the dot product.
        // The remaining smaller terms test exact shifts and rounding.
        let terms = [big.clone(), n.neg(), Int::from(3), big.neg()];
        let weights = [n.clone(), n.clone(), Int::from(5), n.clone()];
        let sum = Int::from(3).sub(&n);
        let dot = Int::from(15).sub(&n.square());
        let squares = big.square().mul_2k(1).add(&n.square()).add(&Int::from(9));
        let exact = Float::from_int(&squares, 2 * width + 400, Nearest);
        let xs = terms.map(|x| Float::from_int(&x, width.max(3), Nearest));
        let ys = weights.map(|y| Float::from_int(&y, width.max(3), Nearest));
        for p in [1, 2, 53, 64, 65, width, width + 129] {
            out.round_assign(p, Nearest).unwrap();
            for mode in [
                Nearest,
                TowardNegative,
                TowardPositive,
                TowardZero,
                AwayFromZero,
            ] {
                let expected = Float::from_int_ternary(&sum, p, mode);
                assert_eq!(ws.sum_into(&mut out, &xs, mode), Ok(expected.1));
                assert_eq!(out, expected.0);
                let expected = Float::from_int_ternary(&dot, p, mode);
                assert_eq!(ws.dot_into(&mut out, &xs, &ys, mode), Ok(expected.1));
                assert_eq!(out, expected.0);
                let expected = exact.sqrt_ternary(p, mode);
                assert_eq!(ws.norm_into(&mut out, &xs, mode), Ok(expected.1));
                assert_eq!(out, expected.0);
                assert_eq!(out.precision(), p);
            }
        }
        ws.release();
    }
}

#[test]
fn reductions_preserve_signed_zeros_and_round_across_gaps() {
    use core::cmp::Ordering::{Equal, Greater, Less};
    let mut ws = FloatScratch::new();
    let mut out = Float::zero(1);
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let one = Float::from_int(&Int::ONE, 1, Nearest);
    let xs = [huge.clone(), tiny.clone(), huge.neg()];
    let ys = [huge.clone(), one.clone(), huge.clone()];
    assert_eq!(ws.sum_into(&mut out, &xs, Nearest), Ok(Equal));
    assert_eq!(out, tiny);
    assert_eq!(ws.dot_into(&mut out, &xs, &ys, Nearest), Ok(Equal));
    assert_eq!(out, tiny);
    let z = [Float::neg_zero(53), Float::neg_zero(1)];
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(ws.sum_into(&mut out, &z, mode), Ok(Equal));
        assert!(out.is_zero() && out.is_sign_negative());
        assert_eq!(ws.dot_into(&mut out, &z, &ys[..2], mode), Ok(Equal));
        assert!(out.is_zero() && out.is_sign_negative());
        assert_eq!(ws.norm_into(&mut out, &z, mode), Ok(Equal));
        assert!(out.is_zero() && !out.is_sign_negative());
        assert_eq!(ws.sum_into(&mut out, &[], mode), Ok(Equal));
        assert!(out.is_zero() && !out.is_sign_negative());
        assert_eq!(ws.dot_into(&mut out, &[], &[], mode), Ok(Equal));
        assert!(out.is_zero() && !out.is_sign_negative());
        assert_eq!(ws.norm_into(&mut out, &[], mode), Ok(Equal));
        assert!(out.is_zero() && !out.is_sign_negative());
        for scale in [one.clone(), huge.clone()] {
            let pair = [scale.clone(), scale.neg()];
            assert_eq!(ws.sum_into(&mut out, &pair, mode), Ok(Equal));
            assert!(out.is_zero());
            assert_eq!(out.is_sign_negative(), mode == TowardNegative);
            assert_eq!(
                ws.dot_into(&mut out, &pair, &[huge.clone(), huge.clone()], mode),
                Ok(Equal)
            );
            assert!(out.is_zero());
            assert_eq!(out.is_sign_negative(), mode == TowardNegative);
        }
    }
    out.round_assign(2, Nearest).unwrap();
    let v = [
        Float::from_int(&Int::from(3), 2, Nearest),
        Float::from_int(&Int::from(-4), 2, Nearest),
        tiny,
    ];
    // 5 is a midpoint at p = 2. Even the tiniest nonzero square
    // makes the rounding direction change.
    assert_eq!(ws.norm_into(&mut out, &v[..2], Nearest), Ok(Less));
    assert_eq!(out.to_f64(), 4.);
    assert_eq!(ws.norm_into(&mut out, &v, Nearest), Ok(Greater));
    assert_eq!(out.to_f64(), 6.);
}

#[test]
fn failed_reductions_leave_destination_and_workspace_usable() {
    use core::cmp::Ordering::Equal;
    let mut ws = FloatScratch::new();
    let mut out = Float::neg_zero(1);
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let invalid = [huge.clone(), tiny.clone(), Float::infinity(1)];
    let xs = [huge.clone(), huge.clone()];
    assert_eq!(ws.sum_into(&mut out, &invalid, Nearest), Err(Error::Domain));
    assert_eq!(
        ws.dot_into(&mut out, &xs, &xs[..1], Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        ws.dot_into(&mut out, &invalid, &invalid, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        ws.norm_into(&mut out, &invalid, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(ws.sum_into(&mut out, &xs, Nearest), Err(Error::Overflow));
    assert_eq!(
        ws.dot_into(&mut out, &xs, &xs, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        ws.norm_into(&mut out, &xs, TowardPositive),
        Err(Error::Overflow)
    );
    assert!(out.is_zero() && out.is_sign_negative() && out.precision() == 1);
    assert_eq!(ws.norm_into(&mut out, &invalid[1..2], Nearest), Ok(Equal));
    assert_eq!(out, tiny);
    out = Float::neg_zero(2);
    assert_eq!(
        ws.sum_into(&mut out, &invalid[1..2], Nearest),
        Err(Error::Overflow)
    );
    assert!(out.is_zero() && out.is_sign_negative() && out.precision() == 2);
    assert_eq!(ws.sum_into(&mut out, &xs, Nearest), Ok(Equal));
    assert_eq!(
        out,
        Float::from_int_exp(&Int::from(2), i64::MAX, 2, Nearest)
    );
}

#[test]
fn products_at_every_short_precision_match_exact_integers() {
    let mut ws = FloatScratch::new();
    for p in 64..=513 {
        let top = Int::ONE.mul_2k(p - 1);
        let all = Int::ONE.mul_2k(p).sub(&Int::ONE);
        let odd = all.sub(&Int::from(2));
        let half = top.add(&Int::ONE.mul_2k(p - 2));
        let mut out = Float::zero(p);
        for (x, y) in [
            (&top, &top),
            (&top, &odd),
            (&half, &odd),
            (&half, &all),
            (&odd, &odd),
            (&all, &all),
        ] {
            let a = Float::from_int(x, p, Nearest);
            let b = Float::from_int(y, p, Nearest).neg();
            let exact = -(x * y);
            for m in [
                Nearest,
                TowardZero,
                TowardPositive,
                TowardNegative,
                AwayFromZero,
            ] {
                let expected = Float::from_int_ternary(&exact, p, m);
                let flag = ws.mul_into(&mut out, &a, &b, m).unwrap();
                assert_eq!((&out, flag), (&expected.0, expected.1), "p={p}");
                assert_eq!(a.mul_ternary(&b, p, m), expected, "p={p}");
            }
        }
    }
}
