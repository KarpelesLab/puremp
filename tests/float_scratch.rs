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
                    check!(div_ternary, div_into, div_assign_round);
                    let u = a.abs();
                    let flag = ws.sqrt_into(&mut out, &u, m).unwrap();
                    assert_eq!((out.clone(), flag), u.sqrt_ternary(p, m));
                    let mut z = u.clone();
                    assert_eq!(z.sqrt_assign_round(m).unwrap(), flag);
                    assert_eq!(z, out);
                    let mut z = a.clone();
                    let flag = z.fma_assign_round(b, &u, m).unwrap();
                    assert_eq!((z, flag), a.fma_ternary(b, &u, p, m));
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
    assert_eq!(out.to_f64(), 1.);
    let mut a = x.clone();
    assert_eq!(a.add_assign_round(&x, Nearest), Err(Error::Overflow));
    assert_eq!(a, x);
}
