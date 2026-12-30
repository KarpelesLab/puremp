//! Both outputs and both rounding directions of a shared sum and difference.
#![cfg(feature = "float")]

use puremp::{Error, Float as F, FloatScratch, Int, RoundingMode::*};

#[test]
fn equal_widths_ties_and_cancellation() {
    let mut scratch = FloatScratch::new();
    for p in [
        1, 2, 31, 53, 63, 64, 65, 90, 127, 128, 129, 173, 192, 255, 256, 302, 320, 381, 394, 448,
        511, 512, 513, 1024, 1088, 1536, 2048, 2049, 4096,
    ] {
        let top = Int::ONE.mul_2k(p - 1);
        let all = Int::ONE.mul_2k(p).sub(&Int::ONE);
        let x = F::from_int(&all, p, Nearest);
        let mut sum = F::zero(p);
        let mut diff = F::zero(p);
        for gap in [0, 1, 2, 31, 62, 63, 64, 65, 513, 50_000] {
            for base in [&top, &all, &all.sub(&Int::ONE)] {
                let y = F::from_int_exp(base, -gap, p, Nearest);
                let neg = x.neg();
                for (a, b) in [(&x, &y), (&neg, &y), (&y, &x), (&y, &neg), (&neg, &y.neg())] {
                    for mode in [
                        Nearest,
                        TowardZero,
                        TowardNegative,
                        TowardPositive,
                        AwayFromZero,
                    ] {
                        let (s, sf) = a.add_ternary(b, p, mode);
                        let (d, df) = a.sub_ternary(b, p, mode);
                        let flags = scratch
                            .add_sub_into(&mut sum, &mut diff, a, b, mode)
                            .unwrap();
                        assert_eq!((&sum, &diff, flags), (&s, &d, (sf, df)));
                        assert_eq!(sum.is_sign_negative(), s.is_sign_negative());
                        assert_eq!(diff.is_sign_negative(), d.is_sign_negative());
                        assert_eq!(a.checked_add_sub(b, p, mode).unwrap(), (s, d));
                    }
                }
            }
        }
    }
}

#[test]
fn mixed_precisions_and_zero_signs() {
    let mut ws = FloatScratch::new();
    let mut s = F::zero(2);
    let mut d = F::zero(5);
    let x = F::from_f64(1.5, 12, Nearest);
    let y = F::from_f64(0.25, 80, Nearest);
    ws.add_sub_into(&mut s, &mut d, &x, &y, Nearest).unwrap();
    assert_eq!(s, F::from_f64(2., 2, Nearest));
    assert_eq!(d, F::from_f64(1.25, 5, Nearest));
    for a in [F::zero(12), F::neg_zero(12)] {
        for b in [F::zero(12), F::neg_zero(12)] {
            for mode in [Nearest, TowardNegative] {
                let (s, d) = a.checked_add_sub(&b, 12, mode).unwrap();
                assert_eq!(s.is_sign_negative(), a.add(&b, 12, mode).is_sign_negative());
                assert_eq!(d.is_sign_negative(), a.sub(&b, 12, mode).is_sign_negative());
            }
        }
    }
}

#[test]
fn either_error_preserves_both_destinations() {
    let mut ws = FloatScratch::new();
    let mut s = F::from_f64(7., 64, Nearest);
    let mut d = F::from_f64(-9., 64, Nearest);
    let before = (s.clone(), d.clone());
    let huge = F::from_int_exp(&Int::ONE.mul_2k(63), i64::MAX, 64, Nearest);
    for (bad, err) in [
        (F::infinity(64), Error::Domain),
        (huge.clone(), Error::Overflow),
        (huge.neg(), Error::Overflow),
    ] {
        assert_eq!(
            ws.add_sub_into(&mut s, &mut d, &huge, &bad, Nearest),
            Err(err)
        );
        assert_eq!((&s, &d), (&before.0, &before.1));
        assert_eq!(huge.checked_add_sub(&bad, 64, Nearest), Err(err));
    }
    ws.add_sub_into(&mut s, &mut d, &before.0, &before.1, Nearest)
        .unwrap();
    assert_eq!(s, F::from_f64(-2., 64, Nearest));
    assert_eq!(d, F::from_f64(16., 64, Nearest));
}
