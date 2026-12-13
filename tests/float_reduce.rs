//! Exact dyadic reduction, including carries and cancellation across empty limbs.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, Rational, RoundingMode::*};
fn f(n: i64, e: i64) -> Float {
    Float::from_int_exp(&Int::from(n), e, 64, Nearest)
}
#[test]
fn sparse_reductions_match_rational_oracle() {
    let xs: Vec<_> = (0..40)
        .map(|i| f((i * 18789 % 1777) - 889, i * 137 % 777 - 389))
        .collect();
    let ys: Vec<_> = (0..40)
        .map(|i| f((i * 451 % 1453) - 726, i * 79 % 1111 - 512))
        .collect();
    let mut sum = Rational::ZERO;
    let mut dot = Rational::ZERO;
    for (i, (x, y)) in xs.iter().zip(&ys).enumerate() {
        let r = x.to_rational().unwrap();
        sum = sum.add(&r);
        dot = dot.add(&r.mul(&y.to_rational().unwrap()));
        for mode in [
            Nearest,
            TowardPositive,
            TowardNegative,
            TowardZero,
            AwayFromZero,
        ] {
            for p in [1, 2, 53, 64, 65, 128, 191, 777] {
                let a = &xs[..=i];
                let b = &ys[..=i];
                assert_eq!(
                    Float::sum_ternary(a, p, mode),
                    Float::from_rational_ternary(&sum, p, mode)
                );
                assert_eq!(
                    Float::dot_ternary(a, b, p, mode),
                    Float::from_rational_ternary(&dot, p, mode)
                );
            }
        }
    }
}
#[test]
fn enormous_gaps_and_products() {
    let x = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let t = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let one = f(1, 0);
    assert_eq!(
        Float::sum(&[x.clone(), t.clone(), -x.clone()], 1, Nearest),
        t
    );
    assert_eq!(
        Float::sum(&[one.clone(), -t.clone()], 64, TowardNegative),
        one.next_down()
    );
    assert_eq!(
        Float::sum(&[-one.clone(), t.clone()], 64, TowardPositive),
        -one.next_down()
    );
    assert_eq!(
        Float::dot(
            &[x.clone(), one.clone(), -x.clone()],
            &[x.clone(), one.clone(), x.clone()],
            64,
            Nearest
        ),
        one
    );
    assert_eq!(
        Float::checked_dot(
            core::slice::from_ref(&x),
            core::slice::from_ref(&x),
            1,
            Nearest
        ),
        Err(Error::Overflow)
    );
    assert_eq!(
        Float::sum(&[f(1, 0), f(1, -53), t], 53, Nearest),
        one.round(53, Nearest).next_up()
    );
}
#[test]
fn zeros_and_special_values() {
    let z = Float::zero(12);
    let n = Float::neg_zero(12);
    let inf = Float::infinity(12);
    assert!(!Float::sum(&[], 12, TowardNegative).is_sign_negative());
    assert!(Float::sum(&[n.clone(), n.clone()], 12, Nearest).is_sign_negative());
    assert!(Float::sum(&[n, z.clone()], 12, TowardNegative).is_sign_negative());
    assert!(Float::sum(&[inf.clone(), -inf.clone()], 12, Nearest).is_nan());
    assert!(Float::dot(&[z], core::slice::from_ref(&inf), 12, Nearest).is_nan());
    assert_eq!(Float::checked_sum(&[inf], 12, Nearest), Err(Error::Domain));
    assert_eq!(
        Float::checked_dot(&[], &[f(1, 0)], 12, Nearest),
        Err(Error::Domain)
    );
}
