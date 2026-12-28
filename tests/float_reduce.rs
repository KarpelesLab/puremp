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

#[test]
fn products_across_limb_boundaries() {
    // Exercise the direct one- and two-word products, carry chains,
    // reused workspace and both directions of dense-window growth.
    let words = |i: usize| {
        let width = [1, 53, 64, 65, 127, 128, 129, 255, 512][i % 9];
        let exp = [0, 1, -63, 65, -355, 777, -1879, 281, 31][(i / 3) % 9];
        let n = Int::ONE.mul_2k(width).sub(&Int::ONE);
        Float::from_int_exp(&n, exp, width, Nearest)
    };
    for block in 0..9 {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut dot = Rational::ZERO;
        let mut sum = Rational::ZERO;
        for i in 0..19 {
            let x = words(i + block);
            let y = words(2 * i + block);
            let x = if (i + block) % 2 == 1 { -x } else { x };
            let r = x.to_rational().unwrap();
            dot = dot.add(&r.mul(&y.to_rational().unwrap()));
            sum = sum.add(&r);
            xs.push(x);
            ys.push(y);
        }
        for m in [
            Nearest,
            TowardZero,
            TowardNegative,
            TowardPositive,
            AwayFromZero,
        ] {
            for p in [1, 53, 128, 129, 300, 4096] {
                assert_eq!(
                    Float::dot_ternary(&xs, &ys, p, m),
                    Float::from_rational_ternary(&dot, p, m)
                );
                assert_eq!(
                    Float::sum_ternary(&xs, p, m),
                    Float::from_rational_ternary(&sum, p, m)
                );
            }
        }
    }
}

#[test]
fn negative_low_limbs_and_cancellation() {
    let x = Float::from_int_exp(&Int::ONE, -128, 1, Nearest);
    let lo = Float::from_int_exp(&Int::ONE, -129, 1, Nearest);
    let high = Float::from_int_exp(&Int::ONE, 1_000_000, 1, Nearest);
    // Two negative low words carry into the next word.
    assert_eq!(
        Float::sum(&[-lo.clone(), -lo.clone()], 1, Nearest),
        -x.clone()
    );
    for gap in [x.clone(), high] {
        let xs = [lo.clone(), gap.clone(), -lo.clone(), -gap];
        assert!(Float::sum(&xs, 64, TowardNegative).is_zero());
        assert!(Float::sum(&xs, 64, TowardNegative).is_sign_negative());
        assert!(!Float::sum(&xs, 64, Nearest).is_sign_negative());
    }
}

#[cfg(feature = "matrix")]
#[test]
fn borrowed_matrix_columns_preserve_cancellation_and_zero_signs() {
    use puremp::Matrix;
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let one = f(1, 0);
    let z = Float::neg_zero(1);
    let a = Matrix::new(
        2,
        3,
        vec![
            huge.clone(),
            one.clone(),
            huge.neg(),
            z.clone(),
            z.clone(),
            z,
        ],
    );
    // Enough output columns to split inside a row when parallelism is
    // enabled. Alternating columns cancel exactly or leave just one.
    let n = 769;
    let mut b = Matrix::filled(huge.clone(), 3, n);
    for j in 0..n {
        b.set(
            1,
            j,
            if j % 2 == 0 {
                one.clone()
            } else {
                Float::zero(37)
            },
        );
    }
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let check = |result: Matrix<Float>| {
            for j in 0..n {
                let v = result.get(0, j);
                assert_eq!(v.precision(), 64);
                if j % 2 == 0 {
                    assert_eq!(v, &one);
                } else {
                    assert!(v.is_zero());
                    assert_eq!(v.is_sign_negative(), mode == TowardNegative);
                }
                let v = result.get(1, j);
                assert!(v.is_zero() && v.is_sign_negative());
            }
        };
        check(a.checked_mul(&b, 64, mode).unwrap());
        #[cfg(feature = "parallel")]
        check(puremp::parallel::with_threads(3, || a.checked_mul_parallel(&b, 64, mode)).unwrap());
    }
    b.set(2, n - 1, one);
    assert_eq!(a.checked_mul(&b, 64, Nearest), Err(Error::Overflow));
    #[cfg(feature = "parallel")]
    assert_eq!(
        a.checked_mul_parallel(&b, 64, Nearest),
        Err(Error::Overflow)
    );
}
