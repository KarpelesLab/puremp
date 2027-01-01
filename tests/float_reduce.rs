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
fn dense_and_padded_products_keep_all_words() {
    // Cancel a full-width product against a differently padded copy.
    // Each prefix exercises the carry chain, exact zero or a tiny residual.
    for limbs in 3..=9 {
        for bits in [64 * limbs - 63, 64 * limbs] {
            let a = Int::ONE.mul_2k(bits).sub(&Int::ONE);
            let b = Int::ONE.mul_2k(bits - 1).add_u64(7);
            let xs = [
                Float::from_int_exp(&a, 31, bits, Nearest),
                -Float::from_int_exp(&a, 31, bits + 192, Nearest),
                Float::from_int_exp(&b, -9973, bits + 64, Nearest),
            ];
            let ys = [
                Float::from_int_exp(&a, -19, bits, Nearest),
                Float::from_int_exp(&a, -19, bits + 128, Nearest),
                -Float::from_int_exp(&a, 89, bits, Nearest),
            ];
            let mut exact = Rational::ZERO;
            for (i, (x, y)) in xs.iter().zip(&ys).enumerate() {
                exact += x.to_rational().unwrap() * y.to_rational().unwrap();
                for mode in [
                    Nearest,
                    TowardPositive,
                    TowardNegative,
                    TowardZero,
                    AwayFromZero,
                ] {
                    for p in [1, 53, bits, 2 * bits] {
                        let got = Float::dot_ternary(&xs[..=i], &ys[..=i], p, mode);
                        assert_eq!(got, Float::from_rational_ternary(&exact, p, mode));
                        if i == 1 {
                            assert!(got.0.is_zero());
                            assert_eq!(got.0.is_sign_negative(), mode == TowardNegative);
                        }
                    }
                }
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

#[test]
fn interpolation_matches_exact_fractions() {
    for i in 0..32 {
        let a = f(i * 41 - 317, i * 53 % 389 - 201);
        let b = f(839 - i * 79, i * 17 % 257 - 119);
        let r = a.to_rational().unwrap();
        let d = b.to_rational().unwrap().sub(&r);
        for t in [f(0, 0), f(1, 0), f(1, -1), f(i - 8, -4), f(-9, -415)] {
            let expected = r.add(&d.mul(&t.to_rational().unwrap()));
            for m in [
                Nearest,
                TowardPositive,
                TowardNegative,
                TowardZero,
                AwayFromZero,
            ] {
                for p in [1, 3, 53, 65, 192] {
                    let got = a.checked_lerp(&b, &t, p, m).unwrap();
                    assert_eq!(got.precision(), p);
                    assert_eq!(got, Float::from_rational(&expected, p, m));
                }
            }
        }
    }
}

#[test]
fn interpolation_extreme_exponents_and_zero_signs() {
    let hi = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let lo = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let z = Float::zero(1);
    let n = Float::neg_zero(1);
    assert_eq!(hi.checked_midpoint(&hi, 1, Nearest).unwrap(), hi);
    assert_eq!(hi.checked_lerp(&hi, &hi, 1, Nearest).unwrap(), hi);
    assert_eq!(hi.checked_midpoint(&lo, 1, TowardPositive).unwrap(), hi);
    assert_eq!(lo.checked_midpoint(&z, 1, Nearest), Err(Error::Overflow));
    assert_eq!(hi.checked_lerp(&z, &hi, 1, Nearest), Err(Error::Overflow));
    assert!(
        n.checked_lerp(&z, &n, 1, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert!(
        z.checked_lerp(&n, &f(1, 0), 1, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert!(
        n.checked_lerp(&n, &f(3, -2), 1, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert!(
        hi.checked_midpoint(&(-hi.clone()), 1, TowardNegative)
            .unwrap()
            .is_sign_negative()
    );
    for bad in [Float::nan(3), Float::infinity(3), Float::neg_infinity(3)] {
        assert_eq!(hi.checked_lerp(&bad, &z, 3, Nearest), Err(Error::Domain));
        assert_eq!(hi.checked_lerp(&lo, &bad, 3, Nearest), Err(Error::Domain));
        assert_eq!(bad.checked_midpoint(&lo, 3, Nearest), Err(Error::Domain));
    }
}

#[test]
fn empty_low_limbs_and_mixed_word_products_preserve_scale() {
    let x = Float::from_int_exp(&Int::ONE.mul_2k(74).add_u64(5), -120, 8192, Nearest);
    let y = Float::from_int_exp(&Int::from(-7), 65, 4096, Nearest);
    let z = Float::from_int_exp(&Int::ONE.mul_2k(140).add_u64(3), -84, 2048, Nearest);
    let xs = [x.clone(), y.clone(), x.clone(), z.clone(), z.clone()];
    let ys = [y.clone(), x.clone(), x.clone(), y.clone(), z.clone()];
    let dot = xs.iter().zip(&ys).fold(Rational::ZERO, |acc, (a, b)| {
        acc + a.to_rational().unwrap() * b.to_rational().unwrap()
    });
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        for p in [1, 63, 128, 191, 768] {
            assert_eq!(
                Float::checked_dot(&xs, &ys, p, mode).unwrap(),
                Float::from_rational(&dot, p, mode)
            );
        }
    }
}

#[test]
fn single_word_products_propagate_multiply_and_shift_carries() {
    let word = Float::from_int(&Int::from_u64(u64::MAX), 64, Nearest);
    for p in [129, 191, 193, 512, 1024, 1088, 4096, 16384] {
        let all = Int::ONE.mul_2k(p).sub_u64(1);
        let wide = Float::from_int(&all, p, Nearest);
        for shift in [0, 1, 31, 63, 64, 65] {
            let x = wide.ldexp(shift);
            let y = x.neg().next_up();
            let a = [x, y, word.clone()];
            let b = [word.clone(), word.clone(), wide.ldexp(-8193)];
            let exact = a.iter().zip(&b).fold(Rational::ZERO, |sum, (x, y)| {
                sum + x.to_rational().unwrap() * y.to_rational().unwrap()
            });
            for mode in [
                Nearest,
                TowardNegative,
                TowardPositive,
                TowardZero,
                AwayFromZero,
            ] {
                for bits in [1, 53, p + 1] {
                    let r = Float::from_rational_ternary(&exact, bits, mode);
                    assert_eq!(Float::dot_ternary(&a, &b, bits, mode), r);
                    assert_eq!(Float::dot_ternary(&b, &a, bits, mode), r);
                }
            }
        }
    }
}
