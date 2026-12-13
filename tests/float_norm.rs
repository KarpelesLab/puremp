//! Single-rounding norms and weighted sums.
#![cfg(feature = "float")]
use core::cmp::Ordering::*;
use puremp::{Float, Int, RoundingMode::*};

#[test]
fn extreme_norms_and_exact_midpoints() {
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    let big = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    for mode in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        let xs = [big.clone(), tiny.clone()];
        assert_eq!(
            Float::norm_ternary(&xs, 96, mode),
            big.hypot_ternary(&tiny, 96, mode)
        );
        assert_eq!(
            Float::norm_ternary(&[tiny.neg()], 1, mode),
            (tiny.clone(), Equal)
        );
        assert_eq!(Float::norm_ternary(&[], 8, mode), (Float::zero(8), Equal));
    }
    let f = |x| Float::from_f64(x, 53, Nearest);
    let mut xs = vec![f(3.), f(-4.)];
    assert_eq!(Float::norm_ternary(&xs, 2, Nearest), (f(4.), Less));
    xs.push(tiny);
    assert_eq!(Float::norm_ternary(&xs, 2, Nearest), (f(6.), Greater));
    let weights = [f(4.), f(3.), f(0.)];
    assert!(
        Float::checked_weighted_sum(&xs, &weights, 2, Nearest)
            .unwrap()
            .is_zero()
    );
    assert!(Float::checked_weighted_sum(&xs, &weights[..2], 2, Nearest).is_err());
}

#[test]
fn exact_against_integer_sum_of_squares() {
    let ints: Vec<_> = (1..40)
        .map(|i| Int::from(i).mul_2k(13 * i as u64).sub(&Int::ONE))
        .collect();
    let xs: Vec<_> = ints
        .iter()
        .map(|n| Float::from_int(n, 520, Nearest))
        .collect();
    let total = ints.iter().fold(Int::ZERO, |s, n| s.add(&n.square()));
    let exact = Float::from_int(&total, 1050, Nearest);
    for p in [1, 2, 53, 64, 65, 128, 256, 513] {
        for mode in [
            Nearest,
            TowardZero,
            TowardNegative,
            TowardPositive,
            AwayFromZero,
        ] {
            assert_eq!(
                Float::norm_ternary(&xs, p, mode),
                exact.sqrt_ternary(p, mode)
            );
        }
    }
}
