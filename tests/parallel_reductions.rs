//! Exact cancellation across chunk boundaries, signed zeros and directed rounding.
#![cfg(all(feature = "float", feature = "parallel"))]
use puremp::{Error, Float as F, Int, RoundingMode::*, parallel::with_threads};

#[test]
fn exact_reductions() {
    let big = F::from_int_exp(&Int::ONE, 1_000_000, 96, Nearest);
    let one = F::from_f64(1., 96, Nearest);
    let mut x = vec![F::zero(128); 16641];
    let mut y = vec![one.clone(); x.len()];
    x[0] = big.clone();
    x[10000] = big.neg();
    x[8311] = one.clone();
    x[101] = F::from_int_exp(&Int::ONE, -300, 80, Nearest);
    y[8311] = F::from_f64(1.125, 120, Nearest);
    for n in [1, 2, 5] {
        with_threads(n, || {
            for m in [
                Nearest,
                TowardPositive,
                TowardNegative,
                TowardZero,
                AwayFromZero,
            ] {
                assert_eq!(F::sum_parallel(&x, 50, m), F::sum(&x, 50, m));
                assert_eq!(F::dot_parallel(&x, &y, 2, m), F::dot(&x, &y, 2, m));
                assert_eq!(
                    F::checked_weighted_sum_parallel(&x, &y, 2, m),
                    F::checked_dot(&x, &y, 2, m)
                );
                assert_eq!(F::norm_parallel(&x, 80, m), F::norm(&x, 80, m));
            }
        });
    }
    x.fill(F::neg_zero(8));
    assert!(F::sum_parallel(&x, 80, Nearest).is_sign_negative());
    x[0] = F::zero(8);
    assert!(!F::sum_parallel(&x, 80, Nearest).is_sign_negative());
    assert!(F::sum_parallel(&x, 80, TowardNegative).is_sign_negative());
    assert_eq!(
        F::checked_dot_parallel(&x, &y[..1], 80, Nearest),
        Err(Error::Domain)
    );
    x[15000] = F::from_f64(f64::INFINITY, 54, Nearest);
    assert_eq!(F::checked_sum_parallel(&x, 8, Nearest), Err(Error::Domain));
    assert!(F::sum_parallel(&x, 8, Nearest).is_infinite());
    x[0] = F::nan(8);
    assert!(F::dot_parallel(&x, &y, 8, Nearest).is_nan());
    assert!(F::norm_parallel(&x, 8, Nearest).is_infinite());
    assert_eq!(F::sum_parallel(&[], 8, Nearest), F::zero(8));
}

#[test]
fn directed_logsumexp() {
    let xs: Vec<_> = (0..127)
        .map(|i| F::from_f64(2000. + (i % 31) as f64, 80, Nearest))
        .collect();
    with_threads(3, || {
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            assert_eq!(
                F::checked_logsumexp_parallel(&xs, 100, m).unwrap(),
                F::logsumexp(&xs, 100, m)
            );
        }
    });
    assert_eq!(
        F::checked_logsumexp_parallel(&[], 32, Nearest),
        Err(Error::Domain)
    );
    assert!(F::logsumexp_parallel(&[], 32, Nearest).is_infinite());
}

#[test]
fn logsumexp_with_sparse_exponents_and_ties() {
    let mut xs = vec![F::zero(130); 193];
    let epsilon = F::from_int_exp(&Int::ONE, -250, 130, Nearest);
    for (i, x) in xs.iter_mut().enumerate() {
        *x = match i % 4 {
            0 => F::zero(130),
            1 => F::from_f64(-12500. - i as f64, 130, Nearest),
            2 => F::from_f64(-1., 130, Nearest).add(&epsilon, 300, Nearest),
            _ => F::from_f64(-2.375, 130, Nearest),
        };
    }
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let expected = F::checked_logsumexp(&xs, 256, m).unwrap().round(80, m);
        for threads in [1, 2, 7] {
            with_threads(threads, || {
                assert_eq!(
                    F::checked_logsumexp_parallel(&xs, 80, m),
                    Ok(expected.clone())
                );
            });
        }
    }
}
