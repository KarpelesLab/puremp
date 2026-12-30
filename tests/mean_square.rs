//! Directed arithmetic means and quadratic means across sparse exponents.
#![cfg(feature = "float")]
use puremp::{Error, Float as F, Int, Rational as Q, RoundingMode::*};

fn num(v: i64, e: i64) -> F {
    F::from_int_exp(&Int::from(v), e, 128, Nearest)
}

#[test]
fn rational_reference_all_modes() {
    let xs: Vec<_> = (0..25)
        .map(|i| num(i * 37 % 71 - 35, i * 53 % 239 - 113))
        .collect();
    let mut sum = Q::ZERO;
    let mut squares = Q::ZERO;
    for (i, x) in xs.iter().enumerate() {
        let r = x.to_rational().unwrap();
        sum = &sum + &r;
        squares = &squares + &(&r * &r);
        let n = Q::from(i as i64 + 1);
        let mean = &sum / &n;
        let power = &squares / &n;
        let a = &xs[..=i];
        for p in [1, 2, 7, 31, 53, 64, 65, 128, 256] {
            for mode in [
                Nearest,
                TowardZero,
                TowardPositive,
                TowardNegative,
                AwayFromZero,
            ] {
                assert_eq!(
                    F::checked_mean(a, p, mode).unwrap(),
                    F::from_rational(&mean, p, mode)
                );
                assert_eq!(
                    F::checked_mean_square(a, p, mode).unwrap(),
                    F::from_rational(&power, p, mode)
                );
                assert_eq!(
                    F::checked_root_mean_square(a, p, mode),
                    F::checked_sqrt_rational(&power, p, mode)
                );
            }
        }
    }
}

#[test]
fn distant_terms_break_mean_and_rms_ties() {
    let tiny = num(1, -100_000);
    for (low, expected) in [(tiny.neg(), 2), (num(0, 0), 2), (tiny.clone(), 3)] {
        let sample = [num(4, 0), num(7, -1), low];
        assert_eq!(
            F::checked_mean(&sample, 2, Nearest).unwrap(),
            num(expected, 0)
        );
        #[cfg(feature = "stats")]
        assert_eq!(puremp::stats::mean(&sample, 2).unwrap(), num(expected, 0));
        #[cfg(feature = "fft")]
        assert_eq!(
            puremp::resample_real(&sample, 1, 2).unwrap(),
            [num(expected, 0)]
        );
    }
    // sqrt((5² + t²) / 4) exceeds the midpoint 2.5 by less than 2^-200000.
    let x = [num(5, 0), num(0, 0), num(0, 0), tiny.clone()];
    assert_eq!(
        F::checked_root_mean_square(&x, 2, Nearest).unwrap(),
        num(3, 0)
    );
    // (3² + 1² + t²) / 4 is also just above that midpoint.
    let y = [num(3, 0), num(1, 0), num(0, 0), tiny];
    assert_eq!(F::checked_mean_square(&y, 2, Nearest).unwrap(), num(3, 0));
    #[cfg(feature = "stats")]
    {
        assert_eq!(puremp::stats::root_mean_square(&x, 2).unwrap(), num(3, 0));
        assert_eq!(puremp::stats::mean_square(&y, 2).unwrap(), num(3, 0));
    }
}

#[test]
fn exponent_extremes_and_invalid_samples() {
    for exp in [i64::MIN, i64::MAX] {
        let v = F::from_int_exp(&Int::ONE, exp, 1, Nearest);
        for n in [1, 2, 3, 8, 13] {
            let x = vec![v.clone(); n];
            assert_eq!(F::checked_mean(&x, 1, Nearest).unwrap(), v);
            assert_eq!(F::checked_root_mean_square(&x, 1, Nearest).unwrap(), v);
            assert_eq!(F::checked_mean_square(&x, 1, Nearest), Err(Error::Overflow));
        }
    }
    for x in [vec![], vec![F::nan(53)], vec![F::infinity(32)]] {
        assert_eq!(F::checked_mean(&x, 64, Nearest), Err(Error::Domain));
        assert_eq!(F::checked_mean_square(&x, 64, Nearest), Err(Error::Domain));
        assert_eq!(
            F::checked_root_mean_square(&x, 64, Nearest),
            Err(Error::Domain)
        );
    }
    let x = [F::neg_zero(17), F::neg_zero(64)];
    assert!(F::checked_mean(&x, 1, Nearest).unwrap().is_sign_negative());
    assert!(
        !F::checked_mean_square(&x, 1, Nearest)
            .unwrap()
            .is_sign_negative()
    );
    assert!(
        F::checked_mean(&[num(-1, 0), num(1, 0)], 1, TowardNegative)
            .unwrap()
            .is_sign_negative()
    );
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_merges_precede_normalization() {
    use puremp::parallel::with_threads;
    let mut x = vec![num(1, 0); 24_683];
    x[1] = num(1, 12000);
    x[8000] = num(1, -10000);
    x[17_000] = num(-1, 12000);
    for mode in [Nearest, TowardNegative, TowardPositive] {
        for threads in [1, 3, 6] {
            with_threads(threads, || {
                assert_eq!(
                    F::checked_mean_parallel(&x, 96, mode),
                    F::checked_mean(&x, 96, mode)
                );
                assert_eq!(
                    F::checked_mean_square_parallel(&x, 96, mode),
                    F::checked_mean_square(&x, 96, mode)
                );
                assert_eq!(
                    F::checked_root_mean_square_parallel(&x, 96, mode),
                    F::checked_root_mean_square(&x, 96, mode)
                );
            });
        }
    }
}
