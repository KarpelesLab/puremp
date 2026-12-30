//! Regression and moments against exact rational sums and wide-exponent cases.
#![cfg(feature = "stats")]
use puremp::{Error, Float, Int, Rational, RoundingMode::Nearest, stats::*};

fn f(i: i64, p: u64) -> Float {
    Float::from_int(&Int::from(i), p, Nearest)
}

#[test]
fn rational_moments_include_low_bits_of_large_offsets() {
    for shift in [0, 53, 127, 260, 1001] {
        let values = |v: &[i64], sign| -> Vec<_> {
            v.iter()
                .enumerate()
                .map(|(i, &a)| {
                    let z = Int::from(sign).mul_2k(shift).add(&Int::from(a));
                    Float::from_int_exp(&z, -7, shift + 16 + (i % 5) as u64, Nearest)
                })
                .collect()
        };
        let xs = values(&[-2, 3, 0, -5, 11, 7, 11], -1);
        let ys = values(&[7, -4, 0, 10, -2, 9, -11], 1);
        let n = Rational::from(7);
        let total = |xs: &[Float]| {
            xs.iter()
                .fold(Rational::ZERO, |s, x| s + x.to_rational().unwrap())
        };
        let mx = &total(&xs) / &n;
        let my = &total(&ys) / &n;
        let inner = |xs: &[Float], ys: &[Float], a: &Rational, b: &Rational| {
            xs.iter().zip(ys).fold(Rational::ZERO, |s, (x, y)| {
                s + (&x.to_rational().unwrap() - a) * (&y.to_rational().unwrap() - b)
            })
        };
        let xx = inner(&xs, &xs, &mx, &mx);
        let xy = inner(&xs, &ys, &mx, &my);
        let yy = inner(&ys, &ys, &my, &my);
        let slope = &xy / &xx;
        for p in [1, 7, 53, 127, 256] {
            let round = |r: &Rational| Float::from_rational(r, p, Nearest);
            assert_eq!(mean(&xs, p).unwrap(), round(&mx));
            assert_eq!(variance(&xs, p).unwrap(), round(&(&xx / &n)));
            assert_eq!(
                sample_variance(&xs, p).unwrap(),
                round(&(&xx / &Rational::from(6)))
            );
            assert_eq!(covariance(&xs, &ys, p).unwrap(), round(&(&xy / &n)));
            assert_eq!(
                sample_covariance(&xs, &ys, p).unwrap(),
                round(&(&xy / &Rational::from(6)))
            );
            let fit = linear_regression(&xs, &ys, p).unwrap();
            assert_eq!(fit.slope, round(&slope));
            assert_eq!(fit.intercept, round(&(&my - &(&slope * &mx))));
            assert_eq!(fit.residual_sum_squares, round(&(&yy - &(&slope * &xy))));
            assert_eq!(fit.r_squared, round(&(&(&slope * &xy) / &yy)));
        }
    }
}

#[test]
fn constants_and_huge_gaps() {
    let big = Float::from_int_exp(&Int::ONE, 10_000_000, 96, Nearest);
    let one = f(1, 96);
    let xs = [big.clone(), one.clone(), -big];
    assert_eq!(mean(&xs, 96).unwrap(), &one / f(3, 96));
    assert_eq!(correlation(&xs, &xs, 96).unwrap(), one);
    let ys = [Float::zero(96), Float::zero(96), Float::zero(96)];
    assert_eq!(correlation(&xs, &ys, 96), Err(Error::Domain));
    assert!(variance(&ys, 96).unwrap().is_zero());
    let fit = linear_regression(&[1, 2, 3].map(|i| f(i, 96)), &ys, 96).unwrap();
    assert_eq!(fit.r_squared, one);
    assert!(fit.residual_sum_squares.is_zero());
    assert!(linear_regression(&ys, &xs, 96).is_err());
}

#[cfg(feature = "parallel")]
#[test]
fn worker_partitions_keep_rounding_and_errors() {
    let xs = (0..17003).map(|i| f(i % 71 - 26, 97)).collect::<Vec<_>>();
    let ys = (0..17003)
        .map(|i| Float::from_int_exp(&Int::from(i % 41 - 22), -90000, 127, Nearest))
        .collect::<Vec<_>>();
    for threads in [1, 3, 8] {
        puremp::parallel::with_threads(threads, || {
            let p = 65;
            assert_eq!(mean_parallel(&xs, p), mean(&xs, p));
            assert_eq!(variance_parallel(&xs, p), variance(&xs, p));
            assert_eq!(sample_variance_parallel(&xs, p), sample_variance(&xs, p));
            assert_eq!(std_dev_parallel(&xs, p), std_dev(&xs, p));
            assert_eq!(sample_std_dev_parallel(&xs, p), sample_std_dev(&xs, p));
            assert_eq!(correlation_parallel(&xs, &ys, p), correlation(&xs, &ys, p));
            assert_eq!(covariance_parallel(&xs, &ys, p), covariance(&xs, &ys, p));
            assert_eq!(
                sample_covariance_parallel(&xs, &ys, p),
                sample_covariance(&xs, &ys, p)
            );
            assert_eq!(
                linear_regression_parallel(&xs, &ys, p),
                linear_regression(&xs, &ys, p)
            );
            assert_eq!(mean_parallel(&[], p), Err(Error::Domain));
            assert_eq!(variance_parallel(&[Float::nan(p)], p), Err(Error::Domain));
            assert_eq!(
                sample_covariance_parallel(&xs, &ys[1..], p),
                Err(Error::Domain)
            );
            assert_eq!(linear_regression_parallel(&xs, &ys, 0), Err(Error::Domain));
        });
    }
}

#[cfg(feature = "parallel")]
#[test]
fn fitted_parameters_match_across_worker_counts() {
    let data: Vec<_> = (0..16384).map(|i| f(i % 79 + 1, 96)).collect();
    let xs = &data[..193];
    puremp::parallel::with_threads(3, || {
        assert_eq!(
            Normal::fit_mle_parallel(&data, 64),
            Normal::fit_mle(&data, 64)
        );
        assert_eq!(
            Exponential::fit_mle_parallel(&data, 64),
            Exponential::fit_mle(&data, 64)
        );
        assert_eq!(Gamma::fit_mle_parallel(xs, 48), Gamma::fit_mle(xs, 48));
        assert_eq!(
            LogNormal::fit_mle_parallel(xs, 48),
            LogNormal::fit_mle(xs, 48)
        );
        assert_eq!(
            Normal::fit_mle_parallel(&[f(2, 96)], 64),
            Err(Error::Domain)
        );
        assert_eq!(
            LogNormal::fit_mle_parallel(&[f(0, 96)], 64),
            Err(Error::Domain)
        );
    });
}

#[test]
fn tiny_observations_break_squared_rounding_ties() {
    let small = |n| f(n, 8);
    let t = small(1).ldexp(-800);
    let mut xs = [5, -5, 0, 0, 0, 0, 0, 0, 0].map(small);
    xs[2] = t.clone();
    xs[3] = t.neg();
    // Both standard deviations are just above 2.5, which would
    // itself round down to 2 at this precision.
    assert_eq!(std_dev(&xs[..8], 2).unwrap(), small(3));
    assert_eq!(sample_std_dev(&xs, 2).unwrap(), small(3));
    let x = [1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0].map(small);
    let mut y = [3, -3, 2, -2, 1, -1, 1, -1, 1, -1, 0, 0].map(small);
    y[10] = t.clone();
    y[11] = t.neg();
    // 3/sqrt(16+t²) lies just below 0.75.
    let half = small(1).ldexp(-1);
    assert_eq!(correlation(&x, &y, 1).unwrap(), half);
    assert_eq!(
        correlation(&x.each_ref().map(Float::neg), &y, 1).unwrap(),
        half.neg()
    );
    #[cfg(feature = "parallel")]
    {
        assert_eq!(std_dev_parallel(&xs[..8], 2).unwrap(), small(3));
        assert_eq!(sample_std_dev_parallel(&xs, 2).unwrap(), small(3));
        assert_eq!(correlation_parallel(&x, &y, 1).unwrap(), half);
    }
}
