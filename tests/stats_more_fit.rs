//! Finite likelihood estimates and central interval inversions.
#![cfg(feature = "stats")]
use puremp::{Error, Float, Int, RoundingMode::*, stats::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}
#[test]
fn mle() {
    let xs = [1., 2., 3., 4., 5.].map(f);
    let normal = Normal::fit_mle(&xs, 53).unwrap();
    assert_eq!(normal.mean(), &f(3.));
    assert_eq!(normal.std_dev(), &f(core::f64::consts::SQRT_2));
    assert_eq!(
        Uniform::fit_mle(&xs, 53).unwrap(),
        Uniform::new(f(1.), f(5.)).unwrap()
    );
    assert_eq!(Exponential::fit_mle(&xs, 53).unwrap().rate(), &f(1. / 3.));
    let lognormal = LogNormal::fit_mle(&[f(0.5), f(2.)], 53).unwrap();
    assert_eq!(lognormal.mu(), &f(0.));
    assert_eq!(lognormal.sigma(), &f(core::f64::consts::LN_2));
    let gamma = Gamma::fit_mle(&xs, 53).unwrap();
    assert_eq!(gamma.shape().to_f64(), 3.7016438100088167);
    assert_eq!(gamma.scale().to_f64(), 0.8104507494449755);
    assert_eq!(Poisson::fit_mle(&[1, 2, 3], 53).unwrap().rate(), &f(2.));
    assert_eq!(
        Binomial::fit_mle(4, &[1, 2, 3], 53).unwrap().probability(),
        &f(0.5)
    );
    assert_eq!(
        NegativeBinomial::fit_mle(f(2.), &[1, 2, 3], 53)
            .unwrap()
            .probability(),
        &f(0.5)
    );
    assert_eq!(
        Binomial::fit_mle(u64::MAX, &[0, u64::MAX], 53)
            .unwrap()
            .probability(),
        &f(0.5)
    );
}
#[test]
fn intervals() {
    let xs = [1., 2., 3., 4., 5.].map(f);
    let mean = normal_mean_interval(&xs, &f(0.95), 80).unwrap();
    assert!((mean.lower.to_f64() - 1.036756838522439).abs() < 1e-12);
    assert!((mean.upper.to_f64() - 4.963243161477561).abs() < 1e-12);
    let bin = binomial_proportion_interval(0, 2, &f(0.5), 80).unwrap();
    assert_eq!(bin.lower, f(0.));
    assert_eq!(bin.upper, f(0.5));
    let mid = binomial_proportion_interval(4, 10, &f(0.95), 60).unwrap();
    assert!((mid.lower.to_f64() - 0.1215522581198272).abs() < 1e-12);
    assert!((mid.upper.to_f64() - 0.737621923393055).abs() < 1e-12);
    let count = poisson_rate_interval(0, &f(2.), &f(0.5), 60).unwrap();
    assert_eq!(count.lower, f(0.));
    assert_eq!(count.upper, f(2.).ln(60, TowardPositive));
    let rate = exponential_rate_interval(&[f(2.)], &f(0.5), 60).unwrap();
    assert_eq!(rate.upper, count.upper);
    assert!(rate.lower > f(0.14) && rate.lower < f(0.15));
    let nearly_one = Float::from_int(&Int::ONE, 120, Nearest).next_down();
    let limits = binomial_proportion_interval(0, 1, &nearly_one, 130).unwrap();
    assert!(limits.upper < f(1.));
}
#[test]
fn invalid_samples() {
    assert_eq!(Normal::fit_mle(&[], 53), Err(Error::Domain));
    assert_eq!(Gamma::fit_mle(&[f(1.), f(1.)], 53), Err(Error::Domain));
    assert_eq!(Exponential::fit_mle(&[f(0.)], 53), Err(Error::Domain));
    assert_eq!(LogNormal::fit_mle(&[f(-1.), f(1.)], 53), Err(Error::Domain));
    assert_eq!(Poisson::fit_mle(&[], 53), Err(Error::Domain));
    assert_eq!(Binomial::fit_mle(1, &[2], 53), Err(Error::Domain));
    assert_eq!(
        poisson_rate_interval(1, &f(1.), &f(1.), 53),
        Err(Error::Domain)
    );
    assert_eq!(
        normal_mean_interval(&[f(1.)], &f(0.95), 53),
        Err(Error::Domain)
    );
}
