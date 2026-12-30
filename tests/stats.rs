//! Exact, high-precision and distribution reference checks.
#![cfg(feature = "stats")]

use puremp::{Error, Float, Int, Rational, RoundingMode::Nearest, stats::*};
const P: u64 = 120;
fn f(i: i64) -> Float {
    Float::from_int(&Int::from(i), P, Nearest)
}
fn tiny(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, P, Nearest)
}
fn ratio(n: i64, d: i64) -> Float {
    Float::from_rational(&Rational::new(Int::from(n), Int::from(d)), P, Nearest)
}
fn near(x: Float, y: Float) {
    assert_eq!(x.precision(), P);
    assert!((&x - &y).abs() < tiny(-101), "{x} versus {y}");
}

#[test]
fn descriptive_and_centered() {
    let xs = [2, 4, 6, 8].map(f);
    let ys = [-3, -9, -15, -21].map(f);
    assert_eq!(mean(&xs, P).unwrap(), f(5));
    assert_eq!(variance(&xs, P).unwrap(), f(5));
    assert_eq!(sample_variance(&xs, P).unwrap(), ratio(20, 3));
    near(std_dev(&xs, P).unwrap(), f(5).sqrt(P, Nearest));
    near(
        sample_std_dev(&xs, P).unwrap(),
        ratio(20, 3).sqrt(P, Nearest),
    );
    assert_eq!(covariance(&xs, &ys, P).unwrap(), f(-15));
    assert_eq!(sample_covariance(&xs, &ys, P).unwrap(), f(-20));
    assert_eq!(correlation(&xs, &ys, P).unwrap(), f(-1));
    let shifted = xs.map(|v| v + tiny(110));
    assert_eq!(variance(&shifted, P).unwrap(), f(5));
    assert_eq!(
        mean(&[tiny(5000), f(1), -tiny(5000)], P).unwrap(),
        ratio(1, 3)
    );
}

#[test]
fn empirical_quantiles_and_domain_errors() {
    let values = [9, 1, 2, 7].map(f);
    for (q, x) in [(f(0), f(1)), (ratio(1, 4), ratio(7, 4)), (f(1), f(9))] {
        assert_eq!(quantile(&values, &q, P).unwrap(), x);
    }
    assert_eq!(median(&values, P).unwrap(), ratio(9, 2));
    assert_eq!(median(&values[..3], P).unwrap(), f(2));
    assert_eq!(values, [9, 1, 2, 7].map(f));
    assert_eq!(mean(&[], P), Err(Error::Domain));
    assert_eq!(mean(&values, 0), Err(Error::Domain));
    assert_eq!(sample_variance(&[f(1)], P), Err(Error::Domain));
    assert_eq!(variance(&[f(1)], P).unwrap(), f(0));
    assert_eq!(
        correlation(&[f(1), f(1)], &[f(2), f(3)], P),
        Err(Error::Domain)
    );
    assert_eq!(covariance(&values, &values[..2], P), Err(Error::Domain));
    assert_eq!(quantile(&values, &f(-1), P), Err(Error::Domain));
    assert_eq!(median(&[Float::nan(P)], P), Err(Error::Domain));
    assert_eq!(variance(&values, 1 << 30), Err(Error::ResourceLimit));
    assert_eq!(mean(&values, u64::MAX), Err(Error::Overflow));
}

#[test]
fn quantiles_match_sorted_ranks_and_interpolation() {
    // Dyadic probabilities make all rank and interpolation arithmetic exact.
    for n in [1, 2, 3, 4, 17, 32, 64, 111] {
        let mut data: Vec<_> = (0..n).map(|i| (19 * i + 13) % 29 - 12).collect();
        let values: Vec<_> = data.iter().copied().map(f).collect();
        data.sort_unstable();
        for k in 0..=64 {
            let (i, r) = (k * (n - 1) / 64, k * (n - 1) % 64);
            let a = data[i as usize];
            let b = data[(i + 1).min(n - 1) as usize];
            let expected = ratio((64 - r) * a + r * b, 64);
            assert_eq!(quantile(&values, &ratio(k, 64), P).unwrap(), expected);
        }
    }
}

#[test]
fn gaussian_center_and_tails() {
    let n = Normal::standard(P).unwrap();
    assert_eq!(n.cdf(&f(0), P).unwrap(), ratio(1, 2));
    assert_eq!(n.quantile(&ratio(1, 2), P).unwrap(), f(0));
    assert_eq!(n.quantile(&f(0), P).unwrap(), Float::neg_infinity(P));
    assert_eq!(n.quantile(&f(1), P).unwrap(), Float::infinity(P));
    assert_eq!(
        n.pdf(&f(0), P).unwrap().to_decimal_string(30),
        "0.398942280401432677939946059934"
    );
    assert_eq!(
        n.cdf(&f(1), P).unwrap().to_decimal_string(30),
        "0.841344746068542948585232545632"
    );
    let tail = n.sf(&f(20), P).unwrap();
    assert!(tail > f(0) && tail < tiny(-280));
    assert_eq!(tail, n.cdf(&f(-20), P).unwrap());
    assert_eq!(n.cdf(&f(20), P).unwrap(), f(1));
    let shifted = Normal::new(f(5), f(2)).unwrap();
    assert_eq!(shifted.cdf(&f(7), P).unwrap(), n.cdf(&f(1), P).unwrap());
    for p in [
        ratio(1, 4),
        ratio(9, 10),
        tiny(-80),
        ratio(1, 2) + tiny(-100),
    ] {
        let x = n.quantile(&p, P).unwrap();
        near(n.cdf(&x, P).unwrap() / p, f(1));
    }
    assert_eq!(n.cdf(&-tiny(60), P), Err(Error::Overflow));
    assert_eq!(n.sf(&tiny(60), P), Err(Error::Overflow));
}

#[test]
fn stable_exponential() {
    let x = Exponential::new(f(2)).unwrap();
    assert_eq!(x.pdf(&f(0), P).unwrap(), f(2));
    assert_eq!(x.pdf(&f(-1), P).unwrap(), f(0));
    assert_eq!(x.cdf(&f(-1), P).unwrap(), f(0));
    assert_eq!(x.sf(&f(-1), P).unwrap(), f(1));
    near(x.sf(&f(2), P).unwrap(), f(-4).exp(P, Nearest));
    assert_eq!(x.quantile(&f(1), P).unwrap(), Float::infinity(P));
    for p in [
        ratio(1, 2),
        ratio(1, 8),
        ratio(9, 10),
        tiny(-5000),
        tiny(-120),
    ] {
        let y = x.quantile(&p, P).unwrap();
        near(x.cdf(&y, P).unwrap() / p, f(1));
    }
}

#[test]
fn uniform_distribution_and_errors() {
    let x = Uniform::new(f(-2), f(3)).unwrap();
    assert_eq!(x.pdf(&f(-2), P).unwrap(), ratio(1, 5));
    assert_eq!(x.pdf(&f(4), P).unwrap(), f(0));
    assert_eq!(x.cdf(&f(0), P).unwrap(), ratio(2, 5));
    assert_eq!(x.sf(&f(0), P).unwrap(), ratio(3, 5));
    assert_eq!(x.quantile(&ratio(1, 2), P).unwrap(), ratio(1, 2));
    assert_eq!(x.quantile(&f(2), P), Err(Error::Domain));
    assert_eq!(x.pdf(&Float::nan(P), P), Err(Error::Domain));
    assert!(Uniform::new(f(2), f(1)).is_err());
    assert!(Exponential::new(f(-1)).is_err());
    assert!(Normal::new(f(1), f(0)).is_err());
}

#[test]
fn sub_ulp_mean_shift_does_not_distort_moments() {
    let xs = [0, 1, 1].map(|x| tiny(119) + f(x));
    assert_eq!(variance(&xs, P).unwrap(), ratio(2, 9));
    assert_eq!(sample_variance(&xs, P).unwrap(), ratio(1, 3));
    assert_eq!(covariance(&xs, &xs, P).unwrap(), ratio(2, 9));
}

#[test]
fn quantile_preserves_a_small_residual_between_opposite_endpoints() {
    let bounds = [f(-1), tiny(5000)];
    let u = Uniform::new(bounds[0].clone(), bounds[1].clone()).unwrap();
    let q = tiny(-5000);
    assert_eq!(quantile(&bounds, &q, P).unwrap(), q);
    assert_eq!(u.quantile(&q, P).unwrap(), q);
}

#[test]
fn interpolation_just_below_a_tie() {
    for (b, k, p) in [(3, -1, 1), (5, -2, 2)] {
        let bounds = [-tiny(-5000), f(b)];
        let u = Uniform::new(bounds[0].clone(), bounds[1].clone()).unwrap();
        let q = tiny(k);
        assert_eq!(quantile(&bounds, &q, p).unwrap(), f(1));
        assert_eq!(u.quantile(&q, p).unwrap(), f(1));
        assert_eq!(u.checked_quantile(&q, p, Nearest).unwrap(), f(1));
        assert_eq!(u.checked_isf(&(f(1) - q), p, Nearest).unwrap(), f(1));
    }
}
