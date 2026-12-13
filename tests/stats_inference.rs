//! Analytic references for tests, regression and bootstrap resampling.
#![cfg(feature = "stats")]
use puremp::{Error, Float, RandomSource, RoundingMode::Nearest, SeedRng, stats::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn t_and_chi_square() {
    use Alternative::*;
    // t = 1 with one degree of freedom, so CDF = 1/2 + atan(1)/π.
    let xs = [f(0.), f(2.)];
    for (side, prob) in [(Less, 0.75), (Greater, 0.25), (TwoSided, 0.5)] {
        let t = one_sample_t_test(&xs, &f(0.), side, 96).unwrap();
        assert_eq!(t.degrees_of_freedom, f(1.));
        assert_eq!(t.statistic, f(1.));
        assert_eq!(t.p_value, f(prob));
        assert_eq!(welch_t_test(&xs, &[f(0.), f(0.)], side, 96), Ok(t));
    }
    let t = welch_t_test(&xs, &[f(-1.), f(3.)], TwoSided, 96).unwrap();
    assert_eq!(t.p_value, f(1.));
    assert_eq!(t.degrees_of_freedom, f(25.) / f(17.));
    let test = chi_square_test(&[8., 10., 12.].map(f), &[f(10.), f(10.), f(10.)], 96).unwrap();
    assert_eq!(test.statistic, f(4.) / f(5.));
    assert_eq!(test.degrees_of_freedom, f(2.));
    assert_eq!(
        test.p_value,
        Float::eval("exp(-2/5)", 170, Nearest)
            .unwrap()
            .round(96, Nearest)
    );
    assert!(chi_square_test(&xs, &xs, 80).is_err());
    assert!(chi_square_test(&xs, &[f(2.), f(1.)], 80).is_err());
    assert!(one_sample_t_test(&[], &f(0.), Less, 96).is_err());
    assert!(welch_t_test(&[f(0.), f(0.)], &[f(2.), f(2.)], Less, 96).is_err());
}

#[test]
fn line_fit() {
    let x = [1., 2., 3.].map(f);
    let model = linear_regression(&x, &[2., 3., 7.].map(f), 96).unwrap();
    assert_eq!(model.slope, f(2.5));
    assert_eq!(model.intercept, f(-1.));
    assert_eq!(model.predict(&f(4.), 96), Ok(f(9.)));
    assert_eq!(model.residual_sum_squares, f(1.5));
    assert_eq!(model.r_squared, f(25.) / f(28.));
    assert!(linear_regression(&[f(1.), f(1.), f(1.)], &x, 96).is_err());
    assert!(linear_regression(&x, &x[..2], 96).is_err());
}

struct Bad;
impl RandomSource for Bad {
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        dest.fill(255);
    }
}

#[test]
fn bootstrap_checks_arguments_and_source() {
    let xs = [1., 2., 3.].map(f);
    let mut rng = SeedRng::new(132);
    let confidence = f(0.9);
    let ci = bootstrap_mean_interval(&xs, &confidence, 129, 96, &mut rng.clone()).unwrap();
    assert!(ci.lower >= f(1.) && ci.lower < f(2.) && ci.upper > f(2.) && ci.upper <= f(3.));
    assert_eq!(
        bootstrap_interval(&xs, &confidence, 129, 96, &mut rng, mean),
        Ok(ci)
    );
    assert_eq!(
        bootstrap_mean_interval(&xs, &confidence, 10, 96, &mut Bad),
        Err(Error::NoConvergence)
    );
    assert!(bootstrap_mean_interval(&xs, &f(1.), 10, 96, &mut rng).is_err());
    assert_eq!(
        bootstrap_interval(&xs, &confidence, 10, 96, &mut rng, |_, _| Err(
            Error::Domain
        )),
        Err(Error::Domain)
    );
}
