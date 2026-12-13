//! Least squares identities and binomial log odds reference problems.
#![cfg(all(feature = "stats", feature = "linalg"))]
use puremp::{Error, Float, Matrix, RoundingMode::Nearest, stats::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 104, Nearest)
}
fn m<const N: usize>(d: usize, xs: [f64; N]) -> Matrix<Float> {
    Matrix::new(N / d, d, xs.map(f).to_vec())
}

#[test]
fn multiple_linear() {
    let a = m(2, [-1., -1., -1., 1., 1., -1., 1., 1.]);
    // y = 10 + 2 x - 3 z + x z. Interaction orthogonal to both predictors.
    let y = [12., 4., 14., 10.].map(f);
    let d = multiple_linear_regression(&a, &y, 104).unwrap();
    assert_eq!(d.coefficients, [2., -3.].map(f));
    assert_eq!(d.intercept, f(10.));
    assert_eq!(d.predict(&[3., 4.].map(f), 104).unwrap(), f(4.));
    assert_eq!(d.predict(&[f(1.)], 104), Err(Error::Domain));
    assert_eq!(d.residual_sum_squares, f(4.));
    assert_eq!(d.r_squared, f(13.) / f(14.));
    let d = multiple_linear_regression(&a, &vec![f(7.); 4], 104).unwrap();
    assert_eq!(d.r_squared, f(1.));
    assert_eq!(d.coefficients, [0., 0.].map(f));
}

#[test]
fn logistic_log_odds() {
    let a = m(1, [0., 0., 0., 0., 1., 1., 1., 1.]);
    let y = [0., 0., 0., 1., 0., 1., 1., 1.].map(f);
    for bits in [32, 104, 200] {
        let d = logistic_regression(&a, &y, bits, 32).unwrap();
        let log = f(3.).ln(bits, Nearest);
        assert_eq!(d.intercept, log.neg());
        assert_eq!(d.coefficients, [log.checked_ldexp(1).unwrap()]);
        assert_eq!(d.predict(&[f(0.5)], bits).unwrap(), f(0.5));
        assert_eq!(
            d.log_likelihood,
            Float::eval("6*ln(3)-8*ln(4)", 300, Nearest)
                .unwrap()
                .round(bits, Nearest)
        );
    }
    assert_eq!(
        logistic_regression(&a, &y, 96, 1),
        Err(Error::NoConvergence)
    );
    let separated = [0., 0., 0., 0., 1., 1., 1., 1.].map(f);
    assert_eq!(
        logistic_regression(&a, &separated, 96, 32),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        logistic_regression(&a, &vec![f(1.); 8], 96, 10),
        Err(Error::Domain)
    );
}

#[test]
fn rank_deficient() {
    for a in [
        m(2, [1., 1., 2., 1., 3., 1.]),
        m(2, [1., 1., 2., 3., 3., 5.]),
    ] {
        let y = [1., 0., 1.].map(f);
        assert_eq!(multiple_linear_regression(&a, &y, 96), Err(Error::Domain));
        assert_eq!(logistic_regression(&a, &y, 96, 8), Err(Error::Domain));
    }
}

#[test]
fn logistic_two_predictors() {
    // Independent 70-digit mpmath root of Xᵀ(y − sigmoid(X b)) = 0.
    let x = m(
        2,
        [
            1., 2., 2., 1., 3., 1., 2., 3., 4., 5., 6., 4., 5., 4., 6., 2., 1., 5., 0., 3.,
        ],
    );
    let y = [0., 0., 1., 0., 1., 0., 1., 0., 0., 1.].map(f);
    let d = logistic_regression(&x, &y, 128, 32).unwrap();
    let z = |s| Float::eval(s, 128, Nearest).unwrap();
    assert_eq!(
        d.intercept,
        z("-0.99888586079208520520248421826603496032622264091879880516828")
    );
    assert_eq!(
        d.coefficients,
        [
            z("-0.02031464943722433163890802069764560051423337468133432560890"),
            z("0.21512674813095215777307343165354502229772175979248533790096")
        ]
    );
    assert_eq!(
        d.log_likelihood,
        z("-6.62326087188428652665686896965797802689919911205397380949999")
    );
}

#[cfg(feature = "parallel")]
#[test]
fn ordered_parallel_regression() {
    let x = Matrix::new(768, 2, (0..1536).map(|i| f((i % 11) as f64 - 5.)).collect());
    let y: Vec<_> = (0..768).map(|i| f(f64::from((i % 7) < 3))).collect();
    let linear = multiple_linear_regression(&x, &y, 80).unwrap();
    let logistic = logistic_regression(&x, &y, 80, 32).unwrap();
    for n in [1, 3, 8] {
        puremp::parallel::with_threads(n, || {
            assert_eq!(
                multiple_linear_regression_parallel(&x, &y, 80).unwrap(),
                linear
            );
            assert_eq!(
                logistic_regression_parallel(&x, &y, 80, 32).unwrap(),
                logistic
            );
            assert_eq!(
                logistic_regression_parallel(&x, &y[..2], 80, 32),
                Err(Error::Domain)
            );
        });
    }
}
