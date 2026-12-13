//! Multivariate Gaussian identities and failure cases.
#![cfg(all(feature = "stats", feature = "linalg"))]
use puremp::{Error, Float, Matrix, RoundingMode::Nearest, SeedRng, stats::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
fn m<const N: usize>(d: usize, xs: [f64; N]) -> Matrix<Float> {
    Matrix::new(N / d, d, xs.map(f).to_vec())
}

#[test]
fn joint_density_and_draws() {
    // L = [[2,0],[1,3]], z = [1,-2].
    let d = MultivariateNormal::new(vec![f(1.), f(2.)], m(2, [4., 2., 2., 10.])).unwrap();
    let x = [3., -3.].map(f);
    let density = Float::eval("exp(-2.5)/(12*pi)", 300, Nearest).unwrap();
    for p in [32, 96, 230] {
        assert_eq!(d.pdf(&x, p), Ok(density.round(p, Nearest)));
        assert_eq!(d.logpdf(&x, p), Ok(density.ln(p, Nearest)));
    }
    let a = d.sample(100, &mut SeedRng::new(42)).unwrap();
    assert_eq!(a, d.sample(100, &mut SeedRng::new(42)).unwrap());
    assert_eq!(a.len(), 2);
    let d1 = MultivariateNormal::new(vec![f(1.)], m(1, [4.])).unwrap();
    assert_eq!(
        d1.pdf(&[f(3.)], 96),
        Normal::new(f(1.), f(2.))
            .unwrap()
            .checked_pdf(&f(3.), 96, Nearest)
    );
}

#[test]
fn mle_and_domains() {
    let rows = m(2, [0., 0., 2., 0., 0., 4., 2., 4.]);
    let d = MultivariateNormal::fit_mle(&rows, 96).unwrap();
    assert_eq!(d.mean(), [1., 2.].map(f));
    assert_eq!(*d.covariance(), m(2, [1., 0., 0., 4.]));
    assert_eq!(d.logpdf(&[f(1.)], 96), Err(Error::Domain));
    for cov in [
        m(2, [1., 2., 2., 1.]),
        m(2, [1., 0., 1., 1.]),
        m(2, [1., 1., 1., 1.]),
    ] {
        assert_eq!(
            MultivariateNormal::new(d.mean().to_vec(), cov),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        MultivariateNormal::fit_mle(&m(2, [1., 2., 2., 4., 3., 6.]), 96),
        Err(Error::Domain)
    );
}
