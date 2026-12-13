//! Simplex laws, exact category weights and conjugate posterior identities.
#![cfg(feature = "stats")]
use puremp::{Error, Float, RoundingMode::*, SeedRng, stats::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn categorical_counts() {
    let d = Categorical::from_weights(&[0., 1., 0., 2.].map(f)).unwrap();
    assert_eq!(d, Categorical::fit_mle(&[0, 2, 0, 4]).unwrap());
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(d.checked_pmf(1, 96, m).unwrap(), f(1.).div(&f(3.), 96, m));
        assert_eq!(
            d.checked_logpmf(1, 96, m).unwrap(),
            (-f(3.).ln(200, Nearest)).round(96, m)
        );
    }
    assert_eq!(d.logpmf(0, 96).unwrap(), -Float::infinity(96));
    assert_eq!(d.pmf(4, 96), Err(Error::Domain));
    assert!(Categorical::new(vec![f(0.25), f(1.)]).is_err());
    let mut rng = SeedRng::new(456);
    let mut counts = vec![0; 4];
    for _ in 0..1024 {
        counts[d.sample(96, &mut rng).unwrap()] += 1;
    }
    assert_eq!(counts[0] + counts[2], 0);
    let joint = Multinomial::from_weights(1024, &[0., 1., 0., 2.].map(f)).unwrap();
    assert_eq!(counts, joint.sample(96, &mut SeedRng::new(456)).unwrap());
}

#[test]
fn simplex() {
    let d = Dirichlet::new(vec![f(1.), f(2.), f(1.)]).unwrap();
    let x = [0.25, 0.5, 0.25].map(f);
    assert_eq!(d.mean(96).unwrap(), x);
    assert_eq!(d.pdf(&x, 96).unwrap(), f(3.));
    assert_eq!(d.logpdf_from_weights(d.alpha(), 96), d.logpdf(&x, 96));
    assert_eq!(d.logpdf(&[f(1.), f(2.), f(1.)], 96), Err(Error::Domain));
    assert_eq!(d.pdf(&[0., 0.5, 0.5].map(f), 96), Err(Error::Domain));
    assert!(Dirichlet::new(vec![f(0.), f(1.)]).is_err());
    let draw = d.sample(96, &mut SeedRng::new(42)).unwrap();
    assert_eq!(draw, d.sample(96, &mut SeedRng::new(42)).unwrap());
    assert_eq!(Float::checked_sum(&draw, 90, Nearest).unwrap(), f(1.));
    assert!(d.logpdf_from_weights(&draw, 96).unwrap().is_finite());
    let posterior = d.posterior_multinomial(&[3, 0, 1], 96).unwrap();
    assert_eq!(posterior.alpha(), [4., 2., 2.].map(f));
    assert_eq!(
        posterior.predictive().unwrap().probabilities(96).unwrap(),
        [0.5, 0.25, 0.25].map(f)
    );
    assert!(posterior.posterior_multinomial(&[1], 96).is_err());
}

#[test]
fn conjugate_updates() {
    let b = Beta::new(f(2.), f(3.)).unwrap();
    assert_eq!(b.posterior_binomial(2, 7, 96), Beta::new(f(4.), f(8.)));
    assert_eq!(b.posterior_binomial(3, 2, 96), Err(Error::Domain));
    let g = Gamma::new(f(3.), f(2.)).unwrap();
    assert_eq!(
        g.posterior_poisson(4, &f(1.5), 96),
        Gamma::new(f(7.), f(0.5))
    );
    assert_eq!(g.posterior_poisson(4, &f(0.), 96), Err(Error::Domain));
    let d = Normal::new(f(1.).checked_ldexp(500).unwrap(), f(2.)).unwrap();
    let post = d.posterior_mean(&[d.mean().neg(), f(2.), f(3.)], &f(2.), 96);
    assert_eq!(post, Normal::new(f(1.25), f(1.)));
    assert_eq!(d.posterior_mean(&[], &f(2.), 96), Ok(d));
}
