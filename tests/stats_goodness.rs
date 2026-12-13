//! One-sample discrepancy statistics and simulations.
#![cfg(feature = "stats")]
use puremp::{Error, Float, RoundingMode::Nearest, SeedRng, stats::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
fn identity(x: &Float, _: u64) -> puremp::Result<Float> {
    Ok(x.clone())
}

#[test]
fn independent_null() {
    let xs = [0.75, 0.25].map(f);
    let mut rng = SeedRng::new(87);
    let ks = kolmogorov_smirnov_test(&xs, identity, 63, 96, &mut rng).unwrap();
    assert_eq!(ks.statistic, f(0.25));
    assert_eq!(ks.p_value, f(1.));
    let ad = anderson_darling_test(&xs, identity, 63, 96, &mut rng).unwrap();
    assert_eq!(
        ad.statistic,
        Float::eval("-2-ln(1/4)-3*ln(3/4)", 200, Nearest)
            .unwrap()
            .round(96, Nearest)
    );
    assert_eq!(ad.exceedances, 63);
    let normal = Normal::standard(96).unwrap();
    let ks = kolmogorov_smirnov_test(&[f(0.)], |x, p| normal.cdf(x, p), 31, 96, &mut rng).unwrap();
    assert_eq!(ks.statistic, f(0.5));
    assert_eq!(ks.p_value, f(1.));
}

#[test]
fn ranks_and_ties() {
    let xs = [0.25, 0.25, 0.25, 0.125].map(f);
    let mut rng = SeedRng::new(21);
    let ks = kolmogorov_smirnov_test(&xs, identity, 127, 96, &mut rng.clone()).unwrap();
    assert_eq!(ks.statistic, f(0.75));
    assert_eq!(ks.p_value, f((ks.exceedances + 1) as f64 / 128.));
    assert_eq!(
        ks,
        kolmogorov_smirnov_test(&xs, identity, 127, 96, &mut rng).unwrap()
    );
    let ad = anderson_darling_test(&[f(1.)], identity, 31, 96, &mut rng).unwrap();
    assert_eq!(ad.statistic, Float::infinity(96));
    assert_eq!(ad.p_value, f(1. / 32.));
    assert_eq!(
        anderson_darling_test(&[], identity, 31, 96, &mut rng),
        Err(Error::Domain)
    );
    assert_eq!(
        anderson_darling_test(&xs, identity, 0, 96, &mut rng),
        Err(Error::Domain)
    );
    assert_eq!(
        kolmogorov_smirnov_test(&xs, |x, _| Ok(f(1.) - x), 1, 96, &mut rng),
        Err(Error::Domain)
    );
    assert_eq!(
        kolmogorov_smirnov_test(&xs, |_, _| Ok(Float::nan(64)), 1, 96, &mut rng),
        Err(Error::Domain)
    );
}
