//! Analytic density, tail and inverse checks.
#![cfg(feature = "stats")]

use puremp::{ChiSquared, Error, FisherF, Float, Normal, RoundingMode::Nearest, StudentT};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
fn near(x: Float, y: f64) {
    assert!((x.to_f64() - y).abs() < 1e-14, "{x:?} vs {y}");
}

#[test]
fn densities_and_probabilities() {
    let t = StudentT::new(f(1.)).unwrap();
    let chi = ChiSquared::new(f(2.)).unwrap();
    let fisher = FisherF::new(f(2.), f(2.)).unwrap();
    near(t.pdf(&f(0.), 80).unwrap(), core::f64::consts::FRAC_1_PI);
    near(t.cdf(&f(-1.), 80).unwrap(), 0.25);
    near(t.sf(&f(1.), 80).unwrap(), 0.25);
    near(chi.pdf(&f(0.), 80).unwrap(), 0.5);
    near(chi.sf(&f(2.), 80).unwrap(), (-1f64).exp());
    near(fisher.pdf(&f(3.), 80).unwrap(), 0.0625);
    near(fisher.cdf(&f(3.), 80).unwrap(), 0.75);
    near(fisher.pdf(&f(-1.), 80).unwrap(), 0.);
    near(fisher.pdf(&f(-0.), 80).unwrap(), 1.);
    near(chi.sf(&f(-1.), 80).unwrap(), 1.);
    assert!(
        ChiSquared::new(f(1.))
            .unwrap()
            .pdf(&f(0.), 80)
            .unwrap()
            .is_infinite()
    );
    assert_eq!(t.quantile(&f(2.), 53), Err(Error::Domain));
    assert!(StudentT::new(f(0.)).is_err());
    assert!(FisherF::new(f(2.), f(-1.)).is_err());
    assert_eq!(t.quantile(&f(0.), 64).unwrap(), Float::neg_infinity(64));
    assert_eq!(chi.isf(&f(1.), 64).unwrap(), f(0.));
    assert_eq!(fisher.quantile(&f(1.), 64).unwrap(), Float::infinity(64));
}

#[test]
fn inverse_round_trips() {
    macro_rules! check {
        ($d:expr) => {{
            let d = $d;
            for q in [
                f(0.25),
                f(0.875),
                Float::from_int_exp(&1.into(), -180, 96, Nearest),
            ] {
                let x = d.quantile(&q, 72).unwrap();
                let y = d.isf(&q, 72).unwrap();
                assert_eq!(d.cdf(&x, 52).unwrap(), q);
                assert_eq!(d.sf(&y, 52).unwrap(), q);
            }
        }};
    }
    check!(Normal::new(f(1.), f(2.)).unwrap());
    check!(ChiSquared::new(f(3.5)).unwrap());
    check!(FisherF::new(f(4.), f(6.5)).unwrap());
    check!(StudentT::new(f(2.5)).unwrap());
}
