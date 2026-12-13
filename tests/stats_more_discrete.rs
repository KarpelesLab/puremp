//! Mass functions, both probability tails and lattice quantiles.
#![cfg(feature = "stats")]
use puremp::{Error, Float, RoundingMode::*, stats::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

#[test]
fn atoms_and_jumps() {
    let b = Binomial::new(4, f(0.5)).unwrap();
    let n = NegativeBinomial::new(f(2.), f(0.5)).unwrap();
    let p = Poisson::new(f(2.)).unwrap();
    for m in [
        Nearest,
        TowardZero,
        AwayFromZero,
        TowardPositive,
        TowardNegative,
    ] {
        assert_eq!(b.checked_pmf(2, 5, m).unwrap(), f(0.375));
        assert_eq!(b.checked_cdf(1, 5, m).unwrap(), f(0.3125));
        assert_eq!(b.checked_sf(1, 5, m).unwrap(), f(0.6875));
        assert_eq!(n.checked_pmf(2, 5, m).unwrap(), f(0.1875));
        assert_eq!(n.checked_cdf(2, 5, m).unwrap(), f(0.6875));
        assert_eq!(n.checked_sf(2, 5, m).unwrap(), f(0.3125));
        assert_eq!(p.checked_logcdf(0, 5, m).unwrap(), f(-2.));
        assert_eq!(p.checked_logpmf(0, 5, m).unwrap(), f(-2.));
        assert_eq!(
            NegativeBinomial::new(f(1.5), f(0.25))
                .unwrap()
                .checked_pmf(1, 53, m)
                .unwrap(),
            f(0.140625)
        );
    }
    assert_eq!(b.quantile(&f(0.3125)).unwrap(), 1);
    assert_eq!(b.quantile(&f(0.3125).next_up()).unwrap(), 2);
    assert_eq!(b.isf(&f(0.6875)).unwrap(), 1);
    assert_eq!(b.isf(&f(0.6875).next_down()).unwrap(), 2);
    assert_eq!(p.quantile(&f(0.5)).unwrap(), 2);
    assert_eq!(p.isf(&f(0.01)).unwrap(), 6);
    assert_eq!(n.quantile(&f(0.6875)).unwrap(), 2);
    assert_eq!(n.isf(&f(0.3125)).unwrap(), 2);
}

#[test]
fn endpoints_and_domains() {
    let b = Binomial::new(3, f(1.)).unwrap();
    assert_eq!(b.quantile(&f(0.)).unwrap(), 3);
    assert_eq!(b.sf(2, 53).unwrap(), f(1.));
    assert_eq!(b.logpmf(2, 53).unwrap(), Float::neg_infinity(53));
    assert_eq!(b.logpmf(3, 53).unwrap(), f(0.));
    assert_eq!(Binomial::new(0, f(0.)).unwrap().pmf(0, 53).unwrap(), f(1.));
    assert!(Binomial::new(1, f(-1.)).is_err());
    assert!(NegativeBinomial::new(f(2.), f(0.)).is_err());
    assert!(Poisson::new(f(-1.)).is_err());
    assert_eq!(Poisson::new(f(0.)).unwrap().isf(&f(0.)).unwrap(), 0);
    assert_eq!(
        Poisson::new(f(1.)).unwrap().quantile(&f(1.)),
        Err(Error::Overflow)
    );
    assert_eq!(
        NegativeBinomial::new(f(2.), f(0.5)).unwrap().isf(&f(0.)),
        Err(Error::Overflow)
    );
}

#[test]
fn independent_references() {
    macro_rules! compare {
        ($law:expr,$expected:expr) => {{
            let d = $law;
            let values = [
                d.pmf(3, 53),
                d.cdf(3, 53),
                d.sf(3, 53),
                d.logpmf(3, 53),
                d.logcdf(3, 53),
                d.logsf(3, 53),
            ];
            assert_eq!(values.map(|x| x.unwrap().to_f64()), $expected);
        }};
    }
    compare!(
        Binomial::new(10, f(0.25)).unwrap(),
        [
            0.25028228759765625,
            0.7758750915527344,
            0.22412490844726562,
            -1.3851658477400923,
            -0.2537637362489918,
            -1.4955517555465359
        ]
    );
    compare!(
        NegativeBinomial::new(f(2.5), f(0.25)).unwrap(),
        [
            0.086517333984375,
            0.253265380859375,
            0.746734619140625,
            -2.447410492237327,
            -1.3733174038007316,
            -0.292045419164495
        ]
    );
    compare!(
        Poisson::new(f(2.5)).unwrap(),
        [
            0.21376301724973645,
            0.7575761331330659,
            0.24242386686693404,
            -1.5428872736055899,
            -0.2776312408627553,
            -1.4170675689617414
        ]
    );
}
