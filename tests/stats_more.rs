//! Directed probability laws with independently computed reference values.
#![cfg(feature = "stats")]
use puremp::{Error, Float, Int, RoundingMode::*, stats::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

#[test]
fn reference_values() {
    // Rounded from 100 decimal digits in mpmath, with bisection for both
    // inverse tails and numerical differentiation of the CDF for densities.
    let (x, q) = (f(0.75), f(0.125));
    macro_rules! compare {
        ($name:ident, $expected:expr) => {{
            let d = $name::new(f(1.5), f(2.)).unwrap();
            let actual = [
                d.pdf(&x, 53),
                d.cdf(&x, 53),
                d.sf(&x, 53),
                d.quantile(&q, 53),
                d.isf(&q, 53),
            ];
            assert_eq!(
                actual.map(|v| v.unwrap().to_f64()),
                $expected,
                stringify!($name)
            );
            let a = d.checked_cdf(&x, 37, TowardNegative).unwrap();
            let b = d.checked_cdf(&x, 37, TowardPositive).unwrap();
            assert!(a == b || a.next_up() == b);
        }};
    }
    compare!(
        Gamma,
        [
            0.23745442481665452,
            0.13861491959545832,
            0.8613850804045416,
            0.6923577273836841,
            5.739413414100005
        ]
    );
    compare!(
        Beta,
        [
            0.8118988160479113,
            0.8930886976527024,
            0.10691130234729765,
            0.14415820262467227,
            0.7284825223351378
        ]
    );
    compare!(
        Weibull,
        [
            0.3650443732124857,
            0.2051800463602684,
            0.7948199536397316,
            0.5224991415383349,
            3.25832554184521
        ]
    );
    compare!(
        LogNormal,
        [
            0.17837279937473116,
            0.18570347477721438,
            0.8142965252227856,
            0.44901510034296654,
            44.73243084218313
        ]
    );
    compare!(
        Cauchy,
        [
            0.13953310079289455,
            0.3857997487800919,
            0.6142002512199082,
            -3.3284271247461903,
            6.32842712474619
        ]
    );
    compare!(
        Logistic,
        [
            0.1207064506264762,
            0.4073334000459302,
            0.5926665999540698,
            -2.3918202981106265,
            5.391820298110627
        ]
    );
}

#[test]
fn boundaries_and_reflections() {
    use puremp::Result;
    fn check() -> Result<()> {
        let g = Gamma::new(f(1.), f(2.))?;
        let c = Cauchy::new(f(1.), f(2.))?;
        let w = Weibull::new(f(0.5), f(2.))?;
        let b = Beta::new(f(1.), f(3.))?;
        let l = LogNormal::new(f(0.), f(2.))?;
        for m in [
            Nearest,
            AwayFromZero,
            TowardNegative,
            TowardPositive,
            TowardZero,
        ] {
            assert_eq!(c.checked_cdf(&f(3.), 53, m)?, f(0.75));
            assert_eq!(c.checked_quantile(&f(0.25), 53, m)?, f(-1.));
            assert_eq!(c.checked_isf(&f(0.25), 53, m)?, f(3.));
            assert_eq!(g.checked_pdf(&f(0.), 53, m)?, f(0.5));
            assert!(w.checked_pdf(&f(0.), 53, m)?.is_infinite());
            assert_eq!(b.checked_pdf(&f(0.), 53, m)?, f(3.));
            assert_eq!(b.checked_pdf(&f(1.), 53, m)?, f(0.));
            assert_eq!(l.checked_pdf(&f(0.), 53, m)?, f(0.));
            assert_eq!(l.checked_quantile(&f(0.5), 53, m)?, f(1.));
            assert_eq!(l.checked_cdf(&f(1.), 53, m)?, f(0.5));
            assert_eq!(b.checked_quantile(&f(1.), 53, m)?, f(1.));
            assert_eq!(w.checked_sf(&f(-1.), 53, m)?, f(1.));
        }
        let t = Float::from_int_exp(&Int::ONE, -200, 53, Nearest);
        for x in [c.isf(&t, 120)?, g.isf(&t, 120)?] {
            assert!(x > f(100.));
        }
        let logistic = Logistic::new(f(-2.), f(1.))?;
        assert_eq!(logistic.cdf(&logistic.quantile(&t, 128)?, 53)?, t);
        assert_eq!(logistic.sf(&logistic.isf(&t, 128)?, 53)?, t);
        assert_eq!(logistic.quantile(&f(2.), 53), Err(Error::Domain));
        assert_eq!(w.pdf(&f(0.), 0), Err(Error::Domain));
        assert!(Gamma::new(f(0.), f(2.)).is_err());
        assert!(LogNormal::new(f(-1.), f(0.)).is_err());
        Ok(())
    }
    check().unwrap();
}

#[test]
fn exact_mixed_beta_at_inverse_trial_points() {
    let a = f(1.5);
    let b = f(2.);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        // I_{1/4}(3/2,2)=(1/8)(1+9/8)=17/64.
        let q = f(17. / 64.);
        assert_eq!(a.checked_regularized_beta(&b, &f(0.25), 53, m).unwrap(), q);
        assert_eq!(
            b.checked_regularized_beta_complement(&a, &f(0.75), 53, m)
                .unwrap(),
            q
        );
        assert_eq!(
            a.checked_regularized_beta_inv(&b, &q, 12, m).unwrap(),
            f(0.25)
        );
        assert_eq!(
            Beta::new(a.clone(), b.clone())
                .unwrap()
                .checked_pdf(&f(0.25), 53, m)
                .unwrap(),
            f(1.40625)
        );
    }
}
