//! Log-domain tails checked against independent high-precision values.
#![cfg(feature = "stats")]
use puremp::{Float, Int, RoundingMode::*, stats::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

#[test]
fn consistent_logs() {
    macro_rules! check {
        ($d:expr) => {{
            let d = $d;
            let x = f(0.25);
            let reference = [
                d.checked_pdf(&x, 180, Nearest),
                d.checked_cdf(&x, 180, Nearest),
                d.checked_sf(&x, 180, Nearest),
            ];
            let reference = reference.map(|y| y.unwrap().ln(61, Nearest));
            let actual = [d.logpdf(&x, 61), d.logcdf(&x, 61), d.logsf(&x, 61)].map(|y| y.unwrap());
            assert_eq!(reference, actual, stringify!($d));
            assert!(d.checked_logpdf(&x, 61, TowardNegative).unwrap() <= actual[0]);
            assert!(d.checked_logsf(&x, 61, TowardPositive).unwrap() >= actual[2]);
        }};
    }
    check!(Uniform::new(f(0.), f(4.)).unwrap());
    check!(Exponential::new(f(1.5)).unwrap());
    check!(Normal::standard(53).unwrap());
    check!(StudentT::new(f(3.)).unwrap());
    check!(FisherF::new(f(1.5), f(2.5)).unwrap());
    check!(ChiSquared::new(f(3.)).unwrap());
    check!(Gamma::new(f(1.25), f(2.)).unwrap());
    check!(Beta::new(f(2.5), f(2.)).unwrap());
    check!(Weibull::new(f(1.25), f(2.)).unwrap());
    check!(Cauchy::new(f(1.25), f(2.)).unwrap());
    check!(LogNormal::new(f(1.25), f(2.)).unwrap());
    check!(Logistic::new(f(1.25), f(2.)).unwrap());
}

#[test]
fn tails_beyond_unscaled_range() {
    let x = Float::from_int_exp(&Int::ONE, 100, 53, Nearest);
    let z = Normal::standard(53).unwrap();
    let g = Gamma::new(f(2.), f(1.)).unwrap();
    let exp = Exponential::new(f(1.)).unwrap();
    let log = z.logsf(&x, 53).unwrap();
    assert_eq!(log, Float::from_int_exp(&Int::from(-1), 199, 53, Nearest));
    assert_eq!(log, z.logcdf(&x.neg(), 53).unwrap());
    assert_eq!(g.logsf(&x, 53).unwrap(), x.neg());
    assert_eq!(exp.checked_logsf(&x, 53, TowardPositive).unwrap(), x.neg());
    assert_eq!(
        Weibull::new(f(2.), f(1.)).unwrap().logsf(&x, 53).unwrap(),
        x.mul(&x, 53, Nearest).neg()
    );
    let tail = z.logcdf(&f(100.), 53).unwrap();
    assert!(tail.is_sign_negative() && !tail.is_zero());
    assert_eq!(z.logsf(&f(100.), 53).unwrap().to_f64(), -5005.524208694205);
    assert_eq!(exp.logcdf(&f(0.), 53).unwrap(), Float::neg_infinity(53));
    assert_eq!(exp.logsf(&f(-1.), 53).unwrap(), f(0.));
    assert_eq!(
        Beta::new(f(0.5), f(1.))
            .unwrap()
            .logpdf(&f(0.), 53)
            .unwrap(),
        Float::infinity(53)
    );
}

#[test]
fn strict_corrections_beyond_exponent_range() {
    let x = Float::from_int_exp(&Int::ONE, 100, 53, Nearest);
    let logistic = Logistic::new(f(0.), f(1.)).unwrap();
    for eval in [Logistic::checked_logpdf, Logistic::checked_logsf] {
        assert_eq!(
            eval(&logistic, &x, 53, TowardNegative).unwrap(),
            x.neg().next_down()
        );
        assert_eq!(eval(&logistic, &x, 53, TowardPositive).unwrap(), x.neg());
    }
    let poisson = Poisson::new(x.clone()).unwrap();
    assert_eq!(
        poisson.checked_logcdf(2, 53, TowardPositive).unwrap(),
        x.neg().next_up()
    );
    assert_eq!(
        poisson.checked_logcdf(2, 53, TowardNegative).unwrap(),
        x.neg()
    );
    assert_eq!(
        Logistic::new(f(0.), f(0.25))
            .unwrap()
            .logpdf(&f(0.), 53)
            .unwrap(),
        f(0.)
    );
}
