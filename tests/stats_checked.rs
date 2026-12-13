//! Independent distribution fixtures and directed rounding at exact cases.
#![cfg(feature = "stats")]

use puremp::{
    Error, Float, Int,
    RoundingMode::*,
    stats::{ChiSquared, Exponential, FisherF, Normal, StudentT, Uniform},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

#[test]
fn independent_reference_values() {
    // Rounded from 80 decimal digits computed with mpmath, using direct
    // regularized integrals and independent bisection of the lower tail.
    let (x, q) = (f(0.75), f(0.125));
    macro_rules! compare {
        ($dist:expr,$expected:expr) => {
            let d = $dist;
            let actual = [
                d.checked_pdf(&x, 53, Nearest).unwrap(),
                d.checked_cdf(&x, 53, Nearest).unwrap(),
                d.checked_sf(&x, 53, Nearest).unwrap(),
                d.checked_quantile(&q, 53, Nearest).unwrap(),
                d.checked_isf(&q, 53, Nearest).unwrap(),
            ];
            assert_eq!(actual.map(|x| x.to_f64()), $expected);
        };
    }
    compare!(
        Normal::standard(53).unwrap(),
        [
            0.30113743215480443,
            0.7733726476231318,
            0.2266273523768682,
            -1.150349380376008,
            1.150349380376008
        ]
    );
    compare!(
        Exponential::new(f(3.)).unwrap(),
        [
            0.316197673685593,
            0.8946007754381357,
            0.10539922456186433,
            0.04451046420817421,
            core::f64::consts::LN_2
        ]
    );
    compare!(
        Uniform::new(f(-2.), f(3.)).unwrap(),
        [0.2, 0.55, 0.45, -1.375, 2.375]
    );
    compare!(
        StudentT::new(f(3.)).unwrap(),
        [
            0.2606467169491759,
            0.7461427102879329,
            0.2538572897120671,
            -1.4226252814618092,
            1.4226252814618092
        ]
    );
    compare!(
        ChiSquared::new(f(3.)).unwrap(),
        [
            0.23745442481665452,
            0.13861491959545832,
            0.8613850804045416,
            0.6923577273836841,
            5.739413414100005
        ]
    );
    compare!(
        FisherF::new(f(3.), f(5.)).unwrap(),
        [
            0.46371976626918465,
            0.43254428581846116,
            0.5674557141815388,
            0.22545646846353337,
            3.139179995841264
        ]
    );
}

#[test]
fn directed_and_exact_cases() {
    let t = StudentT::new(f(1.)).unwrap();
    assert_eq!(
        StudentT::new(f(4.))
            .unwrap()
            .checked_pdf(&f(0.), 64, TowardPositive)
            .unwrap(),
        f(0.375)
    );
    let z = FisherF::new(f(2.), f(2.)).unwrap();
    let n = Normal::new(f(-2.), f(3.)).unwrap();
    let u = Uniform::new(f(-5.), f(5.)).unwrap();
    let c = ChiSquared::new(f(2.)).unwrap();
    for m in [
        Nearest,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
        TowardZero,
    ] {
        assert_eq!(t.checked_cdf(&f(1.), 16, m).unwrap(), f(0.75));
        assert_eq!(t.checked_isf(&f(0.25), 16, m).unwrap(), f(1.));
        assert_eq!(t.checked_quantile(&f(0.25), 16, m).unwrap(), f(-1.));
        assert_eq!(z.checked_pdf(&f(1.), 16, m).unwrap(), f(0.25));
        assert_eq!(z.checked_isf(&f(0.25), 16, m).unwrap(), f(3.));
        assert_eq!(n.checked_cdf(&f(-2.), 16, m).unwrap(), f(0.5));
        assert_eq!(n.checked_quantile(&f(0.5), 16, m).unwrap(), f(-2.));
        assert_eq!(u.checked_isf(&f(0.5), 16, m).unwrap(), f(0.));
        assert_eq!(
            u.checked_quantile(&f(0.125), 3, m).unwrap(),
            f(-3.75).round(3, m)
        );
        assert_eq!(c.checked_pdf(&f(0.), 16, m).unwrap(), f(0.5));
        assert_eq!(
            c.checked_isf(&f(0.5), 16, m).unwrap(),
            Float::ln2(16, m) * f(2.)
        );
    }
}

#[test]
fn endpoints_limits_and_extreme_probabilities() {
    let (zero, one) = (f(0.), f(1.));
    let n = Normal::standard(53).unwrap();
    assert_eq!(
        n.checked_isf(&zero, 19, Nearest).unwrap(),
        Float::infinity(19)
    );
    assert_eq!(
        n.checked_quantile(&zero, 19, Nearest).unwrap(),
        Float::neg_infinity(19)
    );
    let tiny = Float::from_int_exp(&Int::ONE, -8192, 8, Nearest);
    let e = Exponential::new(one.clone()).unwrap();
    assert_eq!(e.checked_isf(&one, 19, Nearest).unwrap(), zero);
    assert_eq!(
        e.checked_isf(&tiny, 40, Nearest).unwrap(),
        Float::ln2(40, Nearest) * f(8192.)
    );
    assert_eq!(
        e.checked_cdf(&f(100.), 40, TowardNegative).unwrap(),
        f(1.).round(40, Nearest).next_down()
    );
    assert_eq!(e.checked_cdf(&f(100.), 40, TowardPositive).unwrap(), one);
    let t = StudentT::new(f(2.)).unwrap();
    assert_eq!(t.checked_isf(&f(1.01), 53, Nearest), Err(Error::Domain));
    assert_eq!(t.checked_cdf(&f(1.), 0, Nearest), Err(Error::Domain));
    assert_eq!(
        t.checked_pdf(&Float::nan(1), 8, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        t.checked_quantile(&one, 1 << 24, Nearest),
        Err(Error::ResourceLimit)
    );
    let chi = ChiSquared::new(f(1.)).unwrap();
    assert_eq!(chi.checked_sf(&f(-1.), 53, Nearest).unwrap(), one);
    assert_eq!(
        chi.checked_pdf(&f(-0.), 53, Nearest).unwrap(),
        Float::infinity(53)
    );
}
