//! First derivatives of finite Dirichlet polynomials. Reference values
//! use mpmath 1.4.1 at 125 decimal digits and direct summation.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Float, Int, Rational, Result,
    RoundingMode::{self, *},
    lfunctions::DirichletSeries,
};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

fn point(x: f64, y: f64) -> Complex<Float> {
    Complex::new(
        Float::from_f64(x, 53, Nearest),
        Float::from_f64(y, 53, Nearest),
    )
}

fn value(x: &str, m: RoundingMode) -> Float {
    Float::from_rational(&x.parse::<Rational>().unwrap(), 151, m)
}

#[test]
fn direct_logarithmic_sums() -> Result<()> {
    let a = DirichletSeries::new((1..=257).map(|j| Int::from(j * 71 % 23 - 11)).collect())?;
    for (s, x, y) in [
        (
            point(0.5, 3.0),
            "-24.31192643968331578594768688496557771919258169838155289432318104485714387323405802678442778387945749",
            "-2.04612328722191988518328468622659266064042616635804443941122294765879838819007949457402970593005229",
        ),
        (
            point(-0.75, -8.25),
            "-1318.6627834525750897312788286926278597431628443815066499592656681168586317982009433552596195841009269",
            "5434.4856173333311824452051954946841331920377909007218331835586434892551878157190421450506300806418861",
        ),
        (
            point(3.0, -0.0),
            "0.8101488652323673540585977185326181064602590389913418023191846581682655989255981517206949358324448",
            "0",
        ),
    ] {
        for m in MODES {
            let got = a.checked_complex_partial_sum_derivative(&s, 151, m)?;
            assert_eq!(got, Complex::new(value(x, m), value(y, m)));
            if s.im.is_zero() {
                assert_eq!(got.im.is_sign_negative(), s.im.is_sign_negative());
                assert_eq!(a.checked_partial_sum_derivative(&s.re, 151, m)?, got.re);
            }
        }
    }
    Ok(())
}

#[test]
fn logarithms_cancel_exactly() -> Result<()> {
    for (s, n, x, y) in [
        (0., 4, 2, -1),
        (1., 4, 1, -1),
        (-2., 4, 8, -1),
        (0.5, 8, 3, -2),
        (-0.5, 8, 6, -1),
        (0.25, 32, 5, -2),
    ] {
        let mut terms = vec![Int::ZERO; n];
        terms[0] = Int::ONE.mul_2k(10000);
        terms[1] = Int::from(x);
        terms[n - 1] = Int::from(y);
        let a = DirichletSeries::new(terms)?;
        for m in MODES {
            assert_eq!(
                a.checked_partial_sum_derivative(&point(s, 0.).re, 69, m)?,
                Float::zero(69)
            );
        }
    }
    for n in [0, 1, 25] {
        let a = DirichletSeries::unit(n)?;
        let y = a.checked_complex_partial_sum_derivative(&point(-256., 1024.), 140, Nearest)?;
        assert!(y.re.is_zero() && y.im.is_zero());
    }
    Ok(())
}

#[test]
fn tiny_displacement_at_a_double_zero() -> Result<()> {
    // F = (1 − 2^(-s))². At s=it the leading components of F' are
    // 3 ln(2)^3 t² and 2 ln(2)^2 t. Constant and linear terms cancel
    // in the real part even at the lowest supported binary exponent.
    let a = DirichletSeries::new([1, -2, 0, 1].map(Int::from).to_vec())?;
    for k in [6000, 65536] {
        let s = Complex::new(
            Float::zero(1),
            Float::from_int_exp(&Int::ONE, -k, 1, Nearest),
        );
        for m in MODES {
            let got = a.checked_complex_partial_sum_derivative(&s, 151, m)?;
            assert_eq!(
                got.re.ldexp(2 * k),
                value(
                    "0.9990739559667884391565607478351916324683794560458199571736355290715575738122130715696676290386",
                    m
                )
            );
            assert_eq!(
                got.im.ldexp(k),
                value(
                    "0.9609060278364028493342050526533299434611059031890911737337282672473307645196689443998965268878",
                    m
                )
            );
        }
    }
    Ok(())
}

#[test]
fn sparse_change_of_argument() -> Result<()> {
    // F(s) = (1−256^(-s))² = G(8s) with G(s) = (1−2^(-s))².
    // Scaling G′(8s) by eight commutes with every rounding mode.
    let g = DirichletSeries::new([1, -2, 0, 1].map(Int::from).to_vec())?;
    let mut a = vec![Int::ZERO; 65536];
    a[0] = Int::ONE;
    a[255] = Int::from(-2);
    a[65535] = Int::ONE;
    let f = DirichletSeries::new(a)?;
    let tiny = Float::from_int_exp(&Int::ONE, -6000, 1, Nearest);
    for s in [
        point(0.375, -0.),
        point(0.5, 3.),
        point(0., 0.),
        Complex::new(Float::zero(1), tiny),
    ] {
        let u = Complex::new(s.re.ldexp(3), s.im.ldexp(3));
        for m in MODES {
            let actual = f.checked_complex_partial_sum(&s, 113, m)?;
            assert_eq!(actual, g.checked_complex_partial_sum(&u, 113, m)?);
            let slope = f.checked_complex_partial_sum_derivative(&s, 113, m)?;
            let d = g.checked_complex_partial_sum_derivative(&u, 113, m)?;
            assert_eq!(slope, Complex::new(d.re.ldexp(3), d.im.ldexp(3)));
            if s.im.is_zero() {
                assert_eq!(actual.im.is_sign_negative(), s.im.is_sign_negative());
                assert_eq!(slope.im.is_sign_negative(), s.im.is_sign_negative());
            }
        }
        #[cfg(feature = "interval")]
        {
            let b = f.enclose_complex_sum(&s, &Rational::ZERO, 0, 96)?;
            let d = f.enclose_complex_sum_derivative(&s, &Rational::ZERO, 0, 96)?;
            let v = g.checked_complex_partial_sum(&u, 191, Nearest)?;
            let w = g.checked_complex_partial_sum_derivative(&u, 191, Nearest)?;
            assert!(b.re.contains(&v.re) && b.im.contains(&v.im));
            assert!(d.re.contains(&w.re.ldexp(3)) && d.im.contains(&w.im.ldexp(3)));
        }
    }
    Ok(())
}

#[test]
fn precision_and_height_limits() -> Result<()> {
    let a = DirichletSeries::zeta(3)?;
    assert_eq!(
        a.checked_partial_sum_derivative(&point(0., 0.).re, 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        a.checked_complex_partial_sum_derivative(&point(0., 65537.), 20, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        a.checked_partial_sum_derivative(&point(0., 0.).re, 8161, Nearest),
        Err(Error::ResourceLimit)
    );
    Ok(())
}

#[cfg(feature = "interval")]
#[test]
fn infinite_derivative_with_logarithmic_tail() -> Result<()> {
    for n in [0, 1, 2, 100] {
        let a = DirichletSeries::zeta(n)?;
        for s in [point(1.0625, 0.), point(2., 3.), point(12., -4.)] {
            let enclosure = a.enclose_complex_sum_derivative(&s, &Rational::ONE, 0, 100)?;
            let z = s.checked_zeta_derivative(180, Nearest)?;
            assert!(enclosure.re.contains(&z.re));
            assert!(enclosure.im.contains(&z.im));
            if s.im.is_zero() {
                assert!(enclosure.im.width().is_zero());
                let r = a.enclose_sum_derivative(&s.re, &Rational::ONE, 0, 100)?;
                assert_eq!(r.lower(), enclosure.re.lower());
                assert_eq!(r.upper(), enclosure.re.upper());
            }
        }
    }
    let a = DirichletSeries::zeta(128)?;
    let t = point(15., 0.).re;
    let r = a.enclose_sum_derivative(&t, &Rational::ONE, 0, 110)?;
    for m in MODES {
        assert_eq!(
            r.unique_rounding(53, m)?,
            Some(t.checked_zeta_derivative(53, m)?)
        );
    }
    assert_eq!(
        a.enclose_sum_derivative(&t, &Rational::ONE, 14, 110)
            .unwrap_err(),
        Error::Domain
    );
    assert_eq!(
        a.enclose_sum_derivative(&t, &Rational::from(-1), 0, 110)
            .unwrap_err(),
        Error::Domain
    );
    let s = point(-1.5, 1.);
    let r = a.enclose_complex_sum_derivative(&s, &Rational::ZERO, i32::MAX, 90)?;
    let expected = a.checked_complex_partial_sum_derivative(&s, 168, Nearest)?;
    assert!(r.re.contains(&expected.re) && r.im.contains(&expected.im));
    Ok(())
}
