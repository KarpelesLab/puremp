//! Independent mpmath 1.4.1 reference values at 160 decimal digits.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Float, Rational,
    RoundingMode::{self, *},
    lfunctions::{checked_gamma_c_derivative, checked_gamma_r_derivative},
};

type C = Complex<Float>;
fn z(re: f64, im: f64) -> C {
    C::new(
        Float::from_f64(re, 64, Nearest),
        Float::from_f64(im, 64, Nearest),
    )
}

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardZero,
    AwayFromZero,
    TowardPositive,
    TowardNegative,
];
fn f(text: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&text.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn archimedean_slopes() {
    let p = 146;
    for mode in MODES {
        let expected = |x, y| Ok(C::new(f(x, p, mode), f(y, p, mode)));
        let s = z(-2.25, 1.5);
        assert_eq!(
            checked_gamma_r_derivative(&s, p, mode),
            expected(
                "-2.6443878909325840004806421693327880208203666011550468132567225336282018711956",
                "2.1162055036771325816935307030819317818737845766622146034098650243787526451952",
            )
        );
        assert_eq!(
            checked_gamma_c_derivative(&s, p, mode),
            expected(
                "-1.3684953502299372859402450693019836911844363396087198875603779229614688968169",
                "-11.068999881096124655063836561832363418071762497446509198100182340297389712732",
            )
        );
        assert_eq!(
            checked_gamma_r_derivative(&z(-1., 0.), p, mode),
            expected(
                "3.4816383655483794817752273128336225267596720731148389858350935207914530719548",
                "0"
            )
        );
    }
    assert_eq!(
        checked_gamma_r_derivative(&z(-2., 0.), p, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        checked_gamma_c_derivative(&z(-1., 0.), p, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        checked_gamma_c_derivative(&z(0., 0.), p, Nearest),
        Err(Error::Domain)
    );
}

#[test]
fn gamma_double_poles() {
    let p = 113;
    let unit = Float::from_f64(1., p, Nearest);
    let t = unit.checked_ldexp(-12_000).unwrap();
    let pole = unit.checked_ldexp(24_001).unwrap();
    for mode in MODES {
        let s = C::new(Float::zero(1), t.clone());
        let r = checked_gamma_r_derivative(&s, p, mode).unwrap();
        let c = checked_gamma_c_derivative(&s, p, mode).unwrap();
        // Both derivatives are strictly above 2/t² by a bounded amount.
        let lead = if matches!(mode, TowardPositive | AwayFromZero) {
            pole.next_up()
        } else {
            pole.clone()
        };
        assert_eq!(r.re, lead);
        assert_eq!(c.re, lead);
        assert_eq!(
            r.im.checked_ldexp(12_000).unwrap(),
            f(
                "-1.333942432519782304030110169472029430169725203140325109780962038263219060452",
                p,
                mode
            )
        );
        assert_eq!(
            c.im.checked_ldexp(12_000).unwrap(),
            f(
                "-18.939043105481054234136618718957721674575340217735189018011292034853016492059",
                p,
                mode
            )
        );
        let s = C::new(z(-2., 0.).re, t.clone());
        let r = checked_gamma_r_derivative(&s, p, mode).unwrap();
        let c = checked_gamma_c_derivative(&s, p, mode).unwrap();
        assert_eq!(
            r.im.checked_ldexp(12_000).unwrap(),
            f(
                "1.704023641076215393035404601542302316939043325138763226269500791377093297482",
                p,
                mode
            )
        );
        assert_eq!(
            c.im.checked_ldexp(12_000).unwrap(),
            f(
                "-116.69566242908143313579774753486018273365334344825489499385959581889622268665",
                p,
                mode
            )
        );
    }
}

#[test]
fn diagonal_gamma_derivative_at_zero() {
    let p = 101;
    let step = Float::from_f64(1., p, Nearest)
        .checked_ldexp(-12_000)
        .unwrap();
    let s = C::new(step.clone(), step);
    let limit = Float::from_f64(1., p, Nearest)
        .checked_ldexp(24_000)
        .unwrap();
    for mode in MODES {
        // -2/s² is purely imaginary on this diagonal and the
        // first correction to that component is strictly negative.
        let lead = if matches!(mode, TowardNegative | TowardZero) {
            limit.next_down()
        } else {
            limit.clone()
        };
        assert_eq!(checked_gamma_r_derivative(&s, p, mode).unwrap().im, lead);
        assert_eq!(checked_gamma_c_derivative(&s, p, mode).unwrap().im, lead);
    }
}
