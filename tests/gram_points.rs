//! Riemann–Siegel theta derivative and the increasing branch of theta.
//! References from mpmath 1.4.1 at 230 decimal digits.
#![cfg(all(feature = "float", feature = "complex"))]

use puremp::{
    Error, Float, Int, Rational,
    RoundingMode::{self, *},
};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

fn f(t: f64) -> Float {
    Float::from_f64(t, 53, Nearest)
}

fn reference(x: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&x.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn theta_slope_is_even() {
    // siegeltheta(t, derivative=1), including both signs of zero.
    for (t, value) in [
        (
            0.,
            "-2.68609170961283279111647874872487114450726962581177692158445131549554728285733969842608886361377552691685987",
        ),
        (
            0.125,
            "-2.5671506858751043759832611366278978063971302265797892148482401765850347531583305514363629805979269321245478",
        ),
        (
            6.25,
            "-0.00318356184183420117105967424506401370187124228328362403817234456072169839181430093401329452379836393944540739",
        ),
        (
            9.,
            "0.179415994467996177018943891522580651528278379697387825819927246543159070985863297814703443286510141737786031",
        ),
        (
            1024.125,
            "2.54685838116294815498782330850804308439567954806887580328167166238150176513957207652074925798997329446405688",
        ),
        (
            1073741824.,
            "9.47826917519450689946008204925893914070157084159962769961610428537426816143318127573461337774608924910900591",
        ),
    ] {
        for p in [1, 81, 257] {
            for m in MODES {
                let want = reference(value, p, m);
                for t in [f(t), f(-t)] {
                    assert_eq!(
                        t.checked_riemann_siegel_theta_derivative(p, m).unwrap(),
                        want,
                        "height {t}, precision {p}, mode {m:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn theta_slope_near_the_minimum() {
    // Adjacent multiples of 2^-224 bracketing the stationary point.
    // Values are scaled by 2^224 after rounding.
    let k: Int = "169573642804167605903082474073666848457697030963209431594450223927720"
        .parse()
        .unwrap();
    for (index, value) in [
        (
            k.clone(),
            "-0.0548287104163027762073457216291578323543456208579766062023274738958121010227353194792659928579338889218024038",
        ),
        (
            k.add_u64(1),
            "0.0248335878313085540558874002762938245886246421455451140320325872482511605351333605478744763373200488274332215",
        ),
    ] {
        let t = Float::from_int_exp(&index, -224, 227, Nearest);
        for m in MODES {
            let d = t.checked_riemann_siegel_theta_derivative(161, m).unwrap();
            assert_eq!(d.checked_ldexp(224).unwrap(), reference(value, 161, m));
        }
    }
}

#[test]
fn theta_slope_limits() {
    let slope = |x: f64, p| f(x).checked_riemann_siegel_theta_derivative(p, Nearest);
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(slope(x, 80), Err(Error::Domain));
    }
    assert_eq!(slope(1., 0), Err(Error::Domain));
    assert_eq!(slope(1., 8161), Err(Error::ResourceLimit));
    assert_eq!(slope(-1073741825., 80), Err(Error::ResourceLimit));
    let tiny = f(1.).checked_ldexp(-12000).unwrap();
    assert_eq!(
        tiny.checked_riemann_siegel_theta_derivative(113, Nearest),
        slope(0., 113)
    );
    let extreme = f(1.).checked_ldexp(-65536).unwrap();
    assert_eq!(
        extreme.checked_riemann_siegel_theta_derivative(80, Nearest),
        Err(Error::ResourceLimit)
    );
}
