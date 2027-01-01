//! Independent mpmath 1.4.1 reference values at 110 or more decimal digits.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Float, Rational,
    RoundingMode::{self, *},
    lfunctions::{
        DirichletCharacter as Chi, checked_completed_zeta_derivative, checked_gamma_c_derivative,
        checked_gamma_r_derivative,
    },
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

fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

#[test]
fn completed_zeta_and_character_derivatives() {
    let quartic = quartic();
    let cubic = Chi::from_exponents(
        7,
        3,
        &[None, Some(0), Some(2), Some(1), Some(1), Some(2), Some(0)],
    )
    .unwrap();
    // At trivial zeros the reference uses two derivatives of the full
    // Hurwitz sum and the first two Laurent coefficients of gamma.
    for (chi, s, x, y) in [
        (
            Chi::principal(1).unwrap(),
            z(-2., 0.),
            "0.13754328717772893243404121893843976810233657169850923626620918704468194851411",
            "0",
        ),
        (
            Chi::principal(1).unwrap(),
            z(-2.25, 1.5),
            "0.000597502444315388848645634189026879266453438457293328601066895244905074619204383",
            "0.0677942940728350665486206472475473411633071299712901696798194693340908590756088",
        ),
        (
            quartic.clone(),
            z(-1., 0.),
            "-0.415412923361100828652885017072467402846649922428465614916486330394533637985718",
            "-0.31197385375193235541523040185752357554631974166785859907912601867834636103546",
        ),
        (
            quartic.induce(10).unwrap(),
            z(-3., 0.),
            "-8.4963187492731320608354078110798636529150344613768625610574846170561291417183",
            "13.3155076243051412756469214961651811247421412980155550434070446806699335405005",
        ),
        (
            quartic.clone(),
            z(1., 0.),
            "0.168557302187307019740172100425163874183150169871749722946895711100074372271192",
            "-0.0885689327182029563445684216856726908965604414223757123334413154431716049465296",
        ),
        (
            quartic.induce(55).unwrap(),
            z(0., 0.),
            "10.6699603766046705704607394160415458246301742131884794797510574069575477193272",
            "3.55665345886822352348691313868051527487672473772949315991701913565251590644242",
        ),
        (
            cubic.clone(),
            z(-2., 0.),
            "-1.19389724217599546223160961360039506073541946212035280060133471064623692996552",
            "0.60273671197137657127633662513910928822127999232229000220026405707946542657707",
        ),
        (
            cubic.induce(14).unwrap(),
            z(2., -1.5),
            "0.407365207351384670005675808703190115181253907792420841421737603722725368017018",
            "-2.32883819384628720707458411846054359576089967868906532898563543991279891314864",
        ),
        (
            Chi::quadratic(-4).unwrap(),
            z(0.5, 3.25),
            "0",
            "0.239668483337440555037215197848548233237075103646835724213351354984345735747035",
        ),
        (
            Chi::principal(6).unwrap(),
            z(1.25, 0.75),
            "1.28098523332279617084791350943668543295440906893410058246990568886694368972236",
            "0.936697755577985299198738366099840067457983205380354972976443791937329665819226",
        ),
    ] {
        for (p, m) in [
            (1, Nearest),
            (62, TowardZero),
            (97, TowardPositive),
            (143, TowardNegative),
            (163, AwayFromZero),
        ] {
            let expected = Ok(C::new(f(x, p, m), f(y, p, m)));
            assert_eq!(
                chi.checked_completed_l_derivative(&s, p, m),
                expected,
                "χ={chi:?} s={s:?} p={p}"
            );
            if chi.modulus() == 1 {
                assert_eq!(checked_completed_zeta_derivative(&s, p, m), expected);
            }
        }
    }
}

#[test]
fn derivative_reflection_and_exact_zeros() {
    let beta = Chi::quadratic(-4).unwrap();
    let p = 97;
    let zero = z(0., 0.);
    let half = z(0.5, 0.);
    for m in MODES {
        for chi in [
            Chi::principal(1).unwrap(),
            beta.clone(),
            Chi::quadratic(5).unwrap(),
        ] {
            assert_eq!(
                chi.checked_completed_l_derivative(&half, p, m),
                Ok(zero.clone())
            );
            assert!(
                chi.checked_completed_l_derivative(&z(0.5, 3.), p, m)
                    .unwrap()
                    .re
                    .is_zero()
            );
            let d = chi
                .checked_completed_l_derivative(&z(-3., 0.125), p, m)
                .unwrap();
            let opposite = match m {
                TowardPositive => TowardNegative,
                TowardNegative => TowardPositive,
                _ => m,
            };
            assert_eq!(
                chi.checked_completed_l_derivative(&z(4., -0.125), p, opposite),
                Ok(C::new(d.re.neg(), d.im.neg()))
            );
        }
        for chi in [
            Chi::principal(30).unwrap(),
            beta.induce(4 * 5 * 13).unwrap(),
            quartic().induce(5 * 11 * 31).unwrap(),
        ] {
            assert_eq!(
                chi.checked_completed_l_derivative(&zero, p, m),
                Ok(zero.clone())
            );
        }
        for (q, expected) in [
            (
                4,
                "-0.917364961966146177720464608180952229731462343334591787368200445733811973534911",
            ),
            (
                6,
                "-0.761500010418808986429122716836503885642301623352362877850964428868994583030339",
            ),
        ] {
            assert_eq!(
                Chi::principal(q)
                    .unwrap()
                    .checked_completed_l_derivative(&zero, p, m),
                Ok(C::new(f(expected, p, m), Float::zero(p)))
            );
        }
    }
}

#[test]
fn completed_domains() {
    for s in [z(0., 0.), z(1., 0.), z(f64::INFINITY, 0.), z(0., f64::NAN)] {
        assert_eq!(
            checked_completed_zeta_derivative(&s, 73, Nearest),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        Chi::principal(6)
            .unwrap()
            .checked_completed_l_derivative(&z(1., 0.), 73, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        quartic().checked_completed_l_derivative(&z(1., 0.), 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        quartic().checked_completed_l_derivative(&z(1., 0.), 8193, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        checked_completed_zeta_derivative(&z(0.5, 65537.), 73, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn completed_derivatives_at_tiny_heights() {
    // Differentiate the Euler product at t=2^-200 in mpmath at 325
    // decimal digits. The displayed coefficients of t have O(t²) error.
    let p = 113;
    let t = Float::from_f64(1., p, Nearest)
        .checked_ldexp(-12_000)
        .unwrap();
    for (q, residue, imag) in [
        (
            1,
            1.,
            "-1.9995003434363644012964418744098514021403668255536549636462438412200802691498268",
        ),
        (
            4,
            1.,
            "0.057079624918490606806748190419814555071679999533404663592654386551962224255991378",
        ),
        (
            9,
            2.,
            "0.3830569091894899758132611109670498476673844096516144313154234829142398604215123",
        ),
    ] {
        let chi = Chi::principal(q).unwrap();
        let s = C::new(z(1., 0.).re, t.clone());
        for m in MODES {
            let d = chi.checked_completed_l_derivative(&s, p, m).unwrap();
            let lead = Float::from_f64(residue, p, Nearest)
                .checked_ldexp(24_000)
                .unwrap();
            assert_eq!(
                d.re,
                if matches!(m, TowardPositive | AwayFromZero) {
                    lead.next_up()
                } else {
                    lead
                }
            );
            assert_eq!(d.im.checked_ldexp(12_000).unwrap(), f(imag, p, m));
            if q == 1 {
                let opposite = match m {
                    TowardPositive => TowardNegative,
                    TowardNegative => TowardPositive,
                    _ => m,
                };
                let s = C::new(Float::zero(1), t.neg());
                assert_eq!(
                    checked_completed_zeta_derivative(&s, p, opposite),
                    Ok(C::new(d.re.neg(), d.im.neg()))
                );
            }
        }
    }
    for (q, imag) in [
        (
            4,
            "-1.9670032060511293963955013892147445710043678554082720377365080595982301728091676",
        ),
        (
            6,
            "-1.4878252556009560781107039460175103889703416672664610727134105076197174235726676",
        ),
        (
            30,
            "-2.4511739741739872408532214350629835643111443897961246524687152156394648768365991",
        ),
    ] {
        let chi = Chi::principal(q).unwrap();
        let s = C::new(Float::zero(1), t.clone());
        for m in MODES {
            let d = chi.checked_completed_l_derivative(&s, p, m).unwrap();
            assert_eq!(d.im.checked_ldexp(12_000).unwrap(), f(imag, p, m));
            if q != 30 {
                assert_eq!(
                    d.re,
                    chi.checked_completed_l_derivative(&z(0., 0.), p, m)
                        .unwrap()
                        .re
                );
            } else {
                assert!(d.re > Float::zero(p));
            }
        }
    }
}
