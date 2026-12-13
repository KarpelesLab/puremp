//! Directed Carlson reductions and Jacobi duplication against independent
//! mpmath references generated with 100 decimal digits.
#![cfg(feature = "float")]
use puremp::{Error, Float, Rational, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 80, Nearest)
}

#[test]
fn real_elliptic_integrals() {
    for (parameter, n, phi, reference) in [
        (
            0.5,
            0.25,
            0.75,
            [
                "1.854074677301371918433850347195260046217598823521766906",
                "1.350643881047675502520174735338725841349522366924354545",
                "2.167619360766555959906157571538397474939143010482124086",
                "0.785381841639308415040695231202441817572888604673497268",
                "0.7173507160771666166041592589516102413567617601183139815",
                "0.8221232750031786428742577053882972928032443781458844625",
            ],
        ),
        (
            -1.25,
            -0.5,
            2.5,
            [
                "1.269494277963332989846406427062491354360796888587651751",
                "1.983179948661323723916457878472884062091260356040812586",
                "1.057911898302777491538672022552076128633997407156376459",
                "1.939767567693202754906869676109784752044999091973060553",
                "3.277124259674784488305318786922517602585686114636235917",
                "1.549158214413484956310435013678277717358679931513745712",
            ],
        ),
        (
            0.875,
            0.125,
            -4.5,
            [
                "2.473596173751343911975589752733039465814949514886034453",
                "1.124617325119752213158613719354261980647792942413165015",
                "2.688425905202486224144190350961018667631206379585160397",
                "-6.847670051723603208993105946410063863851772506105278853",
                "-3.29501024745973345946618381742733165631963574308718343",
                "-7.411623946726143488201613516001342644454831918615534518",
            ],
        ),
    ] {
        let m = f(parameter);
        for mode in [Nearest, TowardPositive, TowardNegative] {
            let p = 71;
            let actual = [
                m.checked_elliptic_k(p, mode),
                m.checked_elliptic_e(p, mode),
                m.checked_elliptic_pi(&f(n), p, mode),
                m.checked_elliptic_f(&f(phi), p, mode),
                m.checked_incomplete_elliptic_e(&f(phi), p, mode),
                m.checked_incomplete_elliptic_pi(&f(n), &f(phi), p, mode),
            ];
            for (y, s) in actual.into_iter().zip(reference) {
                assert_eq!(
                    y,
                    Ok(Float::from_rational(
                        &s.parse::<Rational>().unwrap(),
                        p,
                        mode
                    ))
                );
            }
        }
    }
}

#[test]
fn elliptic_limits() {
    let (p, m) = (50, Nearest);
    assert_eq!(f(1.).checked_elliptic_e(p, m), Ok(f(1.)));
    assert_eq!(f(0.).checked_elliptic_f(&f(7.), p, m), Ok(f(7.)));
    assert_eq!(
        f(1.).checked_incomplete_elliptic_e(&f(-0.5), p, m),
        f(-0.5).checked_sin(p, m)
    );
    assert_eq!(f(1.).checked_elliptic_f(&f(2.), p, m), Err(Error::Domain));
    assert_eq!(f(1.).checked_elliptic_k(p, m), Err(Error::Domain));
    assert_eq!(f(0.5).checked_elliptic_pi(&f(1.), p, m), Err(Error::Domain));
    assert_eq!(f(0.5).checked_elliptic_k(0, m), Err(Error::Domain));
    assert_eq!(
        f(0.5).checked_elliptic_pi(&f(0.), p, m),
        f(0.5).checked_elliptic_k(p, m)
    );
}

#[test]
fn jacobi_functions() {
    for (parameter, u, values) in [
        (
            0.5,
            0.75,
            [
                "0.6585147441299966807918415147240154341731484968329167465",
                "0.7525678253575587203122018668534561352754530063306628763",
                "0.8849741046390580693255324808715632763015447094772027558",
            ],
        ),
        (
            0.875,
            -4.5,
            [
                "-0.4211871172974351340310533912288733312065589251527851821",
                "-0.9069737660057630452551607736930903592811803425293249429",
                "0.9191170957472404889522746331986512251229440076110664564",
            ],
        ),
        (
            0.5,
            13.,
            [
                "-0.9998846751889595260319836822072444204872778289609179142",
                "0.01518671532191561214444824971185353953340433884801578897",
                "0.7071883187391703893086157007482833407769271310365195685",
            ],
        ),
    ] {
        let (m, u) = (f(parameter), f(u));
        for mode in [Nearest, TowardPositive, TowardNegative] {
            let p = 71;
            let actual = [
                m.checked_jacobi_sn(&u, p, mode),
                m.checked_jacobi_cn(&u, p, mode),
                m.checked_jacobi_dn(&u, p, mode),
            ];
            for (y, s) in actual.into_iter().zip(values) {
                assert_eq!(
                    y,
                    Ok(Float::from_rational(
                        &s.parse::<Rational>().unwrap(),
                        p,
                        mode
                    ))
                );
            }
        }
    }
    let u = f(2.);
    assert_eq!(
        f(1.).checked_jacobi_sn(&u, 80, Nearest),
        u.checked_tanh(80, Nearest)
    );
    assert_eq!(
        f(0.).checked_jacobi_cn(&u, 80, Nearest),
        u.checked_cos(80, Nearest)
    );
    assert_eq!(f(0.5).checked_jacobi_dn(&f(0.), 80, Nearest), Ok(f(1.)));
    assert_eq!(
        f(1.25).checked_jacobi_sn(&u, 80, Nearest),
        Err(Error::Domain)
    );
}
