//! Independent Euler–Maclaurin reference checks using mpmath with 100 digits.
#![cfg(feature = "float")]

use puremp::{Error, Float, Rational, RoundingMode::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 120, Nearest)
}

#[test]
fn hurwitz() {
    for (s, a, reference) in [
        (
            0.75,
            1.25,
            "-3.766019088933342584405678991375348647130694509934341666",
        ),
        (
            2.0,
            1.5,
            "0.9348022005446793094172454999380755676568497036203953132",
        ),
        (
            -0.5,
            3.125,
            "-2.822505005496672854822037887003162407555326737409921281",
        ),
        (
            -3.0,
            2.75,
            "-5.781705729166666666666666666666666666666666666666666667",
        ),
        (
            -5.75,
            0.625,
            "0.003397070679500729482907521916394312200715046102310593394",
        ),
        (
            5.75,
            7.125,
            "0.00002580160688899137012023521545077363582150881034540664138",
        ),
    ] {
        let r = reference.parse::<Rational>().unwrap();
        for mode in [Nearest, TowardNegative, TowardPositive] {
            assert_eq!(
                f(s).checked_hurwitz_zeta(&f(a), 100, mode),
                Ok(Float::from_rational(&r, 100, mode)),
                "{s} {a}"
            );
        }
    }
    assert_eq!(
        f(1.).checked_hurwitz_zeta(&f(0.5), 32, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        f(2.).checked_hurwitz_zeta(&f(-0.5), 32, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(f(-6.).checked_hurwitz_zeta(&f(0.5), 32, Nearest), Ok(f(0.)));
    assert_eq!(
        f(0.).checked_hurwitz_zeta(&f(0.75), 32, Nearest),
        Ok(f(-0.25))
    );
}
#[test]
fn psi() {
    for (n, a, reference) in [
        (
            0,
            0.25,
            "-4.227453533376265408089530146096683577367244438708242272",
        ),
        (
            0,
            -0.75,
            "-2.894120200042932074756196812763350244033911105374908938",
        ),
        (
            1,
            2.5,
            "0.4903577561002348649728010554936311232124052591759508688",
        ),
        (
            2,
            -0.625,
            "-30.77011849703414401759315471776719110016710111007975186",
        ),
        (
            5,
            -3.25,
            "492231.2373357213377281534349182431528544661315208820854",
        ),
        (
            6,
            10.25,
            "-0.0001371698823637277363892360027351646637361469221368432339",
        ),
    ] {
        let r = reference.parse::<Rational>().unwrap();
        for mode in [Nearest, TowardNegative, TowardPositive] {
            assert_eq!(
                f(a).checked_polygamma(n, 100, mode),
                Ok(Float::from_rational(&r, 100, mode)),
                "{n} {a}"
            );
        }
    }
    assert_eq!(
        f(1.).checked_digamma(128, Nearest),
        Ok(Float::euler_gamma(128, Nearest).neg())
    );
    assert_eq!(f(-1.).checked_digamma(128, Nearest), Err(Error::Domain));
    assert_eq!(
        f(1.).checked_polygamma(u64::MAX, 128, Nearest),
        Err(Error::ResourceLimit)
    );
}
