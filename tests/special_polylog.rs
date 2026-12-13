//! Independent references from mpmath with 100 digits.
#![cfg(feature = "float")]
use puremp::{Error, Float, Rational, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}
#[test]
fn polylog() {
    for (n, x, r) in [
        (
            -6,
            -2.0,
            "0.4032921810699588477366255144032921810699588477366255144033",
        ),
        (
            -2,
            1.75,
            "-11.40740740740740740740740740740740740740740740740740740741",
        ),
        (
            0,
            0.25,
            "0.3333333333333333333333333333333333333333333333333333333333",
        ),
        (
            1,
            -1.25,
            "-0.810930216216328763956026230928698273143980846924988395228",
        ),
        (
            2,
            0.5,
            "0.5822405264650125059026563201596801087441984748061264254343",
        ),
        (
            3,
            -0.75,
            "-0.6917036036904594510141448426629230968674070473530132220131",
        ),
        (
            4,
            0.875,
            "0.9349429281290232165864642447248987786917817433173258341758",
        ),
        (
            2,
            -0.9375,
            "-0.7787624450878221170845679564701907680101764716954449670547",
        ),
        (
            3,
            -1.0,
            "-0.9015426773696957140498036211335874930737397192553741613442",
        ),
        (
            2,
            -1.125,
            "-0.9076442825164287791659741657902442370979764514355352594118",
        ),
        (
            5,
            -4.0,
            "-3.646912367305734317706559261203230556051430494582854122069",
        ),
    ] {
        let x = f(x);
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            assert_eq!(
                x.checked_polylog(n, 100, m),
                Ok(Float::from_rational(
                    &r.parse::<Rational>().unwrap(),
                    100,
                    m
                )),
                "{n} {x} {m:?}"
            );
        }
    }
}
#[test]
fn exact_and_domains() {
    assert_eq!(f(0.5).checked_polylog(-3, 128, Nearest), Ok(f(26.)));
    assert_eq!(
        f(1.).checked_polylog(3, 128, Nearest),
        f(3.).checked_zeta(128, Nearest)
    );
    assert_eq!(f(1.).checked_polylog(1, 128, Nearest), Err(Error::Domain));
    assert_eq!(f(2.).checked_polylog(4, 128, Nearest), Err(Error::Domain));
    assert_eq!(
        f(-1.).checked_polylog(i64::MIN, 128, Nearest),
        Err(Error::ResourceLimit)
    );
    assert!(
        f(-0.)
            .checked_polylog(4, 128, Nearest)
            .unwrap()
            .is_sign_negative()
    );
}
