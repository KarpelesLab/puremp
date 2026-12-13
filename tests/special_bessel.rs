//! Independent integer-order Bessel references from mpmath with 110 digits.
#![cfg(feature = "float")]

use puremp::{Error, Float, Rational, RoundingMode::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 120, Nearest)
}

#[test]
fn bessel_enclosures() {
    for (n, x, reference) in [
        (
            0,
            0.125,
            [
                "0.9960975630419852046207689994531747123951775904482831913",
                "1.00391006635335448512784672725246769748359913225764391",
                "-1.389680625143840529155822777450186931436665760648481351",
                "2.207869086744970060007612144849820586385246509762812037",
            ],
        ),
        (
            1,
            3.5,
            [
                "0.1373775273623271857161318971839706953169104975238925818",
                "6.20583492225836547362260925264883198349774392180965553",
                "0.4101884178875118828721196834074010689162198120025391586",
                "0.02223939292592383373856367198226221251596459546704629688",
            ],
        ),
        (
            -3,
            1.125,
            [
                "-0.02738964054694718811362294450263973405612916247465749219",
                "0.03208504372369137182854350760122607646739854396169769147",
                "4.247419118316404126177838172985847970669734367665512336",
                "4.839499416864124637248730101515772568941801784431157134",
            ],
        ),
        (
            7,
            34.0,
            [
                "-0.08079155427274612573062766922682347523134256311453102342",
                "19332823250693.33260980794223317355054801996366220182362",
                "-0.1122675377969995339713415925172803115375766089692716858",
                "0.0000000000000007451018589357974891965821283685248497147696525729388064",
            ],
        ),
    ] {
        let x = f(x);
        for p in [1, 53, 101] {
            for m in [Nearest, TowardPositive, TowardNegative] {
                let actual = [
                    x.checked_bessel_j(n, p, m),
                    x.checked_bessel_i(n, p, m),
                    x.checked_bessel_y(n, p, m),
                    x.checked_bessel_k(n, p, m),
                ];
                for (r, got) in reference.iter().zip(actual) {
                    let exact = r.parse::<Rational>().unwrap();
                    assert_eq!(
                        got,
                        Ok(Float::from_rational(&exact, p, m)),
                        "{n}, {p}, {m:?}, {r}"
                    );
                }
            }
        }
    }
}
#[test]
fn bessel_domain_and_sign() {
    for n in [-3, 1, 2] {
        for (a, b) in [
            (
                f(-2.).checked_bessel_j(n, 53, TowardPositive),
                f(2.).checked_bessel_j(n, 53, TowardNegative),
            ),
            (
                f(-2.).checked_bessel_i(n, 53, TowardPositive),
                f(2.).checked_bessel_i(n, 53, TowardNegative),
            ),
        ] {
            if n % 2 != 0 {
                assert_eq!(a.unwrap(), b.unwrap().neg());
            }
        }
    }
    assert_eq!(f(0.).checked_bessel_j(0, 53, Nearest), Ok(f(1.)));
    assert_eq!(f(0.).checked_bessel_i(4, 53, Nearest), Ok(f(0.)));
    assert_eq!(f(-1.).checked_bessel_y(3, 53, Nearest), Err(Error::Domain));
    assert_eq!(f(0.).checked_bessel_k(3, 53, Nearest), Err(Error::Domain));
    assert_eq!(
        f(1.).checked_bessel_j(i64::MIN, 53, Nearest),
        Err(Error::ResourceLimit)
    );
}
