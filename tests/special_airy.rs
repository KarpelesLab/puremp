//! Independent references from mpmath with 100 digits.
#![cfg(feature = "float")]
use puremp::{Error, Float, Rational, RoundingMode::*};

#[test]
fn airy() {
    for (x, ai, bi) in [
        (
            0.0,
            "0.3550280538878172392600631860041831763979791741991772405833",
            "0.6149266274460007351509223690936135535947281886485965050409",
        ),
        (
            -0.375,
            "0.4485444615376431759253850300680208363334092803955289913558",
            "0.4421611876684603788932045421978172252592248985722715995317",
        ),
        (
            1.25,
            "0.09964454475691667147460101896242275325265758985347127051168",
            "1.484388275495106121182301537940592974877311542309103450182",
        ),
        (
            -7.0,
            "0.1842808352505056372799415198167189622996194229592720517483",
            "0.2937620718544140201236471886909493636267666450987274563396",
        ),
        (
            25.0,
            "0.00000000000000000000000000000000000008116026824691386683758343296410234497191176592178879904195",
            "392203077804138177380385011215849345.6544342048415227931048",
        ),
    ] {
        let x = Float::from_f64(x, 128, Nearest);
        for m in [Nearest, TowardNegative, TowardPositive] {
            for (value, r) in [
                (x.checked_airy_ai(100, m), ai),
                (x.checked_airy_bi(100, m), bi),
            ] {
                assert_eq!(
                    value,
                    Ok(Float::from_rational(
                        &r.parse::<Rational>().unwrap(),
                        100,
                        m
                    ))
                );
            }
        }
    }
    assert_eq!(
        Float::from_f64(4294967297., 53, Nearest).checked_airy_ai(53, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Float::nan(10).checked_airy_bi(53, Nearest),
        Err(Error::Domain)
    );
}
