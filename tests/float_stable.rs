//! Directed comparisons for scaled tails and logarithmic sums.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

#[test]
fn tails_in_all_modes() {
    // mpmath 1.4.1 at 105 decimal places. Round the reference strings once.
    for m in [
        Nearest,
        TowardZero,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
    ] {
        for (x, want) in [
            (
                -5.,
                "144009798674.661040410589634305882103743955314576201610610621921",
            ),
            (
                -1.,
                "5.00898008076228346630982459821480981469433468423566648618839548",
            ),
            (
                1.,
                "0.427583576155807004410750344490515180820159503164252663745539771",
            ),
            (
                16.,
                "0.0351933778249308375663729748995335197014277721920620256340421986",
            ),
            (
                128.,
                "0.0044075966205011723947338159028827849536152194589081608271992345",
            ),
            (
                10000.,
                "0.0000564189580726808411523515725046664722042862738751771196042314032",
            ),
        ] {
            assert_eq!(
                Float::from_f64(x, 53, Nearest).checked_erfcx(113, m),
                Float::eval(want, 113, m)
            );
        }
        for (x, want) in [
            (
                Float::from_f64(-55., 53, Nearest),
                "-1.2995814250075030736007142505274256425510445219188763699770193288e-24",
            ),
            (
                Float::from_f64(-1., 53, Nearest),
                "-0.45867514538708189102164364506732970187697790669219414483499816579",
            ),
            (
                Float::from_int_exp(&Int::MINUS_ONE, -100, 1, Nearest),
                "-69.314718055994530941723212145818051238002623941928231276350642317",
            ),
        ] {
            let reference = Float::eval(want, 190, Nearest).unwrap().round(113, m);
            assert_eq!(x.checked_log1mexp(113, m), Ok(reference));
        }
    }
}

#[test]
fn erfcx_resolves_both_sides_of_one_for_tiny_arguments() {
    for p in [1, 53, 128] {
        let one = Float::from_int(&Int::ONE, p, Nearest);
        for e in [-(p as i64) - 5, -10000, i64::MIN] {
            let x = Float::from_int_exp(&Int::ONE, e, 1, Nearest);
            for m in [
                Nearest,
                TowardZero,
                TowardNegative,
                TowardPositive,
                AwayFromZero,
            ] {
                let below = match m {
                    TowardNegative | TowardZero => one.next_down(),
                    _ => one.clone(),
                };
                let above = match m {
                    TowardPositive | AwayFromZero => one.next_up(),
                    _ => one.clone(),
                };
                assert_eq!(x.checked_erfcx(p, m), Ok(below), "p={p} e={e} m={m:?}");
                assert_eq!(
                    x.neg().checked_erfcx(p, m),
                    Ok(above),
                    "p={p} e={e} m={m:?}"
                );
            }
        }
    }
}

#[test]
fn exponential_sums_avoid_oversized_intermediates() {
    let x = Float::from_int_exp(&Int::ONE, 1000, 53, Nearest);
    let z = Float::zero(53);
    assert_eq!(x.checked_logaddexp(&x, 53, TowardPositive), Ok(x.next_up()));
    assert_eq!(x.checked_logaddexp(&z, 53, TowardPositive), Ok(x.next_up()));
    assert_eq!(x.neg().checked_logaddexp(&x, 53, TowardNegative), Ok(x));
    assert_eq!(
        Float::checked_logsumexp(&[z.clone(), z.clone(), z.clone()], 120, Nearest),
        Float::from_f64(3., 53, Nearest).checked_ln(120, Nearest)
    );
    assert_eq!(
        Float::checked_logsumexp(&[], 53, Nearest),
        Err(Error::Domain)
    );
    assert!(Float::logsumexp(&[], 53, Nearest).is_infinite());
    assert!(z.log1mexp(53, Nearest).is_infinite());
    assert_eq!(z.erfcx(53, Nearest), Float::from_f64(1., 53, Nearest));
}
