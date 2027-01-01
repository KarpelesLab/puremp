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

#[test]
fn logarithm_of_a_difference() {
    let f = |x| Float::from_f64(x, 53, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE, -200, 1, Nearest);
    let one = f(1.);
    let zero = f(0.);
    let near = one.checked_sub(&tiny, 201, Nearest).unwrap();
    for m in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        for (x, y, s) in [
            (
                f(1.),
                f(0.),
                "0.54132485461291810897835635493267029812302209330780585516500183420718579092258",
            ),
            (
                f(-1.),
                f(-2.),
                "-1.45867514538708189102164364506732970187697790669219414483499816579281420907742",
            ),
            (
                f(13.),
                f(-20.),
                "12.9999999999999953411138548965917832056979381590642726686923735718591759549813",
            ),
            (
                f(1.),
                near.clone(),
                "-137.629436111989061883446424291635313615100026872051050824136002209829488286996",
            ),
        ] {
            let reference = Float::eval(s, 224, Nearest).unwrap().round(113, m);
            assert_eq!(x.checked_logsubexp(&y, 113, m), Ok(reference));
        }
        assert_eq!(
            zero.checked_logsubexp(&f(-200.), 113, m),
            f(-200.).checked_log1mexp(113, m)
        );
        let x = one.ldexp(1000);
        let dir = if matches!(m, TowardNegative | TowardZero) {
            x.next_down()
        } else {
            x.clone()
        };
        assert_eq!(x.checked_logsubexp(&zero, 53, m), Ok(dir));
    }
    // The tail decides a halfway tie even when exp(x) cannot be represented.
    assert_eq!(f(1.75).checked_logsubexp(&f(-1e50), 2, Nearest), Ok(f(1.5)));
    assert_eq!(one.checked_logsubexp(&one, 53, Nearest), Err(Error::Domain));
    assert_eq!(
        zero.checked_logsubexp(&one, 53, Nearest),
        Err(Error::Domain)
    );
    assert!(one.logsubexp(&one, 53, Nearest).is_infinite());
    assert!(zero.logsubexp(&one, 53, Nearest).is_nan());
    let inf = f(f64::INFINITY);
    assert!(inf.logsubexp(&inf, 53, Nearest).is_nan());
    assert_eq!(one.logsubexp(&inf.neg(), 53, Nearest), one);
    assert_eq!(inf.logsubexp(&one, 53, Nearest), inf);
}

#[test]
fn repeated_log_sum_preserves_multiplicities() {
    let f = |i: usize| Float::from_f64((i % 11) as f64 / 8., 53, Nearest);
    let mut xs = (0..4096).map(f).collect::<Vec<_>>();
    xs[1729] = Float::from_f64(2., 53, Nearest);
    let expected = Float::checked_logsumexp(&xs, 300, Nearest).unwrap();
    for m in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        for p in [3, 53, 113] {
            let y = expected.round(p, m);
            assert_eq!(Float::checked_logsumexp(&xs, p, m), Ok(y.clone()));
            #[cfg(feature = "parallel")]
            assert_eq!(Float::checked_logsumexp_parallel(&xs, p, m), Ok(y.clone()));
            xs.reverse();
            assert_eq!(Float::checked_logsumexp(&xs, p, m), Ok(y));
        }
    }
}

#[test]
fn second_log1p_and_expm1_terms_land_on_breakpoints() -> puremp::Result<()> {
    // The cubic term is nonzero, points away from zero and falls well
    // below the last bit of the exact two-term sum.
    for n in [-13, -1, 1, 23] {
        let p = 16497;
        let x = Float::from_int_exp(&Int::from(n), -12005, p, Nearest);
        let half_square = x.checked_mul(&x, p, Nearest)?.checked_ldexp(-1)?;
        for exp in [false, true] {
            let truncation = if exp {
                x.checked_add(&half_square, p, Nearest)?
            } else {
                x.checked_sub(&half_square, p, Nearest)?
            };
            for m in [
                Nearest,
                TowardNegative,
                TowardPositive,
                TowardZero,
                AwayFromZero,
            ] {
                let expected = match (m, n < 0) {
                    (AwayFromZero | TowardNegative, true) => truncation.next_down(),
                    (AwayFromZero | TowardPositive, false) => truncation.next_up(),
                    _ => truncation.clone(),
                };
                let answer = if exp {
                    x.checked_expm1_with_limit(p, m, p)?
                } else {
                    x.checked_log1p_with_limit(p, m, p)?
                };
                assert_eq!(answer, expected);
            }
        }
    }
    Ok(())
}
