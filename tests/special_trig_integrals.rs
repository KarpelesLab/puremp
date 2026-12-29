//! Independent real integral values and checks at rounding boundaries.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, RoundingMode, RoundingMode::*};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardPositive,
    TowardNegative,
    TowardZero,
    AwayFromZero,
];

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

fn exact(s: &str) -> Float {
    Float::from_exact_string(s).unwrap()
}

#[test]
fn branches_precision_and_signed_zeros() {
    for z in [Float::zero(4), Float::neg_zero(4)] {
        let s = z.checked_si(53, Nearest).unwrap();
        assert!(s.is_zero() && s.is_sign_negative() == z.is_sign_negative());
        let c = z.checked_cin(53, Nearest).unwrap();
        assert!(c.is_zero() && !c.is_sign_negative());
        assert_eq!((s.precision(), c.precision()), (53, 53));
        assert_eq!(z.checked_ci(53, Nearest), Err(Error::Domain));
        assert_eq!(z.checked_si_ci(53, Nearest), Err(Error::Domain));
    }
    let minus_one = pow2(0).neg();
    assert_eq!(minus_one.checked_ci(53, Nearest), Err(Error::Domain));
    assert_eq!(minus_one.checked_si_ci(53, Nearest), Err(Error::Domain));
    for (x, p, err) in [
        (Float::infinity(4), 53, Error::Domain),
        (Float::nan(4), 53, Error::Domain),
        (pow2(0), 0, Error::Domain),
        (pow2(0), u64::MAX, Error::ResourceLimit),
        (pow2(65537), 53, Error::ResourceLimit),
        (pow2(-65537), 53, Error::ResourceLimit),
        (pow2(15), 65536, Error::ResourceLimit),
    ] {
        for f in [Float::checked_si, Float::checked_ci, Float::checked_cin] {
            assert_eq!(f(&x, p, Nearest), Err(err));
        }
        assert_eq!(x.checked_si_ci(p, Nearest), Err(err));
    }
}

#[test]
fn directed_values_and_phase_reduction() {
    // mpmath at 280 bits rounded to 166 bits. The largest phase
    // exercises argument reduction outside the default 4096-bit guard.
    for (x, s, c, cin) in [
        (
            pow2(0),
            "5530807825570743265051945160622121192201746586857p-162@162",
            "986232771523269320791190624229235078490382188771p-161@160",
            "44862112458880180113780787557807868893407217050811p-167@165",
        ),
        (
            Float::from_int(&Int::from(10), 4, Nearest),
            "77557687174868742966947832398111654028618852153137p-165@166",
            "-68029082893551638252666172891078573431802541819223p-170@166",
            "68404290785830355430315824092728056871732946603323p-164@166",
        ),
        (
            pow2(60),
            "73463084912771502764743215608779744749228030512171p-165@166",
            "-77695692263966796378597742361648122688862370359949p-226@166",
            "61625745997326180336729397045034879623504546879285p-160@166",
        ),
        (
            pow2(65536),
            "73463084912771502742156883195892978055266480390691p-165@166",
            "-21183232721831624752196149303809496932424018572899p-65700@164",
            "4052194446556506562623088277617840568132950266837p-146@162",
        ),
    ] {
        let (s, c, cin) = (exact(s), exact(c), exact(cin));
        for m in MODES {
            let p = 96;
            assert_eq!(x.checked_si_ci(p, m), Ok((s.round(p, m), c.round(p, m))));
            assert_eq!(x.checked_si(p, m), Ok(s.round(p, m)));
            assert_eq!(x.neg().checked_si(p, m), Ok(s.neg().round(p, m)));
            assert_eq!(x.checked_ci(p, m), Ok(c.round(p, m)));
            assert_eq!(x.checked_cin(p, m), Ok(cin.round(p, m)));
            assert_eq!(x.neg().checked_cin(p, m), Ok(cin.round(p, m)));
        }
    }
}

#[test]
fn ci_near_zeros() {
    // The nearest 128-bit inputs to selected Ci zeros and independent
    // mpmath evaluations at those exact inputs. The small result
    // forces retries in both the series and asymptotic expansions.
    for (x, y) in [
        (
            "52446486466689978323843472240428349927p-126@126",
            "-76218328518457999960179589402438749197566777001005p-295@166",
        ),
        (
            "267283576240785976585080445844935930115p-121@128",
            "59863804184141095421576501426400485364584062472023p-295@166",
        ),
        (
            "2764900280078949150590138093988305841p-111@122",
            "-62169432302631331445212363917577492285032517261119p-295@166",
        ),
    ] {
        let (x, y) = (exact(x), exact(y));
        for m in MODES {
            assert_eq!(x.checked_ci(80, m), Ok(y.round(80, m)));
            assert_eq!(x.checked_si_ci(80, m).unwrap().1, y.round(80, m));
        }
    }
}

#[test]
fn crossover_and_cin_identity() {
    let w = 640;
    for p in [1u64, 2, 53, 128, 256] {
        let edge = Float::from_int(&Int::from_u64((3 * (p + 48)).div_ceil(4)), 128, Nearest);
        for x in [edge.next_down(), edge.clone(), edge.next_up()] {
            // At higher precision these arguments always use the
            // ascending series, independently of the asymptotic tail.
            let (sl, cl) = x.checked_si_ci(w, TowardNegative).unwrap();
            let (sh, ch) = x.checked_si_ci(w, TowardPositive).unwrap();
            let cin = |d, ci: &Float| {
                Float::euler_gamma(w, d)
                    .add(&x.ln(w, d), w, d)
                    .sub(ci, w, d)
            };
            let (al, ah) = (cin(TowardNegative, &ch), cin(TowardPositive, &cl));
            for m in MODES {
                let expected = (sl.round(p, m), cl.round(p, m));
                assert_eq!(expected, (sh.round(p, m), ch.round(p, m)));
                assert_eq!(x.checked_si_ci(p, m), Ok(expected));
                assert_eq!(al.round(p, m), ah.round(p, m));
                assert_eq!(x.checked_cin(p, m), Ok(al.round(p, m)));
            }
        }
    }
}

#[test]
fn tiny_first_and_second_terms_decide_the_rounding_direction() {
    let x = pow2(-65536);
    for p in [1, 2, 53, 128, 512] {
        let first = x.round(p, Nearest);
        let square = pow2(-131074).round(p, Nearest);
        for m in MODES {
            let down = matches!(m, TowardZero | TowardNegative);
            let up = matches!(m, TowardZero | TowardPositive);
            assert_eq!(
                x.checked_si(p, m),
                Ok(if down {
                    first.next_down()
                } else {
                    first.clone()
                })
            );
            assert_eq!(
                x.neg().checked_si(p, m),
                Ok(if up {
                    first.neg().next_up()
                } else {
                    first.neg()
                })
            );
            assert_eq!(
                x.neg().checked_cin(p, m),
                Ok(if down {
                    square.next_down()
                } else {
                    square.clone()
                })
            );
        }
    }
    // For this x, x − x³/18 and x²/4 − x⁴/96 are exactly dyadic.
    // Both next terms are positive and over 7000 bits below the grid.
    let x = Float::from_int_exp(&Int::from(3), -4001, 2, Nearest);
    let p = 8192;
    let s = x.sub(
        &Float::from_int_exp(&Int::from(3), -12004, 2, Nearest),
        p,
        Nearest,
    );
    let y = x.mul(&x, p, Nearest).ldexp(-2);
    let c = y.sub(
        &Float::from_int_exp(&Int::from(27), -16009, 5, Nearest),
        p,
        Nearest,
    );
    for m in MODES {
        let upper = matches!(m, TowardPositive | AwayFromZero);
        assert_eq!(
            x.checked_si(p, m),
            Ok(if upper { s.next_up() } else { s.clone() })
        );
        assert_eq!(
            x.checked_cin(p, m),
            Ok(if upper { c.next_up() } else { c.clone() })
        );
    }
}
