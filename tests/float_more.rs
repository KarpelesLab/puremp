//! Exact boundaries for roots, common logarithms and means.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

fn f(x: i64) -> Float {
    Float::from_int(&Int::from(x), 64, Nearest)
}
#[test]
fn perfect_powers_and_midpoints() {
    for k in [3, 4, 5, 7, 11, 32, 65] {
        for x in [5i64, 7, 31, 12345] {
            let power = Int::from(x).pow(k.into());
            for sign in [1, -1] {
                if sign < 0 && k % 2 == 0 {
                    continue;
                }
                let n = &power * Int::from(sign);
                let value = Float::from_int(&n, n.bit_len() as u64, Nearest);
                for mode in [
                    Nearest,
                    TowardPositive,
                    TowardNegative,
                    TowardZero,
                    AwayFromZero,
                ] {
                    for p in [1, 2, 3, 10, 53, 64] {
                        assert_eq!(
                            value.checked_rootn(k, p, mode).unwrap(),
                            f(x * sign).round(p, mode)
                        );
                    }
                }
            }
        }
    }
    assert_eq!(f(-8).cbrt(32, Nearest), f(-2));
    assert!(Float::neg_zero(3).cbrt(53, Nearest).is_sign_negative());
    assert_eq!(f(-16).checked_rootn(4, 7, Nearest), Err(Error::Domain));
    assert_eq!(f(9).checked_rootn(0, 7, Nearest), Err(Error::Domain));
    assert_eq!(
        f(0).checked_recip_sqrt(7, Nearest),
        Err(Error::DivisionByZero)
    );
    assert_eq!(
        f(7).checked_rootn(u32::MAX, 53, Nearest),
        Err(Error::ResourceLimit)
    );
    for e in [i64::MIN, i64::MAX, -123, 0, 1, 128] {
        let x = Float::from_int_exp(&Int::ONE, e, 1, Nearest);
        let inv = x.recip_sqrt(128, Nearest);
        assert_eq!(inv.mul(&x, 128, Nearest), x.sqrt(128, Nearest));
    }
}
#[test]
fn decimal_powers_and_means() {
    for m in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        for n in [0, 1, 2, 5, 7, 10, 53, 100, 999] {
            let power = Int::pow10(n);
            let exact = Float::from_int(&power, u64::from(power.bit_len()), Nearest);
            for p in [2, 53, 256] {
                assert_eq!(f(n as i64).checked_exp10(p, m).unwrap(), exact.round(p, m));
                assert_eq!(exact.log10(p, m), f(n as i64).round(p, m));
                assert_eq!(f(n as i64).agm(&f(n as i64), p, m), f(n as i64).round(p, m));
            }
        }
    }
    assert_eq!(f(1).agm(&f(2), 128, Nearest).to_f64(), 1.4567910310469068);
    assert_eq!(f(-3).checked_agm(&f(2), 32, Nearest), Err(Error::Domain));
    assert_eq!(f(0).checked_log10(32, Nearest), Err(Error::Domain));
    assert_eq!(
        Float::eval(
            "agm(3,3)+log10(exp10(2))+cbrt(-8)+recip_sqrt(4)",
            64,
            Nearest
        )
        .unwrap()
        .to_f64(),
        3.5
    );
}
