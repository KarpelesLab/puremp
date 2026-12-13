//! Directed rounding near exact leading terms.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

#[test]
fn tiny_signed_terms() {
    let f = |x| Float::from_f64(x, 128, Nearest);
    for exp in [-10000, -65536] {
        let t = Float::from_int_exp(&Int::ONE, exp, 128, Nearest);
        for p in [1, 2, 53, 127, 512] {
            let one = f(1.).round(p, Nearest);
            for m in [
                Nearest,
                TowardZero,
                TowardPositive,
                TowardNegative,
                AwayFromZero,
            ] {
                let greater = if matches!(m, TowardPositive | AwayFromZero) {
                    one.next_up()
                } else {
                    one.clone()
                };
                let smaller = if matches!(m, TowardNegative | TowardZero) {
                    one.next_down()
                } else {
                    one.clone()
                };
                assert_eq!(t.checked_bessel_i(0, p, m), Ok(greater.clone()));
                assert_eq!(t.neg().checked_bessel_j(0, p, m), Ok(smaller.clone()));
                assert_eq!(
                    t.checked_hypergeometric_0f1(&f(-1.5), p, m),
                    Ok(smaller.clone())
                );
                assert_eq!(
                    t.checked_hypergeometric_1f1(&f(-0.5), &f(-1.5), p, m),
                    Ok(greater.clone())
                );
                assert_eq!(
                    t.neg()
                        .checked_hypergeometric_2f1(&f(1.), &f(1.), &f(2.), p, m),
                    Ok(smaller.clone())
                );
                assert_eq!(
                    t.checked_hypergeometric_pfq(&[f(0.5)], &[], p, m),
                    Ok(greater.clone())
                );
                assert_eq!(
                    t.neg()
                        .checked_hypergeometric_pfq(&[f(0.5)], &[f(0.5)], p, m),
                    Ok(smaller)
                );
                let first = t.checked_ldexp(-1).unwrap().round(p, Nearest);
                let lower = if matches!(m, TowardNegative | TowardZero) {
                    first.next_down()
                } else {
                    first
                };
                assert_eq!(t.checked_bessel_j(1, p, m), Ok(lower));
            }
        }
        assert_eq!(
            t.checked_hypergeometric_0f1(&f(-1.), 53, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(
            t.checked_hypergeometric_pfq(&[f(1.), f(2.)], &[], 53, Nearest),
            Err(Error::Domain)
        );
        // Tiny denominator makes the first correction large.
        assert_eq!(t.checked_hypergeometric_0f1(&t, 53, Nearest), Ok(f(2.)));
    }
}
