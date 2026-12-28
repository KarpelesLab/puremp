//! Arithmetic limits on reduced fractions.
#![cfg(feature = "rational")]

use puremp::{Error, Int, Limits, Rational};

fn fraction(n: i32, d: i32) -> Rational {
    Rational::new(Int::from(n), Int::from(d))
}

#[test]
fn rational_inputs_are_checked_before_shortcuts() {
    let limits = Limits::new(8, 8, 0);
    assert_eq!(limits.parse_rational("256/256"), Ok(Rational::ONE));
    assert_eq!(
        limits.parse_rational("000000001"),
        Err(Error::ResourceLimit)
    );
    assert_eq!(limits.check_rational(&fraction(-255, 254)), Ok(()));
    assert_eq!(
        Limits::new(0, 0, 0).check_rational(&Rational::ZERO),
        Err(Error::ResourceLimit)
    );
    for x in [fraction(-256, 255), fraction(-255, 256)] {
        assert_eq!(limits.check_rational(&x), Err(Error::ResourceLimit));
        assert_eq!(
            limits.mul_rational(&x, &Rational::ZERO),
            Err(Error::ResourceLimit)
        );
        assert_eq!(
            limits.mul_rational(&Rational::ZERO, &x),
            Err(Error::ResourceLimit)
        );
        assert_eq!(limits.div_rational(&x, &x), Err(Error::ResourceLimit));
        assert_eq!(limits.pow_rational(&x, 0), Err(Error::ResourceLimit));
    }
}

#[test]
fn large_cross_factors_cancel_before_growth_checks() {
    let limits = Limits::new(0, 4100, 0);
    let a = Int::ONE.mul_2k(4096);
    let b = a.add_u64(1);
    let x = Rational::new(b.mul_u64(3).neg(), a.mul_u64(5));
    let y = Rational::new(a.mul_u64(7), b.mul_u64(11));
    assert_eq!(limits.mul_rational(&x, &y), Ok(fraction(-21, 55)));
    assert_eq!(
        limits.div_rational(&x, &y.recip().neg()),
        Ok(fraction(21, 55))
    );
    assert_eq!(limits.mul_rational(&x, &x.recip()), Ok(Rational::ONE));
    assert_eq!(limits.div_rational(&x, &x), Ok(Rational::ONE));
    assert_eq!(limits.mul_rational(&x, &x), Err(Error::ResourceLimit));
    assert_eq!(limits.div_rational(&x, &y), Err(Error::ResourceLimit));
}

#[test]
fn rational_products_match_exact_reduced_results() {
    let inputs: Vec<_> = (-7..=7)
        .flat_map(|n| (1..=7).map(move |d| fraction(n, d)))
        .collect();
    // All inputs fit. A three-bit budget rejects many unreduced products.
    for bits in 3..=6 {
        let limits = Limits::new(0, bits, 0);
        let bounded = |r: Rational| limits.check_rational(&r).map(|()| r);
        for x in &inputs {
            for y in &inputs {
                assert_eq!(limits.mul_rational(x, y), bounded(x.mul(y)));
                assert_eq!(
                    limits.div_rational(x, y),
                    x.checked_div(y).and_then(bounded)
                );
            }
        }
    }
}

#[test]
fn signed_powers_check_both_components_and_zero() {
    let limits = Limits::new(0, 8, 0);
    let x = fraction(-2, 3);
    assert_eq!(limits.pow_rational(&x, -5), Ok(fraction(-243, 32)));
    assert_eq!(limits.pow_rational(&Rational::ZERO, 0), Ok(Rational::ONE));
    assert_eq!(
        limits.pow_rational(&Rational::ZERO, i32::MIN),
        Err(Error::DivisionByZero)
    );
    assert_eq!(
        limits.pow_rational(&Rational::MINUS_ONE, i32::MIN),
        Ok(Rational::ONE)
    );
    assert_eq!(
        limits.pow_rational(&Rational::MINUS_ONE, i32::MAX),
        Ok(Rational::MINUS_ONE)
    );
    for exponent in [i32::MIN, -6, 6, i32::MAX] {
        for base in [&x, &x.recip()] {
            assert_eq!(
                limits.pow_rational(base, exponent),
                Err(Error::ResourceLimit)
            );
        }
    }
    for n in -9..=9 {
        for d in 1..=9 {
            let base = fraction(n, d);
            for exponent in -8..=8 {
                let want = base
                    .checked_pow(exponent)
                    .and_then(|value| limits.check_rational(&value).map(|()| value));
                assert_eq!(limits.pow_rational(&base, exponent), want);
            }
        }
    }
}
