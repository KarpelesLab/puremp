//! Checked arithmetic, invalid inputs and configurable size bounds.
#![cfg(feature = "int")]

use puremp::{Error, Int, Limits, ModInt};

#[test]
fn integer_domains() {
    let n = Int::from(-29);
    assert_eq!(n.checked_div(&Int::from(4)), Ok(Int::from(-7)));
    assert_eq!(n.checked_rem(&Int::from(4)), Ok(Int::from(-1)));
    assert_eq!(n.checked_div(&Int::ZERO), Err(Error::DivisionByZero));
    assert_eq!(n.checked_rem(&Int::ZERO), Err(Error::DivisionByZero));
    assert_eq!(n.checked_isqrt(), Err(Error::Domain));
    assert_eq!(n.checked_root(0), Err(Error::Domain));
    assert_eq!(n.checked_root(4), Err(Error::Domain));
    assert_eq!(n.checked_root(3), Ok(Int::from(-3)));
    assert_eq!(
        n.checked_modpow(&Int::ONE, &Int::ZERO),
        Err(Error::DivisionByZero)
    );
    assert_eq!(n.checked_modpow(&n, &Int::ONE), Err(Error::Domain));
    assert_eq!(
        n.checked_modpow(&Int::from(2), &Int::from(-4)),
        Ok(Int::ONE)
    );
}

#[test]
fn modular_units_and_mismatches() {
    let r = |n, m| ModInt::new(Int::from(n), Int::from(m));
    assert_eq!(ModInt::checked_new(Int::ZERO, Int::ONE), Err(Error::Domain));
    let a = r(3, 10);
    let b = r(4, 7);
    assert_eq!(a.checked_div(&r(7, 10)), Ok(r(9, 10)));
    assert_eq!(a.checked_div(&r(2, 10)), Err(Error::Domain));
    assert_eq!(a.checked_div(&r(0, 10)), Err(Error::DivisionByZero));
    assert_eq!(a.checked_add(&b), Err(Error::Domain));
    assert_eq!(a.checked_sub(&b), Err(Error::Domain));
    assert_eq!(a.checked_mul(&b), Err(Error::Domain));
    assert_eq!(a.checked_div(&b), Err(Error::Domain));
}

#[test]
#[should_panic(expected = "different moduli")]
fn moduli_are_checked_in_release_too() {
    let a = ModInt::new(Int::ONE, Int::from(3));
    let b = ModInt::new(Int::ONE, Int::from(5));
    let _ = &a * &b;
}

#[test]
fn magnitude_limits_and_powers() {
    let lim = Limits::new(3, 8, 4);
    assert_eq!(lim.parse_int("255"), Ok(Int::from(255)));
    assert_eq!(lim.parse_int("256"), Err(Error::ResourceLimit));
    assert_eq!(lim.parse_int("0001"), Err(Error::ResourceLimit));
    assert_eq!(lim.parse_int("1a"), Err(Error::Parse));
    assert_eq!(lim.shl(&Int::ONE, u64::MAX), Err(Error::ResourceLimit));
    assert_eq!(lim.shl(&Int::ZERO, u64::MAX), Ok(Int::ZERO));
    assert_eq!(lim.pow(&Int::from(-1), u64::MAX), Ok(Int::from(-1)));
    assert_eq!(lim.pow(&Int::from(2), u64::MAX), Err(Error::ResourceLimit));
    assert_eq!(
        Limits::new(0, 0, 0).pow(&Int::ZERO, 0),
        Err(Error::ResourceLimit)
    );
    for i in -16..=16 {
        let n = Int::from(i);
        for exponent in 0..=10 {
            let value = n.pow(exponent);
            assert_eq!(lim.pow(&n, exponent), lim.check_int(&value).map(|()| value));
        }
    }
}

#[cfg(feature = "dyadic")]
#[test]
fn canonical_dyadic_scale() {
    use puremp::Dyadic;
    let tiny = Dyadic::new(Int::ONE, i64::MAX);
    assert_eq!(
        Dyadic::checked_new(Int::from(2), i64::MIN),
        Err(Error::Overflow)
    );
    assert_eq!(tiny.checked_pow(2), Err(Error::Overflow));
    assert_eq!(tiny.checked_mul(&tiny), Err(Error::Overflow));
    assert_eq!(tiny.checked_mul_2k(-1), Err(Error::Overflow));
    assert_eq!(Dyadic::zero().checked_mul_2k(i64::MIN), Ok(Dyadic::zero()));
}

#[cfg(feature = "rational")]
#[test]
fn rational_checks() {
    use puremp::Rational;
    let zero = Rational::from(0);
    assert_eq!(zero.checked_div(&zero), Err(Error::DivisionByZero));
    assert_eq!(zero.checked_recip(), Err(Error::DivisionByZero));
    assert_eq!(zero.checked_pow(i32::MIN), Err(Error::DivisionByZero));
    let lim = Limits::new(20, 3, 1);
    assert_eq!(lim.parse_rational("1/8"), Err(Error::ResourceLimit));
    assert_eq!(lim.parse_rational("8/8"), Ok(Rational::from(1)));
}

#[cfg(feature = "decimal")]
#[test]
fn fixed_scale_limits() {
    use puremp::{Decimal, Rounding::HalfEven};
    let lim = Limits::new(32, 24, 6);
    assert_eq!(
        lim.parse_decimal("1e9223372036854775807"),
        Err(Error::ResourceLimit)
    );
    let n = Decimal::one();
    assert_eq!(lim.quantize(&n, -6, HalfEven), Err(Error::ResourceLimit));
    assert_eq!(
        lim.quantize(&n, -5, HalfEven).unwrap().to_string(),
        "1.00000"
    );
    assert_eq!(
        lim.quantize(&n, i64::MIN, HalfEven),
        Err(Error::ResourceLimit)
    );
    let a = lim.parse_decimal("1e6").unwrap();
    let b = lim.parse_decimal("2e-6").unwrap();
    assert_eq!(lim.add_decimal(&a, &b), Err(Error::ResourceLimit));
    assert_eq!(lim.add_decimal(&n, &b), Err(Error::ResourceLimit));
    assert_eq!(lim.add_decimal(&n, &n), Ok(Decimal::from(2)));
}

#[cfg(feature = "float")]
#[test]
fn precision_is_checked_before_padding() {
    let lim = Limits::new(32, 256, 128);
    assert_eq!(
        lim.parse_float("1p0@18446744073709551615"),
        Err(Error::ResourceLimit)
    );
    assert_eq!(lim.parse_float("1p-130@128"), Err(Error::ResourceLimit));
    assert_eq!(lim.parse_float("1p0@128").unwrap().precision(), 128);
}
