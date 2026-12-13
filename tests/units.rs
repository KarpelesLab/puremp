//! Exact conversions, dimensional compatibility and overflow.
#![cfg(feature = "units")]

use puremp::{Dimension, Error, Quantity, Rational, Unit};

fn u(s: &str) -> Unit {
    s.parse().unwrap()
}

#[test]
fn coherent_units_and_custom_scales() {
    for (a, b) in [
        ("kg * m / s ^ 2", "N"),
        ("J", "N*m"),
        ("W", "V*A"),
        ("Hz", "1/s"),
        ("Pa", "N/m^2"),
        ("kg/m/s^2", "Pa"),
        ("m*s^-1", "m/s"),
        ("K/K", "1"),
    ] {
        assert_eq!(u(a), u(b));
        assert_eq!(
            u(a).dimension(),
            u(&u(a).dimension().to_string()).dimension()
        );
    }
    let length = Quantity::new(1, &u("mi"));
    assert_eq!(length.in_unit(&u("ft")), Ok(Rational::from(5280)));
    let yard = Unit::new(u("m").dimension(), "0.9144".parse().unwrap()).unwrap();
    assert_eq!(length.in_unit(&yard), Ok(Rational::from(1760)));
    assert_eq!(Quantity::new(1, &u("L")), Quantity::new(1000, &u("cm^3")));
    assert_eq!(u("1").dimension(), Dimension::SCALAR);
}

#[test]
fn arithmetic() {
    let a = Quantity::new(2, &u("m"));
    let b = Quantity::new(100, &u("cm"));
    let t = Quantity::new(250, &u("ms"));
    assert_eq!(a.checked_add(&b).unwrap().to_string(), "3 m");
    assert_eq!(a.checked_sub(&b).unwrap(), b);
    assert_eq!(
        a.checked_div(&t).unwrap().in_unit(&u("m/s")),
        Ok(Rational::from(8))
    );
    assert_eq!(
        a.checked_pow(-1).unwrap().checked_mul(&a).unwrap(),
        Quantity::new(100, &u("%"))
    );
    assert_eq!(a.in_unit(&u("s")), Err(Error::Domain));
    assert_eq!(b.checked_sub(&t), Err(Error::Domain));
    assert_eq!(
        a.checked_div(&Quantity::new(0, &u("m"))),
        Err(Error::DivisionByZero)
    );
}

#[test]
fn malformed_and_extreme() {
    for s in [
        "", "2", "x", "m/", "/s", "m**s", "kg s", "m^--1", "s^0.5", "m^65535", "m^2^3", "K/°C",
    ] {
        assert_eq!(s.parse::<Unit>(), Err(Error::Parse), "{s}");
    }
    assert_eq!(
        Unit::new(Dimension::SCALAR, Rational::ZERO),
        Err(Error::Domain)
    );
    assert_eq!(
        Unit::new(Dimension::SCALAR, Rational::from(-1)),
        Err(Error::Domain)
    );
    for s in ["m^32767*m", "s^-32768/s", "1/cd^-32768"] {
        assert_eq!(s.parse::<Unit>(), Err(Error::Overflow));
    }
}
