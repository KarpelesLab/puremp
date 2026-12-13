//! Exact radix I/O and fixed-point decimal output.
#![cfg(feature = "rational")]

use puremp::{Error, Int, Rational};

#[test]
fn decimal_sign_padding_and_carry() {
    for (s, places, rounded, truncated) in [
        ("0", 2, "0.00", "0.00"),
        ("-12", 0, "-12", "-12"),
        ("-12", 3, "-12.000", "-12.000"),
        ("-1/2", 0, "-1", "-0"),
        ("1/2", 0, "1", "0"),
        ("-1/200", 2, "-0.01", "-0.00"),
        ("-1/201", 2, "-0.00", "-0.00"),
        ("999.995", 2, "1000.00", "999.99"),
        (
            "1/8",
            22,
            "0.1250000000000000000000",
            "0.1250000000000000000000",
        ),
        ("2/3", 19, "0.6666666666666666667", "0.6666666666666666666"),
        (
            "2/3",
            20,
            "0.66666666666666666667",
            "0.66666666666666666666",
        ),
        (
            "18446744073709551615/2",
            19,
            "9223372036854775807.5000000000000000000",
            "9223372036854775807.5000000000000000000",
        ),
    ] {
        let r = s.parse::<Rational>().unwrap();
        assert_eq!(r.to_decimal_string(places), rounded, "{s}");
        let mut out = String::from("prefix ");
        r.write_decimal(&mut out, places, true).unwrap();
        assert_eq!(out, format!("prefix {truncated}"), "{s}");
    }
}

#[test]
fn decimal_large_numerator_and_denominator() {
    // Carry across all n digits of a non-machine-sized quotient.
    let n = 1000;
    let tenth = Int::pow10(n);
    let below_one = Rational::new(tenth.sub(&Int::ONE), tenth);
    assert_eq!(below_one.to_decimal_string(0), "1");
    assert_eq!(
        below_one.to_decimal_string(999),
        format!("1.{}", "0".repeat(999))
    );
    assert_eq!(
        below_one.to_decimal_string(1000),
        format!("0.{}", "9".repeat(1000))
    );

    let half = format!("-{}.005", "9".repeat(100));
    let x = half.parse::<Rational>().unwrap();
    assert_eq!(x.to_decimal_string(2), format!("-{}.01", "9".repeat(100)));

    let tiny = Rational::new(Int::MINUS_ONE, Int::pow10(123));
    assert_eq!(
        tiny.to_decimal_string(100),
        format!("-0.{}", "0".repeat(100))
    );
    assert_eq!(
        tiny.to_decimal_string(124),
        format!("-0.{}10", "0".repeat(122))
    );
}

#[test]
fn exact_radix_io() {
    for (s, radix, expected) in [
        ("-.10100", 2, "-5/8"),
        ("+10.", 3, "3"),
        (".000", 10, "0"),
        ("-A/f", 16, "-2/3"),
        ("Z.z", 36, "1295/36"),
        ("A/a", 62, "5/18"),
        ("z", 62, "61"),
    ] {
        let x = Rational::from_str_radix(s, radix).unwrap();
        assert_eq!(x.to_string(), expected, "{s} in radix {radix}");
    }
    for x in [
        Rational::ZERO,
        Rational::from(-123),
        Rational::new(Int::from(-13).pow(47), Int::from(97).pow(31)),
    ] {
        for radix in 2..=62 {
            let mut s = String::new();
            x.write_radix(&mut s, radix).unwrap();
            assert_eq!(s.contains('/'), !x.is_integer());
            assert_eq!(Rational::from_str_radix(&s, radix), Ok(x.clone()));
        }
    }
}

#[test]
fn invalid_input() {
    for s in [
        "", "+", ".", "-.", "/3", "1/", "1//2", "--1", "1/-2", "2/+1", "3.1/2", "1/0.0", "1..0",
        "1.2.3", " 1", "3 ", "1.٢",
    ] {
        assert_eq!(s.parse::<Rational>(), Err(Error::Parse), "{s}");
    }
    for radix in [0, 1, 63, u32::MAX] {
        for s in ["0", "1/2", ".00", "3.1"] {
            assert_eq!(Rational::from_str_radix(s, radix), Err(Error::Parse));
        }
    }
    assert_eq!(Rational::from_str_radix("1.2", 2), Err(Error::Parse));
    assert_eq!(
        Rational::from_str_radix("-ff/00", 16),
        Err(Error::DivisionByZero)
    );
}
