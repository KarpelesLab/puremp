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

#[test]
fn signed_scientific_literals_are_exact_and_bounded() {
    for (literal, expected) in [
        ("1e-25", "1/10000000000000000000000000"),
        ("+1.25E+2", "125"),
        ("-.5000E-02", "-1/200"),
        ("0.000010000000e4", "1/10"),
        ("1.e+00", "1"),
        (".000e-65536", "0"),
        ("-0e65536", "0"),
        ("100e-4", "1/100"),
        ("-1.000e-0001", "-1/10"),
        (
            "123456789012345678901234567890.12345678901234567890e19",
            "1234567890123456789012345678901234567890123456789",
        ),
    ] {
        assert_eq!(literal.parse::<Rational>().unwrap().to_string(), expected);
    }
    for invalid in [
        "e1", "+e2", ".e1", "3e", "3e+", "3e--1", "3e-+1", "3e1.0", "0e_2", "1e2e3", "1e2/3",
        "1/2e3", "1e 2", "1.2e٣", "1e-0 ", "4..0e2",
    ] {
        assert_eq!(invalid.parse::<Rational>(), Err(Error::Parse), "{invalid}");
    }
    for large in ["1e65537", "1E-65537", ".5e+9999999999999999999999999999"] {
        assert_eq!(large.parse::<Rational>(), Err(Error::ResourceLimit));
    }
    assert_eq!(Rational::from_str_radix("1e3", 16), Ok(Rational::from(483)));
    assert_eq!(
        Rational::from_str_radix("1E3", 10),
        Ok(Rational::from(1000))
    );
    let den = Int::pow10(65536);
    assert_eq!("1e-65536".parse::<Rational>().unwrap().denominator(), &den);
    assert_eq!("1e65536".parse::<Rational>().unwrap().numerator(), &den);
}

#[test]
fn decimal_mantissas_reduce_to_the_same_canonical_fraction() {
    for n in [
        -12345, -1000, -3, -1, 0, 2, 5, 13, 14, 17, 29, 301, 602, 12340,
    ] {
        for frac in 0..=6 {
            let digits = format!("{:07}", i64::abs(n));
            let (left, right) = digits.split_at(7 - frac);
            let sign = if n < 0 { "-" } else { "" };
            for e in -9i32..=9 {
                let text = format!("{sign}{left}.{right}0000E{e:+}");
                let expected = Rational::from(n).mul(&Rational::from(10).pow(e - frac as i32));
                assert_eq!(text.parse::<Rational>(), Ok(expected), "{text}");
            }
        }
    }
}
