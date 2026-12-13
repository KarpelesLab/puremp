//! Tests for the base-10 Decimal type.
#![cfg(feature = "decimal")]

use puremp::{Decimal, Int, Rounding};

fn d(s: &str) -> Decimal {
    s.parse().expect("decimal literal")
}

#[cfg(feature = "serde")]
#[test]
fn serde_preserves_coefficient_and_exponent() {
    assert_eq!(serde_json::to_string(&d("1.50")).unwrap(), r#""1.50""#);
    for exp in [i64::MIN, -1025, -1024, -2, 0, 3, i64::MAX] {
        for n in [Int::ZERO, Int::from(-150)] {
            let x = Decimal::new(n, exp);
            let text = serde_json::to_string(&x).unwrap();
            let y: Decimal = serde_json::from_str(&text).unwrap();
            assert_eq!(y.coefficient(), x.coefficient());
            assert_eq!(y.exponent(), exp);
        }
    }
}

#[test]
fn exact_arithmetic_and_scale() {
    // 0.1 + 0.2 == 0.3 exactly (the classic binary-float trap)
    assert_eq!((d("0.1") + d("0.2")).to_string(), "0.3");
    assert_eq!((d("1.50") * d("1.5")).to_string(), "2.250"); // scale adds
    assert_eq!((d("100") - d("0.01")).to_string(), "99.99");
    assert_eq!(d("-2.5").neg().to_string(), "2.5");

    // trailing zeros preserved but compare equal
    assert_eq!(d("1.50"), d("1.5"));
    assert_eq!(d("1.50").normalized().to_string(), "1.5");
    assert!(d("2.5") > d("2.49"));

    // parsing incl. scientific notation
    assert_eq!(d("1.5e3").to_string(), "1500");
    assert_eq!(d("2E-8").to_string(), "0.00000002");
    assert_eq!(d("-0.001").to_string(), "-0.001");
}

#[test]
fn division_and_rounding() {
    let he = Rounding::HalfEven;
    // 1/3 to 10 significant digits
    assert_eq!(d("1").div(&d("3"), 10, he).to_string(), "0.3333333333");
    // 2/3
    assert_eq!(d("2").div(&d("3"), 5, he).to_string(), "0.66667");
    // exact division stays exact-ish
    assert_eq!(d("1").div(&d("8"), 20, he).to_string(), "0.125");

    // rounding modes on 2.5 to integer
    assert_eq!(
        d("2.5").round_to_digits(1, Rounding::HalfEven).to_string(),
        "2"
    );
    assert_eq!(
        d("3.5").round_to_digits(1, Rounding::HalfEven).to_string(),
        "4"
    );
    assert_eq!(
        d("2.5").round_to_digits(1, Rounding::HalfUp).to_string(),
        "3"
    );
    assert_eq!(d("2.5").round_to_digits(1, Rounding::Down).to_string(), "2");
    assert_eq!(
        d("-2.5").round_to_digits(1, Rounding::Ceiling).to_string(),
        "-2"
    );
    assert_eq!(
        d("-2.5").round_to_digits(1, Rounding::Floor).to_string(),
        "-3"
    );

    // quantize to money scale (2 fractional digits)
    assert_eq!(
        d("1.005").quantize(-2, Rounding::HalfUp).to_string(),
        "1.01"
    );
    assert_eq!(
        d("1.004").quantize(-2, Rounding::HalfEven).to_string(),
        "1.00"
    );
    assert_eq!(d("2").quantize(-2, Rounding::HalfEven).to_string(), "2.00"); // scale up exact
}

#[cfg(feature = "rational")]
#[test]
fn rational_conversion() {
    assert_eq!(d("0.75").to_rational().to_string(), "3/4");
    assert_eq!(d("1.5e3").to_rational().to_string(), "1500");
    assert!(Decimal::new(Int::ZERO, i64::MIN).to_rational().is_zero());
    let r = puremp::Rational::new((-1).into(), 8.into());
    assert_eq!(Decimal::from_rational_exact(&r), Some(d("-0.125")));
    assert!(Decimal::from_rational_exact(&"1/3".parse().unwrap()).is_none());
    assert_eq!(
        Decimal::from_rational(&r, 2, Rounding::HalfEven),
        d("-0.12")
    );
    assert_eq!(Decimal::from_rational(&r, 2, Rounding::Floor), d("-0.13"));
    assert_eq!(
        Decimal::from_rational(&r, 300, Rounding::HalfEven).to_rational(),
        r
    );
}

#[test]
fn exponent_limits_and_scale() {
    for bad in [
        "",
        ".",
        "1e",
        "-1.E",
        "1e+",
        "1e2e3",
        "++1",
        "1e9223372036854775808",
        ".5e-9223372036854775808",
    ] {
        assert!(bad.parse::<Decimal>().is_err(), "accepted {bad:?}");
    }
    assert_eq!(d("0.00").to_string(), "0.00");
    assert_eq!(d("1.50").to_exact_string(), "150e-2");
    let tiny = Decimal::new(Int::ONE, i64::MIN);
    let huge = Decimal::new(Int::ONE, i64::MAX);
    let zero = Decimal::new(Int::ZERO, i64::MAX);
    assert_eq!(huge, d(".1e9223372036854775808"));
    for value in [&tiny, &huge, &zero] {
        let parsed = d(&value.to_exact_string());
        assert_eq!(parsed.exponent(), value.exponent());
        assert_eq!(parsed.coefficient(), value.coefficient());
        assert_eq!(value.div(&Decimal::one(), 50, Rounding::HalfEven), *value);
    }
    assert!(huge > tiny && tiny > zero && tiny.neg() > huge.neg());
    assert!(d("1e4294967296") > d("10"));
    assert_eq!(tiny.add(&zero), tiny);
    assert_eq!(zero.quantize(i64::MIN, Rounding::Up).exponent(), i64::MIN);
    assert_eq!(tiny.quantize(i64::MAX, Rounding::Up), huge);
    assert_eq!(tiny.neg().quantize(i64::MAX, Rounding::Floor), huge.neg());
    for mode in [
        Rounding::Down,
        Rounding::Ceiling,
        Rounding::HalfUp,
        Rounding::HalfDown,
        Rounding::HalfEven,
    ] {
        let q = tiny.neg().quantize(i64::MAX, mode);
        assert!(q.is_zero());
        assert_eq!(q.exponent(), i64::MAX);
    }
    assert_eq!(
        Decimal::new(10.into(), i64::MAX).normalized().exponent(),
        i64::MAX
    );
}

#[test]
fn precision_and_rounding_carry() {
    assert_eq!(Decimal::zero().precision(), 1);
    assert_eq!(d("-1.500").precision(), 4);
    for k in [1, 2, 18, 19, 20, 38, 39, 100, 1000] {
        let ten = Int::pow10(k);
        let almost = Decimal::from_int(ten.sub(&Int::ONE));
        assert_eq!(almost.precision(), k);
        assert_eq!(Decimal::from_int(ten.neg()).precision(), k + 1);
        assert_eq!(Decimal::from_int(ten.add(&Int::ONE)).precision(), k + 1);
        if k > 1 {
            let carry = almost.round_to_digits(1, Rounding::HalfEven);
            assert_eq!(carry.coefficient(), &Int::ONE);
            assert_eq!(carry.exponent(), k as i64);
        }
    }
    assert_eq!(
        d("-9.995")
            .round_to_digits(3, Rounding::HalfEven)
            .to_string(),
        "-10.0"
    );
}

#[test]
fn division_with_exact_remainders() {
    let nearest = Rounding::HalfEven;
    assert_eq!(d("1").div(&d("-8"), 2, nearest), d("-0.12"));
    assert_eq!(d("-3").div(&d("-8"), 2, nearest), d("0.38"));
    assert_eq!(d("1").div(&d("-8"), 2, Rounding::Ceiling), d("-0.12"));
    assert_eq!(d("1").div(&d("-8"), 2, Rounding::Floor), d("-0.13"));
    assert_eq!(d("1").div(&d("-8"), 2, Rounding::HalfUp), d("-0.13"));
    assert_eq!(
        d("1").div(&d("7.99999999999999999999999999999999999"), 2, nearest),
        d("0.13")
    );
    assert_eq!(
        d("3").div(&d("8.00000000000000000000000000000000001"), 2, nearest),
        d("0.37")
    );
    assert_eq!(
        d("1250000000000000000000000000").div(&d("2"), 2, nearest),
        d("6.2e26")
    );
    assert_eq!(
        d("1250000000000000000000000001").div(&d("2"), 2, nearest),
        d("6.3e26")
    );
    assert_eq!(d("1e-100").div(&d("1e100"), 1, nearest), d("1e-200"));
}

#[test]
fn exact_binary_conversions() {
    for x in [
        0.0,
        -0.0,
        -0.1,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        -f64::MAX,
    ] {
        let decimal = Decimal::from_f64(x).unwrap();
        assert_eq!(decimal.to_f64(), x);
    }
    for x in [0.0, -0.1, f32::MIN_POSITIVE, f32::from_bits(1), f32::MAX] {
        let decimal = Decimal::from_f32(x).unwrap();
        assert_eq!(decimal.to_f32(), x);
    }
    assert!(Decimal::from_f32(f32::NAN).is_none());
    assert!(Decimal::from_f64(f64::NEG_INFINITY).is_none());
    assert_eq!(Decimal::from_f64(-0.0).unwrap().to_f64().to_bits(), 0);
    assert_eq!(
        Decimal::from_f32(0.1).unwrap(),
        d("0.100000001490116119384765625")
    );
    assert_eq!(Decimal::new(Int::pow10(500), -500).to_f64(), 1.0);
    assert_eq!(d("0e9223372036854775807").to_f64(), 0.0);
    assert_eq!(d("-1e9223372036854775807").to_f32(), f32::NEG_INFINITY);
    assert_eq!(
        d("-1e-9223372036854775808").to_f64().to_bits(),
        (-0.0f64).to_bits()
    );
    // Just above a binary32 tie. Rounding to binary64 first loses the last digit.
    let above = d("1.00000005960464477539062500000001");
    assert_eq!(above.to_f64() as f32, 1.0);
    assert_eq!(above.to_f32(), 1.0f32.next_up());
    for literal in [
        "0.1",
        "-1.23",
        "2.2250738585072014e-308",
        "2.4703282292062328e-324",
        "-1.7976931348623157e308",
        "1.7976931348623159e308",
        "3.4028234663852886e38",
    ] {
        let x = d(literal);
        assert_eq!(
            x.to_f64().to_bits(),
            literal.parse::<f64>().unwrap().to_bits()
        );
        assert_eq!(
            x.to_f32().to_bits(),
            literal.parse::<f32>().unwrap().to_bits()
        );
    }
}

#[test]
fn exact_division_requires_a_terminating_expansion() {
    for (a, b, expected) in [
        ("1", "8", "0.125"),
        ("-6.00", "24", "-0.25"),
        ("3", "-0.375", "-8"),
        ("0.01", "0.0025", "4"),
        ("0", "7", "0"),
        ("21", "7", "3"),
    ] {
        let quotient = d(a).checked_div_exact(&d(b)).unwrap();
        assert_eq!(quotient.to_string(), expected);
        assert_eq!(d(a).div(&d(b), 10_000, Rounding::Up), quotient);
    }
    for b in ["0", "0.0", "3", "15", "21"] {
        assert!(Decimal::one().checked_div_exact(&d(b)).is_none());
    }
    let two = Decimal::from_int(Int::ONE.mul_2k(512));
    let five = Decimal::from_int(Int::from(5).pow(512));
    assert_eq!(
        Decimal::one().checked_div_exact(&two),
        Some(five.scaleb(-512))
    );
    assert_eq!(
        Decimal::one().checked_div_exact(&five),
        Some(two.scaleb(-512))
    );
    let tiny = Decimal::new(Int::ONE, i64::MIN);
    assert!(tiny.checked_div_exact(&Decimal::from(2)).is_none());
    assert_eq!(tiny.checked_div_exact(&Decimal::one()), Some(tiny));
    let huge = Decimal::new(Int::ONE, i64::MAX);
    assert_eq!(
        huge.div(&d("0.1"), 1000, Rounding::Down),
        Decimal::new(Int::from(10), i64::MAX)
    );
}
