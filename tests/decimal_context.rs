//! Decimal arithmetic, contexts and non-expanding output.
#![cfg(feature = "decimal")]

use puremp::decimal::{DecimalContext, DecimalStatus};
use puremp::{Decimal, Error, Int, Rounding::*};

fn d(s: &str) -> Decimal {
    s.parse().unwrap()
}

#[test]
fn divide_at_fixed_exponent_rounds_just_once() {
    let a = d("12451");
    let b = d("10000");
    assert_eq!(a.div_quantized(&b, -2, HalfEven), d("1.25"));
    assert_eq!(a.div(&b, 4, HalfEven).quantize(-2, HalfEven), d("1.24"));

    for (lhs, rhs, exp, mode, expected) in [
        ("50", "-8", -1, HalfEven, "-6.2"),
        ("50", "-8", -1, HalfUp, "-6.3"),
        ("50", "-8", -1, Floor, "-6.3"),
        ("50", "-8", -1, Ceiling, "-6.2"),
        ("0", "-5", -2, Up, "0.00"),
        ("8e-7", "2e-7", -2, Down, "4.00"),
        ("700", "2", 2, HalfEven, "400"),
        ("700", "2", 2, HalfDown, "300"),
        ("-1e-1000", "-9", -3, Up, "0.001"),
        ("-1e-1000", "9", -3, Up, "-0.001"),
    ] {
        let q = d(lhs).div_quantized(&d(rhs), exp, mode);
        assert_eq!(q.to_string(), expected);
        assert_eq!(q.exponent(), exp);
    }
    let min = Decimal::new(Int::ONE, i64::MIN);
    let max = Decimal::new(Int::ONE, i64::MAX);
    assert_eq!(min.div_quantized(&max, i64::MAX, Ceiling), max);
    assert_eq!(min.div_quantized(&min, -1, Down).to_string(), "1.0");
}

#[test]
fn sqrt_rounding_uses_exact_midpoints() {
    for (value, digits, mode, expected) in [
        ("0.00", 10, Up, "0"),
        ("0.1", 4, Down, "0.3162"),
        ("0.1", 4, Up, "0.3163"),
        ("2", 3, Ceiling, "1.42"),
        ("2", 3, Floor, "1.41"),
        ("2.25", 1, HalfEven, "2"),
        ("6.25", 1, HalfEven, "2"),
        ("6.25", 1, HalfUp, "3"),
        ("6.25", 1, HalfDown, "2"),
        ("6.250000000000000000000000000001", 1, HalfEven, "3"),
        ("2.249999999999999999999999999999", 1, HalfEven, "1"),
        ("1.000000000000000000000000000001", 1, Up, "2"),
        ("1.000000000000000000000000000000", 1, Up, "1"),
        ("99.99", 2, HalfEven, "10"),
        ("1e-101", 4, HalfEven, "3.162e-51"),
        ("1e101", 4, HalfEven, "3.162e50"),
        (
            "2",
            50,
            HalfEven,
            "1.4142135623730950488016887242096980785696718753769",
        ),
    ] {
        assert_eq!(d(value).sqrt(digits, mode), d(expected), "{value} {mode:?}");
    }
    assert_eq!(d("4.00").sqrt(u32::MAX, Up), d("2"));
    let min = Decimal::new(Int::ONE, i64::MIN);
    assert_eq!(min.sqrt(1, Up).pow(2), min);
    let max = Decimal::new(Int::from(10), i64::MAX);
    assert_eq!(max.sqrt(1, Up), Decimal::new(Int::ONE, i64::MAX / 2 + 1));
}

#[test]
fn checked_operations_and_errors() {
    let min = Decimal::new(Int::ONE, i64::MIN);
    let max = Decimal::new(Int::ONE, i64::MAX);
    let one = Decimal::one();
    let zero = Decimal::zero();

    assert_eq!(min.checked_scaleb(-1), Err(Error::Overflow));
    assert_eq!(min.checked_add(&max), Err(Error::Overflow));
    assert_eq!(max.checked_sub(&min), Err(Error::Overflow));
    assert_eq!(max.checked_mul(&d("1e1")), Err(Error::Overflow));
    assert_eq!(max.checked_pow(2), Err(Error::Overflow));
    assert_eq!(d("9").checked_pow(u32::MAX), Err(Error::Overflow));
    assert_eq!(max.checked_quantize(i64::MIN, Down), Err(Error::Overflow));
    assert_eq!(
        max.checked_div_quantized(&min, -1, HalfUp),
        Err(Error::Overflow)
    );
    assert_eq!(max.checked_div(&min, 1, HalfUp), Err(Error::Overflow));
    assert_eq!(min.checked_div(&d("2"), 2, Down), Err(Error::Overflow));
    assert_eq!(
        Decimal::new(99.into(), i64::MAX - 1).checked_round_to_digits(1, Up),
        Err(Error::Overflow)
    );
    assert_eq!(
        one.checked_div(&zero, 5, HalfUp),
        Err(Error::DivisionByZero)
    );
    assert_eq!(zero.checked_recip(2, Up), Err(Error::DivisionByZero));
    assert_eq!(
        one.checked_div_quantized(&zero, 0, Down),
        Err(Error::DivisionByZero)
    );
    assert_eq!(d("-1").checked_sqrt(2, Up), Err(Error::Domain));
    assert_eq!(d("2").checked_sqrt(u32::MAX, Up), Err(Error::Overflow));
    assert_eq!(d("3").checked_recip(u32::MAX, Up), Err(Error::Overflow));
    assert_eq!(one.checked_recip(u32::MAX, Up), Ok(one.clone()));
    assert_eq!(zero.pow(0), one);
    assert_eq!(d("-1.20").pow(3).to_string(), "-1.728000");
    assert_eq!(d("-8").recip(2, HalfEven), d("-0.12"));
}

#[test]
fn context_sticky_status_and_scale_precedence() {
    let mut ctx = DecimalContext::new(2, HalfEven);
    assert_eq!(ctx.precision(), 2);
    assert_eq!(ctx.rounding(), HalfEven);
    assert_eq!(ctx.round(&d("1.000")).unwrap(), d("1.0"));
    assert_eq!(ctx.recip(&d("4")).unwrap(), d("0.25"));
    assert_eq!(ctx.sqrt(&d("2.25")).unwrap(), d("1.5"));
    assert_eq!(ctx.mul(&d("-1.50"), &d("2")).unwrap(), d("-3"));
    assert_eq!(ctx.quantize(&d("12"), -4).unwrap().to_string(), "12.0000");
    assert_eq!(ctx.status(), DecimalStatus::default());

    assert_eq!(
        ctx.div_quantized(&d("12451"), &d("10000"), -2).unwrap(),
        d("1.25")
    );
    assert!(ctx.status().inexact);
    assert_eq!(ctx.sqrt(&d("-7")), Err(Error::Domain));
    assert_eq!(ctx.div(&d("7"), &d("0")), Err(Error::DivisionByZero));
    let max = Decimal::new(Int::ONE, i64::MAX);
    assert_eq!(ctx.mul(&max, &max), Err(Error::Overflow));
    assert_eq!(ctx.add(&d("1"), &d("1")).unwrap(), d("2"));
    assert_eq!(
        ctx.status(),
        DecimalStatus {
            inexact: true,
            division_by_zero: true,
            invalid: true,
            overflow: true
        }
    );
    ctx.clear_status();
    assert_eq!(ctx.status(), DecimalStatus::default());
    assert_eq!(ctx.pow(&d("1.5"), 2).unwrap(), d("2.2"));
    assert!(ctx.status().inexact);
    ctx.clear_status();
    assert_eq!(ctx.sub(&d("1"), &d("0.001")).unwrap(), d("1.0"));
    assert!(ctx.status().inexact);
    ctx.clear_status();
    assert!(ctx.sqrt(&d("2")).is_ok());
    assert!(ctx.status().inexact);
    ctx.clear_status();
    assert!(ctx.div(&d("1"), &d("3")).is_ok());
    assert!(ctx.status().inexact);
}

#[test]
fn scientific_and_engineering_output() {
    for (s, sci, eng) in [
        ("0", "0e0", "0e0"),
        ("0.00", "0e-2", "0.00e0"),
        ("1.5000", "1.5000e0", "1.5000e0"),
        ("-0.012300", "-1.2300e-2", "-12.300e-3"),
        ("12", "1.2e1", "12e0"),
        ("1e4", "1e4", "10e3"),
        ("1e-4", "1e-4", "100e-6"),
        ("1234", "1.234e3", "1.234e3"),
    ] {
        let x = d(s);
        assert_eq!(x.to_scientific_string(), sci);
        assert_eq!(x.to_engineering_string(), eng);
        assert_eq!(d(sci), x);
        assert_eq!(d(eng), x);
    }
    assert_eq!(format!("{:.1e}", d("9.95")), "1.0e1");
    assert_eq!(format!("{:.0E}", d("2.5")), "2E0");
    assert_eq!(format!("{:+.3E}", d("1")), "+1.000E0");
    assert_eq!(format!("{:09.2e}", d("-1.355")), "-001.36e0");
    let max = Decimal::new(Int::from(999), i64::MAX);
    assert_eq!(format!("{max:.1e}"), "1.0e9223372036854775810");
    assert_eq!(d(&max.to_scientific_string()), max);
}
