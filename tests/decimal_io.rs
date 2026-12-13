//! Decimal conversions across inline, chunk and recursive boundaries.
#![cfg(feature = "int")]

use puremp::{Int, Nat, RadixConverter};

fn digits(len: usize) -> String {
    "93748102651000000000000000000007381069852".repeat(len.div_ceil(41))[..len].to_owned()
}

fn reference(s: &str) -> Int {
    let mut value = Int::ZERO;
    for b in s.bytes() {
        value.mul_assign_u64(10);
        value.add_assign_u64(u64::from(b - b'0'));
    }
    value
}

#[test]
fn decimal_digits_roundtrip_without_intermediate_radix_conversions() {
    let converter = RadixConverter::new(10, 40_000);
    for n in (1..=80).chain([128, 301, 308, 309, 480, 512, 1024, 2432, 2433, 8193]) {
        let s = digits(n);
        let value = reference(&s);
        let natural = value.magnitude();
        for text in [s.clone(), format!("0000000000000000000{s}")] {
            assert_eq!(text.parse::<Int>().unwrap(), value);
            assert_eq!(text.parse::<Nat>().unwrap(), natural);
            assert_eq!(converter.parse(text.as_bytes()).unwrap(), natural);
        }
        assert_eq!(value.to_string(), s);
        assert_eq!(natural.to_string(), s);
        assert_eq!(converter.to_ascii(&natural), s.as_bytes());
        let mut buf = b"prefix ".to_vec();
        value.neg().write_ascii_radix(&mut buf, 10);
        assert_eq!(buf, format!("prefix -{s}").as_bytes());
    }
    for value in [0, 1, 9, 10, 99, 100, 10u64.pow(19), u64::MAX] {
        let x = Int::from_u64(value);
        assert_eq!(x.to_ascii_radix(10), value.to_string().as_bytes());
        assert_eq!(Int::from_ascii_radix(&x.to_ascii_radix(10), 10).unwrap(), x);
    }
}

#[test]
fn every_non_digit_byte_is_rejected_in_every_chunk_position() {
    let mut s = [b'3'; 43];
    for i in 0..s.len() {
        for b in 0..=u8::MAX {
            s[i] = b;
            assert_eq!(Nat::from_ascii_radix(&s, 10).is_ok(), b.is_ascii_digit());
        }
        s[i] = b'3';
    }
    for s in ["", "+", "-", "--1", "+-2", "3.0", "١٢٣", "2\0"] {
        assert!(s.parse::<Int>().is_err());
    }
}

#[cfg(feature = "decimal")]
#[test]
fn split_digits_and_scale_survive_chunk_boundaries() {
    use puremp::Decimal;
    for n in [1, 7, 8, 16, 19, 20, 37, 38, 39, 57, 82, 293] {
        let s = digits(n);
        let coeff = reference(&s).neg();
        for i in 0..=s.len() {
            let (a, b) = s.split_at(i);
            let x = format!("-{a}.{b}e+5").parse::<Decimal>().unwrap();
            assert_eq!(x.coefficient(), &coeff);
            assert_eq!(x.exponent(), 5 - b.len() as i64);
            let y = x.to_scientific_string().parse::<Decimal>().unwrap();
            assert_eq!(y.coefficient(), &coeff);
            assert_eq!(y.exponent(), x.exponent());
        }
    }
    for n in [1, 63, 64, 65, 128, 2000] {
        let zeros = "0".repeat(n);
        let positive = Decimal::new(Int::from(-12), n as i64);
        let negative = Decimal::new(Int::from(-12), -(n as i64) - 2);
        assert_eq!(positive.to_string(), format!("-12{zeros}"));
        assert_eq!(negative.to_string(), format!("-0.{zeros}12"));
    }
    for s in [
        ".",
        "+.",
        "1..2",
        "-+1",
        "12345678.a1234567",
        ".e1",
        "1.00e",
        "2.\0",
    ] {
        assert!(s.parse::<Decimal>().is_err());
    }
}
