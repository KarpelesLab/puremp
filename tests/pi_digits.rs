//! Certified π prefixes in decimal and hexadecimal.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, Rational as Q, RoundingMode::TowardPositive};

#[test]
fn prefixes_are_truncated_and_include_internal_zeros() {
    for places in [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79, 100,
    ] {
        let len = if places == 0 { 1 } else { places as usize + 2 };
        let dec = "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679";
        let hex = "3.243f6a8885a308d313198a2e03707344a4093822299f31d0082efa98ec4e6c89452821e638d01377be5466cf34e90c6cc0ac";
        assert_eq!(Float::pi_digits(places).unwrap(), &dec[..len]);
        assert_eq!(Float::pi_hex_digits(places).unwrap(), &hex[..len]);
    }
    for f in [Float::pi_digits, Float::pi_hex_digits] {
        assert_eq!(f((1 << 24) + 1), Err(Error::ResourceLimit));
        assert_eq!(f(u32::MAX), Err(Error::ResourceLimit));
    }
}

#[test]
fn decimal_grid_contains_pi() {
    for (n, end) in [
        (314, "39360726024914127372458700660631"),
        (3141, "47734549202605414665925201497442"),
        (10000, "56959688159205600101655256375678"),
    ] {
        let s = Float::pi_digits(n).unwrap();
        assert_eq!(s.len(), n as usize + 2);
        assert!(s.ends_with(end));
        let floor = Int::from_str_radix(&s.replace('.', ""), 10).unwrap();
        let ceil = floor.add(&Int::ONE);
        let den = Int::pow10(n.into());
        let upper = Float::pi(u64::from(n) * 4, TowardPositive);
        assert!(Q::new(floor, den.clone()) < upper.next_down().to_rational().unwrap());
        assert!(Q::new(ceil, den) > upper.to_rational().unwrap());
        #[cfg(feature = "parallel")]
        assert_eq!(s, Float::pi_digits_parallel(n).unwrap());
    }
}
