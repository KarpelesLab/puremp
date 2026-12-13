//! Fast word-sized division versus the multi-limb integer quotient.
#![cfg(feature = "float")]

use puremp::RoundingMode::*;
use puremp::{Error, Float, Int};

#[test]
fn single_limb_results_and_directions_match_multi_limb_division() {
    let mut seed = 0xc0ffee_f0ccac1au64;
    for i in 1..=96 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let a = if i <= 8 { i } else { seed };
        let b = match i % 5 {
            0 => 1,
            1 => u64::MAX,
            2 => 1 << 63,
            3 => 3,
            _ => seed.rotate_left(13),
        };
        for (x, y) in [(a, b), (b, a)] {
            let x = Int::from_u64(x);
            let y = Int::from_u64(y);
            let a = Float::from_int_exp(&x, -17, u64::from(x.bit_len()), Nearest);
            let b = Float::from_int_exp(&y, 23, u64::from(y.bit_len()), Nearest);
            // Extra trailing zero bits force the general division path.
            let wide = b.round(129, Nearest);
            for p in [1, 2, 3, 7, 32, 53, 63, 64] {
                for m in [
                    Nearest,
                    TowardZero,
                    TowardPositive,
                    TowardNegative,
                    AwayFromZero,
                ] {
                    for a in [&a, &a.neg()] {
                        assert_eq!(a.div_ternary(&b, p, m), a.div_ternary(&wide, p, m));
                    }
                }
            }
        }
    }
}

#[test]
fn carry_can_rescue_a_tiny_normalized_exponent() {
    let x = Float::from_int_exp(&Int::from(3), i64::MIN, 2, Nearest);
    let y = Float::from_int(&Int::from(4), 3, Nearest);
    let tiny = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    assert_eq!(x.checked_div(&y, 1, Nearest), Ok(tiny));
    assert_eq!(x.checked_div(&y, 1, TowardZero), Err(Error::Overflow));
}
