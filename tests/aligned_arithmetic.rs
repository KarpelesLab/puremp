//! Exact checks for equal-precision additions and truncated products.
#![cfg(feature = "float")]
use puremp::{Float, Int, Nat, RoundingMode::*};

#[test]
fn compare_aligned_results_and_rounding_directions() {
    let mut state = 1099263u64;
    for p in [1u64, 53, 64, 256, 1024, 4096] {
        let hi = Int::ONE.mul_2k(p - 1);
        let max = hi.mul_2k(1).sub_u64(1);
        for i in 0..96 {
            let mut operand = || {
                let words = (0..p.div_ceil(64))
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state
                    })
                    .collect();
                hi.add(&Int::from(Nat::from_limb_vec(words).low_bits(p - 1)))
            };
            let (a, b) = match i {
                0 => (max.clone(), max.clone()),
                1 => (hi.clone(), max.clone()),
                2..=4 if p > 2 => (max.clone(), hi.add_u64(i - 2)),
                _ => (operand(), operand()),
            };
            let (a, b) = if i % 2 == 0 {
                (a, b)
            } else {
                (a.neg(), b.neg())
            };
            let x = Float::from_int(&a, p, Nearest);
            let y = Float::from_int(&b, p, Nearest);
            let sum = a.add(&b);
            let product = a.mul(&b);
            for m in [
                Nearest,
                TowardPositive,
                TowardNegative,
                AwayFromZero,
                TowardZero,
            ] {
                assert_eq!(x.add_ternary(&y, p, m), Float::from_int_ternary(&sum, p, m));
                assert_eq!(
                    x.mul_ternary(&y, p, m),
                    Float::from_int_ternary(&product, p, m)
                );
            }
        }
    }
}
