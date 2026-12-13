//! Boundary cases for the inline and stack-assisted integer division paths.
#![cfg(feature = "int")]

use puremp::{ArithmeticScratch, Int, Nat};

fn check(a: Int, b: Int, q: Int, r: Int) {
    for (x, rem) in [(&a, &r), (&a.neg(), &r.neg())] {
        for d in [&b, &b.neg()] {
            let quo = if x.is_negative() == d.is_negative() {
                q.clone()
            } else {
                q.neg()
            };
            assert_eq!(x.div_trunc(d), quo);
            assert_eq!(x.div_rem(d), Some((quo, rem.clone())));
        }
    }
}

#[test]
fn signed_word_boundaries() {
    let max = u64::MAX as i128;
    for x in [0, 1, 2, 3, max - 1, max, max + 1, i128::MAX] {
        for y in [1, 2, 3, max - 1, max, max + 1, i128::MAX] {
            check(x.into(), y.into(), (x / y).into(), (x % y).into());
        }
        assert_eq!(Int::from(x).div_rem(&Int::ZERO), None);
    }
}

#[test]
fn normalized_shifted_and_reused() {
    let mut scratch = ArithmeticScratch::new();
    let (mut q, mut r) = (Nat::zero(), Nat::zero());
    let one = Nat::one();
    for n in [
        2, 3, 4, 8, 15, 16, 17, 31, 42, 43, 63, 64, 65, 95, 96, 128, 192,
    ] {
        for shift in [0, 1, 37, 62, 63] {
            let b = one.shl(64 * n - shift).checked_sub_u64(1).unwrap();
            let high = one.shl(64 * n);
            // Include both possible high quotient digits for a normalized divisor.
            for quot in [
                one.clone(),
                high.checked_sub_u64(1).unwrap(),
                high.add(&one),
            ] {
                for rem in [Nat::zero(), b.checked_sub_u64(1).unwrap()] {
                    let a = quot.mul(&b).add(&rem);
                    scratch.div_rem_into(&mut q, &mut r, &a, &b).unwrap();
                    assert_eq!((&q, &r), (&quot, &rem));
                    check(a.into(), b.clone().into(), quot.clone().into(), rem.into());
                }
            }
        }
    }
}

#[test]
fn quotient_with_deferred_products_near_multiples() {
    let mut seed = 0xb651_5e74_f812_a345u64;
    let mut word = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (n, m) in [
        (11, 7),
        (12, 6),
        (12, 7),
        (32, 15),
        (64, 64),
        (96, 97),
        (128, 128),
        (191, 191),
        (192, 96),
        (192, 192),
        (193, 99),
        (195, 195),
        (223, 219),
        (255, 256),
        (256, 127),
        (256, 129),
        (256, 256),
        // Even and odd recursive windows, including partial high blocks.
        (257, 257),
        (267, 283),
        (272, 295),
        (288, 311),
        (288, 312),
        (288, 313),
        (352, 352),
        (384, 385),
        (512, 512),
    ] {
        for shift in [0, 1, 33, 63] {
            let mut divisor: Vec<_> = (0..n).map(|_| word()).collect();
            divisor[n - 1] = (divisor[n - 1] | 1 << 63) >> shift;
            let d = Int::from(Nat::from_limb_vec(divisor));
            let mut digits: Vec<_> = (0..m).map(|_| word()).collect();
            for i in 0..3 {
                // Corrections can borrow across zero digits. Runs of maximal
                // digits also exercise saturation of the 3-by-2 estimate.
                match i {
                    1 => digits[..m / 2].fill(0),
                    2 => digits[..m / 2].fill(u64::MAX),
                    _ => {}
                }
                let q = Int::from(Nat::from_limbs(&digits));
                let product = q.mul(&d);
                assert_eq!(product.div_trunc(&d), q);
                assert_eq!(product.sub_u64(1).div_trunc(&d), q.sub_u64(1));
                assert_eq!(product.add_u64(1).div_trunc(&d), q);
                let rem = Int::from(Nat::from_limb_vec((0..n - 1).map(|_| word()).collect()));
                check(product.add(&rem), d.clone(), q, rem);
            }
        }
    }
}
