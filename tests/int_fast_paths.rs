//! Boundary cases for integer arithmetic with truncated intermediates.
#![cfg(feature = "int")]

use puremp::{ArithmeticScratch, Int, Nat, SeedRng};

#[test]
fn equal_width_division_estimates_and_power_divisors() {
    let mut scratch = ArithmeticScratch::new();
    let (mut q, mut r) = (Nat::zero(), Nat::zero());
    for n in [3, 4, 8, 32, 128, 1024] {
        let base = Nat::one().shl(64 * (n - 1));
        let d = base.add(&Nat::one());
        for digit in [1, 2, 3, u64::MAX] {
            // Truncating the divisor's low word gives the digit itself.
            let a = base.mul(&Nat::from_u64(digit));
            let want_q = Nat::from_u64(digit - 1);
            let want_r = d.checked_sub(&Nat::from_u64(digit)).unwrap();
            scratch.div_rem_into(&mut q, &mut r, &a, &d).unwrap();
            assert_eq!((&q, &r), (&want_q, &want_r));
            assert_eq!(a.div_rem(&d), Some((want_q, want_r)));
        }
        for shift in [0, 1, 63] {
            let divisor = base.shl(shift);
            let a = divisor
                .square()
                .add(&base.checked_sub(&Nat::one()).unwrap());
            let (q, r) = a.div_rem(&divisor).unwrap();
            assert_eq!(q, divisor);
            assert_eq!(r.add(&Nat::one()), base);
            assert_eq!(Int::from(a).div_trunc(&Int::from(divisor)), Int::from(q));
        }
    }
}

#[test]
fn mixed_width_gcd_and_signed_remainder() {
    let mut scratch = ArithmeticScratch::new();
    let mut out = Nat::zero();
    for len in 31..=48 {
        let value = Nat::from_limbs(&vec![u64::MAX; len]);
        for d in [
            1,
            2,
            3,
            12345,
            (1 << 61) - 1,
            1 << 61,
            (1 << 61) + 1,
            u64::MAX,
        ] {
            let divisor = Nat::from_u64(d);
            let rem = value.div_rem(&divisor).unwrap().1;
            let mut x = d;
            let mut y = rem.to_u64().unwrap();
            while y != 0 {
                (x, y) = (y, x % y);
            }
            scratch.gcd_into(&mut out, &value, &divisor);
            assert_eq!(out, Nat::from_u64(x));
            assert_eq!(value.gcd(&divisor), out);
            assert_eq!(divisor.gcd(&value), out);
            for a in [Int::from(value.clone()), -Int::from(value.clone())] {
                for b in [Int::from(d), -Int::from(d)] {
                    assert_eq!(a.gcd(&b), Int::from(x));
                    assert_eq!(a.rem_trunc(&b), a.div_rem_trunc(&b).1);
                    assert_eq!(a.rem_euclid(&b), a.div_rem_euclid(&b).1);
                }
            }
        }
    }
}

#[test]
fn square_root_guard_and_exact_fallback() {
    let mut rng = SeedRng::new(23071);
    let mut scratch = ArithmeticScratch::new();
    let mut out = Nat::zero();
    for bits in [
        449, 512, 513, 1024, 6143, 6144, 6145, 6176, 6208, 12777, 24576,
    ] {
        let root = Nat::random_bits(bits - 1, &mut rng).add(&Nat::one().shl(bits - 1));
        let sq = root.square();
        let prev = root.checked_sub(&Nat::one()).unwrap();
        for (a, want) in [
            (sq.checked_sub(&Nat::one()).unwrap(), &prev),
            (sq.clone(), &root),
            (sq.add(&Nat::one()), &root),
            (sq.add(&root), &root),
            (sq.add(&root.shl(1)), &root),
        ] {
            assert_eq!(&a.isqrt(), want);
            scratch.isqrt_into(&mut out, &a);
            assert_eq!(&out, want);
        }
    }
}
