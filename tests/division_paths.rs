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
