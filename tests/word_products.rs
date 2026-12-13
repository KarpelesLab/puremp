//! Compare fixed-width multiplication and its neighbours to shift-and-add.
#![cfg(feature = "int")]
use puremp::{Int, Nat};

fn reference(a: &Nat, b: &Nat) -> Nat {
    let mut acc = Nat::zero();
    for i in 0..b.bit_len() {
        if b.bit(i) {
            acc = acc.add(&a.shl(i));
        }
    }
    acc
}

#[test]
fn carry_chains_around_fixed_widths() {
    let mut state = 0x1a36_ee87_91cd_d503u64;
    let mut random = |n| {
        let mut v: Vec<u64> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            })
            .collect();
        v[n - 1] |= 1;
        Nat::from_limb_vec(v)
    };
    for n in [3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        let high = Nat::one().shl((n as u64 - 1) * 64);
        let full = Nat::from_limb_vec(vec![u64::MAX; n]);
        for k in 0..24 {
            let (a, b) = match k {
                0 => (high.clone(), high.add_u64(1)),
                1 => (high.clone(), full.clone()),
                2 => (full.clone(), full.checked_sub(&Nat::one()).unwrap()),
                3 => (full.clone(), Nat::from_limb_vec(vec![u64::MAX / 3; n])),
                _ => (random(n), random(n)),
            };
            let product = reference(&a, &b);
            assert_eq!(a.mul(&b), product);
            assert_eq!(b.mul(&a), product);
            assert_eq!(
                Int::from(a).neg().mul(&Int::from(b)),
                Int::from(product).neg()
            );
        }
    }
}
