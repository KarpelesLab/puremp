//! Word primes and modular arithmetic for exact Hecke operators.
use crate::{Int, Nat};

// Use distinct primes p = c·2³² + 1 < 2⁶¹. A witness with
// a^((p−1)/2) = −1 proves primality, since the order of a modulo
// every prime divisor is divisible by 2³², larger than √p.
pub(super) fn primes() -> impl Iterator<Item = u64> {
    (1..1u32 << 29).step_by(3).rev().filter_map(|c| {
        let p = (u64::from(c) << 32) + 1;
        (power(3, (p - 1) / 2, p) == p - 1).then_some(p)
    })
}

pub(super) fn residue(x: &Int, p: u64) -> u64 {
    let r = match x.limbs() {
        [] => return 0,
        [a] => a % p,
        _ => x.magnitude_in(&mut Nat::zero()).rem_small(p),
    };
    if x.is_negative() && r != 0 { p - r } else { r }
}

#[inline]
pub(super) fn mul(x: u64, y: u64, p: u64) -> u64 {
    ((u128::from(x) * u128::from(y)) % u128::from(p)) as u64
}

pub(super) fn power(mut x: u64, mut n: u64, p: u64) -> u64 {
    let mut y = 1;
    while n != 0 {
        if n & 1 != 0 {
            y = mul(y, x, p);
        }
        x = mul(x, x, p);
        n >>= 1;
    }
    y
}
