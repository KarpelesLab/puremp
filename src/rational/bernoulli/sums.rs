//! Integer power sums for small and large endpoints.

use super::{HurwitzPolynomial, Int, Vec};
use crate::int_roots::primes_up_to;

// Every index >1 occurs once, in nonincreasing order of its prime
// factors. A subtree shares the power of its leading prime. Primes above
// √N can occur only at the root, where their powers are needed once.
fn subtree(n: u64, k: u64, small: &[(u64, Int)]) -> Int {
    let mut sum = Int::ONE;
    for (i, &(p, ref power)) in small.iter().enumerate() {
        if p > n {
            break;
        }
        if p > n / 2 {
            sum += power;
        } else {
            let rest = subtree(n / p, k, &small[..=i]);
            if p == 2 {
                sum += &rest.mul_2k(k);
            } else {
                sum.addmul(&rest, power);
            }
        }
    }
    sum
}

fn short(n: u64, k: u64) -> Int {
    let primes = primes_up_to(n);
    let small: Vec<_> = primes
        .iter()
        .take_while(|&&p| p * p <= n)
        .map(|&p| (p, Int::from(p).pow(k)))
        .collect();
    let mut sum = subtree(n, k, &small);
    // For p > √N the remaining factor is at most N/p < √N.
    // All primes with the same floor(N/p) share one such sum.
    for group in primes[small.len()..].chunk_by(|p, q| n / p == n / q) {
        let mut powers = Int::ZERO;
        for &p in group {
            powers += &Int::from(p).pow(k);
        }
        let m = n / group[0];
        if m == 1 {
            sum += &powers;
        } else {
            sum.addmul(&powers, &subtree(m, k, &small));
        }
    }
    sum
}

// Combine adjacent terms in X² from the constant end, squaring the
// base at each level. This makes the large multiplications balanced.
// The first three terms consume X^m, X^(m−1) and X^(m−2), leaving
// one final factor X when m is odd.
fn wide(p: &mut HurwitzPolynomial, x: &Int) -> Int {
    let c = &mut p.coefficients;
    c[2] = c[0].mul(x).add(&c[1]).mul(x).add(&c[2]);
    let a = &mut c[2..];
    a.reverse();
    let mut len = a.len();
    let mut t = x.square();
    while len > 1 {
        for i in 0..len / 2 {
            a[i] = a[2 * i + 1].mul(&t).add(&a[2 * i]);
        }
        if len % 2 == 1 {
            a.swap(len / 2, len - 1);
        }
        len = len.div_ceil(2);
        if len > 1 {
            t = t.square();
        }
    }
    if p.degree % 2 == 1 {
        a[0].mul(x)
    } else {
        core::mem::take(&mut a[0])
    }
}

pub(super) fn evaluate(n: &Int, end: &Int, k: u64) -> Int {
    if k == 0 || n.is_zero() || n.is_one() {
        return n.clone();
    }
    if k <= 5 {
        let tri = n.mul(end).div_2k_trunc(1);
        return match k {
            1 => tri,
            2 => tri.mul(&n.add(end)).div_exact(&Int::from(3)),
            3 => tri.square(),
            4 => tri
                .mul(&n.add(end))
                .mul(&tri.mul_u64(6).sub_u64(1))
                .div_exact(&Int::from(15)),
            _ => tri
                .square()
                .mul(&tri.mul_u64(4).sub_u64(1))
                .div_exact(&Int::from(3)),
        };
    }
    let m = k + 1;
    // Measured crossover against Faulhaber, at most 14336 indices
    // (13 recursive divisions by 2) even at the maximum exponent.
    let threshold = m * u64::from(m.ilog2().saturating_sub(4).max(2));
    if let Some(n) = n.to_u64().filter(|&n| n <= threshold) {
        return short(n, k);
    }

    let mut p = HurwitzPolynomial::new(m, &Int::ONE);
    // B_m(1)=B_m(0) for m>1. Cancel the constant before evaluation.
    if m % 2 == 0 {
        *p.coefficients.last_mut().unwrap() = Int::ZERO;
    }
    let v = if end.bit_len() > 64 && m * u64::from(end.bit_len()) >= 16_384 {
        wide(&mut p, end)
    } else {
        p.at(end)
    };
    (-v).div_exact(&p.denominator)
}
