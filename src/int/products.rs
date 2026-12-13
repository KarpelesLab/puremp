//! Prime sieving and balanced product trees for factorials and binomials.
use super::Int;
#[cfg(feature = "parallel")]
use super::product_range;
#[cfg(feature = "parallel")]
use crate::parallel;
use alloc::vec::Vec;

// Amortize thread creation over a substantial subtree of small products.
#[cfg(feature = "parallel")]
const MIN_TERMS: usize = 4096;

// Multiply offset+1 through offset+terms for each input. Place the
// numerator and denominator on the same level so that even their two
// final products can run concurrently. Each tree has a power of two
// leaves and all leaf sizes differ by at most one.
#[cfg(feature = "parallel")]
fn products(offsets: &[u64], terms: u64, workers: usize) -> Vec<Int> {
    let leaves = 1usize << (workers / offsets.len()).ilog2();
    let width = terms / leaves as u64;
    let extra = terms % leaves as u64;
    let end = |i: u64| width * i + extra.min(i);
    let mut level = parallel::map_indices(leaves * offsets.len(), 1, |index| {
        let offset = offsets[index / leaves];
        let i = (index % leaves) as u64;
        product_range(offset + end(i) + 1, offset + end(i + 1))
    });
    while level.len() > offsets.len() {
        if level.len() == 2 {
            // Only the factorial root remains. For very large operands
            // its NTT can use the thread budget released by the leaves.
            return alloc::vec![level[0].mul_parallel(&level[1])];
        }
        level = parallel::map_indices(level.len() / 2, 1, |i| level[2 * i].mul(&level[2 * i + 1]));
    }
    level
}

#[cfg(feature = "parallel")]
impl Int {
    /// Returns `n!` as in [`Int::factorial`]. With the `parallel` feature,
    /// large products use independent balanced subtrees.
    pub fn factorial_parallel(n: u64) -> Int {
        let workers = parallel::workers(usize::try_from(n).unwrap_or(usize::MAX), MIN_TERMS);
        if workers == 1 {
            return Int::factorial(n);
        }
        if use_sieve(n, n) {
            return factorial::<true>(n as u32);
        }
        products(&[1], n - 1, workers).pop().unwrap()
    }

    /// Returns `C(n, k)`, including zero for `k > n`. As in [`Int::binomial`],
    /// symmetry minimizes the number of terms. Large central coefficients
    /// split prime ranges between workers. Other products can split the
    /// numerator and denominator before a single exact division.
    pub fn binomial_parallel(n: u64, k: u64) -> Int {
        if k > n {
            return Int::ZERO;
        }
        let k = k.min(n - k);
        let workers = parallel::workers(usize::try_from(2 * k).unwrap_or(usize::MAX), MIN_TERMS);
        if workers == 1 {
            return Int::binomial(n, k);
        }
        if use_sieve(n, k) {
            return binomial::<true>(n as u32, k as u32);
        }
        let values = products(&[n - k, 0], k, workers);
        values[0].div_exact(&values[1])
    }
}

// Limit the odd-prime bitmap to 4 MiB. Avoid sieving up to n if the
// requested coefficient uses only a small number of terms.
pub(super) fn use_sieve(n: u64, k: u64) -> bool {
    n <= 1 << 26 && k >= 64 && k >= n / 32
}

// Bit i represents 2*i+1. Multiples below p² were cleared earlier.
fn sieve(n: u32) -> Vec<u64> {
    let mut primes = alloc::vec![u64::MAX; (n as usize).div_ceil(128)];
    primes[0] &= !1;
    let mut p = 3usize;
    while p * p <= n as usize {
        if primes[p / 128] & (1 << (p / 2 % 64)) != 0 {
            for i in (p * p / 2..(n as usize).div_ceil(2)).step_by(p) {
                primes[i / 64] &= !(1 << (i % 64));
            }
        }
        p += 2;
    }
    primes
}

fn product(words: &[u64]) -> Int {
    match words {
        [] => Int::ONE,
        [a] => Int::from_u64(*a),
        [a, b] => Int::from_u128(*a as u128 * *b as u128),
        _ => {
            let m = words.len() / 2;
            product(&words[..m]).mul(&product(&words[m..]))
        }
    }
}

fn factors<const PAR: bool>(primes: &[u64], n: u32, weight: impl Fn(u32) -> u32 + Sync) -> Int {
    let primes = &primes[..(n as usize).div_ceil(128)];
    let run = |range: core::ops::Range<usize>| {
        // Pack short factors into whole words so that the leaves of the
        // tree are well balanced and do not need separate allocations.
        let mut words = Vec::new();
        let mut pack = 1u64;
        for i in range {
            let mut mask = primes[i];
            while mask != 0 {
                let p = i as u32 * 128 + 2 * mask.trailing_zeros() + 1;
                if p > n {
                    break;
                }
                mask &= mask - 1;
                let v = u64::from(weight(p));
                if let Some(next) = pack.checked_mul(v) {
                    pack = next;
                } else {
                    words.push(pack);
                    pack = v;
                }
            }
        }
        if pack != 1 {
            words.push(pack);
        }
        product(&words)
    };
    #[cfg(feature = "parallel")]
    if PAR {
        // Each sieve word covers 128 values. Small products cannot
        // amortize worker startup and a separate reduction tree.
        const GRAIN: usize = 1024;
        if parallel::workers(primes.len(), GRAIN) <= 1 {
            return run(0..primes.len());
        }
        let mut parts = parallel::chunks(primes.len(), GRAIN, run);
        while parts.len() > 1 {
            let split = parts.len().div_ceil(2);
            for i in 0..parts.len() - split {
                parts[i] = parts[i].mul_parallel(&parts[split + i]);
            }
            parts.truncate(split);
        }
        return parts.pop().unwrap();
    }
    run(0..primes.len())
}

// The exponent of each prime in n! is sum floor(n/p^j). Subtract
// twice its exponent in floor(n/2)! to leave just the parity bits of
// these quotients. Each swing factor divides a power p^j <= n.
pub(super) fn factorial<const PAR: bool>(n: u32) -> Int {
    let primes = sieve(n);
    let mut odd = Int::ONE;
    for bit in (0..n.ilog2()).rev() {
        let m = n >> bit;
        let swing = factors::<PAR>(&primes, m, |p| {
            if p > m / 2 {
                return p;
            }
            let mut q = m;
            let mut f = 1;
            while q >= p {
                q /= p;
                if q & 1 != 0 {
                    f *= p;
                }
            }
            f
        });
        #[cfg(feature = "parallel")]
        if PAR {
            odd = odd.mul_parallel(&odd).mul_parallel(&swing);
            continue;
        }
        odd = odd.square().mul(&swing);
    }
    odd.mul_2k(u64::from(n - n.count_ones()))
}

// Each prime contributes once for every power p^j for which addition of
// k and n-k carries in base p across this digit.
pub(super) fn binomial<const PAR: bool>(n: u32, k: u32) -> Int {
    let primes = sieve(n);
    let odd = factors::<PAR>(&primes, n, |p| {
        if p > n - k {
            return p;
        }
        if p > n / 2 {
            return 1;
        }
        let (mut a, mut b) = (n, k);
        let mut borrow = 0;
        let mut f = 1;
        while a >= p {
            borrow = u32::from(a % p < b % p + borrow);
            if borrow != 0 {
                f *= p;
            }
            a /= p;
            b /= p;
        }
        f
    });
    odd.mul_2k(u64::from(
        k.count_ones() + (n - k).count_ones() - n.count_ones(),
    ))
}
