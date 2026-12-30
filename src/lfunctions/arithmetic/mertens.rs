//! The Mertens function and the summatory Euler totient use the same
//! Möbius prefixes. Large values need storage only at floor quotients.

use super::DirichletSeries;
use crate::{Error, Int, Result, int_roots::primes_up_to};
use alloc::{vec, vec::Vec};

/// Shared sieve for Mertens and totient sums at endpoints through N.
/// Each query builds its own short table of larger floor quotients.
/// The plan uses up to 2²²+1 signed 32-bit entries and fewer than
/// 2¹⁶ pairs of 64-bit words. A query uses at most 2¹⁸ additional words.
///
/// ```
/// use puremp::{Int, lfunctions::MertensPlan};
/// let plan = MertensPlan::new(1_000_000)?;
/// assert_eq!(plan.mertens(10)?, Int::from(-1));
/// let (m, phi) = plan.mertens_and_totient(1_000_000)?;
/// assert_eq!(m, Int::from(212));
/// assert_eq!(phi, Int::from(303_963_552_392u64));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct MertensPlan {
    through: u64,
    prefix: Vec<i32>,
    factors: Vec<(u64, i64)>,
}

impl DirichletSeries {
    /// Mertens function M(N) = ∑_{n≤N} μ(n), with M(0) = 0.
    /// The endpoint must be at most 2⁴⁰. For repeated queries see
    /// [`MertensPlan`].
    pub fn mertens(through: u64) -> Result<Int> {
        MertensPlan::new(through)?.mertens(through)
    }

    /// Sum of Euler's totient φ(n) over 1 ≤ n ≤ N, including φ(1) = 1.
    /// The endpoint must be at most 2⁴⁰. For repeated queries see
    /// [`MertensPlan`].
    pub fn euler_phi_summatory(through: u64) -> Result<Int> {
        MertensPlan::new(through)?.euler_phi_summatory(through)
    }
}

impl MertensPlan {
    /// Prepare a sieve for queries through N ≤ 2⁴⁰. Larger bounds
    /// give [`Error::ResourceLimit`].
    pub fn new(through: u64) -> Result<Self> {
        if through > 1 << 40 {
            return Err(Error::ResourceLimit);
        }
        // B near N^(2/3), capped at 16 MiB of i32 entries plus M(0).
        // B ≥ floor(√N) ensures every μ needed by the hyperbola is here.
        let bits = ((u64::BITS - through.leading_zeros()) * 2 / 3)
            .saturating_sub(1)
            .clamp(8, 22);
        let b = through.min(1 << bits) as usize;
        let prefix = prefix(b);
        // Reuse (ceil(2^64/j), μ(j)) for the most frequent divisors.
        // Index j−2 stores the pair for j, starting at j=2.
        let limit = if through > b as u64 {
            through.isqrt().min(1 << 16)
        } else {
            0
        };
        let factors = factors(&prefix, limit);
        Ok(Self {
            through,
            prefix,
            factors,
        })
    }

    /// Largest supported endpoint.
    pub fn through(&self) -> u64 {
        self.through
    }

    /// Mertens function M(n). Returns [`Error::Domain`] if n exceeds
    /// the upper bound supplied to [`Self::new`].
    pub fn mertens(&self, n: u64) -> Result<Int> {
        Ok(Int::from(self.quotients(n)?.get(1, n)))
    }

    /// Sum of φ through n. Returns [`Error::Domain`] if n exceeds
    /// the upper bound supplied to [`Self::new`].
    pub fn euler_phi_summatory(&self, n: u64) -> Result<Int> {
        Ok(self.mertens_and_totient(n)?.1)
    }

    /// M(n) and ∑_{j≤n} φ(j) with one shared quotient table.
    /// Returns [`Error::Domain`] if n exceeds the plan's upper bound.
    pub fn mertens_and_totient(&self, n: u64) -> Result<(Int, Int)> {
        let table = self.quotients(n)?;
        let r = n.isqrt() as usize;
        // φ = μ * id. Sum μ(d) j over dj ≤ n, splitting at d,j ≤ r.
        // Each of at most 2^20 terms is bounded by 2 n².
        let triangle = |x: i128| x * (x + 1) / 2;
        let mut total = -triangle(r as i128) * i128::from(self.prefix[r]);
        for j in 1..=r {
            let q = n / j as u64;
            let mu = self.prefix[j] - self.prefix[j - 1];
            total +=
                i128::from(mu) * triangle(i128::from(q)) + j as i128 * i128::from(table.get(j, q));
        }
        Ok((Int::from(table.get(1, n)), Int::from_i128(total)))
    }

    fn quotients(&self, n: u64) -> Result<Quotients<'_>> {
        if n > self.through {
            return Err(Error::Domain);
        }
        let h = (n / self.prefix.len() as u64) as usize;
        let small = &self.prefix;
        if h == 0 {
            return Ok(Quotients {
                small,
                large: Vec::new(),
            });
        }
        let mut large = vec![0i64; h + 1];
        for i in (1..=h).rev() {
            // Sum μ(d) over dm ≤ x. Isolate the term m=1 and remove
            // the square counted twice by the two hyperbola strips.
            // M(x)=1+r M(r)−x−∑_{j=2}^r [M(q_j)+μ(j) q_j].
            let x = n / i as u64;
            let r = x.isqrt() as usize;
            let mut value = 1 + r as i64 * i64::from(small[r]) - x as i64;
            // q_j=⌊x/j⌋=⌊n/(ij)⌋ exceeds B iff ij≤h. Those larger
            // quotient indices were filled on previous iterations.
            let split = h / i;
            for j in 2..=split {
                let q = x / j as u64;
                value -= large[i * j] + i64::from(small[j] - small[j - 1]) * q as i64;
            }
            let stop = r.min(self.factors.len() + 1).max(split);
            if split < stop {
                value -= small_terms(x, small, &self.factors[split - 1..stop - 1]);
            }
            for j in stop + 1..=r {
                let q = x / j as u64;
                value -=
                    i64::from(small[q as usize]) + i64::from(small[j] - small[j - 1]) * q as i64;
            }
            // |M(q)|≤q and H_r≤21, so every partial sum is < 45 x.
            large[i] = value;
        }
        Ok(Quotients { small, large })
    }
}

struct Quotients<'a> {
    small: &'a [i32],
    large: Vec<i64>,
}

impl Quotients<'_> {
    // Given q=⌊n/j⌋, return M(q) from the appropriate table.
    fn get(&self, j: usize, q: u64) -> i64 {
        if j < self.large.len() {
            self.large[j]
        } else {
            i64::from(self.small[q as usize])
        }
    }
}

pub(super) fn factors(prefix: &[i32], limit: u64) -> Vec<(u64, i64)> {
    (2..=limit)
        .map(|j| {
            let mu = prefix[j as usize] - prefix[j as usize - 1];
            (u64::MAX / j + 1, i64::from(mu))
        })
        .collect()
}

// For j ≤ 2^16, x ≤ 2^40 the high word of x ceil(2^64/j)
// equals floor(x/j). Rounding up perturbs x/j by less than
// 2^(-24) < 1/j, too little to reach the next integer.
#[inline(never)]
pub(super) fn small_terms(x: u64, small: &[i32], factors: &[(u64, i64)]) -> i64 {
    let mut value = 0;
    let term = |(inv, mu): (u64, i64)| {
        let q = ((u128::from(x) * u128::from(inv)) >> 64) as usize;
        i64::from(small[q]) + mu * q as i64
    };
    let (chunks, tail) = factors.as_chunks::<8>();
    for &[a, b, c, d, e, f, g, h] in chunks {
        value += term(a) + term(b) + term(c) + term(d) + term(e) + term(f) + term(g) + term(h);
    }
    for &pair in tail {
        value += term(pair);
    }
    value
}

pub(super) const BLOCK: usize = 1 << 15;

pub(super) fn prefix(b: usize) -> Vec<i32> {
    let mut v = vec![1i32; b + 1];
    v[0] = 0;
    let primes = primes_up_to(b.isqrt() as u64);
    let mut sum = 0;
    // Sieve each block while it fits in cache.
    for (index, block) in v[1..].chunks_mut(BLOCK).enumerate() {
        let offset = index * BLOCK;
        sieve_block(block, offset, &primes);
        for x in block {
            sum += *x;
            *x = sum;
        }
    }
    v
}

// Start with ones for indices offset+1 through offset+block.len().
// The first multiple of p is at p−1−(offset mod p).
// Store the signed product of the small prime factors and clear
// multiples of prime squares. The product divides its index, so it
// fits in i32. A nonzero product with magnitude below the index
// misses exactly one prime above √B, which flips the sign.
pub(super) fn sieve_block(block: &mut [i32], offset: usize, primes: &[u64]) {
    for &p in primes {
        let p = p as usize;
        let first = |step: usize| step - 1 - offset % step;
        for x in block.iter_mut().skip(first(p)).step_by(p) {
            *x *= -(p as i32);
        }
        for x in block.iter_mut().skip(first(p * p)).step_by(p * p) {
            *x = 0;
        }
    }
    for (i, x) in block.iter_mut().enumerate() {
        let sign = x.signum();
        *x = if x.unsigned_abs() == (offset + i + 1) as u32 {
            sign
        } else {
            -sign
        };
    }
}
