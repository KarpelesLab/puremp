//! Counts of k-free integers by Möbius inversion.

use super::{DirichletSeries, mertens};
use crate::{Error, Int, Result, int_roots::primes_up_to};
use alloc::{vec, vec::Vec};

/// Reusable sieve for counting positive integers divisible by no
/// k-th power greater than one. The inclusive upper bound can be any
/// `u64`. A plan needs less than 22 MiB even for the largest bound.
/// Each query needs at most 64 KiB of extra table space.
///
/// ```
/// use puremp::{Int, lfunctions::PowerFreePlan};
/// let plan = PowerFreePlan::new(2, 1_000_000)?;
/// assert_eq!(plan.count(10)?, Int::from(7));
/// assert_eq!(plan.count(1_000_000)?, Int::from(607_926));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct PowerFreePlan {
    k: u32,
    through: u64,
    bound: usize,
    small: Vec<i32>,
    blocks: Vec<Block>,
    factors: Vec<(u64, i64)>,
}

// Store M just before a block, then the signs of its 64 Möbius values.
#[derive(Clone, Debug)]
struct Block {
    before: i32,
    positive: u64,
    negative: u64,
}

impl DirichletSeries {
    /// Number of squarefree positive integers through the inclusive
    /// endpoint. For repeated queries use [`PowerFreePlan`] with k = 2.
    pub fn squarefree_count(through: u64) -> Result<Int> {
        Self::power_free_count(2, through)
    }

    /// Number of positive integers through the inclusive endpoint
    /// divisible by no k-th power greater than one. Returns zero at
    /// endpoint zero and [`Error::Domain`] for k < 2.
    /// For repeated queries use [`PowerFreePlan`].
    pub fn power_free_count(k: u32, through: u64) -> Result<Int> {
        PowerFreePlan::new(k, through)?.count(through)
    }
}

// Block-aligned cutoffs allow each section to be sieved independently.
const DENSE: usize = 1 << 19;

impl PowerFreePlan {
    /// Prepare the sieve through the inclusive upper bound.
    /// Returns [`Error::Domain`] for k < 2.
    pub fn new(k: u32, through: u64) -> Result<Self> {
        if k < 2 {
            return Err(Error::Domain);
        }
        let r = root(through, k);
        let mut bound = r;
        if k == 2 {
            // A cutoff D near N^(2/5) balances sieving and Mertens work.
            // If D < r then D > N^(2/5), so N/(D+1)^2 < N^(1/5).
            bound = bound.min((root(through, 5) + 1).pow(2));
        }
        // A dense table covers the most frequent arguments. Pack the
        // remaining signs in complete blocks, rounding the end up.
        let dense = bound.min(DENSE);
        if bound > dense {
            bound = bound.next_multiple_of(mertens::BLOCK);
        }
        let small = mertens::prefix(dense);
        let blocks = pack(dense, bound, small[dense]);
        let limit = if r > bound { r.isqrt() as u64 } else { 0 };
        let factors = mertens::factors(&small, limit);
        Ok(Self {
            k,
            through,
            bound,
            small,
            blocks,
            factors,
        })
    }

    /// The exponent k.
    pub fn exponent(&self) -> u32 {
        self.k
    }

    /// Largest supported endpoint.
    pub fn through(&self) -> u64 {
        self.through
    }

    /// Count k-free positive integers at most n. Returns zero at n = 0
    /// and [`Error::Domain`] if n exceeds the plan's upper bound.
    pub fn count(&self, n: u64) -> Result<Int> {
        if n > self.through {
            return Err(Error::Domain);
        }
        let k = self.k;
        let bits = u64::BITS - n.leading_zeros();
        if k >= bits {
            return Ok(Int::from(n));
        }
        // Sum μ(d) floor(n/d^k). Group the terms beyond s by counting
        // pairs (d,i) with d>s and d^k i≤n in order of i instead.
        let r = root(n, k);
        let shift = bits.div_ceil(k + 1) + if k == 2 { 1 } else { 2 };
        // A cutoff near n^(1/(k+1)) balances direct terms and roots.
        let s = r.min(1 << shift).min(self.bound);
        let mut sum = 0i128;
        let dense = s.min(self.small.len() - 1);
        for d in 1..=dense {
            let mu = self.small[d] - self.small[d - 1];
            let power = if k == 2 {
                (d as u64).pow(2)
            } else {
                (d as u64).pow(k)
            };
            sum += i128::from(mu) * i128::from(n / power);
        }
        // If s > DENSE then k = 2 (higher powers use s ≤ 2^18).
        // Here r ≥ 2^27, so s is block-aligned. For d > DENSE even
        // the whole unsigned tail is ≤ n / DENSE. Skip the zeros.
        for (index, block) in self.blocks[..(s - dense) / 64].iter().enumerate() {
            let start = (dense + index * 64 + 1) as u64;
            let terms = |mut bits: u64| {
                let mut part = 0;
                while bits != 0 {
                    let d = start + u64::from(bits.trailing_zeros());
                    part += n / (d * d);
                    bits &= bits - 1;
                }
                part
            };
            sum += i128::from(terms(block.positive)) - i128::from(terms(block.negative));
        }
        if s < r {
            let last = n / (s as u64 + 1).pow(k);
            sum -= i128::from(last) * i128::from(self.mertens(s));
            // Only squares can reach past the sieve bound.
            let h = if r > self.bound {
                n / (self.bound as u64 + 1).pow(2)
            } else {
                0
            };
            for i in h + 1..=last {
                sum += i128::from(self.mertens(root(n / i, k)));
            }
            if h > 0 {
                sum += i128::from(self.large_sum(n, h as usize));
            }
        }
        // The ungrouped terms have absolute sum at most n ζ(k) < 2n.
        // Each grouped M value is at most 2^32 in magnitude and the
        // number of groups is less than n.
        Ok(Int::from_i128(sum))
    }

    fn mertens(&self, x: usize) -> i32 {
        if let Some(&m) = self.small.get(x) {
            return m;
        }
        let i = x - self.small.len();
        let block = &self.blocks[i / 64];
        let mask = u64::MAX >> (63 - i % 64);
        block.before + (block.positive & mask).count_ones() as i32
            - (block.negative & mask).count_ones() as i32
    }

    // Sum M(x_i) for x_i=floor(sqrt(n/i)) above the sieve bound.
    fn large_sum(&self, n: u64, h: usize) -> i64 {
        let mut large = vec![0i64; h + 1];
        let mut total = 0;
        for i in (1..=h).rev() {
            let x = (n / i as u64).isqrt();
            let r = x.isqrt() as usize;
            let mut value = 1 + r as i64 * i64::from(self.small[r]) - x as i64;
            // In the Mertens recurrence floor(x_i/j)=x_{i j²}. The
            // arguments above the bound occur exactly for i j² ≤ h
            // and these larger indices have already been filled.
            let split = (h / i).isqrt();
            for j in 2..=split {
                let mu = self.small[j] - self.small[j - 1];
                value -= large[i * j * j] + i64::from(mu) * (x / j as u64) as i64;
            }
            let stop = (x as usize / self.small.len()).max(split);
            for j in split + 1..=stop {
                let q = x as usize / j;
                let mu = self.small[j] - self.small[j - 1];
                value -= i64::from(self.mertens(q)) + i64::from(mu) * q as i64;
            }
            // The dense prefix covers r ≤ 65535, so stop ≤ r.
            value -= mertens::small_terms(x, &self.small, &self.factors[stop - 1..r - 1]);
            // As in MertensPlan |value| < 45 x, with x < 2^32 and h < 2^13.
            large[i] = value;
            total += value;
        }
        total
    }
}

fn pack(dense: usize, bound: usize, mut sum: i32) -> Vec<Block> {
    if dense == bound {
        return Vec::new();
    }
    // Both cutoffs are block-aligned whenever packing is needed.
    let primes = primes_up_to(bound.isqrt() as u64);
    let mut blocks = Vec::with_capacity((bound - dense) / 64);
    let mut scratch = vec![1; mertens::BLOCK];
    for offset in (dense..bound).step_by(mertens::BLOCK) {
        scratch.fill(1);
        mertens::sieve_block(&mut scratch, offset, &primes);
        for chunk in scratch.as_chunks::<64>().0 {
            let mut positive = 0;
            let mut negative = 0;
            for (i, &mu) in chunk.iter().enumerate() {
                positive |= u64::from(mu > 0) << i;
                negative |= u64::from(mu < 0) << i;
            }
            blocks.push(Block {
                before: sum,
                positive,
                negative,
            });
            sum += positive.count_ones() as i32 - negative.count_ones() as i32;
        }
    }
    blocks
}

// Exact floor of n^(1/k) for k≥2. An overflowing power is above n.
fn root(n: u64, k: u32) -> usize {
    if k == 2 {
        return n.isqrt() as usize;
    }
    let bits = u64::BITS - n.leading_zeros();
    if k >= bits {
        return usize::from(n > 0);
    }
    let mut lo = 1;
    let mut hi = 1u64 << bits.div_ceil(k);
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if mid.checked_pow(k).is_some_and(|v| v <= n) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo as usize
}
