//! Large summatory functions independent of the coefficient table bound.

use super::DirichletSeries;
use crate::{Error, Int, Result, rational::bernoulli::HurwitzPolynomial};

impl DirichletSeries {
    /// Number of ordered pairs of positive integers with product ≤ N,
    /// equivalently the sum of the divisor counts through N.
    /// Uses ⌊√N⌋ quotients and constant space. N must be at most 2⁴⁸.
    ///
    /// ```
    /// use puremp::{Int, lfunctions::DirichletSeries};
    /// assert_eq!(DirichletSeries::divisor_count_summatory(1_000_000_000_000)?,
    ///            Int::from(27_785_452_449_086u64));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn divisor_count_summatory(through: u64) -> Result<Int> {
        if through > 1 << 48 {
            return Err(Error::ResourceLimit);
        }
        let r = through.isqrt();
        // The sum is ≤ N H_r ≤ 25 N by grouping indices in powers of two.
        let half: u64 = (1..=r).map(|d| through / d).sum();
        Ok(Int::from(2 * half - r * r))
    }

    /// Sum of σₖ(n) over 1 ≤ n ≤ N. For k = 0 this is
    /// [`Self::divisor_count_summatory`]. At k = 1 it sums positive divisors.
    ///
    /// For k ≤ 1 the endpoint limit is 2⁴⁸. Otherwise k ≤ 512,
    /// N ≤ 2⁴⁰ and ⌊√N⌋ (k+1)² ≤ 2²⁸. Exceeding a limit gives
    /// [`Error::ResourceLimit`].
    pub fn divisor_sigma_summatory(k: u32, through: u64) -> Result<Int> {
        if k == 0 {
            return Self::divisor_count_summatory(through);
        }
        let max_end = if k == 1 { 1 << 48 } else { 1 << 40 };
        if k > 512 || through > max_end {
            return Err(Error::ResourceLimit);
        }
        let r = through.isqrt();
        if k > 1 && r * u64::from(k + 1).pow(2) > 1 << 28 {
            return Err(Error::ResourceLimit);
        }
        match k {
            1 => return Ok(word_sigma::<1>(through, r)),
            2 => return Ok(word_sigma::<2>(through, r)),
            3 => return Ok(word_sigma::<3>(through, r)),
            4 => return Ok(word_sigma::<4>(through, r)),
            5 => return Ok(word_sigma::<5>(through, r)),
            _ => (),
        }
        let k = u64::from(k);
        if through <= 2 * k {
            // Very short sums need no polynomial, even at high k.
            let mut total = Int::ZERO;
            for d in 1..=through {
                total += &Int::from(d).pow(k).mul_u64(through / d);
            }
            return Ok(total);
        }
        Ok(large_sigma(k, through, r, r))
    }
}

// Split dm ≤ N at d,m ≤ r. With q=⌊N/j⌋ the j-th pair of strips
// contributes j^k (q−r) + S_k(q), where S_k(q)=1^k+...+q^k.
// The first few quotients can require larger powers than the rest.
fn word_sigma<const K: u32>(n: u64, r: u64) -> Int {
    // For k ≤ 4 choose q^(k+1) ≤ 2^120, leaving four bits for
    // denominators through 15. For k = 5, 3 S_5(q) ≤ 3 q^6 < 2^128
    // through 2^21. In all cases q_limit ≥ r.
    let bits = if K == 5 { 21 } else { 120 / (K + 1) };
    let end = n / ((1 << bits) + 1);
    let mut lo = 0u128;
    let mut hi = 0u64;
    for j in end + 1..=r {
        let q = u128::from(n / j);
        let t = q * (q + 1) / 2;
        let powers = match K {
            1 => t,
            2 => t * (2 * q + 1) / 3,
            3 => t * t,
            4 => t * (2 * q + 1) * (6 * t - 1) / 15,
            _ => t * t * (4 * t - 1) / 3,
        };
        // j^k q ≤ N r^(k−1) ≤ 2^120. The two strips fit one u128
        // together, and there are at most 2^24 carry bits to count.
        let strips = u128::from(j).pow(K) * (q - u128::from(r)) + powers;
        if K <= 2 {
            // The full sum is at most N^(k+1) ≤ 2^120.
            lo += strips;
        } else {
            let (next, carry) = lo.overflowing_add(strips);
            lo = next;
            hi += u64::from(carry);
        }
    }
    let mut value = Int::from_u128(lo);
    if hi > 0 {
        value += &Int::from(hi).mul_2k(128);
    }
    if end > 0 {
        value += &large_sigma(u64::from(K), n, r, end);
    }
    value
}

fn large_sigma(k: u64, n: u64, r: u64, end: u64) -> Int {
    // P(a)/D = −B_{k+1}(a)/(k+1), so D S_k(q) = P(1) − P(q+1).
    // Reuse the coefficients over all strips, dividing only once.
    let p = HurwitzPolynomial::new(k + 1, &Int::ONE);
    let mut scaled = p.at_word(1).mul_u64(end);
    let mut total = Int::ZERO;
    for j in 1..=end {
        let q = n / j;
        total += &Int::from(j).pow(k).mul_u64(q - r);
        scaled -= &p.at(&Int::from(q + 1));
    }
    total.add(&scaled.div_exact(&p.denominator))
}
