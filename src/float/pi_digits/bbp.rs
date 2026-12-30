//! Bailey–Borwein–Plouffe hexadecimal digit extraction.

use crate::{Error, Float, Int, Nat, Result};
use alloc::{format, string::String};

impl Float {
    /// Extracts a lowercase hexadecimal block from the fractional part of π
    /// without constructing the preceding digits. Offsets start at zero.
    /// The returned string preserves leading zeros. An empty request succeeds.
    ///
    /// Time grows with the offset. For a whole prefix, [`Self::pi_hex_digits`]
    /// is faster. Nonempty requests support offsets through 2²⁶ and blocks
    /// through 4096 digits. Exceeding these limits or failing to certify the
    /// last digit within 4096 extra bits gives [`Error::ResourceLimit`].
    ///
    /// ```
    /// use puremp::Float;
    /// assert_eq!(Float::pi_hex_block(0, 8)?, "243f6a88");
    /// assert_eq!(Float::pi_hex_block(10, 8)?, "a308d313");
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn pi_hex_block(offset: u64, count: u32) -> Result<String> {
        if count == 0 {
            return Ok(String::new());
        }
        if count > 4096 || offset > 1 << 26 {
            return Err(Error::ResourceLimit);
        }
        if count <= 24
            && let Some(x) = short_block(offset, 4 * count)
        {
            return Ok(format!("{x:0width$x}", width = count as usize));
        }
        let digits = 4 * u64::from(count);
        let mut extra = 128;
        loop {
            if let Some(block) = wide_block(offset, digits, extra) {
                let word = block.to_ascii_radix(16);
                let mut out = String::with_capacity(count as usize);
                out.extend(core::iter::repeat_n('0', count as usize - word.len()));
                out.push_str(core::str::from_utf8(&word).unwrap());
                return Ok(out);
            }
            if extra == 4096 {
                return Err(Error::ResourceLimit);
            }
            extra *= 2;
        }
    }
}

// The four terms in 16^k times the kth summand of the BBP series.
// Their absolute weights sum to 8.
const TERMS: [(u64, i64); 4] = [(1, 4), (4, -2), (5, -1), (6, -1)];

// Compute all four remainders of 16^exponent together, scanning from
// the high bit. Each step appends one bit by squaring and optionally
// multiplying by 16. Since r < d < 2^30, even 16r² fits in u64.
fn residues(k: u64, exponent: u64) -> [(u64, u64); 4] {
    let mut terms = TERMS.map(|(j, _)| (1u64, 8 * k + j));
    for bit in (0..64 - exponent.leading_zeros()).rev() {
        let shift = 4 * ((exponent >> bit) & 1);
        for (r, d) in &mut terms {
            *r = ((*r * *r) << shift) % *d;
        }
    }
    // Modulo one, even 16^0 has residue zero.
    if k == 0 {
        terms[0].0 = 0;
    }
    terms
}

// floor(2^128 r/d) in two 64-bit pieces for 0 ≤ r < d.
fn fraction(r: u64, d: u64) -> u128 {
    let top = u128::from(r) << 64;
    let d = u128::from(d);
    ((top / d) << 64) | (((top % d) << 64) / d)
}

// For W fractional bits, keep W/4 terms after the offset. The remaining
// absolute tail is at most 8 * 16^(-W/4) / 15, below one unit. Each
// included summand contributes less than eight units of truncation error.
fn radius(offset: u64, bits: u64) -> u64 {
    8 * (offset + 1 + bits / 4) + 1
}

// Work modulo 1 by wrapping modulo 2^128. For the prefix, replacing
// 16^(offset-k) by its residue modulo d changes the sum by an integer.
// The error interval is shorter than one output bin even at 24 digits,
// so equal high bits exclude both ordinary boundaries and wraparound.
fn short_block(offset: u64, digits: u32) -> Option<u128> {
    let mut parts = [0u128; 4];
    for k in 0..=offset {
        for (part, (r, d)) in parts.iter_mut().zip(residues(k, offset - k)) {
            *part = part.wrapping_add(fraction(r, d));
        }
    }
    let mut sum = 0u128;
    for (mut part, (j, coefficient)) in parts.into_iter().zip(TERMS) {
        for i in 1..=32 {
            let d = 8 * (offset + i) + j;
            part = part.wrapping_add((1u128 << (128 - 4 * i)) / u128::from(d));
        }
        sum = sum.wrapping_add(part.wrapping_mul(coefficient as u128));
    }
    let error = u128::from(radius(offset, 128));
    let lo = sum.wrapping_sub(error) >> (128 - digits);
    let hi = sum.wrapping_add(error) >> (128 - digits);
    (lo == hi).then_some(lo)
}

fn wide_block(offset: u64, digits: u64, extra: u64) -> Option<Int> {
    // Keep a whole number of words. At least 68 guard bits remain
    // on the first try. Each scaled numerator is a single high word
    // followed by zeros, and we can reuse both division buffers.
    let bits = digits / 64 * 64 + extra;
    let words = (bits / 64) as usize;
    let mut numerator = alloc::vec![0; words + 1];
    let mut quotient = Nat::zero();
    let mut parts = core::array::from_fn::<_, 4, _>(|_| Nat::zero());
    for k in 0..=offset {
        for (part, (r, d)) in parts.iter_mut().zip(residues(k, offset - k)) {
            if r != 0 {
                numerator[words] = r;
                quotient.assign_div_word_limbs(&numerator, d);
                part.add_assign_limbs(quotient.as_limbs());
            }
        }
    }
    let mut sum = Int::ZERO;
    for (mut part, (j, coefficient)) in parts.into_iter().zip(TERMS) {
        let mut power = Nat::one().shl(bits);
        for i in 1..=bits / 4 {
            power.shr_assign_bits(4);
            quotient.assign_div_word(&power, 8 * (offset + i) + j);
            part.add_assign_limbs(quotient.as_limbs());
        }
        sum.addmul(&Int::from(part), &Int::from(coefficient));
    }
    let error = Int::from(radius(offset, bits));
    let unit = Int::ONE.mul_2k(bits - digits);
    let lo = sum.sub(&error).div_floor(&unit);
    let hi = sum.add(&error).div_floor(&unit);
    (lo == hi).then(|| lo.mod_2k(digits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_terms_at_extreme_offsets() {
        for k in [0, 1, 3141, (1 << 26) - 1, 1 << 26] {
            for e in [0, 1, 3, 7, 1 << 20, (1 << 26) - k] {
                for (r, d) in residues(k, e) {
                    let mut power = 16;
                    let mut expected = 1 % d;
                    let mut exp = e;
                    while exp > 0 {
                        if exp & 1 != 0 {
                            expected = expected * power % d;
                        }
                        power = power * power % d;
                        exp >>= 1;
                    }
                    assert_eq!(r, expected);
                }
            }
        }
    }
}
