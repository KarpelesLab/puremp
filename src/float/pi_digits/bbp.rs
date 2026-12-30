//! Bailey–Borwein–Plouffe hexadecimal digit extraction.

use crate::{Error, Float, Int, Result};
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
        let mut extra = 64;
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

// With the offset bound above, d < 2^30. Every product fits in u64.
fn residue(mut exponent: u64, d: u64) -> u64 {
    if d == 1 {
        return 0;
    }
    let mut base = 16;
    let mut x = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            x = x * base % d;
        }
        exponent >>= 1;
        base = base * base % d;
    }
    x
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
    let mut sum = 0u128;
    for (j, coefficient) in TERMS {
        let mut part = 0u128;
        for k in 0..=offset {
            let d = 8 * k + j;
            part = part.wrapping_add(fraction(residue(offset - k, d), d));
        }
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
    let bits = digits + extra;
    let mut sum = Int::ZERO;
    for (j, coefficient) in TERMS {
        let mut part = Int::ZERO;
        for k in 0..=offset {
            let d = 8 * k + j;
            let r = residue(offset - k, d);
            part += Int::from(r).mul_2k(bits).div_trunc(&Int::from(d));
        }
        for i in 1..=bits / 4 {
            let d = 8 * (offset + i) + j;
            part += Int::ONE.mul_2k(bits - 4 * i).div_trunc(&Int::from(d));
        }
        sum.addmul(&part, &Int::from(coefficient));
    }
    let error = Int::from(radius(offset, bits));
    let unit = Int::ONE.mul_2k(extra);
    let lo = sum.sub(&error).div_floor(&unit);
    let hi = sum.add(&error).div_floor(&unit);
    (lo == hi).then(|| lo.mod_2k(digits))
}
