//! Prefix of a signed integer polynomial product by Kronecker substitution.
use crate::{Int, Sign};
use alloc::{vec, vec::Vec};

// Every output coefficient sums at most min(n,m) products, so its
// magnitude is strictly below 2^(k−2). Reserve two bits for signed
// digit extraction and a possible borrow from the preceding slot.
pub(crate) fn slot_bits(a: &[Int], b: &[Int]) -> u32 {
    let bits = |xs: &[Int]| xs.iter().map(Int::bit_len).max().unwrap_or(0);
    let count = a.len().min(b.len()).next_power_of_two().ilog2();
    bits(a)
        .checked_add(bits(b))
        .and_then(|width| width.checked_add(count + 2))
        .expect("Kronecker slot width exceeds u32")
}

// Both inputs are nonempty. Use the width from slot_bits so callers
// with a resource budget can check the packed size before allocating.
pub(crate) fn prefix(a: &[Int], b: &[Int], k: u32, len: usize) -> Vec<Int> {
    let k = k as usize;
    let full = a.len() + b.len() - 1;
    k.checked_mul(full)
        .expect("Kronecker product too large to index");
    let x = pack(a, k);
    let z = if a == b {
        x.square()
    } else {
        x.mul(&pack(b, k))
    };
    let mut result = unpack(&z, k, len.min(full));
    result.resize(len, Int::ZERO);
    result
}

// Write disjoint base-2^k digits directly into two unsigned buffers.
// Subtract once to propagate all borrows across negative coefficients.
fn pack(values: &[Int], k: usize) -> Int {
    let words = (k * values.len()).div_ceil(64) + 1;
    let mut positive = vec![0; words];
    let mut negative = None;
    for (i, x) in values.iter().enumerate() {
        let dst = if x.is_negative() {
            negative.get_or_insert_with(|| vec![0; words])
        } else {
            &mut positive
        };
        let offset = i * k;
        let shift = offset % 64;
        let dst = &mut dst[offset / 64..];
        let limbs = x.limbs();
        if shift == 0 {
            dst[..limbs.len()].copy_from_slice(limbs);
        } else {
            let mut carry = 0;
            for (out, &word) in dst.iter_mut().zip(limbs) {
                *out |= (word << shift) | carry;
                carry = word >> (64 - shift);
            }
            dst[limbs.len()] |= carry;
        }
    }
    let mut packed = Int::from_limb_vec(Sign::Positive, positive);
    if let Some(negative) = negative {
        packed -= Int::from_limb_vec(Sign::Positive, negative);
    }
    packed
}

// After a negative coefficient the next unsigned digit is one too
// small. Add that carry before taking the balanced representative.
// The two guard bits ensure the top bit already determines the sign.
// A run of all-one digits with incoming carry decodes to zeros.
fn unpack(z: &Int, k: usize, len: usize) -> Vec<Int> {
    let words = z.limbs();
    let top = (k - 1) / 64;
    let sign_bit = 1u64 << ((k - 1) % 64);
    let mask = sign_bit | (sign_bit - 1);
    let mut digit = vec![0; top + 1];
    let mut carry = false;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let offset = i * k;
        let shift = offset % 64;
        let start = offset / 64;
        for (j, word) in digit.iter_mut().enumerate() {
            let lo = words.get(start + j).copied().unwrap_or(0);
            *word = lo >> shift;
            if shift != 0 {
                *word |= words.get(start + j + 1).copied().unwrap_or(0) << (64 - shift);
            }
        }
        let negative = digit[top] & sign_bit != 0;
        if negative {
            for word in &mut digit {
                *word = !*word;
            }
        }
        // For a negative digit d the magnitude is !d + 1 − carry.
        // For a positive digit it is d + carry.
        if negative != carry {
            for word in &mut digit {
                *word = word.wrapping_add(1);
                if *word != 0 {
                    break;
                }
            }
        }
        carry = negative;
        digit[top] &= mask;
        // One unusually large input can widen every slot. Copy only
        // the significant limbs and keep single-word results inline.
        let magnitude = match digit.iter().rposition(|&word| word != 0) {
            None | Some(0) => Int::from_u64(digit[0]),
            Some(last) => Int::from_limbs(Sign::Positive, &digit[..=last]),
        };
        out.push(if negative != z.is_negative() {
            -magnitude
        } else {
            magnitude
        });
    }
    out
}
