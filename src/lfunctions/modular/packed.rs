//! Prefix of a signed integer polynomial product by Kronecker substitution.
use crate::{Int, Sign};
use alloc::{vec, vec::Vec};

// The caller bounds the full packed product at 2²⁶ bits and chooses
// k so each input and output coefficient has magnitude below 2^(k−2).
pub(super) fn prefix(a: &[Int], b: &[Int], k: usize, len: usize) -> Vec<Int> {
    let x = pack(a, k);
    let z = if a == b {
        x.square()
    } else {
        x.mul(&pack(b, k))
    };
    let mut result = unpack(&z, k, len.min(a.len() + b.len() - 1));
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
        let magnitude = if digit[1..].iter().all(|&word| word == 0) {
            Int::from_u64(digit[0])
        } else {
            Int::from_limbs(Sign::Positive, &digit)
        };
        out.push(if negative != z.is_negative() {
            -magnitude
        } else {
            magnitude
        });
    }
    out
}
