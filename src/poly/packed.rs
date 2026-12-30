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
    if k < 512 || a.len().min(b.len()) < super::KRONECKER_THRESHOLD {
        return dense(a, b, k, len);
    }
    // One or two exceptionally wide terms can dominate the size of
    // every slot. Reserving k/6 bits per input leaves enough room for
    // carries and the count term in a slot of at most half the width.
    // Limit direct corrections to two so the extra work stays linear.
    let wide = |x: &Int| x.bit_len() > k / 6;
    if a.iter().chain(b).filter(|x| wide(x)).nth(2).is_some() {
        return dense(a, b, k, len);
    }
    let narrow = |xs: &[Int]| -> Vec<_> {
        xs.iter()
            .map(|x| if wide(x) { Int::ZERO } else { x.clone() })
            .collect()
    };
    let (u, v) = (narrow(a), narrow(b));
    let mut out = dense(&u, &v, slot_bits(&u, &v), len);
    // ab = uv + (a−u)b + (b−v)u. Each cross term occurs once.
    for (original, rhs) in [(a, b), (b, u.as_slice())] {
        for (i, x) in original.iter().take(len).enumerate() {
            if wide(x) {
                for (z, y) in out[i..].iter_mut().zip(rhs) {
                    z.addmul(x, y);
                }
            }
        }
    }
    out
}

fn dense(a: &[Int], b: &[Int], k: u32, len: usize) -> Vec<Int> {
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

#[cfg(all(test, feature = "std"))]
#[test]
#[ignore = "paired release timings for polynomials with uneven coefficient sizes"]
fn measure_wide_coefficients() {
    use std::{hint::black_box, time::Instant};
    for (n, m, bits) in [(64, 512, 256), (512, 513, 2048), (32, 513, 4096)] {
        let operand = |len| {
            let mut v: Vec<_> = (0..len)
                .map(|i| Int::from(((i * 34567) % 262139) as i64 - 131069))
                .collect();
            v[len / 2] = Int::ONE.mul_2k(bits) - Int::ONE;
            v
        };
        let (a, b) = (operand(n), operand(m));
        let k = slot_bits(&a, &b);
        let len = n + m - 1;
        assert_eq!(dense(&a, &b, k, len), prefix(&a, &b, k, len));
        let mut samples = [Vec::with_capacity(9), Vec::with_capacity(9)];
        for i in 0..9 {
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                black_box(if j == 0 {
                    dense(&a, &b, k, len)
                } else {
                    prefix(&a, &b, k, len)
                });
                samples[j].push(start.elapsed());
            }
        }
        for times in &mut samples {
            times.sort_unstable();
        }
        std::println!(
            "{n}×{m}, {bits} bits, dense {:?}, corrected {:?}",
            samples[0][4],
            samples[1][4]
        );
    }
}
