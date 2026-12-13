//! Exact fixed-point panels for Float matrices with compact dyadic entries.
use crate::{Float, Int, Result, RoundingMode};
use alloc::vec::Vec;

pub(super) struct Packed {
    left: Vec<i64>,
    right: Vec<i64>,
    exponent: i64,
}

// Ignore trailing zeros when finding the lowest occupied bit.
// No exponent gap ever becomes an allocation size.
fn span(data: &[Float]) -> Option<(i128, u32)> {
    let (mut lo, mut hi) = (i128::MAX, i128::MIN);
    for x in data {
        if let Some(e) = x.exponent() {
            let sig = x.significand()?;
            lo = lo.min(i128::from(e) + i128::from(sig.trailing_zeros()));
            hi = hi.max(i128::from(e) + i128::from(sig.bit_len()));
            if hi - lo > 63 {
                return None;
            }
        }
    }
    if hi < lo {
        return None;
    }
    Some((lo, (hi - lo) as u32))
}

fn pack(data: &[Float], base: i128) -> Option<Vec<i64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(data.len()).ok()?;
    for x in data {
        let Some(e) = x.exponent() else {
            v.push(0);
            continue;
        };
        let limbs = x.significand()?.as_limbs();
        let shift = base - i128::from(e);
        // The span check proves that all discarded bits are zero
        // and the scaled magnitude fits in a positive i64.
        let m = if shift >= 0 {
            crate::binary::shifted_word(limbs, shift as u64)
        } else {
            limbs[0] << (-shift) as u32
        } as i64;
        v.push(if x.is_sign_negative() { -m } else { m });
    }
    Some(v)
}

// Packing discards zero signs. Nonzero products that cancel give
// a negative zero only when rounding downward, as do mixed zeros.
fn signed_zero(
    left: &[Float],
    right: impl Iterator<Item = bool>,
    p: u64,
    mode: RoundingMode,
) -> Float {
    let mut negative = false;
    let mut positive = false;
    for (x, sign) in left.iter().zip(right) {
        if x.is_sign_negative() ^ sign {
            negative = true;
        } else {
            positive = true;
        }
        if positive && negative {
            break;
        }
    }
    if negative && (!positive || mode == RoundingMode::TowardNegative) {
        Float::neg_zero(p)
    } else {
        Float::zero(p)
    }
}

impl Packed {
    pub(super) fn new(left: &[Float], right: &[Float], inner: usize) -> Option<Self> {
        let (a, s) = span(left)?;
        let (b, t) = span(right)?;
        // Bound the sum of absolute products including every prefix.
        if s + t + (usize::BITS - (inner - 1).leading_zeros()) > 127 {
            return None;
        }
        Some(Self {
            exponent: i64::try_from(a + b).ok()?,
            left: pack(left, a)?,
            right: pack(right, b)?,
        })
    }

    pub(super) fn fill(
        &self,
        left: &super::Matrix<Float>,
        right: &super::Matrix<Float>,
        range: core::ops::Range<usize>,
        p: u64,
        mode: RoundingMode,
        out: &mut Vec<Float>,
    ) -> Result<()> {
        let mut begin = range.start;
        while begin < range.end {
            let (i, j) = (begin / right.cols, begin % right.cols);
            // One cache line of right-hand input per inner iteration.
            let mut sums = [0i128; 8];
            let take = sums.len().min(right.cols - j).min(range.end - begin);
            let row = &self.left[i * left.cols..(i + 1) * left.cols];
            for (&a, b) in row.iter().zip(self.right.chunks_exact(right.cols)) {
                for (sum, &v) in sums.iter_mut().zip(&b[j..j + take]) {
                    *sum += i128::from(a) * i128::from(v);
                }
            }
            for (col, &sum) in (j..).zip(&sums[..take]) {
                let value = if sum == 0 {
                    signed_zero(
                        &left.data[i * left.cols..(i + 1) * left.cols],
                        right.data[col..]
                            .iter()
                            .step_by(right.cols)
                            .map(Float::is_sign_negative),
                        p,
                        mode,
                    )
                } else {
                    Float::checked_from_int_exp(&Int::from(sum), self.exponent, p, mode)?
                };
                out.push(value);
            }
            begin += take;
        }
        Ok(())
    }
}
