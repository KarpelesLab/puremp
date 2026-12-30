//! Rectangular splitting at increasing precision for a small fixed-point
//! argument z < 2^-gap. For a block starting at term k, attenuation(k)
//! bounds the number of bits lost by multiplying its contribution by
//! the preceding k ratios. Saved powers are lower bounds, so the same
//! attenuation applies to errors propagated through the computed
//! multipliers. In block b discard at most attenuation(k) − b bits.
//! One local unit therefore costs at most 2^(-b) final units. The sum of
//! the block errors is bounded by twice the largest local error.

use crate::{ArithmeticScratch, Nat};
use alloc::vec::Vec;

struct Blocks {
    powers: Vec<Nat>,
    w: u64,
    count: usize,
    gap: u64,
    stride: u64,
    width: usize,
}

#[derive(Clone, Copy)]
struct Block {
    start: u64,
    skip: usize,
    previous_bits: u64,
}

// Lower bound for −log2 of the multiplier through k terms.
// Sum floor(log2(i)) by grouping i=1..k into dyadic ranges.
fn attenuation(k: u64, gap: u64, stride: u64) -> u64 {
    if k == 0 || stride == 0 {
        return k * gap;
    }
    let d = k.ilog2();
    k * gap + stride * ((k + 1) * u64::from(d) + 2 - (2 << d))
}

impl Blocks {
    // z is exact in units of 2^-w. Each coefficient ratio is at
    // most 1/k^stride at term k: use 0 for a geometric majorant, 1
    // for exp, and 2 for sinc or cosine.
    fn new(z: Nat, w: u64, stride: u64, even: bool, scratch: &mut ArithmeticScratch) -> Self {
        let gap = w - z.bit_len();
        debug_assert!(gap > 0);
        let mut terms = w / gap + 1;
        if stride != 0 {
            let mut low = 0;
            while terms > low + 1 {
                let mid = (terms + low) / 2;
                if attenuation(mid, gap, stride) > w {
                    terms = mid;
                } else {
                    low = mid;
                }
            }
        }
        // The power table uses full precision. Most Horner products
        // cost less, favoring a narrower block than sqrt(terms).
        let mut width = terms.div_ceil(2).isqrt() as usize;
        if even {
            width = width.next_multiple_of(2);
        }
        let count = (terms as usize).div_ceil(width);
        let mut powers = Vec::with_capacity(width + 1);
        powers.push(Nat::one().shl(w));
        powers.push(z);
        let mut product = Nat::zero();
        for i in 2..=width {
            // Each saved power is low by <2 units. z itself is exact.
            // For i>=4 the two factors are at most 1/4, costing less
            // than 2/4+2/4 units before the product is truncated.
            scratch.mul_into(&mut product, &powers[i / 2], &powers[i.div_ceil(2)]);
            powers.push(product.shr(w));
        }
        Self {
            powers,
            w,
            count,
            gap,
            stride,
            width,
        }
    }

    fn scratch(&self, words: usize) -> Nat {
        Nat::from_limbs_with_capacity(&[], words * self.powers[0].as_limbs().len())
    }

    fn indices(&self) -> impl Iterator<Item = Block> {
        let mut previous_bits = 0;
        (0..self.count).rev().map(move |b| {
            let start = (b * self.width) as u64;
            let skip = (attenuation(start, self.gap, self.stride) - b as u64) / 64;
            let block = Block {
                start,
                skip: skip as usize,
                previous_bits,
            };
            previous_bits = self.w - 64 * skip;
            block
        })
    }

    // Drop whole limbs of a saved power. The combined error is <3
    // units at this block's scale.
    fn high(&self, b: Block, i: usize) -> &[u64] {
        self.powers[i].as_limbs().get(b.skip..).unwrap_or(&[])
    }

    fn advance(
        &self,
        b: Block,
        acc: &Nat,
        multiplier: &mut Nat,
        next: &mut Nat,
        scratch: &mut ArithmeticScratch,
    ) {
        // The multiplier and the result use the current block's scale.
        multiplier.assign_div_word_limbs(self.high(b, self.width), 1);
        scratch.mul_shr_into(next, acc, multiplier, b.previous_bits);
    }
}

// Fold the Taylor series from the highest block down. With k=b·c,
// E_k = sum_{j<c} (±z)^j / D_j + z^c E_{k+c} / D_c,
// where D_j is the product of q(k+1),...,q(k+j).
// Even c keeps the last term positive. A common denominator per block
// needs only word multiplications before one division. Truncated powers
// remain nonincreasing, so even the alternating numerator stays positive.
//
// The tail beyond the final block costs <2 units at scale 2^w. Each
// block adds <3c local units from its saved powers, <3·2 from the
// multiplier (|E_k| ≤ 2), and <2 from product and division truncations.
// Summing over all blocks costs at most twice this local error.
fn factorial(
    table: &Blocks,
    alternating: bool,
    series: &Series,
    scratch: &mut ArithmeticScratch,
) -> (Nat, u64) {
    let c = table.width;
    // One spare limb for an unnormalized quotient. The remainder
    // buffer doubles as the multiplier, up to w bits.
    let mut acc = Nat::from_limbs_with_capacity(&[], table.powers[0].as_limbs().len() + 1);
    let mut poly = table.scratch(2);
    let mut product = table.scratch(2);
    let mut rem = table.scratch(1);
    let mut den = Nat::zero();
    for b in table.indices() {
        let k = b.start;
        poly.assign_div_word_limbs(table.high(b, 0), 1);
        den.assign_u128(1);
        for j in 1..=c {
            let d = series.denominator(k + j as u64);
            den.mul_assign_u64(d);
            poly.mul_assign_u64(d);
            if j == c {
                if !acc.is_zero() {
                    table.advance(b, &acc, &mut rem, &mut product, scratch);
                    poly.add_assign_limbs(product.as_limbs());
                }
            } else if alternating && j % 2 == 1 {
                poly.sub_assign_limbs(table.high(b, j));
            } else {
                poly.add_assign_limbs(table.high(b, j));
            }
        }
        scratch
            .div_rem_into(&mut acc, &mut rem, &poly, &den)
            .unwrap();
    }
    (acc, 2 * (3 * c as u64 + 8) + 2)
}

pub(super) enum Series {
    Exp,
    Sinc,
    Cos,
}

impl Series {
    fn denominator(&self, k: u64) -> u64 {
        match self {
            Self::Exp => k,
            Self::Sinc => 2 * k * (2 * k + 1),
            Self::Cos => (2 * k - 1) * (2 * k),
        }
    }

    pub(super) fn sum(&self, z: Nat, w: u64, alternating: bool) -> (Nat, u64) {
        let mut scratch = ArithmeticScratch::new();
        let stride = if matches!(self, Self::Exp) { 1 } else { 2 };
        let table = Blocks::new(z, w, stride, true, &mut scratch);
        factorial(&table, alternating, self, &mut scratch)
    }
}

pub(super) fn pair(z: Nat, w: u64, alternating: bool) -> (Nat, Nat, u64) {
    let mut scratch = ArithmeticScratch::new();
    let table = Blocks::new(z, w, 2, true, &mut scratch);
    let (s, error) = factorial(&table, alternating, &Series::Sinc, &mut scratch);
    let (c, _) = factorial(&table, alternating, &Series::Cos, &mut scratch);
    (s, c, error)
}

// Σ (±z)^k/(2k+1) for z = floor(y²·2^w)/2^w. Truncating z costs
// ≤4 units by the geometric majorant for the derivative. The tail costs
// <2. In each block, saved powers lose <2 units, and truncating a
// high slice divided by an odd integer costs <1 additional unit
// (the discarded low limbs cannot change the quotient). Multiplying
// the carried sum, of magnitude ≤2, costs ≤3·2+1 units. With even
// width the alternating case also keeps all partial sums nonnegative.
pub(super) fn odd(z: Nat, w: u64, alternating: bool, factor: Option<&Nat>) -> (Nat, u64) {
    let mut scratch = ArithmeticScratch::new();
    let table = Blocks::new(z, w, 0, alternating, &mut scratch);
    let c = table.width;
    let mut acc = table.scratch(2);
    let mut next = table.scratch(2);
    let mut term = table.scratch(1);
    for block in table.indices() {
        if !acc.is_zero() {
            table.advance(block, &acc, &mut term, &mut next, &mut scratch);
            core::mem::swap(&mut acc, &mut next);
        }
        for r in 0..c {
            let k = block.start + r as u64;
            term.assign_div_word_limbs(table.high(block, r), 2 * k + 1);
            if alternating && r % 2 == 1 {
                acc.sub_assign_limbs(term.as_limbs());
            } else {
                acc.add_assign_limbs(term.as_limbs());
            }
        }
    }
    let error = 2 * (3 * c as u64 + 7) + 6;
    if let Some(y) = factor {
        // Logarithms also need the leading y ≤ 1, with one truncation.
        scratch.mul_shr_into(&mut next, &acc, y, w);
        (next, error + 1)
    } else {
        (acc, error)
    }
}

// In the alternating asinh series each coefficient ratio r_k is ≤ 1.
// Inside a block evaluate P_j − r_(k+j+1) (P_(j+1) − ...), where
// P_j is the saved j-th power. All inner sums lie in [0,P_j] since
// the powers decrease. This avoids products of long coefficient
// numerators and denominators. Each step adds <3 units for P_j and
// <1 for the division. The boundary and tail bounds are as in odd().
pub(super) fn asinh(z: Nat, w: u64) -> (Nat, u64) {
    let mut scratch = ArithmeticScratch::new();
    let table = Blocks::new(z, w, 0, false, &mut scratch);
    let c = table.width;
    let mut acc = table.scratch(2);
    let mut next = table.scratch(2);
    let mut term = table.scratch(1);
    for block in table.indices() {
        if !acc.is_zero() {
            table.advance(block, &acc, &mut term, &mut next, &mut scratch);
            core::mem::swap(&mut acc, &mut next);
        }
        for r in (0..c).rev() {
            let k = 2 * (block.start + r as u64 + 1);
            acc.mul_assign_u64((k - 1).pow(2));
            next.assign_div_word(&acc, k * (k + 1));
            next.rsub_assign_limbs(table.high(block, r));
            core::mem::swap(&mut acc, &mut next);
        }
    }
    (acc, 2 * (4 * c as u64 + 7) + 6)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Direct term-by-term reference with 64 additional guard bits.
    // Each step loses <2 units before the next term shrinks the
    // accumulated error by at least half.
    fn check(
        z: &Nat,
        w: u64,
        alternating: bool,
        (value, error): (Nat, u64),
        ratio: impl Fn(u64) -> (u64, u64),
    ) {
        let mut scratch = ArithmeticScratch::new();
        let mut sum = Nat::one().shl(w + 64);
        let mut term = sum.clone();
        let mut tmp = Nat::zero();
        for k in 1.. {
            let (a, b) = ratio(k);
            scratch.mul_shr_into(&mut tmp, &term, z, w);
            tmp.mul_assign_u64(a);
            term.assign_div_word(&tmp, b);
            if term.is_zero() {
                let target = value.shl(64);
                let diff = sum
                    .checked_sub(&target)
                    .or_else(|| target.checked_sub(&sum))
                    .unwrap();
                assert!(
                    diff.add(&Nat::from_u64(4 * k + 8)) <= Nat::from_u64(error).shl(64),
                    "w={w}, gap={}, alternating={alternating}",
                    w - z.bit_len()
                );
                break;
            }
            if alternating && k % 2 == 1 {
                sum.sub_assign_limbs(term.as_limbs());
            } else {
                sum.add_assign_limbs(term.as_limbs());
            }
        }
    }

    #[test]
    fn factorial_enclosures() {
        for w in [511, 1152, 1153, 2047, 4096, 8192, 16_425, 32_792] {
            for gap in [1, 6, 16, 23, 45, 64, 137, w / 2, w - 1] {
                if w > 8192 && gap < 16 {
                    continue;
                }
                let z = Nat::one().shl(w - gap).checked_sub(&Nat::one()).unwrap();
                for alternating in [false, true] {
                    let exp = Series::Exp.sum(z.clone(), w, alternating);
                    check(&z, w, alternating, exp, |k| (1, k));
                    let (s, c, error) = pair(z.clone(), w, alternating);
                    check(&z, w, alternating, (s, error), |k| (1, 2 * k * (2 * k + 1)));
                    check(&z, w, alternating, (c, error), |k| (1, (2 * k - 1) * 2 * k));
                }
            }
        }
    }

    #[test]
    fn inverse_enclosures() {
        for w in [193, 1024, 1153, 2047, 4096, 8193] {
            for gap in [2, 5, 16, 63, 65, w / 2, w - 1] {
                let z = Nat::one().shl(w - gap).checked_sub(&Nat::one()).unwrap();
                for alternating in [false, true] {
                    check(
                        &z,
                        w,
                        alternating,
                        odd(z.clone(), w, alternating, None),
                        |k| (2 * k - 1, 2 * k + 1),
                    );
                }
                check(&z, w, true, asinh(z.clone(), w), |k| {
                    ((2 * k - 1).pow(2), 2 * k * (2 * k + 1))
                });
            }
        }
    }
}
