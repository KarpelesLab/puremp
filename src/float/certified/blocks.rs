//! Rectangular splitting at increasing precision for a small fixed-point
//! argument z. If z < 2^-gap, a block of c terms attenuates the previous
//! error by at least 2^(gap·c). Drop h whole bits per block, rounded down
//! to a limb boundary with one bit to spare. Measured in the new units,
//! the carried error then at least halves at every Horner step.

use crate::{ArithmeticScratch, Nat};
use alloc::vec::Vec;

pub(super) struct Blocks {
    powers: Vec<Nat>,
    w: u64,
    step: u64,
    count: usize,
    pub(super) width: usize,
}

impl Blocks {
    // z is represented exactly in units of 2^-w. It must be below 1/2.
    pub(super) fn new(z: Nat, w: u64, even: bool, scratch: &mut ArithmeticScratch) -> Self {
        let gap = w - z.bit_len();
        debug_assert!(gap > 0);
        let terms = (w / gap + 1) as usize;
        // The power table uses full precision. Most Horner products
        // cost less, favoring a narrower block than sqrt(terms).
        let mut width = terms.div_ceil(2).isqrt();
        if even {
            width = width.next_multiple_of(2);
        }
        let step = (gap * width as u64 - 1) / 64 * 64;
        let count = terms.div_ceil(width);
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
            step,
            count,
            width,
        }
    }

    pub(super) fn scratch(&self, words: usize) -> Nat {
        Nat::from_limbs_with_capacity(&[], words * self.powers[0].as_limbs().len())
    }

    pub(super) fn indices(&self) -> impl Iterator<Item = usize> {
        (0..self.count).rev()
    }

    // For block b, return floor(z^i * 2^(w-b·h)) up to the stored
    // power's truncation. The combined error is <3 local units.
    pub(super) fn high(&self, b: usize, i: usize) -> &[u64] {
        self.powers[i]
            .as_limbs()
            .get(b * (self.step / 64) as usize..)
            .unwrap_or(&[])
    }

    pub(super) fn advance(
        &self,
        b: usize,
        acc: &Nat,
        multiplier: &mut Nat,
        next: &mut Nat,
        scratch: &mut ArithmeticScratch,
    ) {
        // acc has w - (b+1)h fractional bits. Both the multiplier and
        // the result have w - bh fractional bits.
        multiplier.assign_div_word_limbs(self.high(b, self.width), 1);
        scratch.mul_shr_into(next, acc, multiplier, self.w - (b as u64 + 1) * self.step);
    }
}

// Fold the Taylor series from the highest block down. With k=b·c,
// E_k = sum_{j<c} (±z)^j k!/(k+j)! + z^c E_{k+c} k!/(k+c)!.
// Even c keeps the last term positive. A common denominator per block
// needs only word multiplications before one division. Truncated powers
// remain nonincreasing, so even the alternating numerator stays positive.
//
// The tail beyond the final block costs <2 units at scale 2^w. Each
// block adds <3c local units from its saved powers, <3·2 from the
// multiplier (|E_k| ≤ 2), and <2 from product and division truncations.
// Summing over all blocks costs at most twice this local error.
pub(super) fn exponential(z: Nat, w: u64, alternating: bool) -> (Nat, u64) {
    let mut scratch = ArithmeticScratch::new();
    let table = Blocks::new(z, w, true, &mut scratch);
    let c = table.width;
    let mut acc = table.scratch(1);
    let mut poly = table.scratch(2);
    let mut product = table.scratch(2);
    let mut rem = Nat::zero();
    let mut den = Nat::zero();
    for b in table.indices() {
        let k = (b * c) as u64;
        poly.assign_div_word_limbs(table.high(b, 0), 1);
        den.assign_u128(1);
        for j in 1..=c {
            let d = k + j as u64;
            den.mul_assign_u64(d);
            poly.mul_assign_u64(d);
            if j == c {
                if !acc.is_zero() {
                    table.advance(b, &acc, &mut rem, &mut product, &mut scratch);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_encloses_independent_fixed_point_sum() {
        // Compare both signs at limb boundaries, including a final block
        // with very few significant bits and exact powers of two.
        for w in [1152, 1153, 2047, 4096, 8192, 16_425, 32_792] {
            for gap in [16, 23, 45, 64, 137, w / 2, w - 1] {
                let mag = Nat::one().shl(w - gap).checked_sub(&Nat::one()).unwrap();
                for negative in [false, true] {
                    let (value, error) = exponential(mag.clone(), w, negative);
                    // Sum the direct recurrence with 64 guard bits.
                    let mut scratch = ArithmeticScratch::new();
                    let mut sum = Nat::one().shl(w + 64);
                    let mut term = sum.clone();
                    let mut tmp = Nat::zero();
                    for k in 1.. {
                        scratch.mul_shr_into(&mut tmp, &term, &mag, w);
                        term.assign_div_word(&tmp, k);
                        if term.is_zero() {
                            let target = value.shl(64);
                            let diff = sum
                                .checked_sub(&target)
                                .or_else(|| target.checked_sub(&sum))
                                .unwrap();
                            assert!(
                                diff.add(&Nat::from_u64(2 * k + 4)) <= Nat::from_u64(error).shl(64)
                            );
                            break;
                        }
                        if negative && k % 2 == 1 {
                            sum.sub_assign_limbs(term.as_limbs());
                        } else {
                            sum.add_assign_limbs(term.as_limbs());
                        }
                    }
                }
            }
        }
    }
}
