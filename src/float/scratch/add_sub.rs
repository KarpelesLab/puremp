//! Compute the sum and difference from one alignment of the operands.
use super::*;
use crate::limb::{adc, sbb};

type Rounded = (Float, Ordering);

impl Float {
    /// Computes `(self + rhs, self - rhs)`, rounding each result once.
    /// Each component has the semantics of [`Self::checked_add`] or
    /// [`Self::checked_sub`], including the signs of exact zeros.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 80, Nearest);
    /// assert_eq!(f(1.).checked_add_sub(&f(3.), 80, Nearest)?, (f(4.), f(-2.)));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_add_sub(
        &self,
        rhs: &Self,
        precision: u64,
        mode: RoundingMode,
    ) -> Result<(Self, Self)> {
        let mut scratch = FloatScratch::new();
        let ((sum, _), (diff, _)) = scratch.pair(self, rhs, precision, precision, mode)?;
        Ok((sum, diff))
    }
}

impl FloatScratch {
    /// Writes `a + b` and `a - b` at the respective destination precisions.
    /// Returns both rounding directions, sum first. On error both outputs
    /// are unchanged. See [`Float::checked_add_sub`].
    pub fn add_sub_into(
        &mut self,
        sum: &mut Float,
        diff: &mut Float,
        a: &Float,
        b: &Float,
        mode: RoundingMode,
    ) -> Result<(Ordering, Ordering)> {
        let ((s, sf), (d, df)) = self.pair(a, b, sum.precision, diff.precision, mode)?;
        self.store(sum, s);
        if let Repr::Normal { sig, .. } = mem::replace(diff, d).repr {
            self.aligned = sig;
        }
        Ok((sf, df))
    }

    fn pair(
        &mut self,
        a: &Float,
        b: &Float,
        p: u64,
        q: u64,
        mode: RoundingMode,
    ) -> Result<(Rounded, Rounded)> {
        if p == q
            && p == a.precision
            && p == b.precision
            && p <= 2048
            && let (
                Repr::Normal {
                    neg: na,
                    sig: sa,
                    exp: ea,
                },
                Repr::Normal {
                    neg: nb,
                    sig: sb,
                    exp: eb,
                },
            ) = (&a.repr, &b.repr)
            && ea.abs_diff(*eb) < 64
        {
            let swapped = ea < eb || (ea == eb && sa < sb);
            let (hi, lo) = if swapped { (sb, sa) } else { (sa, sb) };
            let data = Pair {
                hi: hi.as_limbs(),
                lo: lo.as_limbs(),
                gap: ea.abs_diff(*eb),
                exp: *ea.min(eb),
                p,
                mode,
                plus_sign: *na,
                minus_sign: *na ^ swapped,
            };
            let (plus, minus) = match data.hi.len() {
                1 => data.compute::<1>(self),
                2 => data.compute::<2>(self),
                3 => data.compute::<3>(self),
                4 => data.compute::<4>(self),
                5 => data.compute::<5>(self),
                6 => data.compute::<6>(self),
                7 => data.compute::<7>(self),
                8 => data.compute::<8>(self),
                _ => data.compute::<32>(self),
            }?;
            return Ok(if na == nb {
                (plus, minus)
            } else {
                (minus, plus)
            });
        }
        // Commit both destinations only once both exponents are known
        // to fit. Use a separate retained significand for each result.
        let mut sum = Float::zero(p);
        let mut diff = Float::zero(q);
        let sf = self.sum(&mut sum, a, b, false, mode)?;
        mem::swap(&mut self.value, &mut self.aligned);
        let df = self.sum(&mut diff, a, b, true, mode)?;
        Ok(((sum, sf), (diff, df)))
    }
}

// The larger magnitude is first. The sum of magnitudes has a's sign
// whether it contributes to a+b or a-b. The difference of magnitudes
// has the opposite sign if b dominates, except for exact cancellation.
struct Pair<'a> {
    hi: &'a [u64],
    lo: &'a [u64],
    gap: u64,
    exp: i64,
    p: u64,
    mode: RoundingMode,
    plus_sign: bool,
    minus_sign: bool,
}

impl Pair<'_> {
    fn compute<const N: usize>(&self, scratch: &mut FloatScratch) -> Result<(Rounded, Rounded)> {
        let mut plus = [0; N];
        let mut minus = [0; N];
        let (mut carry, mut borrow, mut high) = (0, 0, 0);
        // Specialize the short loops. Wider inputs share a bounded
        // stack buffer and operate only on its occupied prefix.
        let len = if N <= 8 { N } else { self.hi.len() };
        for i in 0..len {
            let shifted = u128::from(self.hi[i]) << self.gap;
            let aligned = shifted as u64 | high;
            high = (shifted >> 64) as u64;
            (plus[i], carry) = adc(aligned, self.lo[i], carry);
            (minus[i], borrow) = sbb(aligned, self.lo[i], borrow);
        }
        Ok((
            self.round(
                &mut plus[..len],
                high + carry,
                self.plus_sign,
                &mut scratch.value,
            )?,
            self.round(
                &mut minus[..len],
                high - borrow,
                self.minus_sign,
                &mut scratch.aligned,
            )?,
        ))
    }

    fn round(&self, words: &mut [u64], high: u64, neg: bool, storage: &mut Nat) -> Result<Rounded> {
        let last = words[words.len() - 1];
        let bits = 64 * words.len() as u64;
        let width = if high != 0 {
            bits + 64 - u64::from(high.leading_zeros())
        } else if last != 0 {
            bits - u64::from(last.leading_zeros())
        } else {
            // More than a whole word may cancel.
            let mag = Nat::from_limbs(words);
            let sign = if mag.is_zero() {
                self.mode == RoundingMode::TowardNegative
            } else {
                neg
            };
            return Float::round_sig(
                sign,
                Cow::Owned(mag),
                i128::from(self.exp),
                self.p,
                self.mode,
            );
        };
        let mut discarded = (false, false);
        if width > self.p {
            // The exponent gap is at most 63. All dropped bits,
            // including a possible carry, fit in the low word.
            let shift = width - self.p;
            let guard = 1u64 << (shift - 1);
            discarded = (words[0] & guard != 0, words[0] & (guard - 1) != 0);
            let mut next = high;
            for word in words.iter_mut().rev() {
                let both = (u128::from(next) << 64) | u128::from(*word);
                next = *word;
                *word = (both >> shift) as u64;
            }
        } else if width < self.p {
            let shift = self.p - width;
            let mut carry = 0;
            for word in &mut *words {
                let next = *word >> (64 - shift);
                *word = (*word << shift) | carry;
                carry = next;
            }
        }
        let sig = Nat::fixed_significand::<true>(storage, words);
        Float::finish_limbs(
            neg,
            sig,
            i128::from(self.exp) + i128::from(width) - i128::from(self.p),
            self.p,
            self.mode,
            discarded,
        )
    }
}
