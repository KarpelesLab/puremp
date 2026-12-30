//! Reusable arithmetic on finite floating-point values.
use super::{Float, Repr, RoundingMode, reduce::Reduction};
use crate::{ArithmeticScratch, Error, Nat, Result};
use alloc::{borrow::Cow, vec::Vec};
use core::{cmp::Ordering, mem};

mod add_sub;

/// Reusable storage for finite floating-point arithmetic. The output's
/// precision determines the rounding precision. Successful operations
/// return the ordering of the rounded result relative to the exact answer.
/// Errors leave the output unchanged.
///
/// Keep both the workspace and destination across calls to reuse their
/// buffers. Similar-sized operations usually stop allocating after warm-up.
/// Large transforms, widely differing precisions, zero and distant operands
/// can take paths that allocate additional storage.
///
/// ```
/// use puremp::{Float, FloatScratch, RoundingMode::Nearest};
/// let x = Float::from_f64(3., 256, Nearest);
/// let mut scratch = FloatScratch::new();
/// let mut out = Float::zero(128);
/// scratch.mul_into(&mut out, &x, &x, Nearest)?;
/// assert_eq!(out.to_f64(), 9.);
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Default)]
pub struct FloatScratch {
    arithmetic: ArithmeticScratch,
    value: Nat,
    aligned: Nat,
    remainder: Nat,
    bins: Vec<i128>,
}

impl FloatScratch {
    /// Starts with no reserved storage.
    pub fn new() -> Self {
        Self::default()
    }
    /// Drops the workspace's retained memory.
    pub fn release(&mut self) {
        *self = Self::new();
    }

    // Keep the old destination's significand for the next operation.
    fn store(&mut self, out: &mut Float, value: Float) {
        if let Repr::Normal { sig, .. } = mem::replace(out, value).repr {
            self.value = sig;
        }
    }

    fn finish(
        &mut self,
        out: &mut Float,
        negative: bool,
        exp: i128,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        let p = out.precision;
        let (value, flag) = Float::round_sig(
            negative,
            Cow::Owned(mem::take(&mut self.value)),
            exp,
            p,
            mode,
        )?;
        self.store(out, value);
        Ok(flag)
    }

    /// Sums finite inputs exactly and rounds once at the output precision.
    /// Empty input gives +0. The signs of zeros and rounding direction
    /// follow [`Float::sum_ternary`], with the errors of [`Float::checked_sum`].
    pub fn sum_into(
        &mut self,
        out: &mut Float,
        xs: &[Float],
        mode: RoundingMode,
    ) -> Result<Ordering> {
        self.reduce_into(out, Reduction::Sum(xs), mode)
    }

    /// Writes the dot product with a single rounding, even if individual
    /// products exceed the exponent range. Returns [`Error::Domain`] for
    /// unequal lengths or nonfinite inputs. See [`Float::checked_dot`].
    ///
    /// ```
    /// use puremp::{Float, FloatScratch, RoundingMode::Nearest};
    /// let xs = [1e100, 1., -1e100].map(|v| Float::from_f64(v, 53, Nearest));
    /// let ys = [3., 2., 3.].map(|v| Float::from_f64(v, 53, Nearest));
    /// let mut out = Float::zero(53);
    /// let mut scratch = FloatScratch::new();
    /// scratch.dot_into(&mut out, &xs, &ys, Nearest)?;
    /// assert_eq!(out.to_f64(), 2.);
    /// scratch.sum_into(&mut out, &xs, Nearest)?;
    /// assert_eq!(out.to_f64(), 1.);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn dot_into(
        &mut self,
        out: &mut Float,
        xs: &[Float],
        ys: &[Float],
        mode: RoundingMode,
    ) -> Result<Ordering> {
        self.reduce_into(out, Reduction::Dot(xs, ys), mode)
    }

    // A finite row and a borrowed, finite column of the same length.
    #[cfg(feature = "matrix")]
    pub(crate) fn dot_column_into(
        &mut self,
        out: &mut Float,
        row: &[Float],
        col: &[&Float],
        mode: RoundingMode,
    ) -> Result<Ordering> {
        self.reduce_into(out, Reduction::Column(row, col), mode)
    }

    // One rounded b - row·x for finite inputs with matching dimensions.
    #[cfg(feature = "linalg")]
    pub(crate) fn residual_into(
        &mut self,
        out: &mut Float,
        row: &[Float],
        x: &[Float],
        b: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        self.reduce_into(out, Reduction::Residual(row, x, b), mode)
    }

    /// Writes the Euclidean norm of a finite vector. Only the final
    /// square root is rounded. Empty or all-zero inputs give +0.
    /// Returns the same errors as [`Float::checked_norm`].
    pub fn norm_into(
        &mut self,
        out: &mut Float,
        xs: &[Float],
        mode: RoundingMode,
    ) -> Result<Ordering> {
        self.reduce_into(out, Reduction::Norm(xs), mode)
    }

    fn reduce_into(
        &mut self,
        out: &mut Float,
        op: Reduction<'_>,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        let p = out.precision;
        let (negative, exp) = op.collapse(
            &mut self.bins,
            &mut self.arithmetic,
            &mut self.aligned,
            &mut self.remainder,
            p,
            mode,
        )?;
        if self.remainder.is_zero() {
            self.store(out, Float::zero_signed(negative, p));
            return Ok(Ordering::Equal);
        }
        if matches!(op, Reduction::Norm(_)) {
            return self.sqrt_scaled_into(out, None, exp, mode);
        }
        // Normalize directly into a reusable output, even if cancellation
        // left only a few nonzero bits or the terms were much wider than p.
        let bits = self.remainder.bit_len();
        let shift = i128::from(p) - i128::from(bits);
        if shift > 0 && exp - shift < i128::from(i64::MIN) {
            return Err(Error::Overflow);
        }
        let limbs = self.remainder.as_limbs();
        let drop = bits.saturating_sub(p);
        let rounding = crate::binary::discarded(limbs, drop);
        if p <= bits {
            // The shifted words fit in the input length, even on 32-bit
            // targets. Write a final-size result without an alignment limb.
            self.value.write_limbs(p.div_ceil(64) as usize, |out| {
                for (i, word) in out.iter_mut().enumerate() {
                    *word = crate::binary::shifted_word(limbs, drop + 64 * i as u64);
                }
            });
        } else {
            self.value.assign_shifted(&self.remainder, shift)?;
        }
        let (value, flag) = Float::finish_limbs(
            negative,
            mem::take(&mut self.value),
            exp - shift,
            p,
            mode,
            rounding,
        )?;
        self.store(out, value);
        Ok(flag)
    }

    /// Writes a + b, with the errors of [`Float::checked_add`].
    pub fn add_into(
        &mut self,
        out: &mut Float,
        a: &Float,
        b: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        self.sum(out, a, b, false, mode)
    }
    /// Writes a − b, with the errors of [`Float::checked_sub`].
    pub fn sub_into(
        &mut self,
        out: &mut Float,
        a: &Float,
        b: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        self.sum(out, a, b, true, mode)
    }
    fn sum(
        &mut self,
        out: &mut Float,
        a: &Float,
        b: &Float,
        sub: bool,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::Domain);
        }
        let p = out.precision;
        if let (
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
        {
            if ea == eb && *na == (*nb ^ sub) && p == a.precision && p == b.precision {
                // Equal-width aligned sums need only one guard bit.
                // Keep the top carry in place and the low bit separately.
                self.value.assign_div_word(sa, 1); // Copy into retained storage.
                let guard = self.value.average_assign(sb);
                let (value, flag) = Float::finish_limbs(
                    *na,
                    mem::take(&mut self.value),
                    i128::from(*ea) + 1,
                    p,
                    mode,
                    (guard, false),
                )?;
                self.store(out, value);
                return Ok(flag);
            }
            let (neg, exp) = super::arithmetic::sum_into(
                &mut self.value,
                (*na, sa, i128::from(*ea)),
                (*nb ^ sub, sb, i128::from(*eb)),
                i128::from(p),
                mode,
            )?;
            return self.finish(out, neg, exp, mode);
        }
        let (answer, flag) = a.try_sum_ternary(b, sub, p, mode)?;
        *out = answer;
        Ok(flag)
    }

    /// Writes a × b, with the errors of [`Float::checked_mul`].
    #[inline]
    pub fn mul_into(
        &mut self,
        out: &mut Float,
        a: &Float,
        b: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        if let (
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
        {
            let exp = i128::from(*ea) + i128::from(*eb);
            let p = out.precision;
            if a.precision == p
                && b.precision == p
                && let Some((sig, shift, bits)) =
                    super::arithmetic::fixed_product::<true>(sa, sb, p, &mut self.value)
            {
                let (value, flag) =
                    Float::finish_limbs(na ^ nb, sig, exp + i128::from(shift), p, mode, bits)?;
                self.store(out, value);
                return Ok(flag);
            }
            self.arithmetic.mul_into(&mut self.value, sa, sb);
            self.finish(out, na ^ nb, exp, mode)
        } else if !a.is_finite() || !b.is_finite() {
            Err(Error::Domain)
        } else {
            *out = a.mul(b, out.precision, mode);
            Ok(Ordering::Equal)
        }
    }

    /// Writes a² with one rounding, using the square kernel of
    /// [`Self::mul_into`]. Either signed zero yields positive zero.
    /// Returns [`Error::Domain`] for nonfinite input and [`Error::Overflow`]
    /// if the rounded exponent is outside the representable range.
    pub fn square_into(
        &mut self,
        out: &mut Float,
        a: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        self.mul_into(out, a, a, mode)
    }

    /// Writes a × b + c with a single rounding at the output precision.
    /// The product can have an exponent outside the representable range.
    /// Returns the same errors as [`Float::checked_fma`].
    ///
    /// ```
    /// use puremp::{Float, FloatScratch, RoundingMode::Nearest};
    /// let a = Float::from_f64(1.25, 3, Nearest);
    /// let c = Float::from_f64(-1.5, 3, Nearest);
    /// let mut out = Float::zero(3);
    /// FloatScratch::new().fma_into(&mut out, &a, &a, &c, Nearest)?;
    /// assert_eq!(out.to_f64(), 0.0625);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn fma_into(
        &mut self,
        out: &mut Float,
        a: &Float,
        b: &Float,
        c: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return Err(Error::Domain);
        }
        if c.is_zero() && !a.is_zero() && !b.is_zero() {
            return self.mul_into(out, a, b, mode);
        }
        let (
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
            Repr::Normal {
                neg: nc,
                sig: sc,
                exp: ec,
            },
        ) = (&a.repr, &b.repr, &c.repr)
        else {
            let (value, flag) = a.try_fma(b, c, out.precision, mode)?;
            *out = value;
            return Ok(flag);
        };
        self.arithmetic.mul_into(&mut self.aligned, sa, sb);
        let (neg, exp) = super::arithmetic::sum_into(
            &mut self.value,
            (na ^ nb, &self.aligned, i128::from(*ea) + i128::from(*eb)),
            (*nc, sc, i128::from(*ec)),
            i128::from(out.precision),
            mode,
        )?;
        self.finish(out, neg, exp, mode)
    }

    /// Writes a / b, with the errors of [`Float::checked_div`].
    pub fn div_into(
        &mut self,
        out: &mut Float,
        a: &Float,
        b: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::Domain);
        }
        if b.is_zero() {
            return Err(Error::DivisionByZero);
        }
        if let (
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
        {
            let shift =
                i128::from(out.precision) + 2 + i128::from(b.precision) - i128::from(a.precision);
            let lost = self.aligned.assign_shifted(sa, shift)?;
            self.arithmetic.div_rem_into(
                &mut self.value,
                &mut self.remainder,
                &self.aligned,
                sb,
            )?;
            if (lost || !self.remainder.is_zero()) && self.value.is_even() {
                self.value.add_assign_u64(1);
            }
            self.finish(
                out,
                na ^ nb,
                i128::from(*ea) - i128::from(*eb) - shift,
                mode,
            )
        } else {
            *out = a.div(b, out.precision, mode);
            Ok(Ordering::Equal)
        }
    }

    /// Writes √(a² + b²) with a single rounding at the output precision.
    /// Intermediate squares may exceed the exponent range. Returns the
    /// same errors as [`Float::checked_hypot`].
    ///
    /// ```
    /// use puremp::{Float, FloatScratch, RoundingMode::Nearest};
    /// let a = Float::from_f64(-3., 64, Nearest);
    /// let b = Float::from_f64(4., 64, Nearest);
    /// let mut out = Float::zero(64);
    /// let mut scratch = FloatScratch::new();
    /// scratch.hypot_into(&mut out, &a, &b, Nearest)?;
    /// assert_eq!(out.to_f64(), 5.);
    /// scratch.square_into(&mut out, &a, Nearest)?;
    /// assert_eq!(out.to_f64(), 9.);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn hypot_into(
        &mut self,
        out: &mut Float,
        a: &Float,
        b: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::Domain);
        }
        let (
            Repr::Normal {
                sig: sa, exp: ea, ..
            },
            Repr::Normal {
                sig: sb, exp: eb, ..
            },
        ) = (&a.repr, &b.repr)
        else {
            let (value, flag) = a.try_hypot(b, out.precision, mode)?;
            self.store(out, value);
            return Ok(flag);
        };
        self.arithmetic.square_into(&mut self.aligned, sb);
        let exp = if ea == eb {
            self.arithmetic.square_into(&mut self.remainder, sa);
            self.remainder.add_assign_limbs(self.aligned.as_limbs());
            2 * i128::from(*ea)
        } else {
            self.arithmetic.square_into(&mut self.value, sa);
            // As in Float::hypot, the squared rounding breakpoints
            // need twice the output precision when aligning the sum.
            let (_, exp) = super::arithmetic::sum_into(
                &mut self.remainder,
                (false, &self.value, 2 * i128::from(*ea)),
                (false, &self.aligned, 2 * i128::from(*eb)),
                2 * i128::from(out.precision),
                mode,
            )?;
            exp
        };
        self.sqrt_scaled_into(out, None, exp, mode)
    }

    /// Writes √a, with the errors of [`Float::checked_sqrt`].
    pub fn sqrt_into(
        &mut self,
        out: &mut Float,
        a: &Float,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        if a.is_zero() {
            *out = a.round(out.precision, mode);
            return Ok(Ordering::Equal);
        }
        let Repr::Normal {
            neg: false,
            sig,
            exp,
        } = &a.repr
        else {
            return Err(Error::Domain);
        };
        self.sqrt_scaled_into(out, Some(sig), i128::from(*exp), mode)
    }

    // hypot and norm store the radicand in the remainder buffer. Once the
    // input is aligned this buffer is free for the exactness check.
    fn sqrt_scaled_into(
        &mut self,
        out: &mut Float,
        external: Option<&Nat>,
        exp: i128,
        mode: RoundingMode,
    ) -> Result<Ordering> {
        let sig = external.unwrap_or(&self.remainder);
        if let Some(answer) =
            super::arithmetic::sqrt_aligned::<true>(sig, exp, out.precision, mode, &mut self.value)
        {
            let (value, flag) = answer?;
            self.store(out, value);
            return Ok(flag);
        }
        let shift = 2 * (i128::from(out.precision) + 2) - i128::from(sig.bit_len());
        let shift = shift + ((exp - shift) & 1);
        let lost = self.aligned.assign_shifted(sig, shift)?;
        self.arithmetic.isqrt_into(&mut self.value, &self.aligned);
        if self.value.is_even() {
            if !lost {
                self.arithmetic
                    .square_into(&mut self.remainder, &self.value);
            }
            if lost || self.remainder != self.aligned {
                self.value.add_assign_u64(1);
            }
        }
        self.finish(out, false, (exp - shift) / 2, mode)
    }
}

impl Float {
    /// Add into this float, keeping its precision. Returns the direction
    /// of rounding and leaves the receiver unchanged on error.
    pub fn add_assign_round(&mut self, rhs: &Self, mode: RoundingMode) -> Result<Ordering> {
        self.assign_sum(rhs, false, mode)
    }

    /// As [`Self::add_assign_round`] for subtraction.
    pub fn sub_assign_round(&mut self, rhs: &Self, mode: RoundingMode) -> Result<Ordering> {
        self.assign_sum(rhs, true, mode)
    }

    fn assign_sum(&mut self, rhs: &Self, sub: bool, mode: RoundingMode) -> Result<Ordering> {
        if !self.is_finite() || !rhs.is_finite() {
            return Err(Error::Domain);
        }
        // Two aligned p-bit magnitudes have a (p+1)-bit sum. Shift by
        // one without growing the vector. Rounding cannot overflow since
        // even the largest possible average is at most 2^p - 1.
        if self.precision == rhs.precision
            && let (
                Repr::Normal { neg, sig, exp },
                Repr::Normal {
                    neg: b,
                    sig: s,
                    exp: e,
                },
            ) = (&mut self.repr, &rhs.repr)
            && *exp == *e
            && *neg == (*b ^ sub)
        {
            *exp = exp.checked_add(1).ok_or(Error::Overflow)?;
            if !sig.average_assign(s) {
                return Ok(Ordering::Equal);
            }
            let up = crate::binary::increment(mode, *neg, !sig.is_even(), true, false);
            if up {
                sig.add_assign_u64(1);
            }
            return Ok(if up != *neg {
                Ordering::Greater
            } else {
                Ordering::Less
            });
        }
        let (value, flag) = self.try_sum_ternary(rhs, sub, self.precision, mode)?;
        *self = value;
        Ok(flag)
    }
    /// As [`Self::add_assign_round`] for multiplication.
    pub fn mul_assign_round(&mut self, rhs: &Self, mode: RoundingMode) -> Result<Ordering> {
        if !self.is_finite() || !rhs.is_finite() {
            return Err(Error::Domain);
        }
        let (value, flag) = self.try_mul_ternary(rhs, self.precision, mode)?;
        *self = value;
        Ok(flag)
    }
    /// As [`Self::add_assign_round`] for division by a finite nonzero value.
    pub fn div_assign_round(&mut self, rhs: &Self, mode: RoundingMode) -> Result<Ordering> {
        if !self.is_finite() || !rhs.is_finite() {
            return Err(Error::Domain);
        }
        if rhs.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let (value, flag) = self.try_div_ternary(rhs, self.precision, mode)?;
        *self = value;
        Ok(flag)
    }
    /// Square in place, rounded to the receiver's precision. Leaves
    /// the receiver unchanged on nonfinite input or exponent overflow.
    pub fn square_assign_round(&mut self, mode: RoundingMode) -> Result<Ordering> {
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        let (value, flag) = self.try_mul_ternary(self, self.precision, mode)?;
        *self = value;
        Ok(flag)
    }

    /// Replace this value by its Euclidean norm with `rhs`, rounded
    /// once. Follows [`Self::checked_hypot`] and preserves the receiver
    /// on error.
    pub fn hypot_assign_round(&mut self, rhs: &Self, mode: RoundingMode) -> Result<Ordering> {
        if !self.is_finite() || !rhs.is_finite() {
            return Err(Error::Domain);
        }
        let (value, flag) = self.try_hypot(rhs, self.precision, mode)?;
        *self = value;
        Ok(flag)
    }

    /// Square root in place, rounded to the receiver's precision.
    /// Leaves the receiver unchanged on error.
    pub fn sqrt_assign_round(&mut self, mode: RoundingMode) -> Result<Ordering> {
        if !self.is_finite() || (self.is_sign_negative() && !self.is_zero()) {
            return Err(Error::Domain);
        }
        let (answer, flag) = self.try_sqrt_ternary(self.precision, mode)?;
        *self = answer;
        Ok(flag)
    }
    /// Fused multiply-add in place with one rounding at the receiver's
    /// precision. Leaves the receiver unchanged on error.
    pub fn fma_assign_round(&mut self, b: &Self, c: &Self, mode: RoundingMode) -> Result<Ordering> {
        if !self.is_finite() || !b.is_finite() || !c.is_finite() {
            return Err(Error::Domain);
        }
        let (value, flag) = self.try_fma(b, c, self.precision, mode)?;
        *self = value;
        Ok(flag)
    }
}
