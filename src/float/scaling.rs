//! Binary decomposition, exact scaling and remainders of dyadic values.
use super::{Float, Repr, RoundingMode};
use crate::{Error, Nat, Result};
use alloc::borrow::Cow;
use core::cmp::Ordering;

impl Float {
    /// Decomposes a finite nonzero number into (fraction, exponent), where
    /// 1/2 ≤ |fraction| < 1. The fraction retains the original precision.
    /// Zeros and nonfinite values return themselves with exponent zero.
    /// The wide exponent covers the full range of normalized inputs.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let x = Float::from_f64(-12., 80, Nearest);
    /// let (f, e) = x.frexp();
    /// assert_eq!((f.to_f64(), e), (-0.75, 4));
    /// assert_eq!(f.ldexp(e), x);
    /// ```
    pub fn frexp(&self) -> (Self, i128) {
        let mut f = self.clone();
        if let Repr::Normal { exp, .. } = &mut f.repr {
            let scale = i128::from(*exp) + i128::from(self.precision);
            *exp = -(self.precision as i64);
            (f, scale)
        } else {
            (f, 0)
        }
    }

    /// Multiplies a finite value by 2 raised to the given exponent.
    /// The significand is unchanged. Returns [`Error::Overflow`] if the
    /// new stored exponent would be outside the signed 64-bit range.
    pub fn checked_ldexp(&self, shift: impl Into<i128>) -> Result<Self> {
        let mut y = self.clone();
        y.checked_ldexp_assign(shift)?;
        Ok(y)
    }

    /// Scales in place as in [`Self::checked_ldexp`] without copying the
    /// significand. On error, leaves the original value unchanged.
    pub fn checked_ldexp_assign(&mut self, shift: impl Into<i128>) -> Result<()> {
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        if let Repr::Normal { exp, .. } = &mut self.repr {
            *exp = i128::from(*exp)
                .checked_add(shift.into())
                .and_then(|n| i64::try_from(n).ok())
                .ok_or(Error::Overflow)?;
        }
        Ok(())
    }

    /// Exact binary scaling, preserving signed zeros, infinities and NaNs.
    /// Panics on exponent overflow. See [`Self::checked_ldexp`].
    pub fn ldexp(&self, shift: impl Into<i128>) -> Self {
        if self.is_finite() {
            self.checked_ldexp(shift).expect("ldexp exponent overflow")
        } else {
            self.clone()
        }
    }

    /// Rounds x − trunc(x/y)·y once, with the dividend's sign even at zero.
    /// Nonfinite arguments give [`Error::Domain`]. Either signed zero
    /// divisor gives [`Error::DivisionByZero`].
    pub fn checked_fmod(&self, y: &Self, p: u64, m: RoundingMode) -> Result<Self> {
        self.residue(y, p, m, false).map(|r| r.0)
    }

    /// Truncated remainder. Infinite dividends, zero divisors or NaNs
    /// give NaN. Finite dividends modulo infinity round to themselves.
    pub fn fmod(&self, y: &Self, p: u64, m: RoundingMode) -> Self {
        self.unchecked_residue(y, p, m, false).0
    }

    /// Rounds x − n·y once, where n is x/y rounded to the nearest integer
    /// with ties to even. The mode affects only the final remainder.
    pub fn checked_remainder(&self, y: &Self, p: u64, m: RoundingMode) -> Result<Self> {
        self.checked_remquo(y, p, m).map(|r| r.0)
    }

    /// IEEE remainder. The quotient rounds to nearest, ties to even.
    /// Handles nonfinite inputs as [`Self::fmod`] does.
    pub fn remainder(&self, y: &Self, p: u64, m: RoundingMode) -> Self {
        self.remquo(y, p, m).0
    }

    /// Like [`Self::checked_remainder`], also returning the low 31 bits
    /// of the absolute nearest quotient with the quotient's sign.
    /// Neither storage nor runtime grows linearly with the exponent gap.
    pub fn checked_remquo(&self, y: &Self, p: u64, m: RoundingMode) -> Result<(Self, i32)> {
        self.residue(y, p, m, true)
    }

    /// Remainder and signed low 31 quotient bits. Invalid operations
    /// return (NaN, 0). See [`Self::checked_remquo`] for explicit errors.
    pub fn remquo(&self, y: &Self, p: u64, m: RoundingMode) -> (Self, i32) {
        self.unchecked_residue(y, p, m, true)
    }

    fn unchecked_residue(&self, y: &Self, p: u64, m: RoundingMode, nearest: bool) -> (Self, i32) {
        if y.is_infinite() && self.is_finite() {
            return (self.round(p, m), 0);
        }
        match self.residue(y, p, m, nearest) {
            Err(Error::Domain | Error::DivisionByZero) => (Self::nan(p), 0),
            other => other.expect("unrepresentable remainder"),
        }
    }

    fn residue(&self, y: &Self, p: u64, m: RoundingMode, nearest: bool) -> Result<(Self, i32)> {
        if !self.is_finite() || !y.is_finite() {
            return Err(Error::Domain);
        }
        if y.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let (
            Repr::Normal {
                sig: x,
                exp: a,
                neg: sx,
            },
            Repr::Normal {
                sig: d,
                exp: b,
                neg: sy,
            },
        ) = (&self.repr, &y.repr)
        else {
            return Ok((self.checked_round(p, m)?, 0));
        };
        let gap = a.abs_diff(*b);
        let (num, den, e) = if a >= b {
            // Reducing modulo d*2^31 changes the quotient by a multiple
            // of 2^31. This preserves its parity and the exact remainder.
            let num = if gap <= d.bit_len().saturating_add(64) {
                x.shl(gap)
            } else {
                let modulus = d.shl(31);
                let factor = Nat::from_u64(2).modpow(&Nat::from_u64(gap), &modulus);
                x.mul(&factor).div_rem(&modulus).unwrap().1
            };
            (Cow::Owned(num), Cow::Borrowed(d), *b)
        } else {
            if u128::from(gap) + u128::from(d.bit_len()) > u128::from(x.bit_len()) + 1 {
                return Ok((self.checked_round(p, m)?, 0));
            }
            (Cow::Borrowed(x), Cow::Owned(d.shl(gap)), *a)
        };
        let (q, mut r) = num.div_rem(&den).unwrap();
        let mut bits = q.as_limbs().first().copied().unwrap_or(0);
        let mut negative = *sx;
        if nearest {
            let complement = den.checked_sub(&r).unwrap();
            let round_up = match r.cmp(&complement) {
                Ordering::Greater => true,
                Ordering::Equal => !q.is_even(),
                Ordering::Less => false,
            };
            if round_up {
                r = complement;
                negative = !negative;
                bits = bits.wrapping_add(1);
            }
        }
        let bits = (bits & i32::MAX as u64) as i32;
        let (value, _) = Self::round_sig(negative, Cow::Owned(r), i128::from(e), p, m)?;
        Ok((value, if sx ^ sy { -bits } else { bits }))
    }
}
