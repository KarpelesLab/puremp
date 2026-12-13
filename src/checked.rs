//! Inherent fallible arithmetic for integer-based types.
use crate::{Error, Int, Result};

impl Int {
    /// Truncated quotient, returning [`Error::DivisionByZero`] for zero divisors.
    pub fn checked_div(&self, divisor: &Self) -> Result<Self> {
        self.div_rem(divisor)
            .map(|(q, _)| q)
            .ok_or(Error::DivisionByZero)
    }

    /// Truncated remainder with the sign of the dividend.
    pub fn checked_rem(&self, divisor: &Self) -> Result<Self> {
        self.div_rem(divisor)
            .map(|(_, r)| r)
            .ok_or(Error::DivisionByZero)
    }

    /// Modular power with a nonnegative exponent and nonzero modulus.
    pub fn checked_modpow(&self, exponent: &Self, modulus: &Self) -> Result<Self> {
        if modulus.is_zero() {
            Err(Error::DivisionByZero)
        } else if exponent.is_negative() {
            Err(Error::Domain)
        } else {
            Ok(self.modpow(exponent, modulus))
        }
    }

    /// Floor square root, returning [`Error::Domain`] for negative inputs.
    pub fn checked_isqrt(&self) -> Result<Self> {
        if self.is_negative() {
            Err(Error::Domain)
        } else {
            Ok(self.isqrt())
        }
    }

    /// Integer root toward zero. Rejects degree zero and even roots of negative values.
    pub fn checked_root(&self, degree: u64) -> Result<Self> {
        if degree == 0 || (self.is_negative() && degree.is_multiple_of(2)) {
            Err(Error::Domain)
        } else {
            Ok(self.root(degree))
        }
    }
}

#[cfg(feature = "rational")]
impl crate::Rational {
    /// Exact quotient or [`Error::DivisionByZero`].
    pub fn checked_div(&self, divisor: &Self) -> Result<Self> {
        if divisor.is_zero() {
            Err(Error::DivisionByZero)
        } else {
            Ok(self.div(divisor))
        }
    }

    /// Reciprocal or [`Error::DivisionByZero`].
    pub fn checked_recip(&self) -> Result<Self> {
        if self.is_zero() {
            Err(Error::DivisionByZero)
        } else {
            Ok(self.recip())
        }
    }

    /// Exact integer power, rejecting a negative power of zero.
    pub fn checked_pow(&self, exponent: i32) -> Result<Self> {
        if exponent < 0 && self.is_zero() {
            Err(Error::DivisionByZero)
        } else {
            Ok(self.pow(exponent))
        }
    }
}

#[cfg(feature = "dyadic")]
impl crate::Dyadic {
    /// Constructs a canonical dyadic, checking the scale after removing factors of two.
    pub fn checked_new(n: Int, scale: i64) -> Result<Self> {
        if !n.is_zero() {
            scale
                .checked_sub(i64::from(n.trailing_zeros()))
                .ok_or(Error::Overflow)?;
        }
        Ok(Self::new(n, scale))
    }

    /// Exact scaling by a power of two, checking the canonical scale.
    pub fn checked_mul_2k(&self, k: i64) -> Result<Self> {
        if !self.is_zero() {
            self.scale().checked_sub(k).ok_or(Error::Overflow)?;
        }
        Ok(self.mul_2k(k))
    }

    /// Exact product or [`Error::Overflow`] if the scale is out of range.
    pub fn checked_mul(&self, rhs: &Self) -> Result<Self> {
        self.scale()
            .checked_add(rhs.scale())
            .ok_or(Error::Overflow)?;
        Ok(self.mul(rhs))
    }

    /// Exact power or [`Error::Overflow`] if the scale is out of range.
    pub fn checked_pow(&self, exponent: u32) -> Result<Self> {
        self.scale()
            .checked_mul(i64::from(exponent))
            .ok_or(Error::Overflow)?;
        Ok(self.pow(exponent))
    }
}
