//! Decimal arithmetic with a shared precision, rounding rule and status.

use super::{Calculation, Decimal, Rounding};
use crate::{Error, Result};

/// Sticky flags for [`DecimalContext`]. Flags accumulate until
/// [`DecimalContext::clear_status`] is called.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DecimalStatus {
    /// A successful operation discarded nonzero digits.
    pub inexact: bool,
    /// An exponent or a checked coefficient expansion exceeded its range.
    pub overflow: bool,
    /// An argument was outside the mathematical domain, such as a negative
    /// square root.
    pub invalid: bool,
    /// A divisor was zero, including when the numerator was also zero.
    pub division_by_zero: bool,
}

/// A decimal precision, rounding rule and set of sticky [`DecimalStatus`] flags.
///
/// Arithmetic rounds once to the context's significant digits. An explicit
/// target exponent in [`Self::quantize`] or [`Self::div_quantized`] replaces
/// the significant-digit target for that operation. Errors are returned
/// immediately and recorded in the context. An exact result never clears an
/// earlier flag. The default is 34 digits with ties to even.
///
/// ```
/// use puremp::{Decimal, DecimalContext, Error, Rounding};
///
/// let mut ctx = DecimalContext::new(5, Rounding::HalfEven);
/// let third = ctx.div(&Decimal::one(), &Decimal::from(3)).unwrap();
/// assert_eq!(third.to_string(), "0.33333");
/// assert!(ctx.status().inexact);
/// assert_eq!(ctx.recip(&Decimal::zero()), Err(Error::DivisionByZero));
/// assert!(ctx.status().division_by_zero);
/// assert!(ctx.status().inexact);
/// ctx.clear_status();
/// assert!(!ctx.status().inexact);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecimalContext {
    precision: u32,
    mode: Rounding,
    status: DecimalStatus,
}

impl Default for DecimalContext {
    fn default() -> Self {
        Self::new(34, Rounding::HalfEven)
    }
}

impl DecimalContext {
    /// Starts with empty status flags. A precision of zero selects one digit.
    pub fn new(precision: u32, mode: Rounding) -> Self {
        Self {
            precision: precision.max(1),
            mode,
            status: DecimalStatus::default(),
        }
    }

    /// Restores a previous precision, rounding rule and set of sticky flags.
    /// As in [`Self::new`], a precision of zero selects one digit.
    pub fn from_parts(precision: u32, mode: Rounding, status: DecimalStatus) -> Self {
        Self {
            precision: precision.max(1),
            mode,
            status,
        }
    }

    /// Number of significant digits retained by ordinary arithmetic.
    pub fn precision(&self) -> u32 {
        self.precision
    }

    /// The rounding rule used by this context.
    pub fn rounding(&self) -> Rounding {
        self.mode
    }

    /// Snapshot of all flags raised since creation or the last reset.
    pub fn status(&self) -> DecimalStatus {
        self.status
    }

    /// Clears all sticky flags, leaving the precision and rounding unchanged.
    pub fn clear_status(&mut self) {
        self.status = DecimalStatus::default();
    }

    fn record(&mut self, result: Calculation) -> Result<Decimal> {
        match result {
            Ok((value, inexact)) => {
                self.status.inexact |= inexact;
                Ok(value)
            }
            Err(error) => {
                match error {
                    Error::Overflow => self.status.overflow = true,
                    Error::DivisionByZero => self.status.division_by_zero = true,
                    _ => self.status.invalid = true,
                }
                Err(error)
            }
        }
    }

    fn finish(&mut self, result: Result<Decimal>) -> Result<Decimal> {
        self.record(result.and_then(|x| x.rounded(self.precision, self.mode)))
    }

    /// Rounds a value to the context precision.
    pub fn round(&mut self, x: &Decimal) -> Result<Decimal> {
        self.record(x.rounded(self.precision, self.mode))
    }

    /// Adds exactly, then rounds to the context precision.
    pub fn add(&mut self, a: &Decimal, b: &Decimal) -> Result<Decimal> {
        self.finish(a.checked_add(b))
    }

    /// Subtracts exactly, then rounds to the context precision.
    pub fn sub(&mut self, a: &Decimal, b: &Decimal) -> Result<Decimal> {
        self.finish(a.checked_sub(b))
    }

    /// Multiplies exactly, then rounds to the context precision.
    pub fn mul(&mut self, a: &Decimal, b: &Decimal) -> Result<Decimal> {
        self.finish(a.checked_mul(b))
    }

    /// Raises to an integer power exactly, then rounds to the context precision.
    pub fn pow(&mut self, a: &Decimal, power: u32) -> Result<Decimal> {
        self.finish(a.checked_pow(power))
    }

    /// Divides, rounding to the context precision.
    pub fn div(&mut self, a: &Decimal, b: &Decimal) -> Result<Decimal> {
        self.record(a.quotient(b, self.precision, self.mode))
    }

    /// Computes the reciprocal at the context precision.
    pub fn recip(&mut self, x: &Decimal) -> Result<Decimal> {
        self.div(&Decimal::one(), x)
    }

    /// Computes the square root at the context precision.
    pub fn sqrt(&mut self, x: &Decimal) -> Result<Decimal> {
        self.record(x.square_root(self.precision, self.mode))
    }

    /// Rounds to an explicit exponent under the context rounding rule.
    pub fn quantize(&mut self, x: &Decimal, target_exp: i64) -> Result<Decimal> {
        self.div_quantized(x, &Decimal::one(), target_exp)
    }

    /// Divides directly at an explicit exponent under the context rounding rule.
    pub fn div_quantized(&mut self, a: &Decimal, b: &Decimal, target_exp: i64) -> Result<Decimal> {
        self.record(a.quantized_ratio(b, target_exp, self.mode))
    }
}
