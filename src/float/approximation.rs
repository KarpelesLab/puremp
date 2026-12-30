//! Certified nearest fractions of named constants.

use super::{RealFunction, RoundingMode};
use crate::{Error, Int, Rational, Result};

/// A closest fraction and rational bounds on the signed error.
/// A negative upper bound means the fraction is too large.
///
/// ```
/// use puremp::{Int, RationalApproximation};
/// let a = RationalApproximation::for_constant("pi", &Int::from(314))?;
/// assert_eq!(a.value.to_string(), "355/113");
/// assert!(a.error_upper.is_negative());
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RationalApproximation {
    /// A fraction minimizing absolute error under the denominator bound.
    pub value: Rational,
    /// Inclusive lower bound on the constant minus `value`.
    pub error_lower: Rational,
    /// Inclusive upper bound on the constant minus `value`.
    pub error_upper: Rational,
}

impl RationalApproximation {
    /// Look up a constant by its expression name, then call
    /// [`RealFunction::best_rational`]. Unknown names give [`Error::Parse`].
    pub fn for_constant(name: &str, max_denominator: &Int) -> Result<Self> {
        RealFunction::get(name)
            .ok_or(Error::Parse)?
            .best_rational(max_denominator)
    }
}

impl RealFunction {
    /// Return the closest fraction with positive denominator at most
    /// `max_denominator`, together with certified bounds on the error.
    ///
    /// Requires a named constant and a positive bound ([`Error::Domain`]).
    /// Bounds wider than 4096 bits or inconclusive enclosures after
    /// 4096 additional bits give [`Error::ResourceLimit`].
    pub fn best_rational(self, max_denominator: &Int) -> Result<RationalApproximation> {
        if !self.parameters().is_empty() || !max_denominator.is_positive() {
            return Err(Error::Domain);
        }
        let bits = u64::from(max_denominator.bit_len());
        if bits > 4096 {
            return Err(Error::ResourceLimit);
        }
        // Distinct candidates differ by at least 1 / max_denominator².
        // A constant can still lie arbitrarily close to a midpoint.
        for extra in [32, 64, 128, 256, 512, 1024, 2048, 4096] {
            let precision = (2 * bits + extra).max(96);
            let x = self.evaluate(&[], precision, RoundingMode::TowardNegative)?;
            let lo = x.to_rational().ok_or(Error::Domain)?;
            let hi = x.next_up().to_rational().ok_or(Error::Domain)?;
            let value = lo.approximate(max_denominator);
            // For any competitor the squared error difference is affine.
            // A winner at both endpoints wins on the entire interval.
            if hi.approximate(max_denominator) == value {
                return Ok(RationalApproximation {
                    error_lower: lo.sub(&value),
                    error_upper: hi.sub(&value),
                    value,
                });
            }
        }
        Err(Error::ResourceLimit)
    }
}

impl Rational {
    /// Return the closest fraction to π under a positive denominator bound.
    /// See [`RealFunction::best_rational`] for limits and signed error bounds.
    ///
    /// ```
    /// use puremp::{Int, Rational};
    /// assert_eq!(Rational::best_pi(&Int::from(7))?.to_string(), "22/7");
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn best_pi(max_denominator: &Int) -> Result<Self> {
        Ok(RationalApproximation::for_constant("pi", max_denominator)?.value)
    }
}
