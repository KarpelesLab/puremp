//! Padé approximants by polynomial Euclidean division.

use super::{Taylor, finite_coefficients};
use crate::{Error, Field, Result, Ring};
use alloc::vec::Vec;

/// Normalized ratio of polynomials approximating a Taylor series.
///
/// The denominator has constant term one. Coefficient slices start at
/// degree zero, omit trailing zeros, and represent zero by one zero
/// coefficient. Actual degrees can be below the requested bounds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Pade<T> {
    numerator: Vec<T>,
    denominator: Vec<T>,
}

impl<T> Pade<T> {
    /// Numerator coefficients in ascending degree.
    pub fn numerator(&self) -> &[T] {
        &self.numerator
    }

    /// Denominator coefficients in ascending degree.
    pub fn denominator(&self) -> &[T] {
        &self.denominator
    }
}

impl<T: Ring> Pade<T> {
    /// Expands the ratio through `order` using its denominator recurrence.
    /// Beyond the matched degrees, the coefficients belong to the
    /// approximant and can differ from the original function.
    /// Returns [`Error::ResourceLimit`] if the vector cannot be reserved.
    pub fn to_taylor(&self, order: usize) -> Result<Taylor<T>> {
        let count = order.checked_add(1).ok_or(Error::ResourceLimit)?;
        let mut coefficients: Vec<T> = Vec::new();
        coefficients
            .try_reserve_exact(count)
            .map_err(|_| Error::ResourceLimit)?;
        let zero = self.denominator[0].zero();
        for k in 0..count {
            let mut c = self.numerator.get(k).unwrap_or(&zero).clone();
            for (b, x) in self.denominator[1..].iter().zip(coefficients.iter().rev()) {
                if !b.is_zero() {
                    c = c - b.clone() * x.clone();
                }
            }
            coefficients.push(c);
        }
        Ok(Taylor::new(coefficients))
    }
}

impl<T: Field> Pade<T> {
    /// Evaluates at offset `t`. Returns [`Error::DivisionByZero`] at a
    /// zero of the denominator and [`Error::Domain`] for a nonfinite
    /// offset or a noninvertible nonzero denominator.
    pub fn checked_eval(&self, t: &T) -> Result<T> {
        if !finite_coefficients(core::slice::from_ref(t)) {
            return Err(Error::Domain);
        }
        let eval = |p: &[T]| {
            p.iter()
                .rev()
                .fold(t.zero(), |v, c| v * t.clone() + c.clone())
        };
        let den = eval(&self.denominator);
        if den.is_zero() {
            return Err(Error::DivisionByZero);
        }
        if T::EXACT {
            Ok(eval(&self.numerator) * den.inv().ok_or(Error::Domain)?)
        } else {
            Ok(eval(&self.numerator) / den)
        }
    }
}

impl<T: Field> Taylor<T> {
    /// The `[m/n]` Padé approximant at the expansion point.
    ///
    /// Over an exact field this finds polynomials `P`, `Q` of degrees at
    /// most `m`, `n` with `Q(0) = 1` and `Q(t) f(t) − P(t) = O(t^(m+n+1))`.
    /// Only coefficients through degree `m+n` are used. Returns
    /// [`Error::Domain`] for insufficient or nonfinite coefficients, when
    /// no normalized solution exists, or if a required inverse is absent.
    ///
    /// Polynomial Euclidean division uses linear storage. For floating
    /// coefficients use extra precision, particularly near a singular
    /// problem. Rounding can alter the degrees or hide a singularity.
    ///
    /// ```
    /// use puremp::{Rational, Taylor};
    /// let t = Taylor::variable(Rational::ZERO, 4);
    /// let exp = t.exp()?;
    /// let ratio = exp.pade(2, 2)?;
    /// assert_eq!(ratio.checked_eval(&Rational::ONE)?, "19/7".parse()?);
    /// assert_eq!(ratio.to_taylor(4)?, exp);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn pade(&self, m: usize, n: usize) -> Result<Pade<T>> {
        if m > self.order() || n > self.order() - m {
            return Err(Error::Domain);
        }
        let count = m + n + 1;
        let data = &self.coefficients[..count];
        if !finite_coefficients(data) {
            return Err(Error::Domain);
        }
        let (numerator, denominator) = crate::pade::polynomials(data, m)?;
        Ok(Pade {
            numerator,
            denominator,
        })
    }
}
