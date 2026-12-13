//! One rounding per finite complex quotient component.

use super::Complex;
use crate::{Error, Float, Int, Nat, Result, RoundingMode, Sign};

/// A signed product, stored with its leading binary exponent plus one.
/// The exponent is irrelevant for zero, whose sign is retained.
struct Product {
    negative: bool,
    sig: Nat,
    top: i128,
}

impl Product {
    fn new(x: &Float, y: &Float, subtract: bool) -> Self {
        let negative = x.is_sign_negative() ^ y.is_sign_negative() ^ subtract;
        let sig = match (x.significand(), y.significand()) {
            (Some(a), Some(b)) => a.mul(b),
            _ => Nat::zero(),
        };
        let top = i128::from(x.exponent().unwrap_or(0))
            + i128::from(y.exponent().unwrap_or(0))
            + i128::from(sig.bit_len());
        Self { negative, sig, top }
    }

    fn integer(&self, shift: i128) -> Result<Int> {
        let sign = if self.negative {
            Sign::Negative
        } else {
            Sign::Positive
        };
        Ok(Int::from_sign_magnitude(
            sign,
            self.sig
                .shl(u64::try_from(shift).map_err(|_| Error::Overflow)?),
        ))
    }
}

/// The leading product is first, so the sum is measured in units
/// of 2^hi.top. The other product is `gap` binary places lower.
struct Sum {
    hi: Product,
    lo: Product,
    gap: i128,
}

impl Sum {
    fn new(mut hi: Product, mut lo: Product) -> Self {
        if hi.sig.is_zero() || (!lo.sig.is_zero() && hi.top < lo.top) {
            core::mem::swap(&mut hi, &mut lo);
        }
        let gap = if lo.sig.is_zero() { 0 } else { hi.top - lo.top };
        Self { hi, lo, gap }
    }

    fn width(&self) -> i128 {
        i128::from(self.hi.sig.bit_len().max(self.lo.sig.bit_len()))
    }

    /// Return the signed sum and common (low-bit) exponent, replacing
    /// only the separation between the two products.
    fn align(&self, gap: i128) -> Result<(Int, i128)> {
        let a = i128::from(self.hi.sig.bit_len());
        if self.lo.sig.is_zero() {
            return Ok((self.hi.integer(0)?, self.hi.top - a));
        }
        let b = gap + i128::from(self.lo.sig.bit_len());
        let bits = a.max(b);
        let x = self.hi.integer(bits - a)?;
        let y = self.lo.integer(bits - b)?;
        Ok((x.add(&y), self.hi.top - bits))
    }

    fn divide(self, denominator: &Self, p: u64, mode: RoundingMode) -> Result<Float> {
        // Compare the quotient of the two normalized sums with any
        // rounding breakpoint t. If W bounds all product widths, any
        // nonzero numerator has magnitude >= 2^(-W-1): cancellation to
        // below 1/4 requires equal or adjacent leading exponents. The
        // denominator is in [1/2, 2), so the relevant p-bit values and
        // midpoints are <= 4 and multiples of 2^(-W-p-4).
        //
        // In N - t D the four terms thus have leading gaps 0, 0, gN, gD.
        // A nonzero prefix ending at gap g is at least 2^(-g-2W-p-4).
        // Across a jump of L = 2W+p+8 the remaining terms together are
        // smaller. Shorten each larger jump to L: the first nonzero
        // group still decides the sign, including when the leading terms
        // cancel exactly. Capping gN and gD independently would lose ties.
        let limit = 2 * self.width().max(denominator.width()) + i128::from(p) + 8;
        let first = self.gap.min(denominator.gap);
        let compress = |gap: i128| first.min(limit) + (gap - first).min(limit);
        let (n, en) = self.align(compress(self.gap))?;
        if n.is_zero() {
            let negative = if self.hi.negative == self.lo.negative {
                self.hi.negative
            } else {
                mode == RoundingMode::TowardNegative
            };
            return Ok(if negative {
                Float::neg_zero(p)
            } else {
                Float::zero(p)
            });
        }
        let (d, ed) = denominator.align(compress(denominator.gap))?;
        Float::scaled_ratio(n, d, en - ed, p, mode)
    }
}

impl Complex<Float> {
    /// Divide finite complex numbers, rounding each exact component once.
    /// Intermediate products and the squared denominator may lie outside
    /// the exponent range. Memory use depends on precision, including the
    /// input precisions, independently of the exponent gap.
    ///
    /// Returns [`Error::Domain`] for a nonfinite component,
    /// [`Error::DivisionByZero`] for a zero divisor and [`Error::Overflow`]
    /// if a rounded result exponent does not fit.
    ///
    /// ```
    /// use puremp::{Complex, Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int_exp(&Int::ONE, i64::MAX, 53, Nearest);
    /// let z = Complex::new(x.clone(), x);
    /// let q = z.checked_div(&z, 53, Nearest)?;
    /// assert_eq!(q.re.to_f64(), 1.);
    /// assert!(q.im.is_zero());
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_div(&self, rhs: &Self, precision: u64, mode: RoundingMode) -> Result<Self> {
        let (a, b, c, d) = (&self.re, &self.im, &rhs.re, &rhs.im);
        if ![a, b, c, d].into_iter().all(Float::is_finite) {
            return Err(Error::Domain);
        }
        if c.is_zero() && d.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let p = precision.max(1);
        let denom = Sum::new(Product::new(c, c, false), Product::new(d, d, false));
        let re = Sum::new(Product::new(a, c, false), Product::new(b, d, false))
            .divide(&denom, p, mode)?;
        let im = Sum::new(Product::new(b, c, false), Product::new(a, d, true))
            .divide(&denom, p, mode)?;
        Ok(Self::new(re, im))
    }

    /// Like [`Self::checked_div`], returning two NaNs for a zero divisor or
    /// nonfinite input. Panics if the rounded result exponent is out of range.
    pub fn div_rounded(&self, rhs: &Self, precision: u64, mode: RoundingMode) -> Self {
        match self.checked_div(rhs, precision, mode) {
            Ok(q) => q,
            Err(Error::Domain | Error::DivisionByZero) => {
                Self::new(Float::nan(precision), Float::nan(precision))
            }
            Err(e) => panic!("complex division failed: {e}"),
        }
    }
}
