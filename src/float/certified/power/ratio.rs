//! Powers with exact signed integer or rational exponents.
use super::*;

impl Float {
    /// Raise a finite number to an exact signed integer power, with one
    /// final rounding. Uses the limits and domain of [`Self::checked_pow`].
    pub fn checked_powi(&self, n: i64, p: u64, mode: RoundingMode) -> Result<Self> {
        self.checked_pow(&iflt(n, 64), p, mode)
    }

    /// Signed integer power with the special values of [`Self::pow`].
    /// Panics if the result overflows or rounding cannot be certified.
    pub fn powi(&self, n: i64, p: u64, mode: RoundingMode) -> Self {
        self.pow(&iflt(n, 64), p, mode)
    }

    pub(crate) fn reduced_power(n: i64, d: u32) -> Result<(i64, u32)> {
        if d == 0 {
            return Err(Error::Domain);
        }
        let (mut a, mut b) = (n.unsigned_abs(), u64::from(d));
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Ok((n / a as i64, d / a as u32))
    }

    /// Correctly rounded real power with an exact exponent n/d.
    /// Reduces the fraction first. A negative base requires an odd
    /// reduced denominator. Zero to the power zero is one.
    ///
    /// Nonfinite inputs, zero denominators, negative powers of zero and
    /// powers outside the real domain give [`Error::Domain`]. An exponent
    /// outside the output range gives [`Error::Overflow`]. Uses the guard
    /// budget of [`Self::checked_pow`]. Exact root checks are limited to
    /// 2²⁴ input bits. For reduced exponents 1/d, [`Self::checked_rootn`]
    /// can also resolve rounding within its integer root limits. An
    /// unresolved rounding gives [`Error::ResourceLimit`].
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let a = Float::from_f64(-8.0, 53, Nearest);
    /// assert_eq!(a.checked_pow_ratio(-4, 6, 53, Nearest)?.to_f64(), 0.25);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_pow_ratio(&self, n: i64, d: u32, p: u64, mode: RoundingMode) -> Result<Self> {
        let (n, d) = Self::reduced_power(n, d)?;
        if d == 1 {
            return self.checked_powi(n, p, mode);
        }
        if !self.is_finite()
            || self.is_zero() && n < 0
            || !self.is_zero() && self.is_sign_negative() && d.is_multiple_of(2)
        {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        if p > MAX_BITS {
            return Err(Error::ResourceLimit);
        }
        let neg = self.is_sign_negative() && n % 2 != 0;
        if self.is_zero() {
            return Ok(Self::zero_signed(neg, p));
        }
        if d == 2 && n == -1 && p <= 1 << 24 {
            return self.checked_recip_sqrt(p, mode);
        }
        if n == 1 && d <= 16 && u64::from(d) * (p + 2) <= 1 << 24 {
            return self.checked_rootn(d, p, mode);
        }

        // At any binary rounding boundary |x|^(n/d) is dyadic.
        // Coprimality forces every prime valuation of |x| to be
        // divisible by d. Negative powers also require odd part 1.
        let (a, e) = strip_pow2(self.significand().unwrap(), self.exponent().unwrap());
        if e % i128::from(d) == 0 {
            let scale = e / i128::from(d);
            if a.is_one() {
                let exp = scale.checked_mul(i128::from(n)).ok_or(Error::Overflow)?;
                return Self::round_sig(neg, Cow::Owned(Nat::one()), exp, p, mode).map(|r| r.0);
            }
            // A root with h+1 significant bits gives an odd power
            // with at least n·h+1 bits, beyond any tie when n·h > p.
            let h = (a.bit_len() - 1) / u64::from(d);
            if n > 0 && h != 0 && h.saturating_mul(n as u64) <= p && a.bit_len() <= 1 << 24 {
                let root = a.nth_root_floor(d);
                if root.pow(u64::from(d)) == *a {
                    let bits = root.bit_len();
                    let exact = Self::round_sig(
                        self.is_sign_negative(),
                        Cow::Owned(root),
                        scale,
                        bits,
                        mode,
                    )?
                    .0;
                    return exact.checked_powi(n, p, mode);
                }
            }
        }
        let result = self.power_by_log(
            &iflt(n, 64),
            d,
            neg,
            p,
            mode,
            (p + EXTRA_BITS).min(MAX_BITS),
        );
        // A tiny perturbation of a d-th power can put the root closer
        // to a rounding boundary than the logarithmic budget resolves.
        // checked_rootn enforces its own limits and has an integer fallback.
        match result {
            Err(Error::ResourceLimit) if n == 1 => self.checked_rootn(d, p, mode),
            _ => result,
        }
    }
}
