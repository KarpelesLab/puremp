//! Roots use integer inequalities, logarithms and means use enclosures.
use super::{Float, Repr, RoundingMode, iflt, shifted_magnitude};
use crate::{
    Error, Nat, Result,
    special::bounds::{Bounds, certify},
};
use RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};
use alloc::borrow::Cow;

impl Float {
    /// Correctly rounded real nth root. Negative arguments require odd n.
    /// Preserves the sign of zero. Nonfinite inputs and n = 0 give
    /// [`Error::Domain`]. For n > 2 the integer algorithm is limited to
    /// n ≤ 4096 and n·(p+2) ≤ 2²⁴, except for exact powers of two.
    pub fn checked_rootn(&self, n: u32, p: u64, mode: RoundingMode) -> Result<Self> {
        if n == 0
            || !self.is_finite()
            || (n.is_multiple_of(2) && self.is_sign_negative() && !self.is_zero())
        {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        if p > 1 << 24 {
            return Err(Error::ResourceLimit);
        }
        if n == 1 || self.is_zero() {
            return self.checked_round(p, mode);
        }
        if n == 2 {
            return self.checked_sqrt(p, mode);
        }
        let Repr::Normal { neg, sig, exp } = &self.repr else {
            unreachable!()
        };
        let top = i128::from(*exp) + i128::from(self.precision() - 1);
        let k = i128::from(n);
        if top % k == 0 && sig.trailing_zeros() == self.precision() - 1 {
            return Float::round_sig(*neg, Cow::Owned(Nat::one()), top / k, p, mode).map(|r| r.0);
        }
        if n > 4096 || u64::from(n) * (p + 2) > 1 << 24 {
            return Err(Error::ResourceLimit);
        }
        // For high degrees avoid expanding to n·p bits. When the
        // binary scale after removing trailing zeros is indivisible
        // by n, or the odd part of the significand has at
        // most n bits, no nontrivial dyadic root can occur. Try a
        // short log/exp enclosure, retaining the exact integer fallback
        // for any rounding boundary too close to resolve.
        if (n >= 64 || n >= 16 && !n.is_power_of_two()) && u64::from(n) * p >= 512 {
            let tz = sig.trailing_zeros();
            if ((i128::from(*exp) + i128::from(tz)) % k != 0
                || self.precision() - tz <= u64::from(n))
                && let Ok(result) = self.power_by_log(&iflt(1, 1), n, *neg, p, mode, p + 80)
            {
                return Ok(result);
            }
        }
        // At this scale the exact root has p+2 integer bits. Flooring the
        // radicand cannot change its integer root. An inexact result makes
        // the low integer bit sticky even when the discarded input is tiny.
        let e = top.div_euclid(k) - i128::from(p + 1);
        let shift = i128::from(*exp) - k * e;
        let rad = shifted_magnitude(sig, shift)?;
        let mut m = rad.nth_root_floor(n);
        if m.is_even()
            && ((shift < 0 && sig.trailing_zeros() < (-shift) as u64) || m.pow(n.into()) != rad)
        {
            m.add_assign_u64(1);
        }
        Float::round_sig(*neg, Cow::Owned(m), e, p, mode).map(|r| r.0)
    }

    /// Real nth root. Returns NaN for n = 0 or an even root of a negative
    /// number. Use [`Self::checked_rootn`] to handle precision limits.
    pub fn rootn(&self, n: u32, p: u64, mode: RoundingMode) -> Self {
        if self.is_infinite() && n != 0 && (!self.is_sign_negative() || n % 2 == 1) {
            return self.round(p, mode);
        }
        match self.checked_rootn(n, p, mode) {
            Err(Error::Domain) => Self::nan(p),
            r => r.expect("rootn evaluation failed"),
        }
    }
    /// Correctly rounded real cube root, including negative arguments.
    pub fn cbrt(&self, p: u64, mode: RoundingMode) -> Self {
        self.rootn(3, p, mode)
    }
    /// Finite cube root with the limits of [`Self::checked_rootn`].
    pub fn checked_cbrt(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        self.checked_rootn(3, p, mode)
    }

    /// Correctly rounded reciprocal square root, with no intermediate
    /// rounding. Requires a finite positive argument. Zero gives
    /// [`Error::DivisionByZero`], negative and nonfinite inputs give
    /// [`Error::Domain`]. Output precision is limited to 2²⁴ bits.
    pub fn checked_recip_sqrt(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        if self.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let Repr::Normal {
            neg: false,
            sig,
            exp,
        } = &self.repr
        else {
            return Err(Error::Domain);
        };
        let p = p.max(1);
        if p > 1 << 24 {
            return Err(Error::ResourceLimit);
        }
        let top = i128::from(*exp) + i128::from(self.precision() - 1);
        if top % 2 == 0 && sig.trailing_zeros() == self.precision() - 1 {
            return Float::round_sig(false, Cow::Owned(Nat::one()), -top / 2, p, mode).map(|r| r.0);
        }
        // Otherwise 1/sqrt(x) is not dyadic. The exact scaled value
        // lies strictly between consecutive integers and always has a tail.
        let e = -top.div_euclid(2) - 1 - i128::from(p + 1);
        let shift = u64::try_from(-i128::from(*exp) - 2 * e).map_err(|_| Error::Overflow)?;
        let mut m = Nat::one().shl(shift).div_rem(sig).unwrap().0.isqrt();
        if m.is_even() {
            m.add_assign_u64(1);
        }
        Float::round_sig(false, Cow::Owned(m), e, p, mode).map(|r| r.0)
    }

    /// Reciprocal square root. Signed zeros give signed infinities.
    pub fn recip_sqrt(&self, p: u64, mode: RoundingMode) -> Self {
        if self.is_zero() {
            return Self::inf_signed(self.is_sign_negative(), p);
        }
        if self.is_nan() || self.is_sign_negative() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return Self::zero(p);
        }
        self.checked_recip_sqrt(p, mode)
            .expect("recip_sqrt evaluation failed")
    }
}

impl Float {
    /// Correctly rounded base-ten exponential of a finite real.
    /// Uses the precision budget and error handling of [`Self::checked_pow`].
    pub fn checked_exp10(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        iflt(10, 4).checked_pow(self, p, mode)
    }
    /// Base-ten exponential with one rounding.
    pub fn exp10(&self, p: u64, mode: RoundingMode) -> Self {
        iflt(10, 4).pow(self, p, mode)
    }

    /// Correctly rounded common logarithm of a positive finite real.
    /// Exact decimal powers are recognized before refining bounds for
    /// ln(x)/ln(10). Unresolved rounding or working precision above 2²⁴
    /// bits gives [`Error::ResourceLimit`].
    pub fn checked_log10(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        let Repr::Normal {
            neg: false,
            sig,
            exp,
        } = &self.repr
        else {
            return Err(Error::Domain);
        };
        let p = p.max(1);
        if p > 1 << 24 {
            return Err(Error::ResourceLimit);
        }
        // A dyadic number with a rational base-ten logarithm is 10^n
        // for a nonnegative integer n. The binary valuation gives n.
        let z = sig.trailing_zeros();
        let n = i128::from(*exp) + i128::from(z);
        if n >= 0
            && 2 * n < i128::from(self.precision - z)
            && sig.shr(z) == Nat::from_u64(5).pow(n as u64)
        {
            return Ok(Self::from_int(&crate::Int::from(n as u64), p, mode));
        }
        certify(p + 64, p, mode, |w| {
            let a = Bounds::at(|dir| self.checked_ln(w, dir))?;
            let b = Bounds::at(|dir| iflt(10, 4).checked_ln(w, dir))?;
            Ok(Some(a.div(&b)?))
        })
    }
    /// Common logarithm. Returns negative infinity at zero and NaN for
    /// negative arguments. See [`Self::checked_log10`] for precision limits.
    pub fn log10(&self, p: u64, mode: RoundingMode) -> Self {
        if self.is_zero() {
            return Self::neg_infinity(p);
        }
        if self.is_sign_negative() || self.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return Self::infinity(p);
        }
        self.checked_log10(p, mode)
            .expect("log10 evaluation failed")
    }

    /// Correctly rounded arithmetic-geometric mean of two finite,
    /// nonnegative inputs. The geometric means increase to the answer
    /// and the arithmetic means decrease to it. Outward rounding keeps
    /// the lower and upper sequences valid throughout the iteration.
    /// Working precision above 2²⁴ bits or an unresolved rounding gives
    /// [`Error::ResourceLimit`]. Unrepresentable intermediates give
    /// [`Error::Overflow`].
    pub fn checked_agm(&self, y: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        if [self, y]
            .iter()
            .any(|x| !x.is_finite() || (x.is_sign_negative() && !x.is_zero()))
        {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        if self.is_zero() || y.is_zero() {
            return Ok(Self::zero(p));
        }
        let w = p.max(self.precision).max(y.precision);
        if w > 1 << 24 {
            return Err(Error::ResourceLimit);
        }
        if self == y {
            return self.checked_round(p, mode);
        }
        certify(w + 64, p, mode, |w| {
            let mut a = Bounds::point(&self.checked_round(w, Nearest)?);
            let mut b = Bounds::point(&y.checked_round(w, Nearest)?);
            let two = iflt(2, 2);
            for _ in 0..96 + w.ilog2() {
                let next_a = Bounds {
                    lo: a
                        .lo
                        .checked_add(&b.lo, w, Down)?
                        .checked_div(&two, w, Down)?,
                    hi: a.hi.checked_add(&b.hi, w, Up)?.checked_div(&two, w, Up)?,
                };
                let product = a.mul(&b)?;
                b = Bounds {
                    lo: product.lo.checked_sqrt(w, Down)?,
                    hi: product.hi.checked_sqrt(w, Up)?,
                };
                a = next_a;
                if b.lo.checked_round(p, mode)? == a.hi.checked_round(p, mode)? {
                    return Ok(Some(Bounds { lo: b.lo, hi: a.hi }));
                }
            }
            Ok(None)
        })
    }

    /// Arithmetic-geometric mean. Negative inputs or zero paired with
    /// infinity give NaN. For explicit errors see [`Self::checked_agm`].
    pub fn agm(&self, y: &Self, p: u64, mode: RoundingMode) -> Self {
        if [self, y]
            .iter()
            .any(|x| x.is_nan() || (x.is_sign_negative() && !x.is_zero()))
        {
            return Self::nan(p);
        }
        if self.is_infinite() || y.is_infinite() {
            return if self.is_zero() || y.is_zero() {
                Self::nan(p)
            } else {
                Self::infinity(p)
            };
        }
        self.checked_agm(y, p, mode).expect("agm evaluation failed")
    }
}
