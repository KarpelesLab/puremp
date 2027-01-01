//! Principal powers with explicit enclosure of the exponential phase.

use super::{B, C, Pair, ln, refine, sin_cos, start};
use crate::{Complex, Error, Float, Int, Rational, Result, RoundingMode};
use RoundingMode::{Nearest, TowardPositive as Up};

// Exact Gaussian arithmetic resolves dyadic breakpoints, including exact
// zero components. Limit expansion when either exponent is compact.
fn integral(z: &C, y: &Float, p: u64, mode: RoundingMode) -> Option<C> {
    if y.abs() > Float::from_f64(4096., 1, Nearest) {
        return None;
    }
    let n = y.trunc()?.to_i64()?;
    if &Float::from_int(&Int::from(n), 13, Nearest) != y {
        return None;
    }
    let mut k = n.unsigned_abs();
    for x in [&z.re, &z.im] {
        if (x.precision() + x.exponent().unwrap_or(0).unsigned_abs() + 1) > (1 << 20) / k {
            return None;
        }
    }
    let one = Complex::from_real(Rational::ONE);
    let mut r = one.clone();
    let mut x = Complex::new(z.re.to_rational()?, z.im.to_rational()?);
    while k != 0 {
        if k & 1 != 0 {
            r = r.mul(&x);
        }
        k >>= 1;
        if k != 0 {
            x = x.mul(&x);
        }
    }
    if n < 0 {
        r = one.div(&r);
    }
    Some(C::new(
        Float::from_rational(&r.re, p, mode),
        Float::from_rational(&r.im, p, mode),
    ))
}

fn power(z: &C, y: &C, w: u64) -> Result<Pair> {
    let (r, angle) = ln(z, w)?;
    let a = B::point(&y.re.round(w, Nearest));
    let b = B::point(&y.im.round(w, Nearest));
    exp_bounds(
        &r.mul(&a)?.sub(&angle.mul(&b)?),
        &r.mul(&b)?.add(&angle.mul(&a)?),
    )
}

pub(crate) fn exp_bounds(real: &B, phase: &B) -> Result<Pair> {
    polar(&real.exp()?, phase)
}

pub(super) fn polar(amplitude: &B, phase: &B) -> Result<Pair> {
    let (c, s) = phase_bounds(phase, amplitude.lo.precision())?;
    Ok((amplitude.mul(&c)?, amplitude.mul(&s)?))
}

// exp(iθ). Spectral sums use unit amplitudes at every ordinate.
pub(crate) fn phase_bounds(phase: &B, w: u64) -> Result<Pair> {
    let (mut s, mut c) = sin_cos(&phase.lo, w)?;
    // Both derivatives have magnitude ≤ 1, so adding the phase
    // uncertainty is valid even across extrema and whole periods.
    let delta = phase.hi.sub(&phase.lo, w, Up);
    if !delta.is_zero() {
        s = s.widen(&delta);
        c = c.widen(&delta);
    }
    Ok((c, s))
}

impl C {
    /// Correctly rounded principal power `exp(exponent · ln(self))`.
    /// The sign of the imaginary zero selects a side of the negative
    /// real axis. An exponent of zero returns one. Zero raised to a
    /// positive real power gives zero, and other powers of zero return
    /// [`Error::Domain`].
    ///
    /// Exact small integer powers use Gaussian rational arithmetic when
    /// the expanded values fit the work budget. Exact zero components on
    /// that path are positive. Other powers enclose the log, product and
    /// exponential. A rounding breakpoint that cannot be resolved within
    /// the [complex evaluation limits](crate::complex) gives
    /// [`Error::ResourceLimit`] even when the exact value is representable.
    pub fn checked_pow(&self, exponent: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        let w = start(self, p)?.max(start(exponent, p)?);
        let (a, b) = (&exponent.re, &exponent.im);
        if a.is_zero() && b.is_zero() {
            return Ok(C::new(Float::from_f64(1., p, Nearest), Float::zero(p)));
        }
        if self.re.is_zero() && self.im.is_zero() {
            if !b.is_zero() || a.is_sign_negative() {
                return Err(Error::Domain);
            }
            return Ok(C::new(Float::zero(p), Float::zero(p)));
        }
        if b.is_zero() {
            if a == &Float::from_f64(0.5, 1, Nearest) {
                return self.checked_sqrt(p, mode);
            }
            if self.im.is_zero() && !self.re.is_sign_negative() {
                return Ok(C::new(self.re.checked_pow(a, p, mode)?, Float::zero(p)));
            }
            if let Some(result) = integral(self, a, p, mode) {
                return Ok(result);
            }
            // On the axes, work in half-turns to retain exact multiples of π/2.
            if self.im.is_zero() || self.re.is_zero() {
                let (base, turns) = if self.im.is_zero() {
                    (self.re.abs(), a.clone())
                } else {
                    (
                        self.im.abs(),
                        a.checked_mul(&Float::from_f64(0.5, 1, Nearest), w, Nearest)?,
                    )
                };
                let turns = if self.im.is_sign_negative() {
                    turns.neg()
                } else {
                    turns
                };
                return refine(w, p, mode, |w| {
                    let radius = B::at(|m| base.checked_pow(a, w, m))?;
                    let s = B::at(|m| turns.checked_sinpi(w, m))?;
                    let c = B::at(|m| turns.checked_cospi(w, m))?;
                    Ok((radius.mul(&c)?, radius.mul(&s)?))
                });
            }
        }
        if self.im.is_zero() && self.re == Float::from_f64(1., 1, Nearest) {
            return Ok(C::new(Float::from_f64(1., p, Nearest), Float::zero(p)));
        }
        refine(w, p, mode, |w| power(self, exponent, w))
    }
}
