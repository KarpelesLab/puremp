//! Gamma and zeta via Euler–Maclaurin summation. The absolute value
//! of a periodic Bernoulli polynomial B_{2m} is bounded by |B_{2m}|
//! term by term in its cosine series. The same bound works for the
//! integral remainders below.
use super::{
    B, C, Pair, ln,
    power::exp_bounds,
    refine,
    special::{div, mul},
    start,
};
use crate::{Error, Float, Result, RoundingMode, float::bernoulli_coefficients};
use RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};

fn add(x: &Pair, y: &Pair) -> Pair {
    (x.0.add(&y.0), x.1.add(&y.1))
}
fn sub(x: &Pair, y: &Pair) -> Pair {
    (x.0.sub(&y.0), x.1.sub(&y.1))
}
fn scale(x: &Pair, c: &B) -> Result<Pair> {
    Ok((x.0.mul(c)?, x.1.mul(c)?))
}
fn inverse((a, b): &Pair) -> Result<Pair> {
    let den = a.mul(a)?.add(&b.mul(b)?);
    div((a.clone(), b.neg()), &den)
}
fn guard(z: &C, w: u64) -> Result<u64> {
    // Keep the dyadic real part exact under addition of every small
    // integer in the shift. Limit recurrence length and table size.
    let low = z.re.exponent().unwrap_or(0).min(0).unsigned_abs();
    if z.im.exponent().unwrap_or(0) < -65536 {
        return Err(Error::ResourceLimit);
    }
    Ok(w.max(low + 48) + 32)
}

// Leave the exact quarter turns from the recurrence separate until
// we know whether the result will be exponentiated.
fn log_gamma_parts(z: &C, w: u64) -> Result<(Pair, i64)> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    let mut n = w.div_ceil(5) + 1;
    let one = B::integer(1, w);
    let two = B::integer(2, w);
    let half = one.div(&two)?;
    // The integral remainder extends analytically to the slit plane.
    // For T = Re z + |Im z| > 0, |z+t| ≥ (T+t)/√2, even in the
    // left half-plane. At large heights this avoids the recurrence.
    let t = z.re.add(&z.im.abs(), w, Down);
    let diagonal = z.im.abs() >= half.lo && t >= B::integer(2 * n, w).lo;
    let (arg, shift, quarters) = if diagonal {
        // Estimate the first sufficient order. Using ζ(2k)<2, 2π>6
        // and (2k−2)! ≤ k^(2k−2), the error at order k is bounded by
        // (2/(9 T)) (k²/(18 T²))^(k−1). We still enclose it below.
        let h = t.floor().unwrap().to_u64().unwrap();
        n = (2..=n)
            .find(|&k| (k - 1) * (4 + 2 * u64::from((h / k).ilog2())) >= w)
            .unwrap_or(n);
        let arg = C::new(z.re.round(w, Nearest), z.im.round(w, Nearest));
        (arg, (B::integer(0, w), B::integer(0, w)), 0)
    } else {
        gamma_shift::shift(z, n, w)?
    };
    let mut total = (shift.0.neg(), shift.1.neg());
    let a = B::point(&arg.re);
    let b = B::point(&arg.im);
    let lead = mul(&(a.sub(&half), b.clone()), &ln(&arg, w)?)?;
    total = add(&total, &sub(&lead, &(a.clone(), b.clone())));
    let log_twopi = B::at(|m| Float::checked_pi(w, m)?.checked_ldexp(1)?.checked_ln(w, m))?;
    total.0 = total.0.add(&log_twopi.div(&two)?);
    let reciprocal = inverse(&(a.clone(), b))?;
    let inv_square = mul(&reciprocal, &reciprocal)?;
    let mut power = reciprocal;
    for (i, c) in bernoulli_coefficients(n).enumerate() {
        let k = i as u64 + 1;
        let coef = B::at(|m| Ok(Float::from_rational(&c, w, m)))?.div(&B::integer(2 * k - 1, w))?;
        total = add(&total, &scale(&power, &coef)?);
        if k == n {
            // Integrate |B_{2n}| |Z+t|^(-2n) / (2n) for t≥0.
            // After extracting |coef| this leaves either Re(Z)^(1−2n)
            // or 2^n T^(1−2n) for the diagonal estimate.
            let axis = if diagonal { &t } else { &arg.re };
            let inv = one.hi.checked_div(axis, w, Up)?;
            let mut bound = progressions::pow_up(&inv, 2 * n - 1)?;
            if diagonal {
                bound = bound.checked_ldexp(n as i64)?;
            }
            let error = bound.checked_mul(&coef.magnitude(), w, Up)?;
            // On the vertical segment from A+t to A+t+iB the
            // imaginary part of the power is bounded by
            // 2n |B| (A+t)^(−2n−1). After integration the ratio
            // to the previous bound is (2n−1)|B|/A ≤ 2|B|.
            let imag = if arg.im.abs() < half.lo {
                error
                    .checked_mul(&arg.im.abs(), w, RoundingMode::TowardPositive)?
                    .checked_ldexp(1)?
            } else {
                error.clone()
            };
            return Ok(((total.0.widen(&error), total.1.widen(&imag)), -quarters));
        }
        power = mul(&power, &inv_square)?;
    }
    unreachable!()
}

pub(crate) fn log_gamma(z: &C, w: u64) -> Result<Pair> {
    let ((real, mut phase), quarters) = log_gamma_parts(z, w)?;
    if quarters != 0 {
        let half_pi = B::at(|r| Float::checked_pi(w, r)?.checked_ldexp(-1))?;
        let turns = half_pi.mul(&B::integer(quarters.unsigned_abs(), w))?;
        phase = if quarters < 0 {
            phase.sub(&turns)
        } else {
            phase.add(&turns)
        };
    }
    Ok((real, phase))
}

// Γ(z) exp(extra). Rotating the result exactly avoids losing a
// small component when the phase is near a multiple of π/2.
pub(crate) fn exp_gamma(z: &C, w: u64, extra: Option<&Pair>) -> Result<Pair> {
    let (mut log, quarters) = log_gamma_parts(z, w)?;
    if let Some(a) = extra {
        log = add(&log, a);
    }
    let (x, y) = exp_bounds(&log.0, &log.1)?;
    Ok(match quarters.rem_euclid(4) {
        0 => (x, y),
        1 => (y.neg(), x),
        2 => (x.neg(), y.neg()),
        _ => (y, x.neg()),
    })
}

fn gamma_work(z: &C, start: u64) -> Result<u64> {
    if z.re < Float::from_f64(-1024., 1, Nearest)
        || z.re.abs() > Float::from_f64(1073741824., 1, Nearest)
        || z.im.abs() > Float::from_f64(1073741824., 1, Nearest)
    {
        return Err(Error::ResourceLimit);
    }
    // Even at Re z = −1024 and w = 8192 the diagonal bound
    // applies here. Tiny real parts need no shift guard bits.
    if z.im.abs() >= Float::from_f64(8192., 1, Nearest) {
        return Ok(start.max(48) + 32);
    }
    guard(z, start)
}

fn gamma(z: &C, p: u64, mode: RoundingMode, log: bool) -> Result<C> {
    let start = start(z, p)?;
    if z.im.is_zero() && (!log || !z.re.is_sign_negative()) {
        let re = if log {
            z.re.checked_ln_gamma(p, mode)?
        } else {
            z.re.checked_gamma(p, mode)?
        };
        return Ok(C::new(re, z.im.round(p, mode)));
    }
    if z.im.is_zero()
        && (z.re.is_zero()
            || i128::from(z.re.exponent().unwrap())
                + i128::from(z.re.significand().unwrap().trailing_zeros())
                >= 0)
    {
        return Err(Error::Domain);
    }
    refine(gamma_work(z, start)?, p, mode, |w| {
        if log {
            let mut value = log_gamma(z, w)?;
            gamma_axis::near_unit(z, &mut value.0, w)?;
            Ok(value)
        } else {
            let mut value = exp_gamma(z, w, None)?;
            gamma_axis::integer_limit(z, &mut value, w)?;
            Ok(value)
        }
    })
}

mod gamma_axis;
#[cfg(feature = "lfunctions")]
pub(crate) use gamma_axis::strict_final;
mod gamma_shift;
mod hurwitz;
mod log_derivative;
#[cfg(feature = "lfunctions")]
pub(crate) use log_derivative::LogDerivative;
mod polygamma;
#[cfg(feature = "lfunctions")]
pub(crate) fn digamma_bounds(x: &C, w: u64) -> Result<Pair> {
    polygamma::series(x, 0, w)
}
mod progressions;
mod riemann;
pub(crate) use progressions::Progressions;
#[cfg(all(feature = "lfunctions", feature = "interval"))]
pub(crate) use riemann::HardyLine;

impl C {
    /// Componentwise correctly rounded Γ(z). Returns [`Error::Domain`] at
    /// nonpositive integer poles. On the real axis the imaginary zero is
    /// preserved. The recurrence tracks exact quarter turns separately
    /// to retain small components close to the real axis.
    /// See [`Self::checked_ln_gamma`] for off-axis limits.
    pub fn checked_gamma(&self, p: u64, m: RoundingMode) -> Result<Self> {
        gamma(self, p, m, false)
    }

    /// Componentwise correctly rounded log Γ(z), analytic off the
    /// nonpositive real axis and real for z>0. The upper lip at a
    /// nonintegral x<0 has phase −π ceil(−x). An imaginary −0 selects
    /// the conjugate value. Nonpositive integer poles give [`Error::Domain`].
    ///
    /// The shift and Stirling expansion require Re(z) ≥ −1024, component
    /// magnitudes ≤ 2³⁰ and at most 8192 working bits, including guards
    /// for exact integer shifts. Excessive shifts, extreme exponents or
    /// ambiguous rounding give [`Error::ResourceLimit`]. Positive real
    /// arguments use the scalar implementation directly.
    pub fn checked_ln_gamma(&self, p: u64, m: RoundingMode) -> Result<Self> {
        gamma(self, p, m, true)
    }

    /// Componentwise correctly rounded Riemann zeta. At 1 returns
    /// [`Error::Domain`]. The real axis uses [`Float::checked_riemann_zeta`].
    /// Off-axis Euler–Maclaurin summation supports |Re(s)| ≤ 256,
    /// |Im(s)| ≤ 65536 and 8192 working bits. Extreme exponents or an
    /// unresolved decision can give [`Error::ResourceLimit`].
    pub fn checked_riemann_zeta(&self, p: u64, m: RoundingMode) -> Result<Self> {
        let base = start(self, p)?;
        if self.im.is_zero() {
            return Ok(C::new(
                self.re.checked_riemann_zeta(p, m)?,
                self.im.round(p, m),
            ));
        }
        if self.re.abs() > Float::from_f64(256., 1, Nearest)
            || self.im.abs() > crate::complex::certified::zeta_height_limit()
            || [&self.re, &self.im]
                .iter()
                .any(|v| v.exponent().is_some_and(|e| e < -65536))
        {
            return Err(Error::ResourceLimit);
        }
        refine(base.max(48) + 32, p, m, |w| {
            hurwitz::riemann(self, false, w)
        })
    }
    /// Alias for [`Self::checked_riemann_zeta`].
    pub fn checked_zeta(&self, p: u64, m: RoundingMode) -> Result<Self> {
        self.checked_riemann_zeta(p, m)
    }
}
