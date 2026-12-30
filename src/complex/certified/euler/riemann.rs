//! Entire xi and the phase and real value of zeta on the critical line.
use super::super::special::finish;
use super::{
    B, C, Error, Float, Nearest, Pair, Progressions, Result, RoundingMode, exp_bounds, log_gamma,
    mul, refine, scale, start, sub,
};
use crate::special::bounds::certify;
use RoundingMode::TowardPositive as Up;

mod gram;
#[cfg(feature = "interval")]
mod interval;

fn half(w: u64) -> Float {
    Float::from_f64(0.5, w, Nearest)
}

fn log_pi(w: u64) -> Result<B> {
    B::at(|r| Float::checked_pi(w, r)?.checked_ln(w, r))
}

// Im log Γℝ(s), with a phase continuous along Re(s)=1/2.
fn theta(t: &Float, w: u64) -> Result<B> {
    let x = C::new(
        Float::from_f64(0.25, w, Nearest),
        t.round(w, Nearest).checked_ldexp(-1)?,
    );
    let phase = log_gamma(&x, w)?.1;
    Ok(phase.sub(&log_pi(w)?.mul(&B::point(&x.im))?))
}

// θ′(t) = (Re ψ(1/4+it/2) − ln π)/2. Keep the whole
// enclosure through subtraction, including at the stationary point.
fn theta_derivative(t: &Float, w: u64) -> Result<B> {
    let y = t.round(w, Nearest).checked_ldexp(-1)?;
    let psi = super::polygamma::real_digamma_quarter(&y, w)?;
    psi.sub(&log_pi(w)?).div(&B::integer(2, w))
}

#[derive(Clone, Copy, PartialEq)]
enum Critical {
    Theta,
    ThetaDerivative,
    Hardy,
    Derivative,
}

fn critical_bounds(t: &Float, request: Critical, w: u64) -> Result<B> {
    if request == Critical::ThetaDerivative {
        return theta_derivative(t, w);
    }
    let angle = theta(t, w)?;
    if request == Critical::Theta {
        return Ok(angle);
    }
    let s = C::new(half(1), t.clone());
    let phase = exp_bounds(&B::integer(0, w), &angle)?;
    let one = B::integer(1, w);
    if request == Critical::Derivative {
        // Z is real by the functional equation, so the i θ′ Z term
        // in its derivative has exactly zero real part.
        let d = Progressions::derivative(&s, 1, w)?.hurwitz(&one, false)?;
        Ok(phase.0.mul(&d.1)?.add(&phase.1.mul(&d.0)?).neg())
    } else {
        let z = Progressions::new(&s, 1, w)?.hurwitz(&one, false)?;
        Ok(phase.0.mul(&z.0)?.sub(&phase.1.mul(&z.1)?))
    }
}

fn critical(t: &Float, p: u64, mode: RoundingMode, request: Critical) -> Result<Float> {
    let s = C::new(half(1), t.clone());
    let base = start(&s, p)?.max(48);
    let limit = if matches!(request, Critical::Theta | Critical::ThetaDerivative) {
        1073741824.
    } else {
        1024.
    };
    if base > 8192
        || t.abs() > Float::from_f64(limit, 1, Nearest)
        || t.exponent().is_some_and(|e| e < -65536)
    {
        return Err(Error::ResourceLimit);
    }
    if t.is_zero() && request != Critical::ThetaDerivative {
        return if request == Critical::Hardy {
            s.re.checked_riemann_zeta(p, mode)
        } else {
            Ok(t.round(p, mode))
        };
    }
    certify(base, p, mode, |w| critical_bounds(t, request, w).map(Some))
}

// Near 0 and 1 the result may be closer to 1/2 than a working ulp.
// Use the Taylor coefficients c_n of ξ(1+d). On |d|≤1 the integral
// ξ(s)=1/2 + s(s−1)/2 ∫₁^∞ (x^(s/2)+x^((1−s)/2)) Σ_{j≥1}e^(−πj²x) dx/x
// has |ξ| ≤ 1/2 + 4 ∫₁^∞ e^(−3x) dx < 1. Thus |c_n| ≤ 1 by Cauchy.
// The integrand and its s-derivative at 1 are positive. Restricting the
// first to 1≤x≤2 and j=1 gives c₂ ≥ e^(−2π)/2 > 2^−14.
fn tiny_xi(d: &Pair, radius: &Float, w: u64) -> Result<Pair> {
    let one = B::integer(1, w);
    let log_four_pi = B::at(|r| Float::checked_pi(w, r)?.checked_ldexp(2)?.checked_ln(w, r))?;
    let slope = B::integer(2, w)
        .add(&B::at(|r| Float::checked_euler_gamma(w, r))?)
        .sub(&log_four_pi)
        .div(&B::integer(4, w))?;
    let quadratic = B {
        lo: one.lo.checked_ldexp(-14)?,
        hi: one.hi,
    };
    let linear = scale(d, &slope)?;
    let square = mul(d, d)?.0.mul(&quadratic)?;
    let tail = radius
        .checked_mul(radius, w, Up)?
        .checked_mul(radius, w, Up)?
        .checked_ldexp(1)?;
    let re = finish(&B::point(&half(w)), &linear.0.add(&square).widen(&tail))?;
    let im = if d.1.lo.is_zero() {
        B::integer(0, w)
    } else {
        // |Im d^n| ≤ n |Im d| |d|^(n−1). For |d| ≤ 1/4 the sum
        // starting at n=2 is at most 4 |Im d| |d|.
        let error =
            d.1.magnitude()
                .checked_mul(radius, w, Up)?
                .checked_ldexp(2)?;
        linear.1.widen(&error)
    };
    Ok((re, im))
}

fn xi(s: &C, w: u64) -> Result<Pair> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    let one = B::integer(1, w);
    let zero = B::integer(0, w);
    let reflect = s.re < half(1);
    let (x, y) = (s.re.round(w, Nearest), s.im.round(w, Nearest));
    // Work on the right of the critical line. Keep s−1 separately
    // so that reflection can represent arbitrarily small displacements.
    let d = if reflect {
        (B::point(&x.neg()), B::point(&y.neg()))
    } else {
        (B::point(&x).sub(&one), B::point(&y))
    };
    let radius = d.0.magnitude().add(&d.1.magnitude(), w, Up);
    if radius <= one.lo.checked_ldexp(-(w as i64))? {
        return tiny_xi(&d, &radius, w);
    }
    // The gamma recurrence also adds small integers to s/2.
    // Reserve enough low bits even for a small nonzero Re(s).
    let low = s.re.exponent().unwrap_or(0).min(0).unsigned_abs();
    if w < low + 16 {
        return xi(s, low + 16);
    }
    let s = if reflect {
        let (a, exact) = one.lo.sub_ternary(&x, w, Nearest);
        if !exact.is_eq() {
            return Err(Error::ResourceLimit);
        }
        C::new(a, y.neg())
    } else {
        C::new(x, y)
    };
    let t = C::new(s.re.checked_ldexp(-1)?, s.im.checked_ldexp(-1)?);
    let h = (B::point(&t.re), B::point(&t.im));
    let log = sub(&log_gamma(&t, w)?, &scale(&h, &log_pi(w)?)?);
    let factor = exp_bounds(&log.0, &log.1)?;
    // (s−1)ζ(s) = 1 + (s−1)(ζ(s)−1/(s−1)). Use the analytic
    // part close to the pole before multiplying by the gamma factor.
    let near = radius <= Float::from_f64(0.03125, 1, Nearest);
    let zeta = Progressions::new(&s, 1, w)?.hurwitz(&one, near)?;
    let mut z = mul(&d, &zeta)?;
    if near {
        z.0 = z.0.add(&one);
    }
    let mut value = mul(&h, &mul(&factor, &z)?)?;
    if s.im.is_zero() || s.re == half(1) {
        value.1 = zero;
    }
    Ok(value)
}

impl C {
    /// Componentwise correctly rounded entire Riemann xi function
    /// ξ(s) = s(s−1) π^(−s/2) Γ(s/2) ζ(s) / 2.
    /// Reflection gives ξ(1−s) = ξ(s), including ξ(0) = ξ(1) = 1/2.
    /// The imaginary part is exactly zero on the real axis and critical line.
    ///
    /// Requires finite arguments and positive precision. Supports
    /// |Re(s)| ≤ 256, |Im(s)| ≤ 1024 and 8192 working bits. Extreme
    /// exponents and inconclusive rounding give [`Error::ResourceLimit`].
    pub fn checked_riemann_xi(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        let base = start(self, p)?.max(48);
        if base > 8192
            || self.re.abs() > Float::from_f64(256., 1, Nearest)
            || self.im.abs() > Float::from_f64(1024., 1, Nearest)
            || [&self.re, &self.im]
                .iter()
                .any(|v| v.exponent().is_some_and(|e| e < -65536))
        {
            return Err(Error::ResourceLimit);
        }
        if self.im.is_zero() && (self.re.is_zero() || self.re == Float::from_f64(1., 1, Nearest)) {
            return Ok(C::new(half(p), Float::zero(p)));
        }
        refine(base, p, mode, |w| xi(self, w))
    }
}

impl Float {
    /// Correctly rounded entire Riemann xi function on the real axis.
    /// Requires the `complex` feature. See
    /// [`Complex::checked_riemann_xi`](crate::Complex::checked_riemann_xi) for limits.
    pub fn checked_riemann_xi(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        Ok(C::new(self.clone(), Float::zero(1))
            .checked_riemann_xi(p, mode)?
            .re)
    }

    /// Correctly rounded Riemann–Siegel theta
    /// θ(t) = Im log Γ(1/4 + it/2) − (t/2) ln π. The phase is continuous
    /// with θ(0) = 0. Both signs of zero are preserved.
    ///
    /// Requires the `complex` feature, |t| ≤ 2³⁰ and positive precision.
    /// Working precision is limited to 8192 bits. Extreme exponents or
    /// unresolved rounding give [`Error::ResourceLimit`].
    pub fn checked_riemann_siegel_theta(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        critical(self, p, mode, Critical::Theta)
    }

    /// Correctly rounded first derivative of Riemann–Siegel theta
    /// with respect to real height t. The derivative equals
    /// (Re ψ(1/4 + it/2) − ln π)/2 and is even.
    /// The limits of [`Self::checked_riemann_siegel_theta`] apply.
    pub fn checked_riemann_siegel_theta_derivative(
        &self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        critical(self, p, mode, Critical::ThetaDerivative)
    }

    /// Correctly rounded Hardy Z(t) = exp(i θ(t)) ζ(1/2 + it).
    /// This real, even function has the sign fixed by Z(0) = ζ(1/2) < 0.
    /// Requires the `complex` feature. The work limits of
    /// [`Self::checked_riemann_siegel_theta`] apply with |t| ≤ 1024.
    pub fn checked_hardy_z(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        critical(self, p, mode, Critical::Hardy)
    }

    /// Correctly rounded first derivative of Hardy Z with respect to
    /// the real height t. It equals −Im(exp(i θ(t)) ζ′(1/2 + it)).
    /// This odd function preserves both signs of zero. The limits
    /// of [`Self::checked_hardy_z`] apply.
    pub fn checked_hardy_z_derivative(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        critical(self, p, mode, Critical::Derivative)
    }
}
