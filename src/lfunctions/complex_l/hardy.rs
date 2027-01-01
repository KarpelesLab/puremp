//! Critical line of a primitive Dirichlet L-function.
use super::{
    B, C, DirichletCharacter, Error, Float, Nearest, Pair, Result, RoundingMode, arch_log,
    derivative::primitive_pair, exp_bounds, half_shift, l_sum, refine, work,
};
use crate::complex::certified::{digamma_bounds, log_gamma};

#[cfg(feature = "interval")]
mod interval;

/// Real Hardy function for a primitive character, with cached conductor
/// and root-number phases at a fixed output precision.
///
/// For parity a and root number ε use the continuous phase
/// θ(t) = Im log Γ((1/2+a+it)/2) + t log(q/π)/2 − Arg(ε)/2,
/// with −π < Arg(ε) ≤ π. Then Z(t) = exp(iθ(t)) L(1/2+it,χ)
/// is real, also for complex characters. Its zeros are precisely the
/// zeros on that line. This makes no assumption about other zeros.
///
/// The methods round to the requested precision in the supplied mode.
/// They require finite |t| ≤ 65536 and at most 8192 working bits, including
/// the input precision and guards. A nonfinite input gives [`Error::Domain`].
/// Size or refinement limits give [`Error::ResourceLimit`].
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, lfunctions::{DirichletCharacter, DirichletHardyPlan}};
/// let beta = DirichletCharacter::quadratic(-4)?;
/// let plan = DirichletHardyPlan::new(&beta, 80)?;
/// let t = Float::from_f64(6., 8, Nearest);
/// let (z, slope) = plan.checked_value_and_derivative(&t, Nearest)?;
/// assert!(z > Float::zero(80) && slope < Float::zero(80));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone)]
pub struct DirichletHardyPlan<'a> {
    chi: &'a DirichletCharacter,
    precision: u64,
    log_scale: B,
    shift: B,
}

#[derive(Clone, Copy, PartialEq)]
enum Request {
    Theta,
    ThetaDerivative,
    Value,
    Both,
}

fn shift(chi: &DirichletCharacter, w: u64) -> Result<B> {
    if chi.is_real() {
        return Ok(B::integer(0, w));
    }
    // The rounded components have the exact signs, including +0 on
    // the negative real axis. The segment from ε to the rounded point
    // stays on the same branch, has length ≤ 2·2^−r, and lies outside
    // the disk of radius 1/2. Hence |Δ Arg| ≤ 4·2^−r.
    let r = w.min(8160);
    let e = chi.checked_root_number(r, Nearest)?;
    if e.im.is_zero() {
        return if e.re.is_sign_negative() {
            B::at(|m| Float::checked_pi(w, m)?.checked_ldexp(-1))
        } else {
            Ok(B::integer(0, w))
        };
    }
    let angle = B::at(|m| e.im.checked_atan2(&e.re, w, m))?;
    let error = B::integer(4, w).lo.checked_ldexp(-(r as i64))?;
    angle.widen(&error).div(&B::integer(2, w))
}

impl<'a> DirichletHardyPlan<'a> {
    /// Cache the constants for χ. An imprimitive character or zero
    /// precision gives [`Error::Domain`]. Use [`DirichletCharacter::primitive`]
    /// explicitly to evaluate the inducing character.
    pub fn new(chi: &'a DirichletCharacter, precision: u64) -> Result<Self> {
        if !chi.is_primitive() || precision == 0 {
            return Err(Error::Domain);
        }
        if precision > 8160 {
            return Err(Error::ResourceLimit);
        }
        let w = (precision + 32).max(48);
        Ok(Self {
            chi,
            precision,
            log_scale: arch_log(chi.modulus(), false, w)?,
            shift: shift(chi, w)?,
        })
    }

    /// The primitive character used by this plan.
    pub fn character(&self) -> &'a DirichletCharacter {
        self.chi
    }

    /// Output precision in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    fn bounds(&self, s: &C, what: Request, w: u64) -> Result<Pair> {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        let zero = B::integer(0, w);
        let x = half_shift(s, self.chi.parity(), w)?;
        let cached = w <= self.log_scale.lo.precision();
        let scale = if cached {
            &self.log_scale
        } else {
            &arch_log(self.chi.modulus(), false, w)?
        };
        if what == Request::ThetaDerivative {
            let d = digamma_bounds(&x, w)?.0.add(scale).div(&B::integer(2, w))?;
            return Ok((d, zero));
        }
        let offset = if cached {
            &self.shift
        } else {
            &shift(self.chi, w)?
        };
        let theta = if s.im.is_zero() {
            offset.neg()
        } else {
            log_gamma(&x, w)?
                .1
                .add(&scale.mul(&B::point(&x.im))?)
                .sub(offset)
        };
        if what == Request::Theta {
            return Ok((theta, zero));
        }
        let (c, h) = exp_bounds(&zero, &theta)?;
        let (v, d) = if what == Request::Both {
            let (v, d) = primitive_pair(self.chi, s, w)?;
            // The functional equation makes iθ′Z purely imaginary.
            // Thus Z′ = −Im(exp(iθ) L′), with no digamma evaluation.
            (v, c.mul(&d.1)?.add(&h.mul(&d.0)?).neg())
        } else {
            (l_sum(self.chi, s, w)?, zero)
        };
        Ok((c.mul(&v.0)?.sub(&h.mul(&v.1)?), d))
    }

    fn evaluate(&self, t: &Float, m: RoundingMode, what: Request) -> Result<C> {
        let p = self.precision;
        let s = C::new(Float::from_f64(0.5, 1, Nearest), t.clone());
        let w = work(&s, p)?;
        if t.is_zero() && self.chi.is_real() && what != Request::ThetaDerivative {
            let z = if what == Request::Theta {
                t.round(p, m)
            } else {
                self.chi.checked_l(&s.re, p, m)?
            };
            return Ok(C::new(z, t.round(p, m)));
        }
        refine(w, p, m, |w| self.bounds(&s, what, w))
    }

    /// Continuous phase θ(t), including the root-number correction.
    pub fn checked_theta(&self, t: &Float, m: RoundingMode) -> Result<Float> {
        Ok(self.evaluate(t, m, Request::Theta)?.re)
    }

    /// Derivative of the continuous phase with respect to t.
    pub fn checked_theta_derivative(&self, t: &Float, m: RoundingMode) -> Result<Float> {
        Ok(self.evaluate(t, m, Request::ThetaDerivative)?.re)
    }

    /// Real value Z(t).
    pub fn checked_value(&self, t: &Float, m: RoundingMode) -> Result<Float> {
        Ok(self.evaluate(t, m, Request::Value)?.re)
    }

    /// Derivative Z′(t) with respect to the real height.
    pub fn checked_derivative(&self, t: &Float, m: RoundingMode) -> Result<Float> {
        Ok(self.checked_value_and_derivative(t, m)?.1)
    }

    /// Z(t) and Z′(t) from one set of progression sums and one phase.
    pub fn checked_value_and_derivative(
        &self,
        t: &Float,
        m: RoundingMode,
    ) -> Result<(Float, Float)> {
        let pair = self.evaluate(t, m, Request::Both)?;
        Ok((pair.re, pair.im))
    }
}

impl DirichletCharacter {
    /// Real Hardy function for a primitive χ. See [`DirichletHardyPlan`]
    /// for the phase convention and limits.
    pub fn checked_hardy_z(&self, t: &Float, p: u64, m: RoundingMode) -> Result<Float> {
        DirichletHardyPlan::new(self, p)?.checked_value(t, m)
    }

    /// Height derivative of [`Self::checked_hardy_z`].
    pub fn checked_hardy_z_derivative(&self, t: &Float, p: u64, m: RoundingMode) -> Result<Float> {
        DirichletHardyPlan::new(self, p)?.checked_derivative(t, m)
    }

    /// [`Self::checked_hardy_z`] and its derivative, sharing the L-function sum.
    pub fn checked_hardy_z_and_derivative(
        &self,
        t: &Float,
        p: u64,
        m: RoundingMode,
    ) -> Result<(Float, Float)> {
        DirichletHardyPlan::new(self, p)?.checked_value_and_derivative(t, m)
    }
}
