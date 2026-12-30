//! Certified arithmetic for ζ_K(s) = ζ(s) L(s,χ_D).
use super::{
    B, C, Down, Error, Float, Nearest, Progressions, Result, RoundingMode, Up, add, arch,
    derivative::primitive_slope, half_shift, l_sum, mul, real_power, refine, shift_work, work,
};
use crate::{lfunctions::QuadraticZeta, special::bounds::certify};

fn one() -> Float {
    Float::from_f64(1., 1, Nearest)
}

fn on_axis(x: &Float) -> C {
    C::new(x.clone(), Float::zero(1))
}

fn constant(p: u64, m: RoundingMode, f: impl Fn(u64) -> Result<B>) -> Result<Float> {
    let base = work(&on_axis(&one()), p)?;
    certify(base, p, m, |w| {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        f(w).map(Some)
    })
}

impl QuadraticZeta {
    // Odd χ: the completed functional equation gives L(1)=πL(0)/√q.
    // Even χ: expand −ln(2 sin(πa/q)) into its cosine series, sum
    // against χ and use τ(χ)=√q. The constant ln 2 cancels. Pair
    // a and q−a so sin(πx) is increasing on every interval used.
    fn residue(&self, w: u64) -> Result<B> {
        let chi = self.character();
        let q = chi.modulus();
        let d = B::integer(q as u64, w);
        let sqrt = B::at(|r| d.lo.checked_sqrt(w, r))?;
        if chi.parity() == 1 {
            let l0 = chi.l_at_nonpositive(0)?;
            let value = B::at(|r| Ok(Float::from_rational(&l0, w, r)))?;
            return value.mul(&B::at(|r| Float::checked_pi(w, r))?)?.div(&sqrt);
        }
        let mut sum = B::integer(0, w);
        for a in 1..=q / 2 {
            let c = chi.real_value(a)?;
            if c == 0 {
                continue;
            }
            let x = B::integer(a as u64, w).div(&d)?;
            let term = B {
                lo: x.lo.checked_sinpi(w, Down)?.checked_ln(w, Down)?,
                hi: x.hi.checked_sinpi(w, Up)?.checked_ln(w, Up)?,
            };
            sum = if c == 1 {
                sum.sub(&term)
            } else {
                sum.add(&term)
            };
        }
        sum.add(&sum).div(&sqrt)
    }

    /// Residue L(1,χ_D) of the ordinary Dedekind zeta function at s=1.
    /// Uses a finite formula, so the progression term limit does not apply.
    pub fn checked_residue(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        constant(p, mode, |w| self.residue(w))
    }

    /// Constant term L′(1,χ_D) + γ L(1,χ_D) of the Laurent series at 1.
    pub fn checked_finite_part(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        constant(p, mode, |w| {
            let slope = primitive_slope(self.character(), &on_axis(&one()), w)?.0;
            Ok(slope.add(
                &self
                    .residue(w)?
                    .mul(&B::at(|r| Float::checked_euler_gamma(w, r))?)?,
            ))
        })
    }

    /// Euler–Kronecker constant γ_K, the constant term at 1 divided by the residue.
    pub fn checked_euler_kronecker(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        constant(p, mode, |w| {
            let slope = primitive_slope(self.character(), &on_axis(&one()), w)?.0;
            let residue = self.residue(w)?;
            if residue.lo <= Float::zero(1) {
                return Err(Error::ResourceLimit);
            }
            Ok(B::at(|r| Float::checked_euler_gamma(w, r))?.add(&slope.div(&residue)?))
        })
    }

    /// Correctly rounded ζ_K(s) for real s, with a pole at 1.
    pub fn checked_zeta(&self, s: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        Ok(self.checked_complex_zeta(&on_axis(s), p, mode)?.re)
    }

    /// Correctly rounded ζ′_K(s) for real s, with a double pole at 1.
    pub fn checked_zeta_derivative(&self, s: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        Ok(self
            .checked_complex_zeta_derivative(&on_axis(s), p, mode)?
            .re)
    }

    /// Ordinary ζ_K(s), with each component correctly rounded.
    /// At nonpositive integers the exact rational product is rounded once.
    pub fn checked_complex_zeta(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        self.ordinary(s, false, p, mode)
    }

    /// Derivative ζ′_K(s) with respect to s. The two product-rule terms
    /// share the same working precision. Negative even integers are double
    /// zeros of ζ_K for real quadratic fields.
    pub fn checked_complex_zeta_derivative(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        self.ordinary(s, true, p, mode)
    }

    fn ordinary(&self, s: &C, derivative: bool, p: u64, mode: RoundingMode) -> Result<C> {
        let base = work(s, p)?;
        if s.im.is_zero() {
            if s.re == one() {
                return Err(Error::Domain);
            }
            if s.re.is_zero() || s.re.is_sign_negative() {
                let n = s.re.abs().trunc().unwrap().to_u64().unwrap();
                if s.re.abs() == Float::from_f64(n as f64, 10, Nearest) {
                    let zero = s.im.round(p, mode);
                    if !derivative {
                        let v = self.zeta_at_nonpositive(n)?;
                        return Ok(C::new(Float::from_rational(&v, p, mode), zero));
                    }
                    if n > 0 && n.is_multiple_of(2) && self.character().parity() == 0 {
                        return Ok(C::new(Float::zero(p), zero));
                    }
                }
            }
        }
        refine(base, p, mode, |w| {
            let zeta = Progressions::new(s, 1, w)?.sum(1)?;
            let chi = self.character();
            let l = l_sum(chi, s, w)?;
            let mut result = if derivative {
                let dz = Progressions::derivative(s, 1, w)?.sum(1)?;
                let dl = primitive_slope(chi, s, w)?;
                add(&mul(&dz, &l)?, &mul(&zeta, &dl)?)
            } else {
                mul(&zeta, &l)?
            };
            if s.im.is_zero() {
                result.1 = B::point(&s.im.round(w, Nearest));
            }
            Ok(result)
        })
    }
}

impl QuadraticZeta {
    /// Completed ζ_K(s), invariant under s ↦ 1−s. The poles at zero
    /// and one give [`Error::Domain`]. Trivial zeros are evaluated by
    /// reflection before multiplying by the gamma factors.
    pub fn checked_completed_zeta(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        self.completed(s, false, p, mode)
    }

    /// Entire function ξ_K(s) = s(s−1) Λ_K(s) / 2, including the
    /// removable singularities at 0 and 1. Returns a real number on
    /// the real axis and on the critical line.
    pub fn checked_xi(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        self.completed(s, true, p, mode)
    }

    fn completed(&self, s: &C, xi: bool, p: u64, mode: RoundingMode) -> Result<C> {
        let base = shift_work(s, work(s, p)?);
        let chi = self.character();
        let q = chi.modulus();
        if s.im.is_zero() && (s.re.is_zero() || s.re == one()) {
            if !xi {
                return Err(Error::Domain);
            }
            let x = if chi.parity() == 1 {
                // √q Γ_C(1) L(1) = L(0) by the functional equation.
                Float::from_rational(&chi.l_at_nonpositive(0)?, p, mode).checked_ldexp(-1)?
            } else {
                constant(p, mode, |w| {
                    let root = B::at(|r| B::integer(q as u64, w).lo.checked_sqrt(w, r))?;
                    self.residue(w)?.mul(&root)?.div(&B::integer(2, w))
                })?
            };
            return Ok(C::new(x, Float::zero(p)));
        }
        let half = Float::from_f64(0.5, 1, Nearest);
        refine(base, p, mode, |w| {
            if w > 8192 {
                return Err(Error::ResourceLimit);
            }
            let one = B::integer(1, w);
            let t = if s.re < half {
                let (u, exact) = one.lo.sub_ternary(&s.re, w, Nearest);
                if !exact.is_eq() {
                    return Err(Error::ResourceLimit);
                }
                C::new(u, s.im.round(w, Nearest).neg())
            } else {
                C::new(s.re.round(w, Nearest), s.im.round(w, Nearest))
            };
            let h = half_shift(&t, 0, w)?;
            // Real quadratic fields have two real places, imaginary
            // quadratic fields have one complex place.
            let gamma = if chi.parity() == 0 {
                let g = arch(&h, 1, false, w)?;
                mul(&g, &g)?
            } else {
                arch(&t, 1, true, w)?
            };
            let factor = mul(&gamma, &real_power(q, &h, w)?)?;
            let mut plan = Progressions::new(&t, 1, w)?;
            let zeta = if xi {
                let d = (B::point(&t.re).sub(&one), B::point(&t.im));
                let near = d.0.magnitude().add(&d.1.magnitude(), w, Up)
                    <= Float::from_f64(0.03125, 1, Nearest);
                // At a nearby pole use (t−1)ζ(t)=1+(t−1)ζ_reg(t).
                let mut v = mul(&d, &plan.hurwitz(&one, near)?)?;
                if near {
                    v.0 = v.0.add(&one);
                }
                mul(&v, &(B::point(&h.re), B::point(&h.im)))?
            } else {
                plan.sum(1)?
            };
            let mut v = mul(&factor, &mul(&zeta, &l_sum(chi, &t, w)?)?)?;
            if s.im.is_zero() || s.re == half {
                v.1 = B::integer(0, w);
            }
            Ok(v)
        })
    }
}
