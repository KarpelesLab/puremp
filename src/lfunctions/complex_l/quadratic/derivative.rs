//! First derivatives of the completed quadratic zeta and its entire xi.
use super::super::{
    Pair,
    arch_derivative::arch_pair,
    derivative::{log_integer, product},
};
use super::{
    B, C, Error, Float, Nearest, Progressions, QuadraticZeta, Result, RoundingMode, add,
    half_shift, mul, one, primitive_pair, real_power, refine, vertical, work,
};

fn scaled_gamma(field: &QuadraticZeta, t: &C, h: &C, w: u64) -> Result<(Pair, Pair)> {
    let chi = field.character();
    let q = chi.modulus();
    let gamma = if chi.parity() == 0 {
        // Two real places give the square of one gamma factor.
        let g = arch_pair(h, 1, false, w)?;
        product(g.clone(), g)?
    } else {
        arch_pair(t, 1, true, w)?
    };
    let factor = real_power(q, h, w)?;
    let log = log_integer(q, w)?.div(&B::integer(2, w))?;
    let slope = (factor.0.mul(&log)?, factor.1.mul(&log)?);
    product(gamma, (factor, slope))
}

// For xi combine t(t−1)/2 with the zeta factor before taking the
// derivative. With Z the regular part at one, (t−1)ζ(t) = 1+(t−1)Z(t).
fn zeta(t: &C, h: &C, xi: bool, w: u64) -> Result<(Pair, Pair)> {
    if !xi {
        return Progressions::derivative(t, 1, w)?.sum_with_derivative(1);
    }
    let one = B::integer(1, w);
    let zero = B::integer(0, w);
    let d = (B::point(&t.re).sub(&one), B::point(&t.im));
    let near =
        d.0.magnitude().add(&d.1.magnitude(), w, super::Up) <= Float::from_f64(0.03125, 1, Nearest);
    let (z, dz) = if near {
        Progressions::regular_zeta_pair(t, w)?
    } else {
        Progressions::derivative(t, 1, w)?.sum_with_derivative(1)?
    };
    let mut u = mul(&d, &z)?;
    if near {
        u.0 = u.0.add(&one);
    }
    let du = add(&z, &mul(&d, &dz)?);
    let half = one.div(&B::integer(2, w))?;
    product(((B::point(&h.re), B::point(&h.im)), (half, zero)), (u, du))
}

impl QuadraticZeta {
    /// Componentwise correctly rounded derivative Λ′_K(s).
    /// The poles at 0 and 1 give [`Error::Domain`]. Reflection treats
    /// the trivial zeros of ζ_K before evaluating any gamma factors.
    pub fn checked_completed_zeta_derivative(
        &self,
        s: &C,
        p: u64,
        mode: RoundingMode,
    ) -> Result<C> {
        self.completed_slope(s, false, p, mode)
    }

    /// Componentwise correctly rounded derivative ξ′_K(s) of the
    /// entire function s(s−1) Λ_K(s)/2. This includes the finite
    /// derivatives at 0 and 1. On the critical line the derivative
    /// is purely imaginary, with ξ′_K(1/2) = 0.
    pub fn checked_xi_derivative(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        self.completed_slope(s, true, p, mode)
    }

    fn completed_slope(&self, s: &C, xi: bool, p: u64, mode: RoundingMode) -> Result<C> {
        let base = work(s, p)?;
        let half = Float::from_f64(0.5, 1, Nearest);
        if s.im.is_zero() {
            if !xi && (s.re.is_zero() || s.re == one()) {
                return Err(Error::Domain);
            }
            if s.re == half {
                return Ok(C::new(Float::zero(p), Float::zero(p)));
            }
        }
        let reflect = s.re < half;
        refine(base, p, mode, |w| {
            if w > 8192 {
                return Err(Error::ResourceLimit);
            }
            let finish = |mut d: Pair| {
                if reflect {
                    d = (d.0.neg(), d.1.neg());
                }
                if s.im.is_zero() {
                    d.1 = B::integer(0, w);
                }
                if s.re == half {
                    d.0 = B::integer(0, w);
                }
                Ok(d)
            };
            // Keep z=t−1 directly to preserve small displacements
            // when the reflected argument t=1−s would round to one.
            let y = if reflect { s.im.neg() } else { s.im.clone() };
            let (x, exact) = if reflect {
                (s.re.neg(), core::cmp::Ordering::Equal)
            } else {
                s.re.sub_ternary(&one(), w, Nearest)
            };
            if exact.is_eq()
                && let Some(d) = vertical::slope(self, &C::new(x, y.clone()), xi, w)?
            {
                return finish(d);
            }
            let low = s.re.exponent().unwrap_or(0).min(0).unsigned_abs();
            let bits =
                s.re.significand()
                    .map_or(0, |n| n.bit_len() - n.trailing_zeros());
            let w = w.max(low + bits + 16);
            if w > 8192 {
                return Err(Error::ResourceLimit);
            }
            let x = if reflect {
                let (r, exact) = one().sub_ternary(&s.re, w, Nearest);
                if !exact.is_eq() {
                    return Err(Error::ResourceLimit);
                }
                r
            } else {
                s.re.clone()
            };
            let t = C::new(x.round(w, Nearest), y.round(w, Nearest));
            let h = half_shift(&t, 0, w)?;
            let v = product(
                zeta(&t, &h, xi, w)?,
                primitive_pair(self.character(), &t, w)?,
            )?;
            finish(product(scaled_gamma(self, &t, &h, w)?, v)?.1)
        })
    }
}
