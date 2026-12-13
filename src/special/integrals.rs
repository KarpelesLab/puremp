//! Real exponential and Fresnel integrals with explicit series remainders.
use super::bounds::{Bounds as B, certify};
use super::*;
use RoundingMode::TowardPositive as Up;

// E₁(x) = exp(-x)/x ∫₀^∞ exp(-t)/(1+t/x) dt. Expand the denominator
// geometrically. The remainder is bounded by the first omitted term.
fn e1_large(x: &Float, w: u64) -> Result<B> {
    let x = B::point(&x.round(w, Nearest));
    let mut t = B::integer(1, w);
    let mut sum = t.clone();
    let eps = t.lo.ulp();
    for k in 1..=w {
        t = t.neg().mul(&B::integer(k, w))?.div(&x)?;
        if t.magnitude() <= eps {
            return x.neg().exp()?.div(&x)?.mul(&sum.widen(&t.magnitude()));
        }
        sum = sum.add(&t);
    }
    Err(Error::NoConvergence)
}

// Split Ei(x) at x/2 and integrate [x/2,x] by parts N=w times.
// In units of exp(x)/x the remaining integral is at most 2^(N+1) N! / x^N
// ≤ 2·4^(-N) for x≥8N. The lower endpoint terms and Ei(x/2) together
// contribute at most (4+x) exp(−x/2) < 2^(-N), since Ei(t) ≤ exp(t)
// for t≥1 and successive terms at x/2 shrink by a factor of at least 4.
fn ei_large(x: &Float, w: u64) -> Result<B> {
    let x = B::point(&x.round(w, Nearest));
    let mut t = B::integer(1, w);
    let mut sum = t.clone();
    let eps = t.lo.ulp();
    for k in 1..w {
        t = t.mul(&B::integer(k, w))?.div(&x)?;
        sum = sum.add(&t);
    }
    x.exp()?.div(&x)?.mul(&sum.widen(&eps))
}

fn ei(x: &Float, p: u64, mode: RoundingMode, e1: bool) -> Result<Float> {
    let base = work(p, &[], x)?;
    if x.is_zero() || (e1 && x.is_sign_negative()) {
        return Err(Error::Domain);
    }
    let x = if e1 { x.neg() } else { x.clone() };
    let negative = x.is_sign_negative();
    let a = x.abs();
    let threshold = if negative { 2 } else { 8 };
    if a >= num(threshold * base, base) {
        return certify(base, p, mode, |w| {
            if a >= num(threshold * w, w) {
                let y = if negative {
                    e1_large(&a, w)?
                } else {
                    ei_large(&a, w)?
                };
                Ok(Some(if negative && !e1 { y.neg() } else { y }))
            } else {
                Ok(None)
            }
        });
    }
    if a > num(16384, 32) {
        return Err(Error::ResourceLimit);
    }
    let n = a.trunc().unwrap().to_u64().unwrap();
    let guard = if negative { 3 * (n + 1) } else { 0 };
    certify(base + guard, p, mode, |w| {
        let x = B::point(&x.round(w, Nearest));
        let mut sum =
            B::at(|m| Float::checked_euler_gamma(w, m))?.add(&B::at(|m| a.checked_ln(w, m))?);
        let mut t = B::integer(1, w);
        // Ei(x) = γ + ln|x| + Σ xᵏ/(k k!). After k ≥ 2|x|, absolute
        // ratios stay below 1/2. Include twice the first omitted term.
        for k in 1..=8 * (n + w) {
            let d = B::integer(k, w);
            t = t.mul(&x)?.div(&d)?;
            let term = t.div(&d)?;
            if k >= 2 * (n + 1) && term.magnitude() <= sum.hi.ulp() {
                let r = term.magnitude().checked_mul(&num(2, w), w, Up)?;
                let y = sum.widen(&r);
                return Ok(Some(if e1 { y.neg() } else { y }));
            }
            sum = sum.add(&term);
        }
        Err(Error::NoConvergence)
    })
}

// For z = πx²/2 use C(x)/x = Σ (-1)ᵏ z²ᵏ/((2k)!(4k+1)) and the
// corresponding odd expansion for S(x)/x. Bound each tail once terms
// decrease monotonically by the first omitted term.
fn fresnel_small(x: &Float, w: u64, sine: bool) -> Result<B> {
    let x = B::point(&x.round(w, Nearest));
    let z = B::at(|m| Float::checked_pi(w, m))?
        .mul(&x)?
        .mul(&x)?
        .div(&B::integer(2, w))?;
    let ratio = z.mul(&z)?.neg();
    let mut t = if sine { z.clone() } else { B::integer(1, w) };
    let mut sum = t.div(&B::integer(if sine { 3 } else { 1 }, w))?;
    let eps = sum.hi.ulp();
    for k in 1..=4 * w {
        let j = 2 * k + u64::from(sine);
        let d = B::integer(j * (j - 1), w);
        t = t.mul(&ratio)?.div(&d)?;
        let term = t.div(&B::integer(2 * j + 1, w))?;
        if ratio.magnitude() <= d.lo && term.magnitude() <= eps {
            return x.mul(&sum.widen(&term.magnitude()));
        }
        sum = sum.add(&term);
    }
    Err(Error::NoConvergence)
}

// Integrate exp(iπt²/2) from x to ∞ by parts. The leading coefficient
// is i/(πx) and the ratio is −i(2k+1)/(πx²). After each step the
// absolute integral of the remainder is at most the last term's size,
// since ∫_x^∞ (2k+1)t^(-2k-2) dt = x^(-2k-1).
fn fresnel_large(x: &Float, w: u64, sine: bool) -> Result<B> {
    let one = B::integer(1, w);
    let half = one.div(&B::integer(2, w))?;
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    // Keep the phase exact, including when x² is a huge integer.
    let phase = x.checked_mul(x, x.precision() * 2, Nearest)?.checked_mul(
        &half.lo,
        x.precision() * 2,
        Nearest,
    )?;
    let sin = B::at(|m| phase.checked_sinpi(w, m))?;
    let cos = B::at(|m| phase.checked_cospi(w, m))?;
    let x = B::point(&x.round(w, Nearest));
    let mut t = one.div(&pi.mul(&x)?)?;
    let r = t.div(&x)?;
    let mut value = half.clone();
    for k in 0..=w {
        let trig = if sine == (k % 2 == 0) { &cos } else { &sin };
        let term = trig.mul(&t)?;
        value = if (k + if sine { 0 } else { 3 }) % 4 < 2 {
            value.sub(&term)
        } else {
            value.add(&term)
        };
        if t.hi <= half.lo.ulp() {
            return Ok(value.widen(&t.hi));
        }
        t = t.mul(&B::integer(2 * k + 1, w))?.mul(&r)?;
    }
    Err(Error::NoConvergence)
}

fn fresnel(x: &Float, p: u64, mode: RoundingMode, sine: bool) -> Result<Float> {
    let base = work(p, &[], x)?;
    if x.is_zero() {
        return Ok(x.round(p, mode));
    }
    let a = x.abs();
    let sq = a.checked_mul(&a, 64, Up)?;
    let large = sq >= num(base, 64);
    let guard = if large {
        0
    } else {
        3 * sq.ceil().unwrap().to_u64().unwrap()
    };
    certify(base + guard, p, mode, |w| {
        let y = if large {
            fresnel_large(&a, w, sine)?
        } else {
            fresnel_small(&a, w, sine)?
        };
        Ok(Some(if x.is_sign_negative() { y.neg() } else { y }))
    })
}

impl Float {
    /// Correctly rounded real exponential integral Ei(self), taking the
    /// principal value for positive arguments. Zero gives [`Error::Domain`].
    /// The power series supports |x| ≤ 16,384. Larger arguments use
    /// bounded asymptotic expansions. Unresolved rounding can give
    /// [`Error::ResourceLimit`]. See [`crate::special`] for other limits.
    pub fn checked_ei(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        ei(self, p, mode, false)
    }

    /// Correctly rounded exponential integral E₁(self) = −Ei(−self)
    /// for positive self. See [`Float::checked_ei`] for limits.
    pub fn checked_e1(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        ei(self, p, mode, true)
    }

    /// Correctly rounded Fresnel C(self), the integral of cos(πt²/2)
    /// from zero to self. See [`crate::special`] for limits.
    pub fn checked_fresnel_c(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        fresnel(self, p, mode, false)
    }

    /// Correctly rounded Fresnel S(self), the integral of sin(πt²/2)
    /// from zero to self. See [`crate::special`] for limits.
    pub fn checked_fresnel_s(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        fresnel(self, p, mode, true)
    }
}
