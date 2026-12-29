//! Real Fresnel integrals with explicit series remainders.
use super::bounds::{Bounds as B, certify};
use super::*;
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

// For z = πx²/2 use C(x)/x = Σ (-1)ᵏ z²ᵏ/((2k)!(4k+1)) and the
// corresponding odd expansion for S(x)/x. For C return only C(x)−x,
// whose leading term is −π²x⁵/40. Bound each tail once terms decrease
// monotonically by the first omitted term.
fn fresnel_small(x: &Float, w: u64, sine: bool) -> Result<B> {
    let x = B::at(|m| x.checked_round(w, m))?;
    let z = B::at(|m| Float::checked_pi(w, m))?
        .mul(&x)?
        .mul(&x)?
        .div(&B::integer(2, w))?;
    let ratio = z.mul(&z)?.neg();
    let mut t = if sine { z.clone() } else { B::integer(1, w) };
    let mut sum = if sine {
        t.div(&B::integer(3, w))?
    } else {
        B::integer(0, w)
    };
    let eps = if sine { sum.hi.ulp() } else { ratio.lo.ulp() };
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
// since ∫_x^∞ (2k+1)t^(-2k-2) dt = x^(-2k-1). Return the signed
// correction to 1/2, keeping the small tail at its own exponent.
fn fresnel_large(x: &Float, w: u64, sine: bool) -> Result<B> {
    let one = B::integer(1, w);
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    // Keep the phase exact, including when x² is a huge integer.
    let phase = x
        .checked_mul(x, x.precision() * 2, Nearest)?
        .checked_ldexp(-1)?;
    let (sl, cl) = phase.checked_sin_cospi(w, Down)?;
    let (sh, ch) = phase.checked_sin_cospi(w, Up)?;
    let sin = B { lo: sl, hi: sh };
    let cos = B { lo: cl, hi: ch };
    let x = B::at(|m| x.checked_round(w, m))?;
    let mut t = one.div(&pi.mul(&x)?)?;
    let eps = t.hi.ulp();
    let r = t.div(&x)?;
    let mut value = B::integer(0, w);
    for k in 0..=w {
        let trig = if sine == (k % 2 == 0) { &cos } else { &sin };
        let term = trig.mul(&t)?;
        value = if (k + if sine { 0 } else { 3 }) % 4 < 2 {
            value.sub(&term)
        } else {
            value.add(&term)
        };
        // The first coefficient can vanish on an axis. In that case
        // the second coefficient alone decides the side of 1/2.
        if k >= 2 && t.hi <= eps {
            return Ok(value.widen(&t.hi));
        }
        t = t.mul(&B::integer(2 * k + 1, w))?.mul(&r)?;
    }
    Err(Error::NoConvergence)
}

fn fresnel(x: &Float, p: u64, mode: RoundingMode, sine: bool) -> Result<Float> {
    let full = work(p, &[], x)?;
    if x.is_zero() {
        return Ok(x.round(p, mode));
    }
    let a = x.abs();
    // Both series use an enclosure of x, and x²/2 is reduced exactly.
    // Neither requires extra working bits proportional to the exponent.
    let sq = a.checked_mul(&a, 64, Up)?;
    let evaluate = |w| {
        // If cancellation near 1/2 requires more precision than the
        // asymptotic series supplies, retry with the ascending series.
        let (pivot, y) = if sq >= num(w, 64) {
            let half = Float::from_int_exp(&Int::ONE, -1, 1, Nearest);
            let pivot = if x.is_sign_negative() { -half } else { half };
            (pivot, fresnel_large(&a, w, sine)?)
        } else {
            let guarded = w + 3 * sq.ceil().unwrap().to_u64().unwrap();
            if guarded > 1 << 24 {
                return Err(Error::ResourceLimit);
            }
            let pivot = if sine { Float::zero(1) } else { x.clone() };
            (pivot, fresnel_small(&a, guarded, sine)?)
        };
        let y = if x.is_sign_negative() { y.neg() } else { y };
        // Enclose the *rounded* answer by monotonicity. Adding the
        // pivot at working precision first can lose the side of a
        // rounding boundary, even with thousands of guard bits.
        Ok(Some(B {
            lo: pivot.add(&y.lo, p, mode),
            hi: pivot.add(&y.hi, p, mode),
        }))
    };
    match certify(p + 48, p, mode, evaluate) {
        // A high-precision input may lie extraordinarily close to a
        // crossing of 1/2. Give such cases the full input precision.
        Err(Error::ResourceLimit) if full > p + 48 + 4096 => certify(full, p, mode, evaluate),
        result => result,
    }
}

impl Float {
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
