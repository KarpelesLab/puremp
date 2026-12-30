//! Archimedean derivatives, including diagonal approaches to gamma poles.
use super::{
    B, C, Error, Float, Nearest, Pair, Result, RoundingMode, Up, arch_log, half_shift, mul, refine,
    scaled_gamma, shift_work, work,
};
use crate::complex::certified::{digamma_bounds, finish};

// Here x is s for a complex place and (s+a)/2 for a real place.
// Differentiate with respect to s throughout.
pub(super) fn arch_pair(x: &C, q: usize, complex: bool, w: u64) -> Result<(Pair, Pair)> {
    let log = arch_log(q, complex, w)?;
    let value = scaled_gamma(x, complex, &log, w)?;
    let (psi, im) = digamma_bounds(x, w)?;
    let mut slope = mul(&value, &(psi.add(&log), im))?;
    if !complex {
        let two = B::integer(2, w);
        slope = (slope.0.div(&two)?, slope.1.div(&two)?);
    }
    Ok((value, slope))
}

// Derivative of V(z)/z where V(z)=R+c₁z+c₂z²+c₃z³+… has real
// coefficients. For |z|₁=r ≤ 1/4 and |V| ≤ M on |z|=1/2, Cauchy
// gives |c_n| ≤ M 2^n. For n≥4, sum (n−1)(n−2) M 2^n r^(n−4)
// to bound the real tail by 2^11 M r² and the imaginary tail by
// 2^11 M r |Im z|, using |Im z^j| ≤ j r^(j−1) |Im z|.
// Pass the final tail coefficient 2^11 M as error. Separate the
// double pole through final rounding, even on the diagonals x=±y.
pub(super) fn pole_slope(
    z: &C,
    residue: &B,
    quadratic: &B,
    twice_cubic: &B,
    error: &Float,
) -> Result<Pair> {
    let w = residue.lo.precision();
    let x = B::point(&z.re.round(w, Nearest));
    let y = B::point(&z.im.round(w, Nearest));
    let (xx, xy, yy) = (x.mul(&x)?, x.mul(&y)?, y.mul(&y)?);
    let norm = xx.add(&yy);
    let square = norm.mul(&norm)?;
    let re = residue.mul(&yy.sub(&xx))?.div(&square)?;
    let im = residue.mul(&xy.add(&xy))?.div(&square)?;
    let radius = x.magnitude().add(&y.magnitude(), w, Up);
    let linear_error = error.checked_mul(&radius, w, Up)?;
    let real_error = linear_error.checked_mul(&radius, w, Up)?;
    let real = finish(
        &re,
        &quadratic.add(&twice_cubic.mul(&x)?).widen(&real_error),
    )?;
    let imag = if z.im.is_zero() {
        y
    } else {
        finish(&im, &twice_cubic.widen(&linear_error).mul(&y)?)?
    };
    Ok((real, imag))
}

// For x = −k+z (k ≥ 0), write the factor as R F(z)/z, where
// F(z)=c^(−z) Γ(1+z) ∏_{j=1}^k (1−z/j)^(−1) and c is π or 2π.
// The leading derivative at z=iy is R/y². Its imaginary part is
// zero, and the imaginary part of the full derivative is O(y).
fn near_pole(k: u64, z: &C, complex: bool, w: u64) -> Result<Pair> {
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    let c = if complex { pi.add(&pi) } else { pi.clone() };
    let one = B::integer(1, w);
    let two = B::integer(2, w);
    // a,b,2d are the first three derivatives of log F at zero.
    let mut a = arch_log(1, complex, w)?.sub(&B::at(|m| Float::checked_euler_gamma(w, m))?);
    let mut b = pi.mul(&pi)?.div(&B::integer(6, w))?;
    let mut d = B::at(|m| B::integer(3, w).lo.checked_zeta(w, m))?.neg();
    // Include dx/ds in the residue.
    let mut residue = if complex { two.clone() } else { one.div(&two)? };
    for j in 1..=k {
        let inv = one.div(&B::integer(j, w))?;
        let square = inv.mul(&inv)?;
        a = a.add(&inv);
        b = b.add(&square);
        d = d.add(&square.mul(&inv)?);
        residue = residue.mul(&c)?.mul(&inv)?.neg();
    }
    let square = a.mul(&a)?;
    let quadratic = square.add(&b).div(&two)?;
    let twice_cubic = a
        .mul(&square.add(&b.mul(&B::integer(3, w))?))?
        .add(&d.add(&d))
        .div(&B::integer(3, w))?;
    // On |z|=1/2, Euler's integral gives |Γ(1+z)| ≤ √π and
    // ∏(1−1/(2j))^(−1) ≤ k+1 ≤ 257. Thus |F| ≤ 2^11.
    pole_slope(
        z,
        &residue,
        &residue.mul(&quadratic)?,
        &residue.mul(&twice_cubic)?,
        &residue.magnitude().checked_ldexp(22)?,
    )
}

fn derivative(s: &C, complex: bool, p: u64, mode: RoundingMode) -> Result<C> {
    let base = work(s, p)?;
    refine(base, p, mode, |w| {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        let x = if complex {
            s.clone()
        } else {
            half_shift(s, 0, w)?
        };
        let cutoff = B::integer(1, w)
            .lo
            .checked_ldexp(-(w.div_ceil(2) as i64) - 16)?;
        if x.im.abs() <= cutoff {
            let k = x.re.neg().round_to_int().unwrap().to_u64().unwrap_or(0);
            let (r, exact) = x.re.add_ternary(&B::integer(k, w).lo, w, Nearest);
            if exact.is_eq() && r.abs().add(&x.im.abs(), w, Up) <= cutoff {
                if r.is_zero() && x.im.is_zero() {
                    return Err(Error::Domain);
                }
                return near_pole(k, &C::new(r, x.im), complex, w);
            }
        }
        let w = shift_work(s, w);
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        let (_, mut slope) = arch_pair(&x, 1, complex, w)?;
        if x.im.is_zero() {
            slope.1 = B::point(&s.im.round(w, Nearest));
        }
        Ok(slope)
    })
}

/// Componentwise correctly rounded derivative of Γℝ(s) = π^(−s/2) Γ(s/2).
/// Nonpositive even integers give [`Error::Domain`]. See
/// [`super::checked_gamma_r`] for the convention and limits.
pub fn checked_gamma_r_derivative(s: &C, p: u64, mode: RoundingMode) -> Result<C> {
    derivative(s, false, p, mode)
}

/// Componentwise correctly rounded derivative of Γℂ(s) = 2 (2π)^(−s) Γ(s).
/// Nonpositive integers give [`Error::Domain`]. See
/// [`super::checked_gamma_c`] for the convention and limits.
pub fn checked_gamma_c_derivative(s: &C, p: u64, mode: RoundingMode) -> Result<C> {
    derivative(s, true, p, mode)
}
