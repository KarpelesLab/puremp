//! Taylor coefficients at 1 for arguments it and 1+it with tiny t.
//! Keep quadratic corrections separate from dyadic limits through
//! final rounding. Differentiate the regular part analytically.
use super::{
    B, C, Error, Float, Nearest, QuadraticZeta, Result, Up, on_axis, one, primitive_slope,
};
use crate::{Int, Rational, complex::certified::finish};

type Pair = (B, B);
type Series = [B; 4];

fn tiny(field: &QuadraticZeta, t: &Float, w: u64) -> Result<bool> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    // Fall back to the ordinary progression sum if a full period of
    // cubic Taylor expansions would exceed the progression budget.
    Ok(!t.is_zero()
        && t.abs() <= one().checked_ldexp(-(w.div_ceil(2) as i64) - 32)?
        && field.character().modulus() as u64 <= (1 << 19) / ((w + 3).div_ceil(6) + 12))
}

fn product(x: &Series, y: &Series) -> Result<Series> {
    let mut z = core::array::from_fn(|_| B::integer(0, x[0].lo.precision()));
    for (j, term) in z.iter_mut().enumerate() {
        for k in 0..=j {
            *term = term.add(&x[k].mul(&y[j - k])?);
        }
    }
    Ok(z)
}

// ζ(1+z,a)−1/z through z³ from the signed generalized Stieltjes constants.
fn regular(a: &Rational, w: u64) -> Result<Series> {
    let c = Float::stieltjes_bounds(a, 3, w)?;
    Ok([
        c[0].clone(),
        c[1].neg(),
        c[2].div(&B::integer(2, w))?,
        c[3].neg().div(&B::integer(6, w))?,
    ])
}

struct Expansion {
    // H(z) = z ζ_K(1+z), analytic in a neighborhood of 0.
    h: Series,
    gamma: B,
    log_q: B,
}

// The poles of the Hurwitz functions cancel in a full period.
// Form H = (z ζ(1+z)) exp(−z ln q) Σ χ(a) ζ_reg(1+z,a/q)/q.
fn expand(field: &QuadraticZeta, w: u64) -> Result<Expansion> {
    let chi = field.character();
    let q = chi.modulus();
    let size = B::integer(q as u64, w);
    let log_q = B::at(|r| size.lo.checked_ln(w, r))?;
    let mut sum = core::array::from_fn(|_| B::integer(0, w));
    for j in 1..q {
        let sign = chi.real_value(j)?;
        if sign == 0 {
            continue;
        }
        let a = Rational::new(Int::from(j as i64), Int::from(q as i64));
        for (x, y) in sum.iter_mut().zip(regular(&a, w)?) {
            *x = if sign > 0 { x.add(&y) } else { x.sub(&y) };
        }
    }
    for x in &mut sum {
        *x = x.div(&size)?;
    }
    let [gamma, b, c, _] = regular(&Rational::ONE, w)?;
    let zeta = [B::integer(1, w), gamma.clone(), b, c];
    let square = log_q.mul(&log_q)?;
    let exponential = [
        B::integer(1, w),
        log_q.neg(),
        square.div(&B::integer(2, w))?,
        square.mul(&log_q)?.neg().div(&B::integer(6, w))?,
    ];
    let h = product(&product(&zeta, &exponential)?, &sum)?;
    Ok(Expansion { h, gamma, log_q })
}

// V(z) = z Λ_K(1+z). For the archimedean multiplier A = Λ_K/ζ_K,
// α and β are the first two derivatives of log A at 1.
struct Completion {
    v0: B,
    v1: B,
    v2: B,
    alpha: B,
    beta: B,
}

fn log_twopi(w: u64) -> Result<B> {
    B::at(|r| Float::checked_pi(w, r)?.checked_ldexp(1)?.checked_ln(w, r))
}

fn completion(field: &QuadraticZeta, w: u64) -> Result<Completion> {
    let chi = field.character();
    debug_assert_eq!(chi.parity(), 1);
    let Expansion { h, gamma, log_q } = expand(field, w)?;
    let q = B::integer(chi.modulus() as u64, w);
    let two = B::integer(2, w);
    let pi = B::at(|r| Float::checked_pi(w, r))?;
    let log = log_twopi(w)?;
    let scale = B::at(|r| q.lo.checked_sqrt(w, r))?.div(&pi)?;
    let alpha = log_q.div(&two)?.sub(&gamma).sub(&log);
    let beta = pi.mul(&pi)?.div(&B::integer(6, w))?;
    let exact = chi.l_at_nonpositive(0)?;
    let v0 = B::at(|r| Ok(Float::from_rational(&exact, w, r)))?;
    let slope = scale.mul(&h[1])?;
    let v1 = slope.add(&v0.mul(&alpha)?);
    let v2 = scale
        .mul(&h[2])?
        .add(&slope.mul(&alpha)?)
        .add(&v0.mul(&alpha.mul(&alpha)?.add(&beta))?.div(&two)?);
    Ok(Completion {
        v0,
        v1,
        v2,
        alpha,
        beta,
    })
}

// On |z|=1/2, partial summation gives |z ζ(1+z)| ≤ 3 and
// |L(1+z,χ)| ≤ 3q. Both signatures satisfy |A(1+z)| ≤ 25 q^(3/4)
// by Euler's integral for Γ. Hence H, V and ξ_K(1+z) are bounded
// by 2^40. This bound also holds for ζ_K(z) since |ζ(z)| < 3
// and |ζ(z,a/q)| ≤ √q+8 after removing the first term and using
// one Euler–Maclaurin correction at 1+a/q. Here q ≤ 65536.
//
// Each nth coefficient is therefore at most 2^(40+n). At z=it,
// real and imaginary parts use alternate terms. For |t|≤1/4,
// summing the geometric tails gives error ≤ E |t|^k after keeping
// the term of degree k, for k = 0,1,2 in the expansions below.
// E includes the factor n−1 from differentiating H(z)/z.
fn error(t: &B, w: u64) -> Result<Float> {
    let a = t.magnitude();
    a.checked_mul(&a, w, Up)?.checked_ldexp(50)
}

// Evaluate an analytic series c₀+c₁z+c₂z²+… at z=it.
fn analytic(t: &B, c0: B, c1: B, c2: B, w: u64) -> Result<Pair> {
    let e = error(t, w)?;
    let square = t.mul(t)?;
    let re = c2.neg().widen(&e).mul(&square)?;
    Ok((finish(&c0, &re)?, c1.widen(&e).mul(t)?))
}

pub(super) fn ordinary(
    field: &QuadraticZeta,
    s: &C,
    derivative: bool,
    w: u64,
) -> Result<Option<Pair>> {
    let at_center = if derivative {
        s.re == one()
    } else {
        s.re.is_zero()
    };
    if !at_center || !tiny(field, &s.im, w)? {
        return Ok(None);
    }
    let t = B::point(&s.im.round(w, Nearest));
    let two = B::integer(2, w);
    if derivative {
        let h = expand(field, w)?.h;
        let e = error(&t, w)?;
        let lead = h[0].div(&t.mul(&t)?)?;
        let re = finish(&lead, &h[2].widen(&e))?;
        let im = h[3].mul(&two)?.widen(&e).mul(&t)?;
        return Ok(Some((re, im)));
    }
    // By reflection ζ_K(s) = −V(−s)/(s A(s)). For D>0 the extra
    // zero means only the first derivative of L is needed. Expanding
    // s² A(s) at 0 gives c₁=−√q L(1)/4 and
    // c₂=√q (L′(1) + L(1)(ln q − γ − 2 ln(2π)))/4.
    let chi = field.character();
    if chi.parity() == 0 {
        let q = B::integer(chi.modulus() as u64, w);
        let scale = B::at(|r| q.lo.checked_sqrt(w, r)?.checked_ldexp(-2))?;
        let log = log_twopi(w)?;
        let factor = B::at(|r| q.lo.checked_ln(w, r))?
            .sub(&B::at(|r| Float::checked_euler_gamma(w, r))?)
            .sub(&log.add(&log));
        let residue = field.residue(w)?;
        let slope = primitive_slope(chi, &on_axis(&one()), w)?.0;
        let c1 = scale.mul(&residue)?.neg();
        let c2 = scale.mul(&slope.add(&residue.mul(&factor)?))?;
        return analytic(&t, B::integer(0, w), c1, c2, w).map(Some);
    }
    // For D<0 use s A(s) = 2 A(1+s)/A(1).
    let Completion {
        v0,
        v1,
        v2,
        alpha,
        beta,
    } = completion(field, w)?;
    let c0 = v0.neg().div(&two)?;
    let c1 = v1.add(&v0.mul(&alpha)?).div(&two)?;
    let c2 = v2
        .add(&v1.mul(&alpha)?)
        .add(&v0.mul(&alpha.mul(&alpha)?.sub(&beta))?.div(&two)?)
        .neg()
        .div(&two)?;
    analytic(&t, c0, c1, c2, w).map(Some)
}

pub(super) fn completed(field: &QuadraticZeta, s: &C, xi: bool, w: u64) -> Result<Option<Pair>> {
    // Only imaginary quadratic fields have rational completed
    // residues. For real fields the direct product stays well scaled
    // and avoids an unnecessary cubic expansion at every residue.
    if field.character().parity() == 0
        || !(s.re.is_zero() || s.re == one())
        || !tiny(field, &s.im, w)?
    {
        return Ok(None);
    }
    let Completion { v0, v1, v2, .. } = completion(field, w)?;
    let t = B::point(&s.im.round(w, Nearest));
    let t = if s.re.is_zero() { t.neg() } else { t };
    if xi {
        // ξ_K(1+z) = (1+z)V(z)/2.
        let two = B::integer(2, w);
        return analytic(
            &t,
            v0.div(&two)?,
            v1.add(&v0).div(&two)?,
            v2.add(&v1).div(&two)?,
            w,
        )
        .map(Some);
    }
    let e = error(&t, w)?;
    let pole = v0.div(&B::point(&t.magnitude()))?;
    let lead = if t.lo.is_sign_negative() {
        pole
    } else {
        pole.neg()
    };
    Ok(Some((v1.widen(&e), finish(&lead, &v2.widen(&e).mul(&t)?)?)))
}
