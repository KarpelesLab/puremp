//! Entire complex functions with componentwise geometric remainder bounds.
use super::{B, C, Pair, refine, start};
use crate::{Error, Float, Int, Result, RoundingMode};
use RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up};

#[derive(Clone, Copy)]
enum Kind {
    Erf,
    Erfc,
    Erfi,
    Dawson,
    J,
    I,
}
use Kind::*;

fn reversed(mode: RoundingMode) -> RoundingMode {
    match mode {
        Up => Down,
        Down => Up,
        _ => mode,
    }
}

pub(super) fn mul((a, b): &Pair, (c, d): &Pair) -> Result<Pair> {
    Ok((a.mul(c)?.sub(&b.mul(d)?), a.mul(d)?.add(&b.mul(c)?)))
}

pub(super) fn div((a, b): Pair, d: &B) -> Result<Pair> {
    Ok((a.div(d)?, b.div(d)?))
}

// When an exact leading component lies on a rounding boundary, a
// nonzero correction inside a single working-precision gap places the
// answer strictly on one side. Only use this observation at final rounding.
pub(super) fn finish(lead: &B, delta: &B) -> Result<B> {
    if lead.lo == lead.hi
        && !lead.lo.is_zero()
        && delta.magnitude() < lead.lo.ulp().checked_ldexp(-1)?
    {
        let exact = lead.lo.round(lead.lo.precision() + 1, Nearest);
        if delta.lo > Float::zero(1) {
            return Ok(B::point(&exact.next_up()));
        }
        if delta.hi < Float::zero(1) {
            return Ok(B::point(&exact.next_down()));
        }
    }
    Ok(lead.add(delta))
}

fn series(z: &C, n: u64, w: u64, kind: Kind) -> Result<Pair> {
    let one = B::integer(1, w);
    let zero = B::integer(0, w);
    let two = B::integer(2, w);
    let z = (
        B::point(&z.re.round(w, Nearest)),
        B::point(&z.im.round(w, Nearest)),
    );
    let bessel = matches!(kind, J | I);
    let mut lead = if bessel {
        (one.clone(), zero.clone())
    } else {
        z.clone()
    };
    // (z/2)^n / n! for J_n and I_n.
    for k in 1..=n {
        lead = div(mul(&lead, &z)?, &B::integer(2 * k, w))?;
    }
    let mut square = mul(&z, &z)?;
    if matches!(kind, Erf | Erfc | Dawson | J) {
        square = (square.0.neg(), square.1.neg());
    }
    let cross = square.1.magnitude();
    let norm = square.0.magnitude().checked_add(&cross, w, Up)?;
    let mut term = lead.clone();
    let mut sum = (zero.clone(), zero);
    for k in 1..=1 << 20 {
        let mut t = mul(&term, &square)?;
        // All subsequent complex multipliers are square times a
        // positive real number bounded by the reciprocal of scale.
        let scale = if bessel { 4 * k * (n + k) } else { k };
        let bound = B::integer(scale, w);
        term = match kind {
            Erf | Erfi | Erfc => {
                let factor = B::integer(2 * k - 1, w).div(&B::integer(k * (2 * k + 1), w))?;
                (t.0.mul(&factor)?, t.1.mul(&factor)?)
            }
            Dawson => {
                t = (t.0.add(&t.0), t.1.add(&t.1));
                div(t, &B::integer(2 * k + 1, w))?
            }
            J | I => div(t, &bound)?,
        };
        sum = (sum.0.add(&term.0), sum.1.add(&term.1));
        if k < 2 || norm.checked_ldexp(1)? > bound.lo {
            continue;
        }
        let re = term.0.magnitude();
        let im = term.1.magnitude();
        let re_ulp = lead.0.add(&sum.0).magnitude().ulp();
        let im_ulp = lead.1.add(&sum.1).magnitude().ulp();
        if re > re_ulp || im > im_ulp {
            continue;
        }
        // Let M=max(|Re T_k|,|Im T_k|), rho=norm/scale ≤ 1/2,
        // beta=cross/scale. At the next index each absolute component
        // E is bounded by rho E + beta M, and M shrinks by rho.
        // Summing the geometric bounds for subsequent terms gives
        // E rho/(1-rho) + beta M/(1-rho)^2 ≤ 2 rho E + 4 beta M.
        let largest = if re > im { &re } else { &im };
        let mixed = cross.checked_mul(largest, w, Up)?.checked_ldexp(2)?;
        let radius = |v: &Float| {
            norm.checked_mul(v, w, Up)?
                .checked_ldexp(1)?
                .checked_add(&mixed, w, Up)?
                .checked_div(&bound.lo, w, Up)
        };
        let (r, s) = (radius(&re)?, radius(&im)?);
        if r > re_ulp || s > im_ulp {
            continue;
        }
        let (a, b) = (sum.0.widen(&r), sum.1.widen(&s));
        if matches!(kind, J | I | Dawson) {
            return Ok((finish(&lead.0, &a)?, finish(&lead.1, &b)?));
        }
        let root = B::at(|m| Float::checked_pi(w, m)?.checked_sqrt(w, m))?;
        let scale = two.div(&root)?;
        let real = lead.0.add(&a).mul(&scale)?;
        let imag = lead.1.add(&b).mul(&scale)?;
        return if matches!(kind, Erfc) {
            Ok((finish(&one, &real.neg())?, imag.neg()))
        } else {
            Ok((real, imag))
        };
    }
    Err(Error::NoConvergence)
}

// D(iy) = i (√π/2) exp(y²) erf(y). At tiny y the leading term
// is exactly y and the correction has the same sign as y.
fn imaginary_dawson(y: &Float, w: u64) -> Result<B> {
    let square = B::at(|r| y.checked_mul(y, w, r))?;
    if square.hi < Float::from_int_exp(&Int::ONE, -(w as i64) - 4, w, Nearest) {
        let lead = y.round(w + 1, Nearest);
        return Ok(B::point(&if y.is_sign_negative() {
            lead.next_down()
        } else {
            lead.next_up()
        }));
    }
    let root = B::at(|r| Float::checked_pi(w, r)?.checked_sqrt(w, r))?;
    root.mul(&square.exp()?)?
        .mul(&B::at(|r| y.checked_erf(w, r))?)?
        .div(&B::integer(2, w))
}

fn evaluate(z: &C, kind: Kind, n: i64, p: u64, mode: RoundingMode) -> Result<C> {
    let base = start(z, p)?.max(48);
    let order = n.unsigned_abs();
    let bessel = matches!(kind, J | I);
    if order > 65536
        || [&z.re, &z.im].iter().any(|v| {
            v.exponent()
                .is_some_and(|e| (i128::from(e) + i128::from(v.precision()) - 1).abs() > 65536)
        })
    {
        return Err(Error::ResourceLimit);
    }
    if z.im.is_zero() {
        let x = &z.re;
        let value = match kind {
            Erf => x.checked_erf(p, mode),
            Erfc => x.checked_erfc(p, mode),
            Erfi => x.checked_erfi(p, mode),
            Dawson => x.checked_dawson(p, mode),
            J => x.checked_bessel_j(n, p, mode),
            I => x.checked_bessel_i(n, p, mode),
        }?;
        let zero = z.im.checked_round(p, mode)?;
        return Ok(C::new(
            value,
            if matches!(kind, Erfc) {
                zero.neg()
            } else {
                zero
            },
        ));
    }
    if z.re.is_zero() {
        let y = &z.im;
        let zero = z.re.checked_round(p, mode)?;
        return Ok(match kind {
            Erf => C::new(zero, y.checked_erfi(p, mode)?),
            Erfc => C::new(
                Float::from_f64(1., p, Nearest),
                y.checked_erfi(p, reversed(mode))?.neg(),
            ),
            Erfi => C::new(zero, y.checked_erf(p, mode)?),
            Dawson => refine(base, p, mode, |w| {
                Ok((B::point(&zero), imaginary_dawson(y, w)?))
            })?,
            J | I => {
                let phase = n.rem_euclid(4);
                let r = if phase >= 2 { reversed(mode) } else { mode };
                let v = if matches!(kind, J) {
                    y.checked_bessel_i(n, p, r)?
                } else {
                    y.checked_bessel_j(n, p, r)?
                };
                let v = if phase >= 2 { v.neg() } else { v };
                if phase % 2 == 0 {
                    C::new(v, zero)
                } else {
                    C::new(zero, v)
                }
            }
        });
    }
    // Estimate cancellation before evaluation. Only the independent
    // endpoint comparisons in refine decide whether rounding succeeded.
    let norm = z.re.abs().checked_add(&z.im.abs(), 64, Up)?;
    if norm > Float::from_f64(if bessel { 4096. } else { 32. }, 64, Nearest) {
        return Err(Error::ResourceLimit);
    }
    let size = norm.trunc().unwrap().to_u64().unwrap() + 1;
    let guard = if bessel { 2 * size } else { 4 * size * size };
    refine(base + guard, p, mode, |w| {
        let (a, b) = series(z, order, w, kind)?;
        Ok(if n < 0 && n % 2 != 0 && matches!(kind, J) {
            (a.neg(), b.neg())
        } else {
            (a, b)
        })
    })
}

impl C {
    /// Correctly rounded complex error function. For non-axis inputs
    /// |Re z| + |Im z| must be at most 32. The power series has a
    /// budget of 2²⁰ terms. Both components use independent rigorous
    /// enclosures. See [`crate::complex`] for the general limits.
    pub fn checked_erf(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        evaluate(self, Erf, 0, p, mode)
    }
    /// Correctly rounded complementary error function 1−erf(z).
    /// See [`Self::checked_erf`] for input limits.
    pub fn checked_erfc(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        evaluate(self, Erfc, 0, p, mode)
    }
    /// Correctly rounded imaginary error function −i erf(iz).
    /// See [`Self::checked_erf`] for input limits.
    pub fn checked_erfi(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        evaluate(self, Erfi, 0, p, mode)
    }
    /// Correctly rounded complex Dawson integral exp(−z²) ∫₀ᶻ exp(t²) dt.
    /// See [`Self::checked_erf`] for input limits.
    pub fn checked_dawson(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        evaluate(self, Dawson, 0, p, mode)
    }
    /// Correctly rounded Bessel Jₙ(z). Supports |n| ≤ 65536.
    /// Away from the axes, |Re z| + |Im z| must be at most 4096.
    /// Axis values use [`Float::checked_bessel_j`] or [`Float::checked_bessel_i`].
    pub fn checked_bessel_j(&self, n: i64, p: u64, mode: RoundingMode) -> Result<Self> {
        evaluate(self, J, n, p, mode)
    }
    /// Correctly rounded modified Bessel Iₙ(z).
    /// See [`Self::checked_bessel_j`] for input limits.
    pub fn checked_bessel_i(&self, n: i64, p: u64, mode: RoundingMode) -> Result<Self> {
        evaluate(self, I, n, p, mode)
    }
}
