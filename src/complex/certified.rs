//! Outward-rounded complex elementary functions. All real primitives enclose
//! their exact values in the working precision. Refine the two components
//! together until both lower and upper bounds round identically.

use super::Complex;
mod euler;
#[cfg(all(feature = "lfunctions", feature = "interval"))]
pub(crate) use {euler::HardyLine, power::phase_bounds};
mod inverse;
mod lambert;
mod power;
mod special;
use crate::{
    Error, Float, Result,
    RoundingMode::{self, Nearest, TowardNegative as Down, TowardPositive as Up},
};
use inverse::{acos, acosh, asin, asinh, atan, atanh};
#[cfg(feature = "lfunctions")]
pub(crate) use {
    euler::{LogDerivative, Progressions, digamma_bounds, exp_gamma, log_gamma, strict_final},
    power::exp_bounds,
    special::{finish, mul},
};

use crate::special::bounds::Bounds as B;
// This limit is a power of two. The interval proof supplies one
// derivative-bound row for every band up to and including this height.
pub(crate) const MAX_ZETA_HEIGHT: u32 = 65536;
pub(crate) fn zeta_height_limit() -> Float {
    Float::from_f64(f64::from(MAX_ZETA_HEIGHT), 1, Nearest)
}
#[cfg(feature = "interval")]
pub(crate) const HARDY_BANDS: usize = MAX_ZETA_HEIGHT.ilog2() as usize + 1;

#[cfg(feature = "interval")]
pub(crate) fn hardy_band(x: &Float) -> usize {
    x.exponent().map_or(0, |e| {
        (e + x.precision() as i64).clamp(0, HARDY_BANDS as i64 - 1) as usize
    })
}

type C = Complex<Float>;
type Pair = (B, B);

pub(crate) fn start(z: &C, p: u64) -> Result<u64> {
    if p == 0 || !z.re.is_finite() || !z.im.is_finite() {
        return Err(Error::Domain);
    }
    // Reserve headroom for shifts, squares, quotients and argument reduction.
    if [&z.re, &z.im]
        .iter()
        .any(|x| x.exponent().is_some_and(|e| e.unsigned_abs() > 1 << 56))
    {
        return Err(Error::ResourceLimit);
    }
    let w = p.max(z.re.precision()).max(z.im.precision());
    if w >= 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Ok(w + 32)
}

pub(crate) fn refine(
    w: u64,
    p: u64,
    mode: RoundingMode,
    compute: impl Fn(u64) -> Result<Pair>,
) -> Result<C> {
    refine_optional(w, p, mode, |w| compute(w).map(Some))
}

pub(crate) fn rounded(x: Pair, p: u64, mode: RoundingMode) -> Result<Option<C>> {
    // A rounded exponential can be at the edge of the exponent range.
    // Multiplication by one provides a fallible final rounding.
    let one = Float::from_f64(1., 1, Nearest);
    let agree = |x: B| -> Result<Option<Float>> {
        let lo = x.lo.checked_mul(&one, p, mode)?;
        let hi = x.hi.checked_mul(&one, p, mode)?;
        Ok((lo == hi && lo.is_sign_negative() == hi.is_sign_negative()).then_some(lo))
    };
    Ok(match (agree(x.0)?, agree(x.1)?) {
        (Some(re), Some(im)) => Some(C::new(re, im)),
        _ => None,
    })
}

pub(crate) fn refine_optional(
    w: u64,
    p: u64,
    mode: RoundingMode,
    compute: impl Fn(u64) -> Result<Option<Pair>>,
) -> Result<C> {
    for extra in [0, 64, 256, 1024, 4096] {
        let w = w + extra;
        if w > 1 << 24 {
            break;
        }
        if let Some(pair) = compute(w)?
            && let Some(value) = rounded(pair, p, mode)?
        {
            return Ok(value);
        }
    }
    Err(Error::ResourceLimit)
}

fn signed(x: B, negative: bool) -> B {
    if negative { x.neg() } else { x }
}

// Monotonically increasing map of an enclosure.
fn increasing(x: &B, f: impl Fn(&Float, RoundingMode) -> Result<Float>) -> Result<B> {
    Ok(B {
        lo: f(&x.lo, Down)?,
        hi: f(&x.hi, Up)?,
    })
}

fn sin_cos(x: &Float, w: u64) -> Result<Pair> {
    let (s, c) = x.checked_sin_cos(w, Down)?;
    if x.is_zero() {
        return Ok((B::point(&s), B::point(&c)));
    }
    // At one argument the successor of the downward rounding
    // is an upper bound. This saves a second argument reduction.
    let enclose = |lo: Float| B {
        hi: lo.next_up(),
        lo,
    };
    Ok((enclose(s), enclose(c)))
}

fn exp(z: &C, w: u64) -> Result<Pair> {
    let exp = B::at(|m| z.re.checked_exp(w, m))?;
    let (s, c) = sin_cos(&z.im, w)?;
    Ok((exp.mul(&c)?, exp.mul(&s)?))
}

fn ln(z: &C, w: u64) -> Result<Pair> {
    let (mut x, mut y) = (z.re.abs(), z.im.abs());
    if x < y {
        core::mem::swap(&mut x, &mut y);
    }
    let log = if !y.is_zero()
        && x >= Float::from_f64(0.5, 1, Nearest)
        && x <= Float::from_f64(1.5, 2, Nearest)
    {
        // x²−1 is exact at this precision. Form the residual directly so
        // ln(1+i·2^-k) does not require 2k bits of working precision.
        let d = x.checked_fma(
            &x,
            &Float::from_f64(-1.0, 1, Nearest),
            2 * x.precision() + 2,
            Nearest,
        )?;
        B::at(|m| {
            y.checked_fma(&y, &d, w, m)?
                .checked_log1p(w, m)?
                .checked_div(&Float::from_f64(2., 1, Nearest), w, m)
        })?
    } else {
        B::at(|m| x.checked_hypot(&y, w, m)?.checked_ln(w, m))?
    };
    Ok((log, B::at(|m| z.im.checked_atan2(&z.re, w, m))?))
}

fn sqrt(z: &C, w: u64) -> Result<Pair> {
    let (x, y) = (z.re.abs(), z.im.abs());
    let two = B::integer(2, w);
    let (large, small) = if y.is_zero() {
        (B::at(|m| x.checked_sqrt(w, m))?, B::integer(0, w))
    } else {
        let norm = B::at(|m| x.checked_hypot(&y, w, m))?;
        let a = norm.add(&B::point(&x)).div(&two)?;
        let large = increasing(&a, |x, m| x.checked_sqrt(w, m))?;
        let small = B::point(&y.round(w, Nearest)).div(&large.mul(&two)?)?;
        (large, small)
    };
    let (re, im) = if z.re.is_sign_negative() {
        (small, large)
    } else {
        (large, small)
    };
    Ok((re, signed(im, z.im.is_sign_negative())))
}

#[derive(Clone, Copy, PartialEq)]
enum Trig {
    Sin,
    Cos,
    Tan,
    Cot,
}

fn trig(x: &Float, y: &Float, w: u64, kind: Trig) -> Result<Pair> {
    if kind == Trig::Tan {
        if y.is_zero() {
            return Ok((B::at(|m| x.checked_tan(w, m))?, B::point(y)));
        }
        if x.is_zero() {
            return Ok((B::point(x), B::at(|m| y.checked_tanh(w, m))?));
        }
    }
    let (s, c) = sin_cos(x, w)?;
    let sh = B::at(|m| y.checked_sinh(w, m))?;
    let ch = B::at(|m| y.checked_cosh(w, m))?;
    match kind {
        Trig::Sin => Ok((s.mul(&ch)?, c.mul(&sh)?)),
        Trig::Cos => Ok((c.mul(&ch)?, s.mul(&sh)?.neg())),
        Trig::Tan | Trig::Cot => {
            // The squared denominator is a sum, even near poles.
            let cot = kind == Trig::Cot;
            let t = if cot { &s } else { &c };
            let d = t.mul(t)?.add(&sh.mul(&sh)?);
            Ok((s.mul(&c)?.div(&d)?, signed(sh.mul(&ch)?.div(&d)?, cot)))
        }
    }
}

fn sin(z: &C, w: u64) -> Result<Pair> {
    trig(&z.re, &z.im, w, Trig::Sin)
}
fn cos(z: &C, w: u64) -> Result<Pair> {
    trig(&z.re, &z.im, w, Trig::Cos)
}
fn tan(z: &C, w: u64) -> Result<Pair> {
    trig(&z.re, &z.im, w, Trig::Tan)
}
fn cot(z: &C, w: u64) -> Result<Pair> {
    trig(&z.re, &z.im, w, Trig::Cot)
}
fn sinh(z: &C, w: u64) -> Result<Pair> {
    let (a, b) = trig(&z.im, &z.re, w, Trig::Sin)?;
    Ok((b, a))
}
fn cosh(z: &C, w: u64) -> Result<Pair> {
    let (a, b) = trig(&z.im, &z.re, w, Trig::Cos)?;
    Ok((a, b.neg()))
}
fn tanh(z: &C, w: u64) -> Result<Pair> {
    let (a, b) = trig(&z.im, &z.re, w, Trig::Tan)?;
    Ok((b, a))
}

macro_rules! checked {
    ($method:ident, $function:ident, $name:literal) => {
        #[doc = concat!("Correctly rounded complex ", $name, ".")]
        ///
        /// Uses outward-rounded real enclosures. Each component rounds once
        /// to `precision` bits under `mode`. See [`crate::complex`] for
        /// branch conventions, input restrictions and precision limits.
        pub fn $method(&self, precision: u64, mode: RoundingMode) -> Result<Self> {
            refine(start(self, precision)?, precision, mode, |w| {
                $function(self, w)
            })
        }
    };
}

impl C {
    checked!(checked_asin, asin, "principal inverse sine");
    checked!(checked_acos, acos, "principal inverse cosine");
    checked!(checked_atan, atan, "principal inverse tangent");
    checked!(checked_asinh, asinh, "principal inverse hyperbolic sine");
    checked!(checked_acosh, acosh, "principal inverse hyperbolic cosine");
    checked!(checked_atanh, atanh, "principal inverse hyperbolic tangent");
    checked!(checked_exp, exp, "exponential");
    checked!(checked_ln, ln, "principal natural logarithm");
    checked!(checked_sqrt, sqrt, "principal square root");
    checked!(checked_sin, sin, "sine");
    checked!(checked_cos, cos, "cosine");
    checked!(checked_tan, tan, "tangent");
    checked!(checked_cot, cot, "cotangent");
    checked!(checked_sinh, sinh, "hyperbolic sine");
    checked!(checked_cosh, cosh, "hyperbolic cosine");
    checked!(checked_tanh, tanh, "hyperbolic tangent");
}
