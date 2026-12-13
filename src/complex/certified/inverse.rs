//! Principal inverse functions with signed branch cuts.

use super::{B, C, Pair, increasing, signed};
use crate::{
    Error, Float, Result,
    RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up},
};

// atan2(y,x) for fixed y >= 0. Decreasing in x on the upper half plane.
fn argument(y: &Float, x: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: y.checked_atan2(&x.hi, w, Down)?,
        hi: y.checked_atan2(&x.lo, w, Up)?,
    })
}

enum Inverse {
    Asin,
    Acos,
    Acosh,
}

fn elliptic(x: &Float, y: &Float, w: u64, kind: Inverse) -> Result<Pair> {
    // A = (hypot(X+1,Y) + hypot(X−1,Y))/2, X = |x|, Y = |y|.
    // Rationalize hypot(t,Y) - t. The correction to max(X,1)
    // stays significant even when Y is far smaller than one ulp.
    let one = B::integer(1, w);
    let two = B::integer(2, w);
    let ax = x.abs().round(w, Nearest);
    let ay = y.abs().round(w, Nearest);
    let a = B::point(&ax);
    let b = B::point(&ay);
    let plus = a.add(&one);
    let diff = if ax > one.lo {
        a.sub(&one)
    } else if ax < one.lo {
        one.sub(&a)
    } else {
        B::integer(0, w)
    };
    let excess = if y.is_zero() {
        B::integer(0, w)
    } else {
        let square = b.mul(&b)?;
        let term = |t: &B| {
            let r = increasing(t, |v, m| v.checked_hypot(&ay, w, m))?;
            square.div(&r.add(t))
        };
        term(&plus)?.add(&term(&diff)?).div(&two)?
    };
    // u = A - 1, v = A - X. Both are nonnegative sums.
    let (u, v) = if ax >= one.lo {
        (diff.add(&excess), excess)
    } else {
        (excess.clone(), diff.add(&excess))
    };
    let s = increasing(&v.mul(&plus.add(&u))?, |v, m| v.checked_sqrt(w, m))?;
    // acosh(A) = log1p(u + sqrt(u(u+2))).
    let r = increasing(&u.mul(&u.add(&two))?, |v, m| v.checked_sqrt(w, m))?;
    let h = increasing(&u.add(&r), |v, m| v.checked_log1p(w, m))?;
    if matches!(kind, Inverse::Asin) {
        let re = signed(argument(&ax, &s, w)?, x.is_sign_negative());
        return Ok((re, signed(h, y.is_sign_negative())));
    }
    let angle = if x.is_sign_negative() {
        B {
            lo: s.hi.checked_atan2(x, w, Down)?,
            hi: s.lo.checked_atan2(x, w, Up)?,
        }
    } else {
        increasing(&s, |v, m| v.checked_atan2(x, w, m))?
    };
    if matches!(kind, Inverse::Acos) {
        Ok((angle, signed(h, !y.is_sign_negative())))
    } else {
        Ok((h, signed(angle, y.is_sign_negative())))
    }
}

pub(super) fn asin(z: &C, w: u64) -> Result<Pair> {
    elliptic(&z.re, &z.im, w, Inverse::Asin)
}
pub(super) fn acos(z: &C, w: u64) -> Result<Pair> {
    elliptic(&z.re, &z.im, w, Inverse::Acos)
}
pub(super) fn acosh(z: &C, w: u64) -> Result<Pair> {
    elliptic(&z.re, &z.im, w, Inverse::Acosh)
}
pub(super) fn asinh(z: &C, w: u64) -> Result<Pair> {
    let (a, b) = elliptic(&z.im, &z.re, w, Inverse::Asin)?;
    Ok((b, a))
}

fn tangent(x: &Float, y: &Float, w: u64) -> Result<Pair> {
    // atan(x+iy) = atan2(2x,1−x²−y²)/2 + i log(1+4y/(x²+(1−y)²))/4
    // in the first quadrant. Reflect to avoid subtracting nearly equal logs.
    let xmag = B::point(&x.abs().round(w, Nearest));
    let ymag = B::point(&y.abs().round(w, Nearest));
    let one = B::integer(1, w);
    if x.is_zero() && ymag.lo == one.lo {
        return Err(Error::Domain);
    }
    let two = B::integer(2, w);
    let four = B::integer(4, w);
    let xx = xmag.mul(&xmag)?;
    let a = one.sub(&xx).sub(&ymag.mul(&ymag)?);
    let real = argument(&xmag.mul(&two)?.lo, &a, w)?.div(&two)?;
    let delta = one.sub(&ymag);
    let denom = xx.add(&delta.mul(&delta)?);
    let residual = ymag.mul(&four)?.div(&denom)?;
    let imag = increasing(&residual, |v, m| v.checked_log1p(w, m))?.div(&four)?;
    Ok((
        signed(real, x.is_sign_negative()),
        signed(imag, y.is_sign_negative()),
    ))
}

pub(super) fn atan(z: &C, w: u64) -> Result<Pair> {
    tangent(&z.re, &z.im, w)
}
pub(super) fn atanh(z: &C, w: u64) -> Result<Pair> {
    let (a, b) = tangent(&z.im, &z.re, w)?;
    Ok((b, a))
}
