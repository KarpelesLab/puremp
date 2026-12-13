//! Legendre integrals with parameter m = k². Carlson duplication and
//! reductions follow DLMF §§19.25–19.26. Jacobi duplication uses §22.8.
//! All operations enclose the true values. The number of steps controls
//! tightness only, and endpoint agreement determines successful rounding.
use super::bounds::{Bounds as B, certify};
use super::*;
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

fn sqrt(x: &B) -> Result<B> {
    let w = x.lo.precision();
    Ok(B {
        lo: x.lo.checked_sqrt(w, Down)?,
        hi: x.hi.checked_sqrt(w, Up)?,
    })
}

fn span(x: &B, y: &B) -> B {
    B {
        lo: if x.lo < y.lo {
            x.lo.clone()
        } else {
            y.lo.clone()
        },
        hi: if x.hi > y.hi {
            x.hi.clone()
        } else {
            y.hi.clone()
        },
    }
}

// R_C(x,y) = R_F(x,y,y) is decreasing in both positive arguments.
// Evaluate at point endpoints so subtraction near x=y retains precision.
fn rc(x: &B, y: &B) -> Result<B> {
    let w = x.lo.precision();
    let one = B::integer(1, w);
    if x.lo <= y.hi && y.lo <= x.hi {
        return one.div(&sqrt(&span(x, y))?);
    }
    let at = |x: &Float, y: &Float| -> Result<B> {
        let (a, b) = if x < y { (y, x) } else { (x, y) };
        let d = B::point(a).sub(&B::point(b));
        let t = sqrt(&d.div(&B::point(b))?)?;
        let angle = if x < y {
            B {
                lo: t.lo.checked_atan(w, Down)?,
                hi: t.hi.checked_atan(w, Up)?,
            }
        } else {
            B {
                lo: t.lo.checked_asinh(w, Down)?,
                hi: t.hi.checked_asinh(w, Up)?,
            }
        };
        angle.div(&sqrt(&d)?)
    };
    Ok(B {
        lo: at(&x.hi, &y.hi)?.lo,
        hi: at(&x.lo, &y.lo)?.hi,
    })
}

// Evaluate RF(x,y,1) and optionally RJ(x,y,1,p)/3. RD is the special
// case p=1. In each step RF is invariant, RJ gets a factor 1/4, and
// all differences between arguments shrink by exactly 1/4.
fn carlson(mut x: B, mut y: B, mut pole: Option<B>, rd: bool) -> Result<(B, B)> {
    let w = x.lo.precision();
    let one = B::integer(1, w);
    let quarter = B::point(&Float::from_f64(0.25, w, Nearest));
    let mut z = one.clone();
    let mut weight = one.clone();
    let mut sum = B::integer(0, w);
    for _ in 0..w.div_ceil(2) + 8 {
        let (u, v, t) = (sqrt(&x)?, sqrt(&y)?, sqrt(&z)?);
        let uv = u.mul(&v)?;
        let lambda = uv.add(&t.mul(&u.add(&v))?);
        if let Some(p) = &mut pole {
            let next = p.add(&lambda);
            let correction = if rd {
                one.div(&t.mul(&next)?)?
            } else {
                let alpha = p.mul(&u.add(&v).add(&t))?.add(&uv.mul(&t)?);
                rc(&alpha.mul(&alpha)?, &p.mul(&next.mul(&next)?)?)?
            };
            sum = sum.add(&weight.mul(&correction)?);
            weight = weight.mul(&quarter)?;
            *p = next.mul(&quarter)?;
        }
        x = x.add(&lambda).mul(&quarter)?;
        y = y.add(&lambda).mul(&quarter)?;
        z = z.add(&lambda).mul(&quarter)?;
    }
    // Each integral decreases in every argument. On the diagonal
    // RF(a,a,a) = a^(-1/2), RJ(a,a,a,a) = a^(-3/2).
    let all = span(&x, &span(&y, &z));
    let rf = one.div(&sqrt(&all)?)?;
    if let Some(p) = pole {
        let all = span(&all, &p);
        let rj = weight.div(&all.mul(&sqrt(&all)?)?)?;
        sum = sum.add(&rj.div(&B::integer(3, w))?);
    }
    Ok((rf, sum))
}

#[derive(Clone, Copy)]
enum Kind<'a> {
    First,
    Second,
    Third(&'a Float),
}

// The amplitude is reduced to its absolute principal value by using
// |sin φ| and |cos φ|, without subtracting a large multiple of π.
fn principal(m: &Float, phi: Option<&Float>, kind: Kind<'_>, w: u64) -> Result<B> {
    let one = B::integer(1, w);
    let (s, c2, neg) = match phi {
        None => (one.clone(), B::integer(0, w), false),
        Some(a) => {
            let lo = a.checked_sin_cos(w, Down)?;
            let hi = a.checked_sin_cos(w, Up)?;
            let neg = lo.0.is_sign_negative() != lo.1.is_sign_negative();
            let sin = B { lo: lo.0, hi: hi.0 };
            let cos = B { lo: lo.1, hi: hi.1 };
            (
                if sin.lo.is_sign_negative() {
                    sin.neg()
                } else {
                    sin
                },
                cos.mul(&cos)?,
                neg,
            )
        }
    };
    if matches!(kind, Kind::Second) && m == &one.lo {
        return Ok(if neg { s.neg() } else { s });
    }
    let s2 = s.mul(&s)?;
    let complement = |k: &Float| -> Result<B> {
        let t = B::point(&k.round(w, Nearest));
        Ok(if k.is_sign_negative() {
            one.sub(&t.mul(&s2)?)
        } else {
            one.sub(&t).add(&t.mul(&c2)?)
        })
    };
    let pole = match kind {
        Kind::First => None,
        Kind::Second => Some(one.clone()),
        Kind::Third(n) => Some(complement(n)?),
    };
    let y = complement(m)?;
    let (f, j) = carlson(c2, y, pole, matches!(kind, Kind::Second))?;
    let result = match kind {
        Kind::First => f,
        Kind::Second => f.sub(&s2.mul(&j)?.mul(&B::point(m))?),
        Kind::Third(n) => f.add(&s2.mul(&j)?.mul(&B::point(n))?),
    }
    .mul(&s)?;
    Ok(if neg { result.neg() } else { result })
}

fn integral(
    m: &Float,
    phi: Option<&Float>,
    mut kind: Kind<'_>,
    p: u64,
    mode: RoundingMode,
) -> Result<Float> {
    let mut base = work(p, &[], m)?;
    let one = num(1, 1);
    if m > &one {
        return Err(Error::Domain);
    }
    if let Kind::Third(n) = kind {
        base = base.max(work(p, &[], n)?);
        if n >= &one {
            return Err(Error::Domain);
        }
        if n.is_zero() {
            kind = Kind::First;
        }
    }
    let singular = m == &one && !matches!(kind, Kind::Second);
    if let Some(phi) = phi {
        base = base.max(work(p, &[], phi)?);
        if phi.is_zero() || (m.is_zero() && !matches!(kind, Kind::Third(_))) {
            return Ok(phi.round(p, mode));
        }
    } else if singular {
        return Err(Error::Domain);
    }
    certify(base, p, mode, |w| {
        let Some(phi) = phi else {
            return principal(m, None, kind, w).map(Some);
        };
        let pi = B::at(|dir| Float::checked_pi(w, dir))?;
        let q = B::point(&phi.round(w, Nearest)).div(&pi)?;
        let j = q.lo.round_to_int().unwrap();
        if j != q.hi.round_to_int().unwrap() {
            return Ok(None);
        }
        if singular && !j.is_zero() {
            return Err(Error::Domain);
        }
        let mut result = principal(m, Some(phi), kind, w)?;
        if !j.is_zero() {
            let periods = B::at(|d| Float::checked_from_int_exp(&j, 1, w, d))?;
            result = result.add(&periods.mul(&principal(m, None, kind, w)?)?);
        }
        Ok(Some(result))
    })
}

impl Float {
    /// Correctly rounded complete elliptic integral K(m), m = self < 1.
    /// The parameter m is the square of the modulus. See [`crate::special`]
    /// for input and resource limits.
    pub fn checked_elliptic_k(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        integral(self, None, Kind::First, p, mode)
    }
    /// Correctly rounded complete elliptic integral E(m), m = self ≤ 1.
    pub fn checked_elliptic_e(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        integral(self, None, Kind::Second, p, mode)
    }
    /// Correctly rounded complete elliptic integral Π(n|m).
    /// Both the characteristic n and parameter m = self must be below one.
    pub fn checked_elliptic_pi(&self, n: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        integral(self, None, Kind::Third(n), p, mode)
    }
    /// Correctly rounded incomplete elliptic integral F(φ|m) for m = self < 1
    /// and real amplitude φ in radians. For m = 1, |φ| must be below π/2.
    pub fn checked_elliptic_f(&self, phi: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        integral(self, Some(phi), Kind::First, p, mode)
    }
    /// Correctly rounded incomplete elliptic integral E(φ|m) with
    /// parameter m = self ≤ 1 and real amplitude φ in radians.
    pub fn checked_incomplete_elliptic_e(
        &self,
        phi: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        integral(self, Some(phi), Kind::Second, p, mode)
    }
    /// Correctly rounded incomplete elliptic integral Π(n;φ|m) with
    /// characteristic n < 1. See [`Float::checked_elliptic_f`] for the
    /// domain of the parameter m = self and amplitude φ in radians.
    pub fn checked_incomplete_elliptic_pi(
        &self,
        n: &Float,
        phi: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        integral(self, Some(phi), Kind::Third(n), p, mode)
    }
}
