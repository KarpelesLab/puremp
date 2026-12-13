//! Private enclosures for the `float` feature. Arithmetical operations
//! enclose the exact result at a common precision. Products and quotients
//! propagate exponent errors. All inputs must be finite.
use super::*;
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

#[derive(Clone)]
pub(crate) struct Bounds {
    pub(crate) lo: Float,
    pub(crate) hi: Float,
}

impl Bounds {
    pub(crate) fn point(x: &Float) -> Self {
        Self {
            lo: x.clone(),
            hi: x.clone(),
        }
    }

    pub(crate) fn integer(n: u64, w: u64) -> Self {
        debug_assert!(64 - n.leading_zeros() as u64 <= w);
        Self::point(&num(n, w))
    }

    pub(crate) fn at(mut f: impl FnMut(RoundingMode) -> Result<Float>) -> Result<Self> {
        Ok(Self {
            lo: f(Down)?,
            hi: f(Up)?,
        })
    }

    pub(crate) fn neg(&self) -> Self {
        Self {
            lo: self.hi.neg(),
            hi: self.lo.neg(),
        }
    }

    pub(crate) fn add(&self, b: &Self) -> Self {
        let w = self.lo.precision();
        Self {
            lo: self.lo.add(&b.lo, w, Down),
            hi: self.hi.add(&b.hi, w, Up),
        }
    }

    pub(crate) fn sub(&self, b: &Self) -> Self {
        let w = self.lo.precision();
        Self {
            lo: self.lo.sub(&b.hi, w, Down),
            hi: self.hi.sub(&b.lo, w, Up),
        }
    }

    pub(crate) fn mul(&self, b: &Self) -> Result<Self> {
        let w = self.lo.precision();
        if !b.lo.is_sign_negative() {
            let bl = if self.lo.is_sign_negative() {
                &b.hi
            } else {
                &b.lo
            };
            let bh = if self.hi.is_sign_negative() {
                &b.lo
            } else {
                &b.hi
            };
            return Ok(Self {
                lo: self.lo.checked_mul(bl, w, Down)?,
                hi: self.hi.checked_mul(bh, w, Up)?,
            });
        }
        if b.hi.is_sign_negative() {
            return Ok(self.mul(&b.neg())?.neg());
        }
        let mut result = self.mul(&Self::point(&b.lo))?;
        let other = self.mul(&Self::point(&b.hi))?;
        if result.lo > other.lo {
            result.lo = other.lo;
        }
        if result.hi < other.hi {
            result.hi = other.hi;
        }
        Ok(result)
    }

    // Divisors in these series are strictly positive.
    pub(crate) fn div(&self, b: &Self) -> Result<Self> {
        if b.lo.is_zero() || b.lo.is_sign_negative() {
            return Err(Error::Domain);
        }
        let w = self.lo.precision();
        let bl = if self.lo.is_sign_negative() {
            &b.lo
        } else {
            &b.hi
        };
        let bh = if self.hi.is_sign_negative() {
            &b.hi
        } else {
            &b.lo
        };
        Ok(Self {
            lo: self.lo.checked_div(bl, w, Down)?,
            hi: self.hi.checked_div(bh, w, Up)?,
        })
    }

    pub(crate) fn exp(&self) -> Result<Self> {
        let w = self.lo.precision();
        Ok(Self {
            lo: self.lo.checked_exp(w, Down)?,
            hi: self.hi.checked_exp(w, Up)?,
        })
    }

    pub(crate) fn widen(&self, r: &Float) -> Self {
        let w = self.lo.precision();
        Self {
            lo: self.lo.sub(r, w, Down),
            hi: self.hi.add(r, w, Up),
        }
    }

    pub(crate) fn magnitude(&self) -> Float {
        let a = self.lo.abs();
        let b = self.hi.abs();
        if a >= b { a } else { b }
    }
}

pub(crate) fn certify(
    w: u64,
    p: u64,
    mode: RoundingMode,
    mut f: impl FnMut(u64) -> Result<Option<Bounds>>,
) -> Result<Float> {
    for extra in [0, 64, 256, 1024, 4096] {
        let w = w + extra;
        if w > 1 << 24 {
            break;
        }
        if let Some(range) = f(w)? {
            debug_assert!(range.lo <= range.hi);
            let lo = range.lo.round(p, mode);
            let hi = range.hi.round(p, mode);
            if lo == hi && lo.is_sign_negative() == hi.is_sign_negative() {
                return Ok(lo);
            }
        }
    }
    Err(Error::ResourceLimit)
}
