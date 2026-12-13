//! Real polylogarithms of integral order. Series at zero and at one
//! overlap inside the unit interval. Duplication and inversion map the
//! negative axis into this region.
use super::*;
use crate::Rational;
use crate::special::bounds::{Bounds as B, certify};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

fn nonpositive(x: &Float, n: u64, p: u64, mode: RoundingMode) -> Result<Float> {
    // D=x d/dx takes Li_{−m} to Li_{−m−1}. Factoring x/(1−x)^(m+1)
    // leaves the Eulerian polynomial. Keep it rational to preserve ties.
    let mut c = alloc::vec![Int::ONE];
    for m in 2..=n {
        c.push(Int::ZERO);
        for j in (1..m as usize).rev() {
            c[j] = c[j]
                .mul_u64(j as u64 + 1)
                .add(&c[j - 1].mul_u64(m - j as u64));
        }
    }
    let x = x.to_rational().ok_or(Error::Domain)?;
    let mut value = Rational::from(0);
    for a in c.into_iter().rev() {
        value = value.mul(&x).add(&Rational::from(a));
    }
    let den = Rational::from(1).sub(&x).pow(n as i32 + 1);
    Ok(Float::from_rational(&value.mul(&x).div(&den), p, mode))
}

fn zeta(n: u64, w: u64) -> Result<B> {
    B::at(|dir| iflt(n as i64, 32).checked_zeta(w, dir))
}

fn at_minus_one(n: u64, w: u64) -> Result<B> {
    // Li_n(−1) = (2^(1−n)−1) ζ(n), n≥2.
    let x = B::point(&iflt(1, w).scale_pow2(1 - n as i64));
    x.sub(&B::integer(1, w)).mul(&zeta(n, w)?)
}

fn series(x: &B, n: u64, w: u64) -> Result<B> {
    let mut power = x.clone();
    let mut sum = x.clone();
    for k in 2..=4 * w + 32 {
        power = power.mul(x)?;
        let d = Int::from(k).pow(n);
        let term = power.div(&B::at(|dir| Ok(Float::from_int(&d, w, dir)))?)?;
        if term.magnitude() <= sum.hi.ulp() {
            // Every subsequent ratio has magnitude at most 3/4.
            let r = term.magnitude().checked_mul(&iflt(4, w), w, Up)?;
            return Ok(sum.widen(&r));
        }
        sum = sum.add(&term);
    }
    Err(Error::NoConvergence)
}

// Jonquière expansion for Li_n(exp(−u)), 0<u≤1. The pole at k=n−1
// combines with the gamma term to give H_{n−1}−ln u.
fn near_one(u: &B, n: u64, w: u64) -> Result<B> {
    if u.hi > iflt(1, w) {
        return Err(Error::ResourceLimit);
    }
    let m = w.div_ceil(5) + 1;
    let mut tangent = gamma::tangent_numbers(m).into_iter();
    let one = B::integer(1, w);
    let mut sum = B::integer(0, w);
    let mut weight = one.clone();
    for k in 0..n + 2 * m {
        let c = if k < n - 1 {
            zeta(n - k, w)?
        } else if k == n - 1 {
            let mut h = B::integer(0, w);
            for j in 1..n {
                h = h.add(&one.div(&B::integer(j, w))?);
            }
            h.sub(&B {
                lo: u.lo.checked_ln(w, Down)?,
                hi: u.hi.checked_ln(w, Up)?,
            })
        } else if k == n {
            one.div(&B::integer(2, w))?.neg()
        } else if (k - n) % 2 == 1 {
            let t = tangent.next().unwrap();
            let r = hurwitz::coefficient((k - n).div_ceil(2), t).neg();
            B::at(|dir| Ok(Float::from_rational(&r, w, dir)))?
        } else {
            B::integer(0, w)
        };
        sum = sum.add(&weight.mul(&c)?);
        weight = weight.mul(&u.neg())?.div(&B::integer(k + 1, w))?;
    }
    // For j=k−n≥2m, reflection gives |ζ(−j)| ≤ 4 j!/6^(j+1).
    // Summing the bound after division by k! costs < 6^(−2m) < 2^(−5m).
    Ok(sum.widen(&iflt(1, w).scale_pow2(-(5 * m as i64))))
}

fn positive_order(x: &Float, n: u64, w: u64) -> Result<B> {
    let a = x.abs();
    let one = B::integer(1, w);
    if a == one.lo {
        return at_minus_one(n, w);
    }
    let invert = a > one.lo;
    let z = if invert {
        one.div(&B::point(&a))?
    } else {
        B::point(&a)
    };
    let value = if z.hi <= Float::from_f64(0.75, w, Nearest) {
        series(&if x.is_sign_negative() { z.neg() } else { z }, n, w)?
    } else {
        let log = B::at(|dir| a.checked_ln(w, dir))?;
        let u = if invert { log } else { log.neg() };
        let primary = near_one(&u, n, w)?;
        if x.is_sign_negative() {
            let scale = B::point(&iflt(1, w).scale_pow2(1 - n as i64));
            near_one(&u.add(&u), n, w)?.mul(&scale)?.sub(&primary)
        } else {
            primary
        }
    };
    if !invert {
        return Ok(value);
    }
    // Li_n(−a) + (−1)^n Li_n(−1/a) is a polynomial in ln(a).
    // Differentiate in ln(a) to lower the order. At a=1 the even
    // orders give twice Li_n(−1), the odd ones vanish.
    let log = B::at(|dir| a.checked_ln(w, dir))?;
    let mut weight = one;
    let mut total = B::integer(0, w);
    for j in 0..n {
        if (n - j).is_multiple_of(2) {
            let t = weight.mul(&at_minus_one(n - j, w)?)?;
            total = total.add(&t.add(&t));
        }
        weight = weight.mul(&log)?.div(&B::integer(j + 1, w))?;
    }
    total = total.sub(&weight);
    Ok(if n.is_multiple_of(2) {
        total.sub(&value)
    } else {
        total.add(&value)
    })
}

impl Float {
    /// Correctly rounded real polylogarithm Liₙ(self) of integral order.
    /// For n > 0 the domain is finite x ≤ 1, excluding x=1 for n=1.
    /// Nonpositive orders use the rational continuation for x ≠ 1.
    ///
    /// Outside this domain returns [`Error::Domain`]. Order magnitudes
    /// above 256, precisions above 16,384 bits, extreme exponents, large
    /// exact intermediates and unresolved rounds can give [`Error::ResourceLimit`].
    pub fn checked_polylog(&self, n: i64, p: u64, mode: RoundingMode) -> Result<Float> {
        let one = iflt(1, 1);
        if !self.is_finite() || (self == &one && n <= 1) || (self > &one && n > 0) {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        let base = p.max(self.precision());
        if base > 16384 || n.unsigned_abs() > 256 {
            return Err(Error::ResourceLimit);
        }
        if self.is_zero() {
            return Ok(self.round(p, mode));
        }
        if top(self).abs() > 65536 {
            return Err(Error::ResourceLimit);
        }
        if n <= 0 {
            if (n.unsigned_abs() + 1) * (base + top(self).unsigned_abs() as u64) > 262144 {
                return Err(Error::ResourceLimit);
            }
            return nonpositive(self, n.unsigned_abs(), p, mode);
        }
        if n == 1 {
            let reverse = match mode {
                Up => Down,
                Down => Up,
                other => other,
            };
            return Ok(self.neg().checked_log1p(p, reverse)?.neg());
        }
        if self == &one {
            return iflt(n, 32).checked_zeta(p, mode);
        }
        certify(base + 48, p, mode, |w| {
            Ok(Some(positive_order(&self.round(w, Nearest), n as u64, w)?))
        })
    }
}
