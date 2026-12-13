//! Real Airy functions. Two independent series follow from y″=xy.
//! Their first terms are 1 and x, so the values at 0 and derivatives
//! at 0 determine the required linear combination.
use super::bounds::{Bounds as B, certify};
use super::*;
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

// Return 3^(−a) / Γ(a), a = k/3 for k = 1,2. Both functions in
// the quotient decrease on [1/4,1]. For gamma, log-convexity and
// ψ(1)=−γ < 0 imply ψ(x)<0 throughout that interval.
fn initial(k: u64, w: u64) -> Result<B> {
    let three = num(3, w);
    let a = B::integer(k, w).div(&B::point(&three))?;
    let power = B {
        lo: three.checked_pow(&a.hi.neg(), w, Down)?,
        hi: three.checked_pow(&a.lo.neg(), w, Up)?,
    };
    power.div(&B {
        lo: a.hi.checked_gamma(w, Down)?,
        hi: a.lo.checked_gamma(w, Up)?,
    })
}

fn basis(z: &B, odd: bool) -> Result<B> {
    let w = z.lo.precision();
    let mut t = B::integer(1, w);
    let mut sum = t.clone();
    let eps = t.hi.ulp();
    let half = Float::from_f64(0.5, w, Nearest);
    for j in 1..=4 * w {
        let n = 3 * j;
        let ratio = z.div(&B::integer(n * if odd { n + 1 } else { n - 1 }, w))?;
        t = t.mul(&ratio)?;
        if ratio.magnitude() <= half && t.magnitude() <= eps {
            // The ratios decrease in magnitude, so twice the first
            // omitted absolute term covers the entire tail.
            let r = t.magnitude().checked_mul(&num(2, w), w, Up)?;
            return Ok(sum.widen(&r));
        }
        sum = sum.add(&t);
    }
    Err(Error::NoConvergence)
}

fn airy(x: &Float, p: u64, mode: RoundingMode, bi: bool) -> Result<Float> {
    let base = work(p, &[], x)?;
    let magnitude = x.abs();
    if magnitude > num(1 << 32, 64) {
        return Err(Error::ResourceLimit);
    }
    if magnitude > num(256, 16) || magnitude >= num(base, 64) {
        return asymptotic::airy(x, base, p, mode, bi);
    }
    let n = x.abs().trunc().unwrap().to_u64().unwrap() + 1;
    let guard = 2 * n * (n.isqrt() + 1);
    certify(base + guard, p, mode, |w| {
        let x = B::point(&x.round(w, Nearest));
        let z = x.mul(&x)?.mul(&x)?;
        let a = initial(2, w)?.mul(&basis(&z, false)?)?;
        let b = initial(1, w)?.mul(&x)?.mul(&basis(&z, true)?)?;
        Ok(Some(if bi {
            a.add(&b)
                .mul(&B::at(|dir| num(3, w).checked_sqrt(w, dir))?)?
        } else {
            a.sub(&b)
        }))
    })
}

impl Float {
    /// Correctly rounded real Airy function Ai(x) for finite |x| ≤ 2³².
    /// Beyond |x| = 256, the asymptotic expansion may not resolve
    /// very high precisions. Unresolved rounds and larger arguments return [`Error::ResourceLimit`]. See [`crate::special`].
    pub fn checked_airy_ai(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        airy(self, p, mode, false)
    }

    /// Correctly rounded real Airy function Bi(x) for finite |x| ≤ 2³².
    /// See [`Float::checked_airy_ai`] for limits and error conditions.
    pub fn checked_airy_bi(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        airy(self, p, mode, true)
    }
}
