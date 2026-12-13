//! Real large-argument series with explicit error bounds from NIST DLMF
//! §§9.7(iii), 10.17(iv), 10.34 and 10.40(iii). See docs/special.md.
use super::bounds::{Bounds as B, certify};
use super::*;
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

pub(super) enum Series {
    Alternating,
    Plain,
    Oscillatory,
}

pub(super) fn sqrt(x: &B) -> Result<B> {
    let w = x.lo.precision();
    Ok(B {
        lo: x.lo.checked_sqrt(w, Down)?,
        hi: x.hi.checked_sqrt(w, Up)?,
    })
}

// Sine and cosine are 1-Lipschitz even when the interval straddles an
// extremum. Evaluate at one endpoint and include the full phase error.
pub(super) fn sin_cos(phase: &B) -> Result<(B, B)> {
    let w = phase.lo.precision();
    let delta = phase.hi.sub(&phase.lo, w, Up);
    let (sl, cl) = phase.lo.checked_sin_cos(w, Down)?;
    let (sh, ch) = phase.lo.checked_sin_cos(w, Up)?;
    Ok((
        B { lo: sl, hi: sh }.widen(&delta),
        B { lo: cl, hi: ch }.widen(&delta),
    ))
}

// Airy coefficients when order is None, Hankel coefficients otherwise.
// Oscillatory series separate even and odd powers, effectively i^k.
pub(super) fn expansion(z: &B, order: Option<u64>, series: Series) -> Result<(B, B)> {
    let w = z.lo.precision();
    let mut t = B::integer(1, w);
    let mut even = t.clone();
    let mut odd = B::integer(0, w);
    let eps = t.lo.ulp();
    for k in 1..=2 * w {
        let (numerator, denominator) = if let Some(n) = order {
            let a = 4 * n * n;
            let b = (2 * k - 1).pow(2);
            let coef = B::integer(a.abs_diff(b), w);
            (if a < b { coef.neg() } else { coef }, 8 * k)
        } else {
            (B::integer((6 * k - 5) * (6 * k - 1), w), 72 * k)
        };
        t = t
            .mul(&numerator)?
            .div(&z.mul(&B::integer(denominator, w))?)?;
        if k.is_multiple_of(2) {
            // At x ≥ max(n²,1), DLMF 10.17.14–15 and 10.40.11–12
            // bound both Hankel components and K by 2e times the first
            // omitted term. For I take the imaginary part of K(x exp(iπ))
            // via 10.34.5. The factor becomes 4χ(k) exp(2) ≤ 64(k+1)
            // by log-convexity of Γ, χ(k) ≤ sqrt(π(k+1)/2).
            // For Airy, 9.7(iii) gives 1 or χ(k+1/6)+1. The first
            // omitted odd coefficient is no larger than the even one
            // while k+1 ≤ 2ζ. A single conservative factor covers all.
            if B::integer(k + 1, w).hi > z.lo.add(&z.lo, w, Down) {
                return Err(Error::ResourceLimit);
            }
            let err = t.magnitude().checked_mul(&num(64 * (k + 1), w), w, Up)?;
            if err <= eps {
                return Ok((even.widen(&err), odd.widen(&err)));
            }
        }
        let (sum, neg) = match series {
            Series::Alternating => (&mut even, k % 2 != 0),
            Series::Plain => (&mut even, false),
            Series::Oscillatory => (if k % 2 == 0 { &mut even } else { &mut odd }, k % 4 >= 2),
        };
        *sum = if neg { sum.sub(&t) } else { sum.add(&t) };
    }
    Err(Error::ResourceLimit)
}

pub(super) fn airy(x: &Float, base: u64, p: u64, mode: RoundingMode, bi: bool) -> Result<Float> {
    certify(base + 32, p, mode, |w| {
        let a = B::point(&x.abs().round(w, Nearest));
        let root = sqrt(&a)?;
        let two = B::integer(2, w);
        let z = a.mul(&root)?.mul(&two)?.div(&B::integer(3, w))?;
        let pi = B::at(|m| Float::checked_pi(w, m))?;
        let denominator = sqrt(&pi.mul(&root)?)?;
        let y = if x.is_sign_negative() {
            let (a, b) = expansion(&z, None, Series::Oscillatory)?;
            let (s, c) = sin_cos(&z.sub(&pi.div(&B::integer(4, w))?))?;
            if bi {
                c.mul(&b)?.sub(&s.mul(&a)?)
            } else {
                c.mul(&a)?.add(&s.mul(&b)?)
            }
        } else if bi {
            expansion(&z, None, Series::Plain)?.0.mul(&z.exp()?)?
        } else {
            expansion(&z, None, Series::Alternating)?
                .0
                .mul(&z.neg().exp()?)?
                .div(&two)?
        };
        Ok(Some(y.div(&denominator)?))
    })
}
