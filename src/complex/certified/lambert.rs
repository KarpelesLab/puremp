//! Principal Lambert W via a monotone scalar equation for its phase.
use super::{
    B, C, Pair, increasing, refine_optional, signed, sin_cos,
    special::{div, finish, mul},
    start,
};
use crate::{Error, Float, Result, RoundingMode};
use RoundingMode::{Nearest, TowardPositive as Up};

fn tiny(z: &Pair, norm: &Float, ratio: &Float, w: u64) -> Result<Pair> {
    // W(z)=Σ (-n)^{n-1} z^n/n!. Successive magnitude ratios
    // (1+1/n)^{n-1} |z| are bounded by 3 ||z||_1 < 1/2.
    let mut power = z.clone();
    let mut real = z.0.clone();
    let mut delta = (B::integer(0, w), B::integer(0, w));
    let mut tail = norm.clone();
    for (i, (num, den)) in [(1, 1), (3, 2), (8, 3), (125, 24), (54, 5)]
        .into_iter()
        .enumerate()
    {
        power = mul(&power, z)?;
        let scaled = div(
            (
                power.0.mul(&B::integer(num, w))?,
                power.1.mul(&B::integer(num, w))?,
            ),
            &B::integer(den, w),
        )?;
        let neg = i % 2 == 0;
        // On the imaginary axis the leading real term is −z².
        // Keep that term separate to resolve rounding at exact powers.
        if i == 0 && z.0.lo.is_zero() {
            real = signed(scaled.0, neg);
        } else {
            delta.0 = delta.0.add(&signed(scaled.0, neg));
        }
        delta.1 = delta.1.add(&signed(scaled.1, neg));
        tail = tail.checked_mul(ratio, w, Up)?;
    }
    tail = tail.checked_mul(ratio, w, Up)?.checked_ldexp(1)?;
    Ok((
        finish(&real, &delta.0.widen(&tail))?,
        finish(&z.1, &delta.1.widen(&tail))?,
    ))
}

// Rotate z by −y. The sine/cosine change by at most the width of y.
fn rotate(z: &Pair, y: &B, w: u64) -> Result<Pair> {
    let (s, c) = sin_cos(&y.lo, w)?;
    let err = y.hi.checked_sub(&y.lo, w, Up)?;
    mul(z, &(c.widen(&err), s.neg().widen(&err)))
}

fn solve(z: &C, w: u64) -> Result<Option<Pair>> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    let one = B::integer(1, w);
    let zero = Float::zero(w);
    let z = (
        B::point(&z.re.round(w, Nearest)),
        B::point(&z.im.abs().round(w, Nearest)),
    );
    let norm = z.0.magnitude().checked_add(&z.1.hi, w, Up)?;
    let ratio = norm.checked_mul(&B::integer(3, w).lo, w, Up)?;
    if ratio < one.lo.checked_ldexp(-i128::from(w / 3))? {
        return Ok(Some(tiny(&z, &norm, &ratio, w)?));
    }
    // Let θ = arg z in (0,π], W=x+iy and z exp(−iy)=b+ia.
    // For 0<y<θ we have a>0, x=y b/a, f(y)=x+ln(y/a)=0.
    // f increases from −∞ (or −1−ln|z| on the cut) to +∞ since
    // f'(y)=y+(1+x)^2/y>0. This selects the branch continuous
    // from positive real arguments. A nonpositive a implies y>=θ
    // within the initial bracket, whose right endpoint rounds θ up.
    let mut range = B {
        lo: zero.clone(),
        hi: z.1.lo.checked_atan2(&z.0.lo, w, Up)?,
    };
    for _ in 0..2 * w {
        let mid = range
            .lo
            .checked_add(&range.hi, w, Nearest)?
            .checked_ldexp(-1)?;
        if mid == range.lo || mid == range.hi {
            break;
        }
        let m = B::point(&mid);
        let (b, a) = rotate(&z, &m, w)?;
        if a.hi <= zero {
            range.hi = mid;
            continue;
        }
        if a.lo <= zero {
            return Ok(None);
        }
        let frac = m.div(&a)?;
        let residual = frac
            .mul(&b)?
            .add(&increasing(&frac, |x, d| x.checked_ln(w, d))?);
        // Interval Newton contracts rapidly once the entire bracket
        // avoids both angular endpoints. Otherwise use the sign.
        if range.lo > zero {
            let (cos, sin) = rotate(&z, &range, w)?;
            if sin.lo > zero {
                let t = one.add(&range.mul(&cos)?.div(&sin)?);
                let mut square = t.mul(&t)?;
                if square.lo < zero {
                    square.lo = zero.clone();
                }
                let derivative = range.add(&square.div(&range)?);
                let mut candidate = m.sub(&residual.div(&derivative)?);
                if candidate.lo < range.lo {
                    candidate.lo = range.lo.clone();
                }
                if candidate.hi > range.hi {
                    candidate.hi = range.hi.clone();
                }
                if candidate.hi.checked_sub(&candidate.lo, w, Up)?
                    < range.hi.checked_sub(&range.lo, w, Up)?.checked_ldexp(-1)?
                {
                    range = candidate;
                    continue;
                }
            }
        }
        if residual.hi < zero {
            range.lo = mid;
        } else if residual.lo > zero {
            range.hi = mid;
        } else {
            break;
        }
    }
    let (b, a) = rotate(&z, &range, w)?;
    if a.lo <= zero {
        return Ok(None);
    }
    Ok(Some((range.mul(&b)?.div(&a)?, range)))
}

impl C {
    /// Componentwise correctly rounded principal Lambert W, satisfying
    /// W(z) exp(W(z)) = z. On the real cut x < −1/e, imaginary +0
    /// selects the upper lip and −0 the lower. Inputs on the real
    /// branch preserve the imaginary signed zero.
    ///
    /// The complex solver allows leading binary exponents of magnitude
    /// at most 65536 and 8192 working bits. Extreme inputs and unresolved
    /// rounding may give [`Error::ResourceLimit`].
    pub fn checked_lambert_w(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        let base = start(self, p)?;
        if [&self.re, &self.im].iter().any(|v| {
            v.exponent()
                .is_some_and(|e| (i128::from(e) + i128::from(v.precision()) - 1).abs() > 65536)
        }) {
            return Err(Error::ResourceLimit);
        }
        if self.im.is_zero() {
            match self.re.checked_lambert_w(p, mode) {
                Ok(x) => return Ok(Self::new(x, self.im.round(p, mode))),
                Err(Error::Domain) => {}
                Err(e) => return Err(e),
            }
        }
        refine_optional(base + 32, p, mode, |w| {
            Ok(solve(self, w)?.map(|(x, y)| (x, signed(y, self.im.is_sign_negative()))))
        })
    }
}
