//! Bounds on Hardy Z and its derivative over a closed height interval.
use super::{B, Critical, Error, Float, Nearest, Result, RoundingMode, Up, critical_bounds};
use crate::{CertifiedZero, Interval};
use RoundingMode::TowardNegative as Down;

mod bounds;
mod isolate;
use alloc::vec::Vec;

/// Point enclosures and uniform bounds on |Z|, |Z′| and |Z″| suffice
/// for the same interpolation and zero isolation proof on each line.
pub(crate) trait HardyLine: Sized {
    fn sample(&self, t: &Float, derivative: bool, w: u64) -> Result<B>;
    fn pair(&self, t: &Float, w: u64) -> Result<(B, B)>;
    fn bounds(&self, t: &Interval) -> Result<[u64; 3]>;
    fn even(&self) -> bool;

    fn range(&self, t: &Interval, derivative: bool) -> Result<Interval> {
        range(self, t, derivative)
    }

    #[cfg(feature = "lfunctions")]
    fn verify(&self, brackets: &[Interval], p: u64) -> Result<()> {
        for t in brackets {
            validate(t)?;
        }
        let w = (p + 32).max(48);
        for (i, t) in brackets.iter().enumerate() {
            // An exact reflection has the same proof for an even function.
            if self.even() && i >= brackets.len().div_ceil(2) {
                let other = &brackets[brackets.len() - 1 - i];
                if other.lower().neg() == *t.upper() && other.upper().neg() == *t.lower() {
                    continue;
                }
            }
            let dd = self.bounds(t)?[2];
            if matches!(verify_pair(self, t, dd, w), Ok(true)) {
                continue;
            }
            // A wide or very asymmetric bracket can need direct evaluations.
            let a = self.sample(t.lower(), false, w)?;
            let b = self.sample(t.upper(), false, w)?;
            if !opposite(&a, &b) || self.range(t, true)?.contains_zero() {
                return Err(Error::NoConvergence);
            }
        }
        Ok(())
    }

    fn zero(&self, t: &Interval, tolerance: &Float, budget: usize) -> Result<CertifiedZero> {
        validate(t)?;
        t.newton_root_joint(
            |x| self.range(x, false),
            |mid, bracket| step(self, mid.lower(), bracket),
            tolerance,
            budget,
        )
    }

    fn zeros(&self, t: &Interval, tolerance: &Float, budget: usize) -> Result<Vec<Interval>> {
        isolate::zeros(self, t, tolerance, budget)
    }
}

#[cfg(feature = "lfunctions")]
fn opposite(a: &B, b: &B) -> bool {
    let zero = Float::zero(1);
    (a.hi < zero && b.lo > zero) || (a.lo > zero && b.hi < zero)
}

// For a saved narrow bracket [a,b] a single joint evaluation often
// suffices. With h=b−a and M ≥ |Z″|, the slope changes by at most Mh,
// and Z(b) differs from Z(a)+h Z′(a) by at most Mh²/2.
#[cfg(feature = "lfunctions")]
fn verify_pair(line: &impl HardyLine, t: &Interval, dd: u64, w: u64) -> Result<bool> {
    let (a, d) = line.pair(t.lower(), w)?;
    let h = B::at(|mode| t.upper().checked_sub(t.lower(), w, mode))?;
    let delta = h.hi.checked_mul(&B::integer(dd, w).hi, w, Up)?;
    if d.lo <= delta && d.hi >= delta.neg() {
        return Ok(false);
    }
    let err = delta.checked_mul(&h.hi, w, Up)?.checked_ldexp(-1)?;
    let b = a.add(&d.mul(&h)?).widen(&err);
    Ok(opposite(&a, &b))
}

struct Riemann;

impl HardyLine for Riemann {
    fn sample(&self, t: &Float, derivative: bool, w: u64) -> Result<B> {
        let kind = if derivative {
            Critical::Derivative
        } else {
            Critical::Hardy
        };
        critical_bounds(t, kind, w)
    }

    fn pair(&self, t: &Float, w: u64) -> Result<(B, B)> {
        super::hardy_pair(t, w)
    }

    fn bounds(&self, t: &Interval) -> Result<[u64; 3]> {
        Ok(bounds::bounds(t))
    }

    fn even(&self) -> bool {
        true
    }
}

// A Newton contraction is at best quadratic in the current width.
// Aim at twice the available absolute bits plus guards. Rounding the
// midpoint to this precision is safe if we account for the displacement
// in the value and the entire bracket in the slope.
fn step(line: &impl HardyLine, mid: &Float, t: &Interval) -> Result<(Interval, Interval)> {
    let p = validate(t)?;
    let full = (p + 32).max(48);
    let h = t.width();
    let bits = -(h.exponent().unwrap_or(0) + h.precision() as i64);
    let small = (48 + 2 * bits.max(0) as u64).max(64).min(full);
    let [_, d, dd] = line.bounds(t)?;
    let compute = |w: u64| -> Result<(Interval, Interval)> {
        let x = mid.round(w, Nearest);
        if x < *t.lower() || x > *t.upper() {
            return Err(Error::NoConvergence);
        }
        let delta = B::point(&x).sub(&B::point(mid)).magnitude();
        let radius = B {
            lo: x.sub(t.upper(), w, Down),
            hi: x.sub(t.lower(), w, Up),
        }
        .magnitude();
        let (v, slope) = line.pair(&x, w)?;
        let enclose = |z: B, r: Float, m| -> Result<Interval> {
            let e = r.checked_mul(&B::integer(m, w).hi, w, Up)?;
            let b = z.widen(&e);
            Ok(Interval::new(b.lo.round(p, Down), b.hi.round(p, Up), p))
        };
        Ok((enclose(v, delta, d)?, enclose(slope, radius, dd)?))
    };
    if small < full
        && let Ok(pair) = compute(small)
        && (!pair.0.contains_zero() || !pair.1.contains_zero())
    {
        return Ok(pair);
    }
    compute(full)
}

fn validate(t: &Interval) -> Result<u64> {
    let (a, b) = (t.lower(), t.upper());
    if t.precision() == 0 || !a.is_finite() || !b.is_finite() || a > b {
        return Err(Error::Domain);
    }
    let p = t.precision().max(a.precision()).max(b.precision());
    if p > 8160
        || [a, b].iter().any(|x| {
            x.abs() > crate::complex::certified::zeta_height_limit()
                || x.exponent().is_some_and(|e| e < -65536)
        })
    {
        return Err(Error::ResourceLimit);
    }
    Ok(p)
}

// If |Z″| ≤ M and the interval has width h, then Z′ differs from
// the chord slope by at most M h/2. The corresponding endpoint
// difference threshold M h²/2 also bounds four times the error of
// linear interpolation.
fn threshold(t: &Interval, m: u64, w: u64) -> Result<Float> {
    let h = t.upper().sub(t.lower(), w, Up);
    h.checked_mul(&h, w, Up)?
        .checked_mul(&B::integer(m, w).hi, w, Up)?
        .checked_ldexp(-1)
}

fn chord(line: &impl HardyLine, t: &Interval, limit: &Float, w: u64) -> Result<B> {
    let mut a = line.sample(t.lower(), false, w)?;
    let mut b = line.sample(t.upper(), false, w)?;
    if a.lo > b.lo {
        core::mem::swap(&mut a, &mut b);
    }
    if b.lo.sub(&a.hi, w, Down) > *limit {
        // Strictly monotone. Both extrema occur at the endpoints.
        return Ok(B { lo: a.lo, hi: b.hi });
    }
    let hull = B {
        lo: a.lo,
        hi: if a.hi > b.hi { a.hi } else { b.hi },
    };
    Ok(hull.widen(&limit.checked_ldexp(-2)?))
}

fn range(line: &impl HardyLine, t: &Interval, derivative: bool) -> Result<Interval> {
    let p = validate(t)?;
    let w = (p + 32).max(48);
    if t.lower() == t.upper() {
        let x = line.sample(t.lower(), derivative, w)?;
        return Ok(Interval::new(x.lo.round(p, Down), x.hi.round(p, Up), p));
    }
    let mid = t.midpoint_at(p);
    let radius = B {
        lo: t.lower().sub(&mid, w, Down),
        hi: t.upper().sub(&mid, w, Up),
    }
    .magnitude();
    let [z, d, dd] = line.bounds(t)?;
    let (height, slope) = if derivative { (d, dd) } else { (z, d) };
    let max = B::integer(height, w).hi;
    let error = radius.checked_mul(&B::integer(slope, w).hi, w, Up)?;
    let (lo, hi) = if error >= max {
        (max.neg(), max)
    } else {
        let mut value = line.sample(&mid, derivative, w)?.widen(&error);
        if !derivative
            && !radius.is_zero()
            && let limit = threshold(t, dd, w)?
            && limit <= error
        {
            // On short intervals the interpolation error is quadratic
            // in the width. Keep the better bound at each end.
            let linear = chord(line, t, &limit, w)?;
            if linear.lo > value.lo {
                value.lo = linear.lo;
            }
            if linear.hi < value.hi {
                value.hi = linear.hi;
            }
            debug_assert!(value.lo <= value.hi);
        }
        let lo = if value.lo < max.neg() {
            max.neg()
        } else {
            value.lo
        };
        let hi = if value.hi > max { max } else { value.hi };
        (lo, hi)
    };
    Ok(Interval::new(lo.round(p, Down), hi.round(p, Up), p))
}

impl Interval {
    #[cfg(feature = "lfunctions")]
    pub(crate) fn verify_hardy_brackets(brackets: &[Interval], p: u64) -> Result<()> {
        Riemann.verify(brackets, p)
    }

    /// Outward enclosure of Hardy Z over a finite interval in [−4096,4096].
    /// Uses a bound on |Z′| around the midpoint and, on short intervals,
    /// linear interpolation with a bound on |Z″|. Wide intervals may
    /// give conservative enclosures. Requires `interval` and `complex`
    /// with at most 8160 bits of input precision.
    pub fn checked_hardy_z(&self) -> Result<Self> {
        Riemann.range(self, false)
    }

    /// Outward enclosure of Hardy Z′ over the interval, using a bound
    /// on |Z″|. See [`Self::checked_hardy_z`] for the work limits.
    pub fn checked_hardy_z_derivative(&self) -> Result<Self> {
        Riemann.range(self, true)
    }

    /// Certify at least one ordinate t with ζ(1/2+it)=0, starting from
    /// a bracket with opposite signs of Hardy Z. Returns a subinterval
    /// of absolute width at most `tolerance`. The `unique` flag proves
    /// uniqueness only in the returned interval. An initial interval
    /// containing several zeros may converge to any one of them.
    ///
    /// Uses [`Self::newton_root`] with a derivative enclosure, falling
    /// back to bisection where the derivative may vanish. The same error
    /// and callback budget rules apply. Inputs must also meet the
    /// [`Self::checked_hardy_z`] limits. There is no search for a sign
    /// change when the supplied endpoints have the same sign.
    ///
    /// ```
    /// use puremp::{Float, Interval, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 128, Nearest);
    /// let bracket = Interval::new(f(14.), f(15.), 128);
    /// let root = bracket.hardy_z_zero(&f(1e-24), 96)?;
    /// assert!(root.unique);
    /// assert!(root.enclosure.width() <= f(1e-24));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn hardy_z_zero(&self, tolerance: &Float, budget: usize) -> Result<CertifiedZero> {
        Riemann.zero(self, tolerance, budget)
    }
}
