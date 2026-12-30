//! Bounds on Hardy Z and its derivative over a closed height interval.
use super::{B, Critical, Error, Float, Nearest, Result, RoundingMode, Up, critical_bounds};
use crate::{CertifiedZero, Interval};
use RoundingMode::TowardNegative as Down;

fn validate(t: &Interval) -> Result<u64> {
    let (a, b) = (t.lower(), t.upper());
    if t.precision() == 0 || !a.is_finite() || !b.is_finite() || a > b {
        return Err(Error::Domain);
    }
    let p = t.precision().max(a.precision()).max(b.precision());
    if p > 8160
        || [a, b].iter().any(|x| {
            x.abs() > Float::from_f64(1024., 1, Nearest) || x.exponent().is_some_and(|e| e < -65536)
        })
    {
        return Err(Error::ResourceLimit);
    }
    Ok(p)
}

// For s=1/2+it and |t|≤h, write b=1+h ≥ |s|. Differentiate
// ζ(s)=s/(s−1)−s ∫₁^∞ {x} x^(−s−1) dx. The integrals of
// x^(−3/2) ln^k x are 2,4,16 for k=0,1,2. Hence
// |ζ|≤1+2b, |ζ′|≤6+4b, |ζ″|≤24+16b.
//
// With z=1/4+it/2, ψ(z)=−γ−1/z+Σ_{k≥1} z/(k(k+z)).
// Bound the first 1024 terms by H₁₀₂₄<8 and the rest by
// |z|/1024<1. Thus |ψ|<14 and |θ′|≤(|ψ|+ln π)/2<8.
// Z′=−Im(exp(iθ) ζ′) gives |Z′|≤|ζ′| and |Z″|≤|ζ″|+8|ζ′|.
fn bounds(t: &Interval, derivative: bool) -> (u64, u64) {
    let h = B {
        lo: t.lower().clone(),
        hi: t.upper().clone(),
    }
    .magnitude()
    .ceil()
    .unwrap()
    .to_u64()
    .unwrap();
    let slope = 10 + 4 * h;
    if derivative {
        (slope, 120 + 48 * h)
    } else {
        (3 + 2 * h, slope)
    }
}

fn range(t: &Interval, derivative: bool) -> Result<Interval> {
    let p = validate(t)?;
    let w = (p + 32).max(48);
    let mid = t.midpoint_at(p);
    let radius = B {
        lo: t.lower().sub(&mid, w, Down),
        hi: t.upper().sub(&mid, w, Up),
    }
    .magnitude();
    let (height, slope) = bounds(t, derivative);
    let max = B::integer(height, w).hi;
    let error = radius.checked_mul(&B::integer(slope, w).hi, w, Up)?;
    let (lo, hi) = if error >= max {
        (max.neg(), max)
    } else {
        let kind = if derivative {
            Critical::Derivative
        } else {
            Critical::Hardy
        };
        let value = critical_bounds(&mid, kind, w)?.widen(&error);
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
    /// Outward enclosure of Hardy Z over a finite interval in [−1024,1024].
    /// The midpoint evaluation is widened by a bound on |Z′|. Wide
    /// intervals can give conservative enclosures. Requires `interval`
    /// and `complex` with at most 8160 bits of input precision.
    pub fn checked_hardy_z(&self) -> Result<Self> {
        range(self, false)
    }

    /// Outward enclosure of Hardy Z′ over the interval, using a bound
    /// on |Z″|. See [`Self::checked_hardy_z`] for the work limits.
    pub fn checked_hardy_z_derivative(&self) -> Result<Self> {
        range(self, true)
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
        validate(self)?;
        self.newton_root(
            Self::checked_hardy_z,
            Self::checked_hardy_z_derivative,
            tolerance,
            budget,
        )
    }
}
