//! Inversion of the increasing branch of the Riemann–Siegel phase.
use super::{B, Error, Float, Nearest, Result, RoundingMode, theta, theta_derivative};
use core::f64::consts::TAU;

// Directed endpoint checks in tests/gram_points.rs verify
// θ(9) < −π, θ′(9) > 1/8 and LAST < θ(2^30)/π < LAST+1.
const LAST: i64 = 3_068_616_521;
const LIMIT: u64 = 1 << 30;

// Newton steps for the leading asymptotic phase, adding the first
// four inverse powers to the residual. This only chooses a point in
// [9, 2^30]. No accuracy of this approximation enters the proof.
fn seed(n: i64) -> Result<Float> {
    let mut x = ((8 * n + 18) as f64).min(LIMIT as f64);
    for _ in 0..5 {
        let log = Float::from_f64(x / TAU, 53, Nearest)
            .checked_ln(53, Nearest)?
            .to_f64();
        let r = 1. / (x * x);
        let tail = 31. / 40320. + r * (127. / 215040.);
        let delta = (1. / 24. + r * (7. / 2880. + r * tail)) / x;
        x = ((x + TAU * (n as f64 + 0.125) - delta) / log).clamp(9., LIMIT as f64);
    }
    Ok(Float::from_f64(x, 53, Nearest))
}

// For z=1/4+it/2 and t>0 the series ψ′(z)=Σ_{k≥0}(k+z)^(-2)
// gives θ″(t)=−Im ψ′(z)/4 > 0. Bound the absolute sum by its
// first term and the integral over [0,∞) after replacing 1/4 by 0.
// Then θ″ ≤ 1/t² + π/(4t) < 1/t on [9, 2^30], and θ′ > 1/8.
//
// Thus a residual f=θ(x)−nπ bounds |x−g_n| by R=8|f|. On the
// segment joining x and g_n, θ′ differs from θ′(x) by at most
// R/max(9,x−R). The mean value theorem gives a Newton enclosure
// for any choice of center x in the interval.
fn enclose(n: i64, center: &Float, w: u64) -> Result<B> {
    let q = w.div_ceil(2) + 16;
    // Resolve the slope at lower precision. Both evaluations refer
    // to the same exact dyadic center, rounded before either call.
    let x = center.round(q, Nearest);
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    let target = if n < 0 {
        pi.neg()
    } else {
        pi.mul(&B::integer(n as u64, w))?
    };
    let f = theta(&x, w)?.sub(&target);
    let left = B::integer(9, w).lo;
    let radius = f.magnitude().checked_ldexp(3)?;
    let lower = x.sub(&radius, w, RoundingMode::TowardNegative);
    let variation = radius.checked_div(
        if lower < left { &left } else { &lower },
        w,
        RoundingMode::TowardPositive,
    )?;
    let d = theta_derivative(&x, q)?;
    let mut slope = B {
        lo: d.lo.round(w, Nearest),
        hi: d.hi.round(w, Nearest),
    }
    .widen(&variation);
    let minimum = Float::from_f64(0.125, w, Nearest);
    if slope.lo < minimum {
        slope.lo = minimum;
    }
    let mut root = B::point(&x.round(w, Nearest)).sub(&f.div(&slope)?);
    let right = B::integer(LIMIT, w).hi;
    if root.lo < left {
        root.lo = left;
    }
    if root.hi > right {
        root.hi = right;
    }
    debug_assert!(root.lo <= root.hi);
    Ok(root)
}

impl Float {
    /// Correctly rounded Gram point gₙ, the unique solution of
    /// θ(gₙ) = nπ in [9, 2³⁰]. This selects the increasing branch,
    /// including g₋₁ ≈ 9.66691 and g₀ ≈ 17.84560.
    ///
    /// Requires the `complex` feature. An index below −1 or zero
    /// precision gives [`Error::Domain`]. Indices above 3,068,616,521,
    /// precision above 8160 bits or inconclusive rounding after at
    /// most 16 enclosures of up to 8192 working bits give
    /// [`Error::ResourceLimit`].
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let g = Float::checked_gram_point(0, 96, Nearest)?;
    /// assert_eq!(g.to_f64(), 17.84559954041086);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_gram_point(n: i64, p: u64, mode: RoundingMode) -> Result<Self> {
        if n < -1 || p == 0 {
            return Err(Error::Domain);
        }
        if n > LAST || p > 8160 {
            return Err(Error::ResourceLimit);
        }
        let mut center = seed(n)?;
        let target = (p + 32).max(64);
        // Plan precision backwards from the desired enclosure.
        let mut w = target;
        while w > 112 {
            w = w.div_ceil(2) + 8;
        }
        for _ in 0..16 {
            let root = enclose(n, &center, w)?;
            if w >= p {
                let lo = root.lo.round(p, mode);
                if lo == root.hi.round(p, mode) {
                    return Ok(lo);
                }
            }
            if w == 8192 {
                break;
            }
            center = root.lo.add(&root.hi, w, Nearest).checked_ldexp(-1)?;
            // Increase precision with quadratic convergence, then
            // reserve additional bits for difficult rounding boundaries.
            w = if w < target {
                (2 * w - 16).min(target)
            } else {
                (w + 64).min(8192)
            };
        }
        Err(Error::ResourceLimit)
    }
}
