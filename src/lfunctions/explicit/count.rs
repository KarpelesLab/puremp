//! Count all zeros below a nonzero horizontal boundary by the argument
//! principle. The contour test is independent of critical-line isolation.
use super::{B, Complex, Error, Float, Int, Result, ZetaZeroTable, vec, work};
use crate::{RoundingMode::Nearest, complex::certified::Progressions};

struct Sample {
    x: Float,
    value: (B, B),
    slope: (B, B),
}

impl Sample {
    fn new(x: Float, t: &Float, w: u64, remaining: &mut usize) -> Result<Self> {
        *remaining = remaining.checked_sub(1).ok_or(Error::ResourceLimit)?;
        let s = Complex::new(x.clone(), t.clone());
        let (value, slope) = Progressions::derivative(&s, 1, w)?.sum_with_derivative(1)?;
        Ok(Self { x, value, slope })
    }
}

// For 1/2 ≤ Re s ≤ 2, 1 ≤ T ≤ 1024, |ζ^(4)(s)| < 2^21.
// Apply Euler summation at N=2048, L=log N<8, sqrt(N)<46. After
// four derivatives the finite sum (including a half endpoint) costs
// ≤ 2 sqrt(N) L^4. The term N^(1−s)/(s−1) costs ≤ sqrt(N)·7128,
// since |s−1|≥1 and 8^4+4·8^3+12·8²+24·8+24=7128.
// For the remainder −s ∫ B₁({x}) x^(−s−1) dx, use |B₁|≤1/2.
// Integrating x^(−3/2) log^j(x) from N gives at most 2/sqrt(N)
// times 13184 for j=4 and 1136 for j=3. Hence altogether at most
// 46·(2·4096+7128) + (1026·13184+4·1136)/45 < 2^21.
//
// For either real component the cubic Hermite interpolation error
// on a segment of length h is at most 2^21 h^4 /384 < 2^13 h^4.
// Each cubic stays in the convex hull of its four Bézier controls.
// Return the center of an open half-plane, in quarter turns.
fn half_plane(left: &Sample, right: &Sample, w: u64) -> Result<Option<i64>> {
    let h = B::point(&right.x).sub(&B::point(&left.x));
    let square = h.mul(&h)?;
    let error = square.mul(&square)?.hi.checked_ldexp(13)?;
    let step = h.div(&B::integer(3, w))?;
    let axis = |a: &B, b: &B, da: &B, db: &B| -> Result<Option<i64>> {
        let positive = a.lo > error && b.lo > error;
        let negative = a.hi < error.neg() && b.hi < error.neg();
        if !positive && !negative {
            return Ok(None);
        }
        let c = a.add(&step.mul(da)?);
        let d = b.sub(&step.mul(db)?);
        if positive && c.lo > error && d.lo > error {
            return Ok(Some(0));
        }
        if negative && c.hi < error.neg() && d.hi < error.neg() {
            return Ok(Some(2));
        }
        Ok(None)
    };
    if let Some(i) = axis(&left.value.0, &right.value.0, &left.slope.0, &right.slope.0)? {
        return Ok(Some(i));
    }
    Ok(axis(&left.value.1, &right.value.1, &left.slope.1, &right.slope.1)?.map(|i| i + 1))
}

/// Number of nontrivial Riemann zeta zeros with 0 < Im ρ ≤ height,
/// with multiplicities, including any zeros off the critical line.
/// Supports 1 ≤ height ≤ 1024 and at most 8160 input bits. Requires
/// the `lfunctions` and `interval` features.
///
/// The budget counts joint evaluations of ζ and ζ′ on the horizontal
/// contour. Failure to separate the boundary from zero can give
/// [`Error::NoConvergence`] or exhaust the budget ([`Error::ResourceLimit`]).
/// A successful count proves there is no zero at the given height.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, lfunctions::zeta_zero_count};
/// let t = Float::from_f64(30., 64, Nearest);
/// assert_eq!(zeta_zero_count(&t, 256)?, 3);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn zeta_zero_count(height: &Float, budget: usize) -> Result<usize> {
    if !height.is_finite() || height < &Float::from_f64(1., 1, Nearest) {
        return Err(Error::Domain);
    }
    if height > &Float::from_f64(1024., 1, Nearest) || height.precision() > 8160 {
        return Err(Error::ResourceLimit);
    }
    let short = height.round(64, Nearest);
    let t = if short == *height { &short } else { height };
    let w = work(t.precision())?;
    let mut remaining = budget;
    let mut right = Sample::new(B::integer(2, w).lo, t, w, &mut remaining)?;
    let left = Sample::new(Float::from_f64(0.5, w, Nearest), t, w, &mut remaining)?;
    let mut pending = vec![left];
    // On Re s = 2, |ζ(s)−1| ≤ ζ(2)−1 < 1. Start in the right
    // half-plane. Adjacent certified half-planes share a nonzero
    // endpoint, hence differ by at most a quarter turn.
    let mut turns = 0i64;
    while let Some(left) = pending.pop() {
        if let Some(axis) = half_plane(&left, &right, w)? {
            turns += match (axis - turns).rem_euclid(4) {
                0 => 0,
                1 => 1,
                3 => -1,
                _ => return Err(Error::NoConvergence),
            };
            right = left;
        } else {
            let mid = left.x.add(&right.x, w, Nearest).checked_ldexp(-1)?;
            if mid <= left.x || mid >= right.x {
                return Err(Error::NoConvergence);
            }
            pending.push(left);
            pending.push(Sample::new(mid, t, w, &mut remaining)?);
        }
    }
    // The argument principle for ξ, reflected across Re s=1/2,
    // gives N(T)=1+θ(T)/π+arg ζ(1/2+iT)/π. The last argument is
    // strictly within π/2 of turns·π/2, so nearest integer suffices.
    let theta = B::at(|m| t.checked_riemann_siegel_theta(w - 32, m))?;
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    let offset = Float::from_int(&Int::from(turns + 2), w, Nearest).checked_ldexp(-1)?;
    let center = B::point(&offset).add(&theta.div(&pi)?);
    let n = center.lo.round_to_int().ok_or(Error::NoConvergence)?;
    if center.hi.round_to_int() != Some(n.clone()) {
        return Err(Error::NoConvergence);
    }
    n.to_u64()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or(Error::NoConvergence)
}

impl ZetaZeroTable {
    /// Compare the number of stored brackets below the requested height
    /// with [`zeta_zero_count`]. On equality all nontrivial zeros in this
    /// range have been accounted for and are simple and on the line.
    /// A mismatch returns false. It may reflect missing brackets or a
    /// bracket straddling the cutoff. Previous certificates are retained.
    pub fn certify_through(&mut self, height: &Float, budget: usize) -> Result<bool> {
        let total = zeta_zero_count(height, budget)?;
        let known = self.ordinates.partition_point(|z| z.upper() <= height);
        if known != total {
            return Ok(false);
        }
        if self
            .complete_through
            .as_ref()
            .is_none_or(|old| old < height)
        {
            self.complete_through = Some(height.clone());
        }
        Ok(true)
    }

    /// Greatest height certified by [`Self::certify_through`], if any.
    pub fn complete_through(&self) -> Option<&Float> {
        self.complete_through.as_ref()
    }
}
