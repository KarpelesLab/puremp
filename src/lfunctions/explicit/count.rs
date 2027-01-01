//! Count all zeros below a nonzero horizontal boundary by the argument
//! principle. The contour test is independent of critical-line isolation.
use super::{B, Complex, Error, Float, Int, Result, ZetaZeroTable, vec, work};
use crate::{
    Interval,
    RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up, TowardZero},
    complex::certified::Progressions,
    lfunctions::{DirichletCharacter, DirichletHardyPlan, complex_l::primitive_pair},
};

struct Sample {
    x: Float,
    value: (B, B),
    slope: (B, B),
}

impl Sample {
    fn new(
        x: Float,
        t: &Float,
        w: u64,
        remaining: &mut usize,
        chi: Option<&DirichletCharacter>,
    ) -> Result<Self> {
        *remaining = remaining.checked_sub(1).ok_or(Error::ResourceLimit)?;
        let s = Complex::new(x.clone(), t.clone());
        let (value, slope) = match chi {
            Some(c) => primitive_pair(c, &s, w)?,
            None => Progressions::derivative(&s, 1, w)?.sum_with_derivative(1)?,
        };
        Ok(Self { x, value, slope })
    }
}

// Bound derivatives of orders 1, 2 and 4 on the segment. Put H ≥ |s|,
// N = qH, L ≥ log N and R ≥ sqrt(N). The initial sum through
// N contributes at most 2R L^4. For j = 3,4 use
// ∫_N^∞ log^j(x) x^(−3/2) dx ≤ 2/sqrt(N) I_j, where
// I_j = L^j + 2j I_{j−1}, I_0 = 1.
//
// For a nonprincipal character, the rest is s ∫ A(x)x^(−s−1) dx.
// A(x) sums χ after N and |A| ≤ q. Differentiating four times costs
// ≤ 2 q/sqrt(N) (H I_4 + 4 I_3) ≤ 2R (I_4 + 2 I_3).
// For ζ, Euler summation has the same integral with |A| ≤ 1/2,
// a half endpoint already covered above and N^(1−s)/(s−1).
// Since |s−1| ≥ 1, the latter costs ≤ R times
// L^4 + 4 L³ + 12 L² + 24 L + 24. The same bounds majorize
// derivatives of orders 1 and 2 because L ≥ 1 and I_j is increasing.
// They hold down to any smaller |t| (still at least 1 for ζ).
fn interpolation_bound(t: &Float, chi: Option<&DirichletCharacter>, w: u64) -> Result<B> {
    let h = t
        .abs()
        .ceil()
        .and_then(|x| x.to_u64())
        .ok_or(Error::ResourceLimit)?
        + 2;
    let n = chi.map_or(1, |c| c.modulus() as u64) * h;
    let bits = (n - 1).ilog2() + 1;
    let l = u64::from((7 * bits).div_ceil(10)); // log 2 < 7/10
    let r = 1u64 << bits.div_ceil(2);
    let i3 = l.pow(3) + 6 * l * l + 24 * l + 48;
    let i4 = l.pow(4) + 8 * i3;
    let tail = if chi.is_some() {
        2 * (i4 + 2 * i3)
    } else {
        i4 + 2 * i3 + l.pow(4) + 4 * l.pow(3) + 12 * l * l + 24 * l + 24
    };
    Ok(B::integer(r * (2 * l.pow(4) + tail), w))
}

// For normalized position u in [0,1], put v = u(1−u). The Hermite
// remainder is at most M h^4 v² /24 with M ≥ max |f^(4)|. If the
// endpoints are ≥ a and both interior Bézier controls ≥ c, then
// the interpolant is ≥ (1−3v)a + 3vc. Subtracting the remainder
// gives a concave quadratic in v. It suffices to test v=0 and 1/4:
// a > 0 and a + 3c > M h^4 /96. In particular an arbitrarily small
// endpoint need only have a certified sign.
// Return the center of an open half-plane, in quarter turns.
fn half_plane(left: &Sample, right: &Sample, w: u64, bound: &B) -> Result<Option<i64>> {
    let h = B::point(&right.x).sub(&B::point(&left.x));
    let square = h.mul(&h)?;
    let error = square.mul(&square)?.mul(bound)?.hi;
    let three = Float::from_f64(3., w, Nearest);
    let step = h.div(&B::point(&three))?;
    let zero = Float::zero(1);
    fn min<'a>(x: &'a Float, y: &'a Float) -> &'a Float {
        if x < y { x } else { y }
    }
    let inside = |a: &Float, c: &Float| -> Result<bool> {
        Ok(c.checked_mul(&three, w, Down)?.add(a, w, Down) > error)
    };
    let axis = |a: &B, b: &B, da: &B, db: &B| -> Result<Option<i64>> {
        let positive = a.lo > zero && b.lo > zero;
        let negative = a.hi < zero && b.hi < zero;
        if !positive && !negative {
            return Ok(None);
        }
        let c = a.add(&step.mul(da)?);
        let d = b.sub(&step.mul(db)?);
        if positive {
            if inside(min(&a.lo, &b.lo), min(&c.lo, &d.lo))? {
                return Ok(Some(0));
            }
        } else if inside(min(&a.hi.neg(), &b.hi.neg()), min(&c.hi.neg(), &d.hi.neg()))? {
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
/// Supports 1 ≤ height ≤ 65536 and at most 8160 input bits. Requires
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
    if height > &crate::complex::certified::zeta_height_limit() || height.precision() > 8160 {
        return Err(Error::ResourceLimit);
    }
    let mut remaining = budget;
    let total = boundary(None, height, &mut remaining)?;
    usize::try_from(total).map_err(|_| Error::NoConvergence)
}

// For nonprincipal χ this is the integer (θχ(T) + arg L(1/2+iT,χ))/π.
// For ζ take the upper half strip and include the contribution of s(s−1).
fn boundary(
    chi: Option<&DirichletCharacter>,
    height: &Float,
    remaining: &mut usize,
) -> Result<i64> {
    let short = height.round(64, Nearest);
    let t = if short == *height {
        short
    } else {
        height.round(height.precision().min(96), TowardZero)
    };
    let w = work(t.precision())?;
    let majorant = interpolation_bound(height, chi, w)?;
    let bound = majorant.div(&B::integer(96, w))?;
    let delta = height.abs().sub(&t.abs(), w, Up);
    let radius = delta.checked_mul(&majorant.hi, w, Up)?;
    let mut sample = |x: Float| -> Result<Sample> {
        let mut s = Sample::new(x, &t, w, remaining, chi)?;
        if radius.is_zero() {
            return Ok(s);
        }
        // Enclose displacement in height by |Δt| sup |L′| for the
        // value and |Δt| sup |L″| for the derivative. Only a point
        // very close to an axis needs its full-precision evaluation.
        for b in [
            &mut s.value.0,
            &mut s.value.1,
            &mut s.slope.0,
            &mut s.slope.1,
        ] {
            *b = b.widen(&radius);
        }
        let uncertain = |v: &B| v.lo <= Float::zero(1) && v.hi >= Float::zero(1);
        if uncertain(&s.value.0) || uncertain(&s.value.1) {
            let full = work(height.precision())?;
            let mut exact = Sample::new(s.x.clone(), height, full, remaining, chi)?;
            for b in [
                &mut exact.value.0,
                &mut exact.value.1,
                &mut exact.slope.0,
                &mut exact.slope.1,
            ] {
                b.lo = b.lo.round(w, Down);
                b.hi = b.hi.round(w, Up);
            }
            return Ok(exact);
        }
        Ok(s)
    };
    let mut right = sample(B::integer(2, w).lo)?;
    let left = sample(Float::from_f64(0.5, w, Nearest))?;
    let mut pending = vec![left];
    // On Re s = 2, |L(s,χ)−1| ≤ ζ(2)−1 < 1. Start in the right
    // half-plane. Adjacent certified half-planes share a nonzero
    // endpoint, hence differ by at most a quarter turn.
    let mut turns = 0i64;
    while let Some(left) = pending.pop() {
        if let Some(axis) = half_plane(&left, &right, w, &bound)? {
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
            pending.push(sample(mid)?);
        }
    }
    // The argument is strictly within π/2 of turns·π/2,
    // so nearest integer suffices. The extra π for ζ is the
    // argument of s(s−1) on the positive critical half-line.
    let theta = if let Some(c) = chi {
        let plan = DirichletHardyPlan::new(c, w - 32)?;
        B::at(|m| plan.checked_theta(&t, m))?
    } else {
        turns += 2;
        B::at(|m| t.checked_riemann_siegel_theta(w - 32, m))?
    };
    // With z=(1/2+a+it)/2, |z| ≤ 2049 and Re z ≥ 1/4. In the
    // series ψ(z)=−γ−1/z+Σ z/(n(n+z)) each summand is bounded
    // by min(1/n,2049/n²). Through 2048 the sum is < 9, and the
    // tail is < 2. Thus |ψ(z)| < 16 and |log(q/π)| < 12 gives
    // |θ′| < 16 throughout the range.
    let theta = theta.widen(&delta.checked_ldexp(4)?);
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    let offset = Float::from_int(&Int::from(turns), w, Nearest).checked_ldexp(-1)?;
    let center = B::point(&offset).add(&theta.div(&pi)?);
    let n = center.lo.round_to_int().ok_or(Error::NoConvergence)?;
    if center.hi.round_to_int() != Some(n.clone()) {
        return Err(Error::NoConvergence);
    }
    n.to_i64().ok_or(Error::NoConvergence)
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

impl DirichletCharacter {
    /// Count all nontrivial zeros in a closed height interval, with
    /// multiplicity, by the argument principle. Requires a primitive
    /// character. On success both horizontal edges are zero-free.
    ///
    /// This counts zeros across the entire critical strip. Compare
    /// with [`Self::hardy_z_zeros`] on the same interval to test whether
    /// all of them are simple and on the critical line. The budget
    /// counts joint evaluations of L and L′ across both edges.
    /// The height limits and errors are as for [`Self::checked_hardy_z_interval`].
    /// An unresolved contour can give [`Error::NoConvergence`].
    pub fn critical_strip_zero_count(&self, window: &Interval, budget: usize) -> Result<usize> {
        super::valid(window)?;
        if !self.is_primitive() {
            return Err(Error::Domain);
        }
        let (a, b) = (window.lower(), window.upper());
        if [a, b].iter().any(|t| {
            t.abs() > crate::complex::certified::zeta_height_limit()
                || t.exponent().is_some_and(|e| e < -65536)
        }) {
            return Err(Error::ResourceLimit);
        }
        let mut remaining = budget;
        let mut index = |t: &Float| -> Result<i64> {
            if self.modulus() != 1 {
                return boundary(Some(self), t, &mut remaining);
            }
            let one = Float::from_f64(1., 1, Nearest);
            if t.abs() < one {
                // Avoid a contour passing through the pole at s=1.
                if boundary(None, &one, &mut remaining)? != 0 {
                    return Err(Error::NoConvergence);
                }
                return Ok(0);
            }
            let n = boundary(None, &t.abs(), &mut remaining)?;
            Ok(if t.is_sign_negative() { -n } else { n })
        };
        // The completed L-function rotated by exp(−i Arg ε / 2)
        // is real on the line, with conjugate values at points
        // reflected across it. Doubling the change of argument on
        // the right half of the rectangle counts the whole strip.
        let bottom = index(a)?;
        let top = if a == b {
            bottom
        } else if self.is_real() && a.neg() == *b {
            -bottom
        } else {
            index(b)?
        };
        usize::try_from(top - bottom).map_err(|_| Error::NoConvergence)
    }
}
