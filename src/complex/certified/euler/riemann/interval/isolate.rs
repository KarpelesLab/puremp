//! Cover an interval with certified zero-free or strictly monotone pieces.
use super::{Down, Error, Float, HardyLine, Interval, Result, threshold, validate};
use alloc::{vec, vec::Vec};

struct Sample {
    x: Float,
    z: Interval,
}

impl Sample {
    fn new(line: &impl HardyLine, x: Float, p: u64, remaining: &mut usize) -> Result<Self> {
        *remaining = remaining.checked_sub(1).ok_or(Error::ResourceLimit)?;
        // A directed low-precision sign and magnitude bound usually
        // suffice for subdivision. Shorten only exactly representable
        // heights and fall back if the sign is ambiguous.
        if p > 32 {
            let short = x.round(32, super::Nearest);
            if short == x
                && let Ok(v) = line.sample(&short, false, 64)
            {
                let z = Interval::new(v.lo, v.hi, 64);
                if !z.contains_zero() {
                    return Ok(Self { x, z });
                }
            }
        }
        let z = line.range(&Interval::new(x.clone(), x.clone(), p), false)?;
        if z.contains_zero() {
            return Err(Error::NoConvergence);
        }
        Ok(Self { x, z })
    }

    fn magnitude_lower(&self) -> Float {
        if self.z.lower().is_sign_negative() {
            self.z.upper().neg()
        } else {
            self.z.lower().clone()
        }
    }
}

// Let h be the width, M ≥ |Z″|, A and B lower bounds on the endpoint
// magnitudes. If the signs differ and A+B > M h²/2, Z′ has constant
// strict sign. Indeed the slope of the chord is the average of Z′,
// and at every point Z′ differs from this average by at most M h/2.
//
// For equal signs, orient Z to be positive at both ends. At fraction
// u of the width the interpolation error is at most M h² u(1−u)/2.
// The chord is ≥ A(1−u)² + B u² + (A+B)u(1−u). The first two terms
// contribute at least 2 min(A,B) u(1−u), giving a zero exclusion test.
fn resolved(
    line: &impl HardyLine,
    t: &Interval,
    a: &Sample,
    b: &Sample,
    crossing: bool,
) -> Result<bool> {
    let w = (t.precision() + 32).max(48);
    let limit = threshold(t, line.bounds(t)?[2], w)?;
    let (x, y) = (a.magnitude_lower(), b.magnitude_lower());
    let mut lower = x.add(&y, w, Down);
    if !crossing {
        let small = if x < y { x } else { y };
        lower = lower.add(&small.checked_ldexp(1)?, w, Down);
    }
    Ok(lower > limit)
}

// The monotonicity proof applies to the full piece, even when it is
// already narrower than the tolerance. Reuse the two endpoint calls
// charged by Sample::new and pay only for new Newton evaluations.
fn refine(
    line: &impl HardyLine,
    t: &Interval,
    a: &Sample,
    b: &Sample,
    tolerance: &Float,
    remaining: &mut usize,
) -> Result<Interval> {
    let root = t.newton_root_joint(
        |x| {
            if x.lower() == &a.x && x.upper() == &a.x {
                Ok(a.z.clone())
            } else if x.lower() == &b.x && x.upper() == &b.x {
                Ok(b.z.clone())
            } else {
                line.range(x, false)
            }
        },
        |mid, bracket| super::step(line, mid.lower(), bracket),
        tolerance,
        remaining.saturating_add(2),
    )?;
    *remaining -= root.evaluations - 2;
    Ok(root.enclosure)
}

impl Interval {
    /// Isolate every zero of Hardy Z in this interval, including when
    /// its endpoints have the same sign. On success, the returned closed
    /// intervals are sorted, pairwise disjoint and at most `tolerance`
    /// wide. Each contains exactly one simple zero. There are no other
    /// zeros in the input interval. An empty vector certifies no zeros.
    ///
    /// Requires `complex` and `interval`. Input limits are those of
    /// [`Self::checked_hardy_z`]. A nonpositive or nonfinite tolerance
    /// gives [`Error::Domain`]. The shared `budget` counts evaluations of
    /// Z and Z′ for both subdivision and refinement. Exhausting it gives
    /// [`Error::ResourceLimit`]. An unresolved sign or subdivision at the
    /// available precision gives [`Error::NoConvergence`]. An endpoint
    /// zero or a multiple zero can prevent certification. Errors never
    /// return a partial list.
    ///
    /// ```
    /// use puremp::{Float, Interval, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 96, Nearest);
    /// let t = Interval::new(f(282.), f(284.), 96);
    /// let roots = t.hardy_z_zeros(&f(1e-20), 128)?;
    /// assert_eq!(roots.len(), 2);
    /// assert!(roots[0].upper() < &f(283.) && roots[1].lower() > &f(283.));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn hardy_z_zeros(&self, tolerance: &Float, budget: usize) -> Result<Vec<Self>> {
        super::Riemann.zeros(self, tolerance, budget)
    }
}

pub(super) fn zeros(
    line: &impl HardyLine,
    window: &Interval,
    tolerance: &Float,
    budget: usize,
) -> Result<Vec<Interval>> {
    let p = validate(window)?;

    if !tolerance.is_finite() || tolerance.is_zero() || tolerance.is_sign_negative() {
        return Err(Error::Domain);
    }
    let mut remaining = budget;
    let mut roots = Vec::new();
    // If Z is even, a single search on a symmetric interval proves
    // both halves. No crossing piece can touch 0 since Z′(0)=0
    // and the proof requires a strict derivative sign throughout.
    let reflect = line.even() && window.lower().neg() == *window.upper();
    let start = if reflect {
        Float::zero(p)
    } else {
        window.lower().clone()
    };
    let mut left = Sample::new(line, start, p, &mut remaining)?;
    if window.lower() == window.upper() {
        return Ok(roots);
    }
    let mut pending = vec![Sample::new(
        line,
        window.upper().clone(),
        p,
        &mut remaining,
    )?];
    // Process the left child first. Every split point is sampled only
    // once and becomes the shared endpoint of its two children.
    while let Some(right) = pending.pop() {
        let t = Interval::new(left.x.clone(), right.x.clone(), p);
        let crossing = left.z.lower().is_sign_negative() != right.z.lower().is_sign_negative();
        if !resolved(line, &t, &left, &right, crossing)? {
            let mid = t.midpoint();
            if mid <= left.x || mid >= right.x {
                return Err(Error::NoConvergence);
            }
            pending.push(right);
            pending.push(Sample::new(line, mid, p, &mut remaining)?);
            continue;
        }
        if crossing {
            // Two crossing pieces cannot share an endpoint. Their
            // strict derivative signs there would have to disagree.
            roots.push(refine(line, &t, &left, &right, tolerance, &mut remaining)?);
        }
        left = right;
    }
    if reflect {
        debug_assert!(roots.first().is_none_or(|r| r.lower() > &Float::zero(p)));
        let mut all = Vec::with_capacity(2 * roots.len());
        all.extend(roots.iter().rev().map(Interval::neg));
        all.extend(roots);
        return Ok(all);
    }
    Ok(roots)
}
