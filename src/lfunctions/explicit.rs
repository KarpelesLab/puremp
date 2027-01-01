//! Finite spectral sums and arithmetic tests of explicit formulas.
use crate::{
    Complex, Error, Float, Int, Interval, Result,
    RoundingMode::{TowardNegative as Down, TowardPositive as Up},
    complex::certified::phase_bounds,
    special::bounds::Bounds as B,
};
use alloc::{vec, vec::Vec};

mod count;
pub use count::zeta_zero_count;
mod dirichlet;
pub use dirichlet::{DirichletWeilComparison, DirichletZeroTable};
mod landau;
mod recovery;
pub use recovery::{MangoldtPlan, MangoldtRecovery};
mod weil;
pub use weil::{WeilComparison, WeilKernel};

fn work(p: u64) -> Result<u64> {
    match p {
        0 => Err(Error::Domain),
        1..=8160 => Ok((p + 32).max(64)),
        _ => Err(Error::ResourceLimit),
    }
}

fn bounds(t: &Interval, w: u64) -> B {
    B {
        lo: t.lower().round(w, Down),
        hi: t.upper().round(w, Up),
    }
}

fn finish(t: &B, p: u64) -> Interval {
    Interval::new(t.lo.round(p, Down), t.hi.round(p, Up), p)
}

fn valid(t: &Interval) -> Result<u64> {
    let (a, b) = (t.lower(), t.upper());
    if t.precision() == 0 || !a.is_finite() || !b.is_finite() || a > b {
        return Err(Error::Domain);
    }
    let p = t.precision().max(a.precision()).max(b.precision());
    work(p)?;
    if [a, b]
        .iter()
        .any(|x| x.exponent().is_some_and(|e| e.unsigned_abs() > 1 << 56))
    {
        return Err(Error::ResourceLimit);
    }
    Ok(p)
}

/// Sorted, disjoint enclosures of distinct simple zeros of ζ on the
/// critical line at positive heights. Only certified constructors are
/// provided. Isolation covers a full segment of the line, whereas
/// certification of individual brackets can leave gaps. Neither
/// construction excludes zeros away from the line.
///
/// ```
/// use puremp::{Float, Interval, RoundingMode::Nearest, lfunctions::ZetaZeroTable};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let window = Interval::new(f(0.), f(30.), 96);
/// let table = ZetaZeroTable::isolate(&window, &f(1e-18), 512)?;
/// assert_eq!(table.ordinates().len(), 3);
/// let sum = table.checked_weighted_sum(|t| Ok(t.square()))?;
/// assert!(sum.lower() > &f(1200.) && sum.upper() < &f(1300.));
/// # Ok::<(), puremp::Error>(())
/// ```
#[doc = include_str!("../../docs/explicit_formula.md")]
#[derive(Clone, Debug)]
pub struct ZetaZeroTable {
    ordinates: Vec<Interval>,
    precision: u64,
    complete_through: Option<Float>,
}

impl ZetaZeroTable {
    /// Largest number of positive brackets accepted by [`Self::from_brackets`].
    pub const MAX_BRACKETS: usize = 131072;

    /// Certify all zeros on a critical-line segment of nonnegative
    /// heights. See [`Interval::hardy_z_zeros`] for limits, including
    /// the shared evaluation budget. A zero-free segment gives an empty table.
    pub fn isolate(window: &Interval, tolerance: &Float, budget: usize) -> Result<Self> {
        let precision = valid(window)?;
        if window.lower() < &Float::zero(1) {
            return Err(Error::Domain);
        }
        let ordinates = window.hardy_z_zeros(tolerance, budget)?;
        Ok(Self {
            ordinates,
            precision,
            complete_through: None,
        })
    }

    /// Verify individual brackets, for example after loading saved data.
    /// Requires 1 to 131072 disjoint, strictly increasing, positive brackets.
    /// Each must certify a sign change and exclude zero from the derivative
    /// range. An inconclusive bracket gives [`Error::NoConvergence`].
    pub fn from_brackets(brackets: &[Interval]) -> Result<Self> {
        Self::reload::<false>(brackets)
    }

    /// As [`Self::from_brackets`], using the `parallel` thread budget
    /// to check disjoint groups after validating the entire list.
    #[cfg(feature = "parallel")]
    pub fn from_brackets_parallel(brackets: &[Interval]) -> Result<Self> {
        Self::reload::<true>(brackets)
    }

    fn reload<const PARALLEL: bool>(brackets: &[Interval]) -> Result<Self> {
        if brackets.len() > Self::MAX_BRACKETS {
            return Err(Error::ResourceLimit);
        }
        if brackets
            .first()
            .is_some_and(|x| x.lower() <= &Float::zero(1))
        {
            return Err(Error::Domain);
        }
        let precision =
            verify_brackets::<PARALLEL>(brackets, false, Interval::verify_hardy_brackets)?;
        Ok(Self {
            ordinates: brackets.to_vec(),
            precision,
            complete_through: None,
        })
    }

    /// Combine two verified tables in linear time without reevaluating Z.
    /// The brackets must be pairwise disjoint, including their endpoints.
    /// Keeps the higher output precision and the largest certified cutoff.
    /// The result is subject to [`Self::MAX_BRACKETS`].
    pub fn merged(&self, other: &Self) -> Result<Self> {
        Ok(Self {
            ordinates: merge_ordinates(&self.ordinates, &other.ordinates, Self::MAX_BRACKETS)?,
            precision: self.precision.max(other.precision),
            complete_through: higher_cutoff(self.complete_through(), other.complete_through()),
        })
    }

    /// Positive ordinates, each included once.
    pub fn ordinates(&self) -> &[Interval] {
        &self.ordinates
    }

    /// Working precision for the output intervals.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Sum a real weight over the stored positive ordinates. The callback
    /// must enclose the weight on the entire input interval. No reflection,
    /// normalization or estimate of omitted terms is applied.
    pub fn checked_weighted_sum(
        &self,
        weight: impl FnMut(&Interval) -> Result<Interval>,
    ) -> Result<Interval> {
        weighted_sum(self.ordinates(), self.precision, weight)
    }
}

// Each input already proves simplicity and strict ordering. Comparing the
// two front brackets rules out double counting without any Hardy evaluations.
fn merge_ordinates(mut a: &[Interval], mut b: &[Interval], limit: usize) -> Result<Vec<Interval>> {
    let len = a
        .len()
        .checked_add(b.len())
        .filter(|&n| n <= limit)
        .ok_or(Error::ResourceLimit)?;
    let mut out = Vec::with_capacity(len);
    while let ([x, xs @ ..], [y, ys @ ..]) = (a, b) {
        if x.upper() < y.lower() {
            out.push(x.clone());
            a = xs;
        } else if y.upper() < x.lower() {
            out.push(y.clone());
            b = ys;
        } else {
            return Err(Error::Domain);
        }
    }
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    Ok(out)
}

// Adding disjoint, certified zeros cannot invalidate a full-strip count.
// No new completeness claim follows merely from having a larger table.
fn higher_cutoff(a: Option<&Float>, b: Option<&Float>) -> Option<Float> {
    if a >= b { a.cloned() } else { b.cloned() }
}

fn weighted_sum(
    ordinates: &[Interval],
    p: u64,
    mut weight: impl FnMut(&Interval) -> Result<Interval>,
) -> Result<Interval> {
    let w = work(p)?;
    let mut total = B::integer(0, w);
    for t in ordinates {
        let y = weight(t)?;
        valid(&y)?;
        total = total.add(&bounds(&y, w));
    }
    Ok(finish(&total, p))
}

// For an even Hardy function, exact reflection preserves sign changes
// and exclusion of zero from the derivative range. This also lets us
// pair conjugate contributions to transforms with real coefficients.
fn paired(brackets: &[Interval], even: bool) -> (&[Interval], bool) {
    if even && brackets.len().is_multiple_of(2) {
        let (left, right) = brackets.split_at(brackets.len() / 2);
        if left
            .iter()
            .rev()
            .zip(right)
            .all(|(a, b)| a.lower().neg() == *b.upper() && a.upper().neg() == *b.lower())
        {
            return (right, true);
        }
    }
    (brackets, false)
}

fn verify_brackets<const PARALLEL: bool>(
    brackets: &[Interval],
    even: bool,
    check: impl Fn(&[Interval], u64) -> Result<()> + Sync,
) -> Result<u64> {
    if brackets.is_empty() {
        return Err(Error::Domain);
    }
    if brackets.len() > DirichletZeroTable::MAX_BRACKETS {
        return Err(Error::ResourceLimit);
    }
    let mut precision = 1;
    let mut last = None;
    for t in brackets {
        precision = precision.max(t.hardy_precision()?);
        if last.is_some_and(|prev| t.lower() <= prev) || t.lower() == t.upper() {
            return Err(Error::Domain);
        }
        last = Some(t.upper());
    }
    let (unique, _) = paired(brackets, even);
    #[cfg(feature = "parallel")]
    if PARALLEL {
        for result in crate::parallel::chunks(unique.len(), 2, |r| check(&unique[r], precision)) {
            result?;
        }
        return Ok(precision);
    }
    check(unique, precision)?;
    Ok(precision)
}

fn square(x: &B) -> Result<B> {
    let mut y = x.mul(x)?;
    if y.lo.is_sign_negative() {
        y.lo = Float::zero(x.lo.precision());
    }
    Ok(y)
}
