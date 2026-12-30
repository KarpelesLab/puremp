//! An owned nonempty sample for repeated order and probability queries.
use super::{
    Entry, Error, Float, Nearest, QuantileMethod, Rank, Result, RoundingMode, Vec, cmp, compare,
    num, working,
};
use core::ops::Range;

/// Empirical distribution with equal mass on each observation, including
/// duplicates. Construction sorts once. Probability queries then take
/// logarithmic time, and a quantile needs at most two indexed observations.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, stats::{Empirical, QuantileMethod}};
/// let f = |x| Float::from_f64(x, 80, Nearest);
/// let data = Empirical::new(&[5., 1., 1., 9.].map(f))?;
/// assert_eq!(data.cdf(&f(1.), 80)?, f(0.5));
/// assert_eq!(data.quantile(&f(0.5), 80)?, f(1.));
/// assert_eq!(data.quantile_with(&f(0.5), QuantileMethod::Linear, 80)?, f(3.));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Empirical {
    xs: Vec<Float>,
}

impl Empirical {
    /// Copies a nonempty sample of finite observations in sorted order.
    /// Use [`Self::from_vec`] to transfer ownership of an existing vector.
    pub fn new(xs: &[Float]) -> Result<Self> {
        if xs.is_empty() {
            return Err(Error::Domain);
        }
        working(1, xs)?;
        let mut entries: Vec<_> = xs.iter().map(Entry::new).collect();
        entries.sort_unstable_by(cmp);
        Ok(Self {
            xs: entries.into_iter().map(|e| e.value.clone()).collect(),
        })
    }

    /// Takes ownership of the sample and sorts in place.
    pub fn from_vec(mut xs: Vec<Float>) -> Result<Self> {
        if xs.is_empty() {
            return Err(Error::Domain);
        }
        working(1, &xs)?;
        xs.sort_unstable_by(compare);
        Ok(Self { xs })
    }

    /// All observations in ascending order, including repeated values.
    pub fn as_slice(&self) -> &[Float] {
        &self.xs
    }

    /// Returns the owned, sorted observations without copying.
    pub fn into_vec(self) -> Vec<Float> {
        self.xs
    }

    /// Smallest observation.
    pub fn min(&self) -> &Float {
        &self.xs[0]
    }

    /// Largest observation.
    pub fn max(&self) -> &Float {
        self.xs.last().unwrap()
    }

    /// Half-open range of observations equal to `x`. Its start counts
    /// observations strictly below `x`, and its end counts all at or below
    /// `x`. The signs of zero compare equal.
    pub fn equal_range(&self, x: &Float) -> Result<Range<usize>> {
        working(1, [x])?;
        let below = self.xs.partition_point(|v| v < x);
        let equal = self.xs[below..].partition_point(|v| v == x);
        Ok(below..below + equal)
    }

    fn fraction(&self, count: usize, p: u64, mode: RoundingMode) -> Result<Float> {
        // The numerator and denominator fit exactly, even at one output bit.
        let w = u64::from(usize::BITS);
        num(count, w).checked_div(&num(self.xs.len(), w), p, mode)
    }

    /// Probability mass at `x`, including all ties.
    pub fn pmf(&self, x: &Float, p: u64) -> Result<Float> {
        self.checked_pmf(x, p, Nearest)
    }

    /// Correctly rounded fraction of the observations equal to `x`.
    pub fn checked_pmf(&self, x: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        working(p, [x])?;
        self.fraction(self.equal_range(x)?.len(), p, mode)
    }

    /// Empirical distribution function P(X ≤ x).
    pub fn cdf(&self, x: &Float, p: u64) -> Result<Float> {
        self.checked_cdf(x, p, Nearest)
    }

    /// Correctly rounded fraction of observations at or below `x`.
    pub fn checked_cdf(&self, x: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        working(p, [x])?;
        self.fraction(self.xs.partition_point(|v| v <= x), p, mode)
    }

    /// Empirical survival probability P(X > x).
    pub fn sf(&self, x: &Float, p: u64) -> Result<Float> {
        self.checked_sf(x, p, Nearest)
    }

    /// Correctly rounded fraction strictly above `x`. Counts the upper
    /// tail directly, preserving it even when the CDF would round to one.
    pub fn checked_sf(&self, x: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        working(p, [x])?;
        let above = self.xs.len() - self.xs.partition_point(|v| v <= x);
        self.fraction(above, p, mode)
    }

    /// Inverse empirical CDF. Returns the least observation with CDF at
    /// least `q`, with `q = 0` giving the minimum. This uses
    /// [`QuantileMethod::InvertedCdf`]. Use [`Self::quantile_with`] for
    /// linear interpolation.
    pub fn quantile(&self, q: &Float, p: u64) -> Result<Float> {
        self.checked_quantile(q, p, Nearest)
    }

    /// Correctly rounded inverse empirical CDF.
    pub fn checked_quantile(&self, q: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        self.checked_quantile_with(q, QuantileMethod::InvertedCdf, p, mode)
    }

    /// Inverse survival probability. Returns the least observation
    /// whose strict upper tail is at most `q`.
    pub fn isf(&self, q: &Float, p: u64) -> Result<Float> {
        self.checked_isf(q, p, Nearest)
    }

    /// Correctly rounded inverse survival probability without subtracting
    /// `q` from one.
    pub fn checked_isf(&self, q: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        working(p, [q])?;
        // ceil(n(1-q)) - 1 = n - 1 - floor(nq), clamped at zero.
        // The rank helper scales q by one less than its size argument.
        let n = self.xs.len();
        let drop = Rank::new(n + 1, q, QuantileMethod::Lower)?.lo;
        self.xs[(n - 1).saturating_sub(drop)].checked_round(p, mode)
    }

    /// Sample quantile with the selected rank rule.
    pub fn quantile_with(&self, q: &Float, method: QuantileMethod, p: u64) -> Result<Float> {
        self.checked_quantile_with(q, method, p, Nearest)
    }

    /// Correctly rounded sample quantile using the stored order.
    pub fn checked_quantile_with(
        &self,
        q: &Float,
        method: QuantileMethod,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        working(p, [q])?;
        Rank::new(self.xs.len(), q, method)?.value(|i| &self.xs[i], p, mode)
    }

    /// Inverse empirical CDF for each probability in input order.
    pub fn quantiles(&self, qs: &[Float], p: u64) -> Result<Vec<Float>> {
        self.quantiles_with(qs, QuantileMethod::InvertedCdf, p)
    }

    /// Sample quantiles with a common rule, in input order.
    pub fn quantiles_with(
        &self,
        qs: &[Float],
        method: QuantileMethod,
        p: u64,
    ) -> Result<Vec<Float>> {
        self.checked_quantiles_with(qs, method, p, Nearest)
    }

    /// Correctly rounded batch of quantiles using the stored order.
    pub fn checked_quantiles_with(
        &self,
        qs: &[Float],
        method: QuantileMethod,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Vec<Float>> {
        working(p, qs)?;
        qs.iter()
            .map(|q| Rank::new(self.xs.len(), q, method)?.value(|i| &self.xs[i], p, mode))
            .collect()
    }

    /// Sample median with linear interpolation for an even sample size.
    pub fn median(&self, p: u64) -> Result<Float> {
        working(p, [])?;
        Rank::median(self.xs.len()).value(|i| &self.xs[i], p, Nearest)
    }

    /// Mean after removing `count` observations from each end.
    /// At least one observation must remain.
    pub fn trimmed_mean(&self, count: usize, p: u64) -> Result<Float> {
        if count > (self.xs.len() - 1) / 2 {
            return Err(Error::Domain);
        }
        super::super::mean(&self.xs[count..self.xs.len() - count], p)
    }
}
