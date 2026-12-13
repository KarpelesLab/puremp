//! Descriptive statistics, continuous and discrete probability laws and fitting.
//!
//! Each computation takes an output precision in binary bits. Inputs and
//! parameters retain their own precision internally, with additional guard
//! bits and nearest-even arithmetic. Means use compensated summation and
//! moments use centered data. Ordinary methods give estimates. Severe cancellation,
//! ill-conditioned data and extreme distribution tails can cost accuracy.
//!
//! For correctly rounded univariate distribution results, use `checked_pdf` (or
//! `checked_pmf`), `checked_cdf` and `checked_sf` with a rounding mode.
//! Logarithmic versions include `checked_logpdf`, `checked_logpmf`,
//! `checked_logcdf` and `checked_logsf`. Continuous univariate laws also provide
//! `checked_quantile` and `checked_isf`. These methods use directed arithmetic and
//! certified special functions. They return [`Error::ResourceLimit`] if
//! rounding cannot be determined with up to 4096 additional bits or the
//! working precision exceeds 2²⁴ bits. Limits of [`crate::special`] apply
//! to intermediate arguments. Direct `sf` and `isf` calls preserve small
//! upper tails without first forming a probability close to one.
//!
//! [`Binomial`], [`Poisson`], [`Geometric`], [`Hypergeometric`] and
//! [`NegativeBinomial`] take integer counts. Their `quantile` and `isf`
//! methods return the least qualifying support point as a u64.
//! [`Categorical`] takes a zero-based index and [`Multinomial`] accepts a vector
//! of counts. [`Dirichlet`] models the corresponding probability vector.
//! See [`fit`] for likelihood
//! estimation and confidence limits. [`StreamingStats`] and
//! [`StreamingCovariance`] summarize data in a single pass.
//!
//! Empty data, unequal sample lengths, nonfinite observations or arguments,
//! zero precision and invalid distribution parameters return [`Error::Domain`].
//! Working precision at or above `2^30` bits returns [`Error::ResourceLimit`].
//! Quantile interpolation can require twice the usual working precision.
//! [`Error::Overflow`] covers size arithmetic, input leading binary exponents
//! of magnitude at least `2^56`, and unrepresentable tail probabilities.
//! Checked elementary function errors propagate.
//!
//! ```
//! use puremp::{Float, Int, RoundingMode::Nearest, stats::{mean, variance, Normal}};
//! let values = [2, 4, 6, 8].map(|n| Float::from_int(&Int::from(n), 100, Nearest));
//! assert_eq!(mean(&values, 100)?, variance(&values, 100)?); // both 5
//! let standard = Normal::standard(100)?;
//! assert_eq!(standard.cdf(&Float::zero(100), 100)?.to_f64(), 0.5);
//! let tail = Float::from_int_exp(&Int::ONE, -200, 100, Nearest);
//! let cutoff = standard.checked_isf(&tail, 128, Nearest)?;
//! assert_eq!(standard.checked_sf(&cutoff, 100, Nearest)?, tail);
//! # Ok::<(), puremp::Error>(())
//! ```
#![doc = include_str!("../docs/stats.md")]

use crate::{Error, Float, Int, Result, RoundingMode::Nearest};
use alloc::vec::Vec;

mod bayes;
pub use bayes::Dirichlet;
mod discrete;
pub use discrete::{
    Binomial, Categorical, Geometric, Hypergeometric, Multinomial, NegativeBinomial, Poisson,
};
mod distributions;
pub use distributions::{
    Beta, Cauchy, ChiSquared, FisherF, Gamma, LogNormal, Logistic, Pareto, StudentT, Weibull,
};
pub mod fit;
mod goodness;
pub use goodness::{GoodnessOfFit, anderson_darling_test, kolmogorov_smirnov_test};
#[cfg(feature = "parallel")]
pub use goodness::{anderson_darling_test_parallel, kolmogorov_smirnov_test_parallel};
mod inference;
pub use inference::{
    Alternative, LinearRegression, TestResult, bootstrap_interval, bootstrap_mean_interval,
    chi_square_test, linear_regression, one_sample_t_test, welch_t_test,
};
#[cfg(feature = "parallel")]
pub use inference::{bootstrap_interval_parallel, bootstrap_mean_interval_parallel};
#[cfg(feature = "linalg")]
mod multivariate;
#[cfg(feature = "linalg")]
pub use multivariate::MultivariateNormal;
#[cfg(feature = "linalg")]
mod regression;
#[cfg(feature = "linalg")]
pub use regression::{
    LogisticRegression, MultipleLinearRegression, logistic_regression, multiple_linear_regression,
};
mod sample;
mod stream;
pub use fit::{
    ConfidenceInterval, binomial_proportion_interval, exponential_rate_interval,
    normal_mean_interval, poisson_rate_interval,
};
pub use stream::{StreamingCovariance, StreamingStats};

fn top(x: &Float) -> Option<i128> {
    x.exponent()
        .map(|e| i128::from(e) + i128::from(x.precision()) - 1)
}
fn working<'a>(p: u64, values: impl IntoIterator<Item = &'a Float>) -> Result<u64> {
    if p == 0 {
        return Err(Error::Domain);
    }
    let mut w = p;
    let mut count = 0usize;
    for x in values {
        if !x.is_finite() {
            return Err(Error::Domain);
        }
        if top(x).is_some_and(|e| e.abs() >= 1 << 56) {
            return Err(Error::Overflow);
        }
        w = w.max(x.precision());
        count += 1;
    }
    let w = w
        .checked_add(32 + u64::from(usize::BITS - count.leading_zeros()))
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}
fn num(n: usize, p: u64) -> Float {
    Float::from_int(&Int::from(n), p, Nearest)
}
fn half(p: u64) -> Float {
    Float::from_int_exp(&Int::ONE, -1, p, Nearest)
}
fn probability(q: &Float, w: u64) -> Result<Float> {
    if (q.is_sign_negative() && !q.is_zero()) || q > &num(1, w) {
        return Err(Error::Domain);
    }
    Ok(q.round(w, Nearest))
}

// Neumaier summation retains a low-order correction when either the
// accumulator or the new term is the larger one.
fn sum(values: impl Iterator<Item = Float>, w: u64) -> Float {
    let mut sum = Float::zero(w);
    let mut correction = Float::zero(w);
    for x in values {
        let next = &sum + &x;
        let low = if sum.abs() >= x.abs() {
            (&sum - &next) + x
        } else {
            (&x - &next) + sum
        };
        correction = correction + low;
        sum = next;
    }
    sum + correction
}

fn average(xs: &[Float], w: u64) -> Result<Float> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    Ok(sum(xs.iter().map(|x| x.round(w, Nearest)), w) / num(xs.len(), w))
}

// A mean can be orders of magnitude larger than the deviations. Keep
// its rounding residual separate so the centering step can recover it.
fn centered(xs: &[Float], w: u64) -> Result<impl Iterator<Item = Float> + '_> {
    let center = average(xs, w)?;
    let correction = sum(xs.iter().map(|x| x - &center), w) / num(xs.len(), w);
    Ok(xs.iter().map(move |x| &(x - &center) - &correction))
}

/// Arithmetic mean of a nonempty sample.
pub fn mean(xs: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs)?;
    Ok(average(xs, w)?.round(precision, Nearest))
}

fn second(xs: &[Float], sample: bool, w: u64) -> Result<Float> {
    if xs.len() <= usize::from(sample) {
        return Err(Error::Domain);
    }
    let s = sum(centered(xs, w)?.map(|d| &d * &d), w);
    Ok(s / num(xs.len() - usize::from(sample), w))
}

/// Population variance, dividing the centered sum of squares by `n`.
pub fn variance(xs: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs)?;
    Ok(second(xs, false, w)?.round(precision, Nearest))
}

/// Sample variance with Bessel's correction. Requires at least two observations.
pub fn sample_variance(xs: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs)?;
    Ok(second(xs, true, w)?.round(precision, Nearest))
}

/// Population standard deviation.
pub fn std_dev(xs: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs)?;
    second(xs, false, w)?.checked_sqrt(precision, Nearest)
}

/// Square root of [`sample_variance`]. Requires at least two observations.
pub fn sample_std_dev(xs: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs)?;
    second(xs, true, w)?.checked_sqrt(precision, Nearest)
}

fn cross(xs: &[Float], ys: &[Float], w: u64) -> Result<Float> {
    if xs.len() != ys.len() {
        return Err(Error::Domain);
    }
    let pairs = centered(xs, w)?.zip(centered(ys, w)?);
    Ok(sum(pairs.map(|(x, y)| x * y), w))
}

/// Population covariance of equally sized paired samples, with divisor `n`.
pub fn covariance(xs: &[Float], ys: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs.iter().chain(ys))?;
    cross(xs, ys, w)?.checked_div(&num(xs.len(), w), precision, Nearest)
}

/// Covariance with divisor `n-1`. Requires at least two pairs.
pub fn sample_covariance(xs: &[Float], ys: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs.iter().chain(ys))?;
    if xs.len() < 2 {
        return Err(Error::Domain);
    }
    cross(xs, ys, w)?.checked_div(&num(xs.len() - 1, w), precision, Nearest)
}

/// Pearson correlation. Returns [`Error::Domain`] when either sample is
/// constant or there are fewer than two pairs.
pub fn correlation(xs: &[Float], ys: &[Float], precision: u64) -> Result<Float> {
    let w = working(precision, xs.iter().chain(ys))?;
    let numerator = cross(xs, ys, w)?;
    let den = (second(xs, false, w)? * second(ys, false, w)?).sqrt(w, Nearest) * num(xs.len(), w);
    if den.is_zero() {
        return Err(Error::Domain);
    }
    let r = numerator.checked_div(&den, precision, Nearest)?;
    let limit = num(1, precision);
    if r.abs() > limit {
        Ok(if r.is_sign_negative() { -limit } else { limit })
    } else {
        Ok(r)
    }
}

// Start at the nearer endpoint. Computing (1-t)*a + t*b directly would
// discard t*a for tiny t, even if a and t*b cancel completely.
fn interpolate(a: &Float, b: &Float, t: Float, p: u64) -> Result<Float> {
    let w = t.precision();
    let (a, b, t) = if t > half(w) {
        (b, a, num(1, w) - t)
    } else {
        (a, b, t)
    };
    if t.is_zero() {
        return Ok(a.round(p, Nearest));
    }
    let wide = w + a.precision().max(b.precision()) + 2;
    if wide >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    let base = t.checked_fma(b, a, wide, Nearest)?;
    (-t).checked_fma(a, &base, p, Nearest)
}

/// Sample quantile with linear interpolation at zero-based index
/// `q (n − 1)` in sorted order (Hyndman–Fan type 7). Requires `0 ≤ q ≤ 1`.
/// Selects the required ranks in linear time without moving the input.
pub fn quantile(xs: &[Float], q: &Float, precision: u64) -> Result<Float> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    let w = working(precision, xs.iter().chain([q]))?;
    let index = probability(q, w)? * num(xs.len() - 1, w);
    let i = index
        .floor()
        .and_then(|n| n.to_u64())
        .ok_or(Error::Overflow)? as usize;
    let t = index - num(i, w);
    // Validation above excludes NaNs. The two endpoints need no scratch.
    let cmp = |a: &&Float, b: &&Float| a.partial_cmp(b).unwrap();
    if t.is_zero() && (i == 0 || i == xs.len() - 1) {
        let x = if i == 0 {
            xs.iter().min_by(cmp)
        } else {
            xs.iter().max_by(cmp)
        };
        return Ok(x.unwrap().round(precision, Nearest));
    }
    let mut refs: Vec<_> = xs.iter().collect();
    if t.is_zero() {
        return Ok(refs
            .select_nth_unstable_by(i, cmp)
            .1
            .round(precision, Nearest));
    }
    // Find the adjacent rank by scanning just the smaller partition.
    if i < xs.len() / 2 {
        let (left, upper, _) = refs.select_nth_unstable_by(i + 1, cmp);
        interpolate(
            left.iter().copied().max_by(cmp).unwrap(),
            upper,
            t,
            precision,
        )
    } else {
        let (_, lower, right) = refs.select_nth_unstable_by(i, cmp);
        interpolate(
            lower,
            right.iter().copied().min_by(cmp).unwrap(),
            t,
            precision,
        )
    }
}

/// Median. For even lengths this averages the two central observations.
pub fn median(xs: &[Float], precision: u64) -> Result<Float> {
    quantile(xs, &half(1), precision)
}

/// Normal distribution with finite mean and strictly positive standard deviation.
#[derive(Clone, Debug, PartialEq)]
pub struct Normal {
    mean: Float,
    std_dev: Float,
}

impl Normal {
    /// Constructs a normal distribution with the given mean and standard deviation.
    pub fn new(mean: Float, std_dev: Float) -> Result<Self> {
        working(1, [&mean, &std_dev])?;
        if std_dev.is_sign_negative() || std_dev.is_zero() {
            return Err(Error::Domain);
        }
        Ok(Self { mean, std_dev })
    }
    /// Standard normal, with mean zero and standard deviation one.
    pub fn standard(precision: u64) -> Result<Self> {
        working(precision, [])?;
        Self::new(Float::zero(precision), num(1, precision))
    }
    /// Mean parameter.
    pub fn mean(&self) -> &Float {
        &self.mean
    }
    /// Standard deviation parameter.
    pub fn std_dev(&self) -> &Float {
        &self.std_dev
    }
    fn standardized(&self, x: &Float, p: u64) -> Result<(Float, u64)> {
        let w = working(p, [x, &self.mean, &self.std_dev])?;
        let diff = x.sub(&self.mean, w, Nearest);
        Ok((&diff / &self.std_dev, w))
    }
    /// Probability density.
    pub fn pdf(&self, x: &Float, precision: u64) -> Result<Float> {
        let (z, w) = self.standardized(x, precision)?;
        let exponent = -(&z * &z) * half(w);
        let denominator = &(num(2, w) * Float::pi(w, Nearest)).sqrt(w, Nearest) * &self.std_dev;
        exponent
            .checked_exp(w, Nearest)?
            .checked_div(&denominator, precision, Nearest)
    }
    fn tail(&self, x: &Float, p: u64, upper: bool) -> Result<Float> {
        let (z, w) = self.standardized(x, p)?;
        let a = if upper { z } else { -z } / num(2, w).sqrt(w, Nearest);
        if top(&a).is_some_and(|e| e >= 31) {
            return if a.is_sign_negative() {
                Ok(num(1, p))
            } else {
                Err(Error::Overflow)
            };
        }
        Ok((a.checked_erfc(w, Nearest)? * half(w)).round(p, Nearest))
    }
    /// Cumulative probability `P(X ≤ x)`, using erfc to preserve the lower tail.
    pub fn cdf(&self, x: &Float, precision: u64) -> Result<Float> {
        self.tail(x, precision, false)
    }
    /// Survival probability `P(X > x)`, evaluated directly in the upper tail.
    pub fn sf(&self, x: &Float, precision: u64) -> Result<Float> {
        self.tail(x, precision, true)
    }
    /// Inverse cumulative probability. The endpoints map to negative and
    /// positive infinity. Bisection uses erf near the center and erfc in
    /// the tails so small probabilities are never subtracted from one.
    pub fn quantile(&self, q: &Float, precision: u64) -> Result<Float> {
        let w = working(precision, [q, &self.mean, &self.std_dev])?;
        let q = probability(q, w)?;
        let one = num(1, w);
        if q.is_zero() {
            return Ok(Float::neg_infinity(precision));
        }
        if q == one {
            return Ok(Float::infinity(precision));
        }
        if q == half(w) {
            return Ok(self.mean.round(precision, Nearest));
        }
        let negative = q < half(w);
        let tail = if negative { q } else { &one - &q } * num(2, w);
        let center = tail > half(w);
        let target = if center { &one - &tail } else { tail };
        let mut lo = Float::zero(w);
        let mut hi = if center { &target + &target } else { one };
        while !center && hi.checked_erfc(w, Nearest)? > target {
            lo = hi;
            hi = &lo + &lo;
            if top(&hi).is_some_and(|e| e >= 31) {
                return Err(Error::Overflow);
            }
        }
        let h = half(w);
        for _ in 0..w + 2 {
            let mid = &(&lo + &hi) * &h;
            if mid == lo || mid == hi {
                break;
            }
            let left = if center {
                mid.checked_erf(w, Nearest)? < target
            } else {
                mid.checked_erfc(w, Nearest)? > target
            };
            if left {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let z = (&lo + &hi) * h * num(2, w).sqrt(w, Nearest);
        let offset = &z * &self.std_dev;
        Ok(self
            .mean
            .add(&if negative { -offset } else { offset }, precision, Nearest))
    }
}

/// Exponential distribution parameterized by a strictly positive rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Exponential {
    rate: Float,
}

impl Exponential {
    /// Creates a distribution with density `λ exp(−λ x)` on `x ≥ 0`.
    pub fn new(rate: Float) -> Result<Self> {
        working(1, [&rate])?;
        if rate.is_sign_negative() || rate.is_zero() {
            return Err(Error::Domain);
        }
        Ok(Self { rate })
    }
    /// Rate parameter `λ`.
    pub fn rate(&self) -> &Float {
        &self.rate
    }
    fn scaled(&self, x: &Float, p: u64) -> Result<(Float, u64)> {
        let w = working(p, [x, &self.rate])?;
        Ok((x.mul(&self.rate, w, Nearest), w))
    }
    /// Probability density, zero below the support.
    pub fn pdf(&self, x: &Float, precision: u64) -> Result<Float> {
        let (t, w) = self.scaled(x, precision)?;
        if t.is_sign_negative() && !t.is_zero() {
            return Ok(Float::zero(precision));
        }
        (-t).checked_exp(w, Nearest)?
            .checked_mul(&self.rate, precision, Nearest)
    }
    /// Survival probability `P(X > x)` without subtraction from one.
    pub fn sf(&self, x: &Float, precision: u64) -> Result<Float> {
        let (t, _) = self.scaled(x, precision)?;
        if t.is_sign_negative() {
            return Ok(num(1, precision));
        }
        (-t).checked_exp(precision, Nearest)
    }
    /// Cumulative probability computed with `expm1` to preserve small values.
    pub fn cdf(&self, x: &Float, precision: u64) -> Result<Float> {
        let (t, w) = self.scaled(x, precision)?;
        if t.is_zero() || t.is_sign_negative() {
            return Ok(Float::zero(precision));
        }
        if t > num(w as usize, w) {
            return Ok(num(1, precision));
        }
        Ok(-(-t).checked_expm1(precision, Nearest)?)
    }
    /// Inverse cumulative probability `−ln(1−q)/λ`, with `q=1` mapping
    /// to positive infinity. Preserves the small difference from one.
    pub fn quantile(&self, q: &Float, precision: u64) -> Result<Float> {
        let w = working(precision, [q, &self.rate])?;
        let q = probability(q, w)?;
        if q.is_zero() {
            return Ok(Float::zero(precision));
        }
        if q == num(1, w) {
            return Ok(Float::infinity(precision));
        }
        let t = -(-q).checked_log1p(w, Nearest)?;
        t.checked_div(&self.rate, precision, Nearest)
    }
}

/// Continuous uniform distribution over a finite interval of positive length.
#[derive(Clone, Debug, PartialEq)]
pub struct Uniform {
    lower: Float,
    upper: Float,
}

impl Uniform {
    /// Constructs a uniform distribution on `[lower, upper]`.
    pub fn new(lower: Float, upper: Float) -> Result<Self> {
        working(1, [&lower, &upper])?;
        if lower >= upper {
            return Err(Error::Domain);
        }
        Ok(Self { lower, upper })
    }
    /// Lower endpoint.
    pub fn lower(&self) -> &Float {
        &self.lower
    }
    /// Upper endpoint.
    pub fn upper(&self) -> &Float {
        &self.upper
    }
    fn width(&self, x: &Float, p: u64) -> Result<(Float, u64)> {
        let w = working(p, [x, &self.lower, &self.upper])?;
        Ok((self.upper.sub(&self.lower, w, Nearest), w))
    }
    /// Density `1/(upper-lower)` on the closed interval, zero outside.
    pub fn pdf(&self, x: &Float, precision: u64) -> Result<Float> {
        let (width, w) = self.width(x, precision)?;
        if x < &self.lower || x > &self.upper {
            return Ok(Float::zero(precision));
        }
        num(1, w).checked_div(&width, precision, Nearest)
    }
    /// Cumulative probability `P(X ≤ x)`.
    pub fn cdf(&self, x: &Float, precision: u64) -> Result<Float> {
        let (width, w) = self.width(x, precision)?;
        if x <= &self.lower {
            return Ok(Float::zero(precision));
        }
        if x >= &self.upper {
            return Ok(num(1, precision));
        }
        x.sub(&self.lower, w, Nearest)
            .checked_div(&width, precision, Nearest)
    }
    /// Survival probability `P(X > x)`, avoiding cancellation near the upper endpoint.
    pub fn sf(&self, x: &Float, precision: u64) -> Result<Float> {
        let (width, w) = self.width(x, precision)?;
        if x <= &self.lower {
            return Ok(num(1, precision));
        }
        if x >= &self.upper {
            return Ok(Float::zero(precision));
        }
        self.upper
            .sub(x, w, Nearest)
            .checked_div(&width, precision, Nearest)
    }
    /// Inverse cumulative probability by linear interpolation.
    pub fn quantile(&self, q: &Float, precision: u64) -> Result<Float> {
        let (_, w) = self.width(q, precision)?;
        let q = probability(q, w)?;
        interpolate(&self.lower, &self.upper, q, precision)
    }
}
