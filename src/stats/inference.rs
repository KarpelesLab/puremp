//! Classical tests, line fitting and resampling. These are numerical
//! estimates for independent observations. Confidence levels and p-values
//! assume the statistical model specified for each method.
use super::*;
use crate::RandomSource;

/// Alternative hypothesis for a mean or a difference of means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alternative {
    /// The parameter is below its null value.
    Less,
    /// The parameter is above its null value.
    Greater,
    /// The parameter differs from its null value in either direction.
    TwoSided,
}

/// Test statistic, reference degrees of freedom and tail probability.
#[derive(Clone, Debug, PartialEq)]
pub struct TestResult {
    /// Signed t statistic or nonnegative Pearson statistic.
    pub statistic: Float,
    /// Degrees of freedom of the reference distribution, possibly fractional.
    pub degrees_of_freedom: Float,
    /// Tail probability under the null hypothesis.
    pub p_value: Float,
}

fn t_test(
    diff: Float,
    variance: Float,
    df: Float,
    side: Alternative,
    p: u64,
    w: u64,
) -> Result<TestResult> {
    if variance.is_zero() {
        return Err(Error::Domain);
    }
    let t = diff.checked_div(&variance.checked_sqrt(w, Nearest)?, w, Nearest)?;
    let dist = StudentT::new(df.clone())?;
    let prob = match side {
        Alternative::Less => dist.cdf(&t, w)?,
        Alternative::Greater => dist.sf(&t, w)?,
        Alternative::TwoSided => dist.sf(&t.abs(), w)?.checked_ldexp(1)?,
    };
    Ok(TestResult {
        statistic: t.checked_round(p, Nearest)?,
        degrees_of_freedom: df.checked_round(p, Nearest)?,
        p_value: prob.checked_round(p, Nearest)?,
    })
}

/// One-sample Student t test for a specified mean, assuming independent
/// normal observations. Requires a nonzero sample variance.
pub fn one_sample_t_test(
    xs: &[Float],
    null: &Float,
    alternative: Alternative,
    bits: u64,
) -> Result<TestResult> {
    let w = working(bits, xs.iter().chain([null]))?.max(96);
    let n = num(xs.len(), w);
    let variance = second(xs, true, w)? / &n;
    let centered: Vec<_> = xs.iter().map(|x| x.sub(null, w, Nearest)).collect();
    let diff = Float::checked_sum(&centered, w, Nearest)? / &n;
    t_test(diff, variance, num(xs.len() - 1, w), alternative, bits, w)
}

/// Welch's test of a zero difference between the means of two independent
/// samples. The sign follows x minus y. Requires at least two observations
/// per group, with a nonconstant sample in at least one group. Uses the
/// Welch–Satterthwaite approximation for unequal variances.
pub fn welch_t_test(
    xs: &[Float],
    ys: &[Float],
    alternative: Alternative,
    bits: u64,
) -> Result<TestResult> {
    let w = working(bits, xs.iter().chain(ys))?.max(96);
    let a = second(xs, true, w)? / num(xs.len(), w);
    let b = second(ys, true, w)? / num(ys.len(), w);
    let v = &a + &b;
    if v.is_zero() {
        return Err(Error::Domain);
    }
    let df = &v * &v / (&a * &a / num(xs.len() - 1, w) + &b * &b / num(ys.len() - 1, w));
    let diff = average(xs, w)? - average(ys, w)?;
    t_test(diff, v, df, alternative, bits, w)
}

/// Pearson goodness-of-fit test against fixed expected counts. Requires at
/// least two categories, nonnegative observations, positive expectations
/// and equal totals for the stored values. Uses the asymptotic chi-square
/// reference with k−1 degrees of freedom. Small expected counts can make
/// this approximation unreliable. No parameters are fitted to the sample.
pub fn chi_square_test(observed: &[Float], expected: &[Float], bits: u64) -> Result<TestResult> {
    let w = working(bits, observed.iter().chain(expected))?.max(96);
    if observed.len() < 2
        || observed.len() != expected.len()
        || observed
            .iter()
            .any(|x| x.is_sign_negative() && !x.is_zero())
        || expected.iter().any(|x| x.is_sign_negative() || x.is_zero())
    {
        return Err(Error::Domain);
    }
    let values: Vec<_> = observed
        .iter()
        .cloned()
        .chain(expected.iter().map(Float::neg))
        .collect();
    if !Float::checked_sum(&values, w, Nearest)?.is_zero() {
        return Err(Error::Domain);
    }
    let statistic = sum(
        observed.iter().zip(expected).map(|(a, b)| {
            let d = a.sub(b, w, Nearest);
            &d * &d / b
        }),
        w,
    );
    let df = num(observed.len() - 1, w);
    let p_value = ChiSquared::new(df.clone())?.sf(&statistic, bits)?;
    Ok(TestResult {
        statistic: statistic.checked_round(bits, Nearest)?,
        degrees_of_freedom: df.checked_round(bits, Nearest)?,
        p_value,
    })
}

/// Ordinary least-squares estimate of y = intercept + slope × x.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearRegression {
    /// Slope coefficient.
    pub slope: Float,
    /// Fitted value at zero.
    pub intercept: Float,
    /// Fraction of centered response variation explained by the model.
    /// Defined as one for an exactly constant response.
    pub r_squared: Float,
    /// Sum of squared residuals computed before rounding the coefficients.
    pub residual_sum_squares: Float,
}

impl LinearRegression {
    /// Predicts from the stored coefficients with one final rounding.
    pub fn predict(&self, x: &Float, bits: u64) -> Result<Float> {
        working(bits, [x])?;
        self.slope.checked_fma(x, &self.intercept, bits, Nearest)
    }
}

/// Fits a line with an intercept by centering both columns and accumulating
/// the inner products exactly before division. Requires two or more pairs,
/// equal lengths and a nonconstant predictor.
pub fn linear_regression(xs: &[Float], ys: &[Float], bits: u64) -> Result<LinearRegression> {
    let w = working(bits, xs.iter().chain(ys))?.max(96);
    if xs.len() < 2 || xs.len() != ys.len() {
        return Err(Error::Domain);
    }
    let x: Vec<_> = centered(xs, w)?.collect();
    let y: Vec<_> = centered(ys, w)?.collect();
    let xx = Float::checked_dot(&x, &x, w, Nearest)?;
    if xx.is_zero() {
        return Err(Error::Domain);
    }
    let xy = Float::checked_dot(&x, &y, w, Nearest)?;
    let slope = xy.checked_div(&xx, w, Nearest)?;
    let neg = slope.neg();
    let intercept = neg.checked_fma(&average(xs, w)?, &average(ys, w)?, bits, Nearest)?;
    let residual: Vec<_> = x
        .iter()
        .zip(&y)
        .map(|(a, b)| neg.checked_fma(a, b, w, Nearest))
        .collect::<Result<_>>()?;
    let rss = Float::checked_dot(&residual, &residual, w, Nearest)?;
    let yy = Float::checked_dot(&y, &y, w, Nearest)?;
    let r_squared = if yy.is_zero() {
        num(1, bits)
    } else {
        let r = &xy * &xy / (&xx * yy);
        if r > num(1, w) {
            num(1, bits)
        } else {
            r.checked_round(bits, Nearest)?
        }
    };
    Ok(LinearRegression {
        slope: slope.checked_round(bits, Nearest)?,
        intercept,
        r_squared,
        residual_sum_squares: rss.checked_round(bits, Nearest)?,
    })
}

// Draw an unbiased bounded integer from uniform bytes. Each attempt
// succeeds with probability above one half. Bound the number of retries so
// a defective random source cannot hang the caller.
pub(super) fn below(n: u64, rng: &mut impl RandomSource) -> Result<u64> {
    debug_assert!(n > 0);
    if n == 1 {
        return Ok(0);
    }
    let mask = u64::MAX >> (n - 1).leading_zeros();
    for _ in 0..128 {
        let mut bytes = [0u8; 8];
        rng.fill_bytes(&mut bytes);
        let x = u64::from_le_bytes(bytes) & mask;
        if x < n {
            return Ok(x);
        }
    }
    Err(Error::NoConvergence)
}

/// Two-sided percentile bootstrap interval for a user-supplied statistic.
/// Draws n observations with replacement from a nonempty sample of size n
/// in each replicate. The callback receives the resample and a working
/// precision, and must return a finite estimate. The type 7 quantiles of
/// at least two replicates determine the endpoints. Errors from a
/// degenerate replicate are propagated. Storage grows as n + resamples.
pub fn bootstrap_interval(
    xs: &[Float],
    confidence: &Float,
    resamples: usize,
    bits: u64,
    rng: &mut impl RandomSource,
    mut statistic: impl FnMut(&[Float], u64) -> Result<Float>,
) -> Result<ConfidenceInterval> {
    if xs.is_empty() || resamples < 2 {
        return Err(Error::Domain);
    }
    let tail = fit::alpha(confidence, bits)?;
    let w = working(bits, xs)?.max(tail.precision());
    let mut sample = Vec::new();
    let mut estimates = Vec::new();
    sample
        .try_reserve_exact(xs.len())
        .map_err(|_| Error::ResourceLimit)?;
    estimates
        .try_reserve_exact(resamples)
        .map_err(|_| Error::ResourceLimit)?;
    for _ in 0..resamples {
        sample.clear();
        for _ in 0..xs.len() {
            sample.push(xs[below(xs.len() as u64, rng)? as usize].clone());
        }
        let value = statistic(&sample, w)?;
        working(bits, [&value])?;
        estimates.push(value);
    }
    Ok(ConfidenceInterval {
        lower: quantile(&estimates, &tail, bits)?,
        upper: quantile(&estimates, &(num(1, w) - tail), bits)?,
    })
}

/// Percentile bootstrap interval for the arithmetic mean. Use a seeded
/// random source for a repeatable interval.
pub fn bootstrap_mean_interval(
    xs: &[Float],
    confidence: &Float,
    resamples: usize,
    bits: u64,
    rng: &mut impl RandomSource,
) -> Result<ConfidenceInterval> {
    bootstrap_interval(xs, confidence, resamples, bits, rng, mean)
}
