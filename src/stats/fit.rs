//! Maximum likelihood estimates and central confidence intervals.
//!
//! The estimators assume independent samples from one distribution.
//! A missing finite optimum, empty data or observations outside the
//! support give [`Error::Domain`]. The continuous fits are numerical
//! estimates. Statistical confidence describes repeated sampling under
//! the model. See each method for its numerical rounding guarantees.
//!
//! ```
//! use puremp::{Float,RoundingMode::Nearest,stats::{Normal,normal_mean_interval}};
//! let f = |x| Float::from_f64(x,80,Nearest);
//! let data = [1.,2.,3.,4.,5.].map(f);
//! let model = Normal::fit_mle(&data,80)?;
//! assert_eq!(model.mean(),&f(3.));
//! let limits = normal_mean_interval(&data,&f(0.95),80)?;
//! assert!(limits.lower < f(3.) && limits.upper > f(3.));
//! # Ok::<(),puremp::Error>(())
//! ```
use super::*;
use crate::RoundingMode::{TowardNegative as Down, TowardPositive as Up};

fn check_samples(xs: &[Float], p: u64) -> Result<u64> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    let w = working(p, xs)?.max(96);
    if w > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

mod joint;
mod profile;

fn fit_work(xs: &[Float], p: u64) -> Result<u64> {
    let w = 2 * check_samples(xs, p)? + 64;
    if w > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

fn average(xs: &[Float], w: u64) -> Result<Float> {
    Float::checked_sum(xs, w, Nearest)?.checked_div(&num(xs.len(), w), w, Nearest)
}

fn normal_params(xs: &[Float], w: u64) -> Result<(Float, Float)> {
    fit_normal::<false>(xs, w)
}

fn fit_normal<const PAR: bool>(xs: &[Float], w: u64) -> Result<(Float, Float)> {
    if xs.iter().all(|x| x == &xs[0]) {
        return Err(Error::Domain);
    }
    if let Some(params) = moments::normal_fit::<PAR>(xs, w)? {
        return Ok(params);
    }
    let mu = average(xs, w)?;
    let d: Vec<_> = xs.iter().map(|x| x.sub(&mu, w, Nearest)).collect();
    let variance =
        Float::checked_dot(&d, &d, w, Nearest)?.checked_div(&num(xs.len(), w), w, Nearest)?;
    Ok((mu, variance.checked_sqrt(w, Nearest)?))
}

fn positive_logs(xs: &[Float], w: u64) -> Result<Vec<Float>> {
    logs::<false>(xs, w)
}

fn logs<const PAR: bool>(xs: &[Float], w: u64) -> Result<Vec<Float>> {
    let log = |x: &Float| {
        if x.is_sign_negative() || x.is_zero() {
            return Err(Error::Domain);
        }
        x.checked_ln(w, Nearest)
    };
    #[cfg(feature = "parallel")]
    if PAR {
        return crate::parallel::map_indices(xs.len(), 64, |i| log(&xs[i]))
            .into_iter()
            .collect();
    }
    xs.iter().map(log).collect()
}

fn exposure(xs: &[Float]) -> Result<()> {
    if xs.iter().any(|x| x.is_sign_negative() && !x.is_zero()) || xs.iter().all(Float::is_zero) {
        return Err(Error::Domain);
    }
    Ok(())
}

impl Normal {
    /// Maximum likelihood normal fit. Uses the population divisor n.
    /// A constant sample has no finite optimum with positive variance.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        Self::fit_impl::<false>(xs, p)
    }

    /// Parallel [`Self::fit_mle`] with the same rounding and validation.
    #[cfg(feature = "parallel")]
    pub fn fit_mle_parallel(xs: &[Float], p: u64) -> Result<Self> {
        Self::fit_impl::<true>(xs, p)
    }

    fn fit_impl<const PAR: bool>(xs: &[Float], p: u64) -> Result<Self> {
        let w = check_samples(xs, p)?;
        let (mu, sd) = fit_normal::<PAR>(xs, w)?;
        Self::new(mu.checked_round(p, Nearest)?, sd.checked_round(p, Nearest)?)
    }
}
impl LogNormal {
    /// Maximum likelihood fit to strictly positive, nonconstant observations.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        Self::fit_impl::<false>(xs, p)
    }

    /// Parallel [`Self::fit_mle`] with the same rounding and validation.
    #[cfg(feature = "parallel")]
    pub fn fit_mle_parallel(xs: &[Float], p: u64) -> Result<Self> {
        Self::fit_impl::<true>(xs, p)
    }

    fn fit_impl<const PAR: bool>(xs: &[Float], p: u64) -> Result<Self> {
        let w = check_samples(xs, p)?;
        let logs = logs::<PAR>(xs, w)?;
        let (mu, sd) = fit_normal::<PAR>(&logs, w)?;
        Self::new(mu.checked_round(p, Nearest)?, sd.checked_round(p, Nearest)?)
    }
}
impl Exponential {
    /// Fits the rate n/Σxᵢ for nonnegative observations with positive sum.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        Self::fit_impl::<false>(xs, p)
    }

    /// Parallel [`Self::fit_mle`] with the same rounding and validation.
    #[cfg(feature = "parallel")]
    pub fn fit_mle_parallel(xs: &[Float], p: u64) -> Result<Self> {
        Self::fit_impl::<true>(xs, p)
    }

    fn fit_impl<const PAR: bool>(xs: &[Float], p: u64) -> Result<Self> {
        let w = check_samples(xs, p)?;
        exposure(xs)?;
        #[cfg(feature = "parallel")]
        if PAR {
            let total = Float::checked_sum_parallel(xs, w, Nearest)?;
            return Self::new(num(xs.len(), w).checked_div(&total, p, Nearest)?);
        }
        Self::new(num(xs.len(), w).checked_div(&Float::checked_sum(xs, w, Nearest)?, p, Nearest)?)
    }
}
impl Uniform {
    /// Fits the sample minimum and maximum. Rounds the lower endpoint
    /// downward and the upper endpoint upward to retain every observation.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        check_samples(xs, p)?;
        let (mut lo, mut hi) = (&xs[0], &xs[0]);
        for x in &xs[1..] {
            if x < lo {
                lo = x;
            }
            if x > hi {
                hi = x;
            }
        }
        if lo == hi {
            return Err(Error::Domain);
        }
        Self::new(lo.checked_round(p, Down)?, hi.checked_round(p, Up)?)
    }
}

fn count_sum(xs: &[u64], p: u64) -> Result<Int> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    if working(p, [])? > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Ok(xs
        .iter()
        .fold(Int::ZERO, |total, &n| total.add(&Int::from(n))))
}

fn from_count(n: u64) -> Float {
    Float::from_int(&Int::from(n), 128, Nearest)
}

impl Poisson {
    /// Fits the expected count for equal observation times. Sums the
    /// observations as integers, then rounds the rate once.
    pub fn fit_mle(xs: &[u64], p: u64) -> Result<Self> {
        let n = Float::from_int(&count_sum(xs, p)?, 128, Nearest);
        Self::new(n.checked_div(&num(xs.len(), 128), p, Nearest)?)
    }
}
impl Binomial {
    /// Fits the success probability for independent counts with the same
    /// positive number of trials. Each count must lie in 0..=trials.
    pub fn fit_mle(trials: u64, xs: &[u64], p: u64) -> Result<Self> {
        if trials == 0 || xs.iter().any(|&x| x > trials) {
            return Err(Error::Domain);
        }
        let successes = Float::from_int(&count_sum(xs, p)?, 128, Nearest);
        let total = from_count(trials).mul(&num(xs.len(), 128), 128, Nearest);
        Self::new(trials, successes.checked_div(&total, p, Nearest)?)
    }
}
impl NegativeBinomial {
    /// Fits the success probability at a fixed positive shape, from
    /// observations counting failures before the specified successes.
    pub fn fit_mle(shape: Float, xs: &[u64], p: u64) -> Result<Self> {
        let w = check_samples(core::slice::from_ref(&shape), p)?.max(128);
        if shape.is_zero() || shape.is_sign_negative() {
            return Err(Error::Domain);
        }
        let successes = shape.checked_mul(&num(xs.len(), w), w, Nearest)?;
        let failures = Float::from_int(&count_sum(xs, p)?, w, Nearest);
        let total = successes.checked_add(&failures, w, Nearest)?;
        Self::new(shape, successes.checked_div(&total, p, Nearest)?)
    }
}

impl Gamma {
    /// Maximum likelihood gamma fit to positive nonconstant observations.
    /// Bisects the profile equation for the shape. Working precision includes
    /// extra bits for close samples. Unresolved cancellation returns
    /// [`Error::ResourceLimit`].
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        Self::fit_impl::<false>(xs, p)
    }

    /// Parallel [`Self::fit_mle`] with the same rounding and validation.
    #[cfg(feature = "parallel")]
    pub fn fit_mle_parallel(xs: &[Float], p: u64) -> Result<Self> {
        Self::fit_impl::<true>(xs, p)
    }

    fn fit_impl<const PAR: bool>(xs: &[Float], p: u64) -> Result<Self> {
        let base = check_samples(xs, p)?;
        if xs.iter().all(|x| x == &xs[0]) {
            return Err(Error::Domain);
        }
        let w = base * 2 + 64;
        if w > 1 << 24 {
            return Err(Error::ResourceLimit);
        }
        let logs = logs::<PAR>(xs, w)?;
        let mu = average(xs, w)?;
        let gap = mu
            .checked_ln(w, Nearest)?
            .sub(&average(&logs, w)?, w, Nearest);
        if gap.is_zero() || gap.is_sign_negative() {
            return Err(Error::ResourceLimit);
        }
        // ln k − ψ(k) decreases from infinity to zero. In its Laplace
        // integral the factor 1/(1−exp(−u)) − 1/u lies between 1/2 and 1.
        // Thus 1/(2·gap) and 1/gap bracket the positive root.
        let mut hi = num(1, w).checked_div(&gap, w, Nearest)?;
        let mut lo = &hi * half(w);
        for _ in 0..p + 24 {
            let mid = (&lo + &hi) * half(w);
            let diff =
                mid.checked_ln(w, Nearest)?
                    .sub(&mid.checked_digamma(w, Nearest)?, w, Nearest);
            if diff > gap {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let shape = (&lo + &hi) * half(w);
        Self::new(
            shape.checked_round(p, Nearest)?,
            mu.checked_div(&shape, p, Nearest)?,
        )
    }
}

/// Central confidence limits. Coverage depends on the sampling model.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfidenceInterval {
    /// Lower endpoint.
    pub lower: Float,
    /// Upper endpoint.
    pub upper: Float,
}

// The tail size is an exact dyadic, even for very low confidence levels.
pub(super) fn alpha(c: &Float, p: u64) -> Result<Float> {
    let w = check_samples(core::slice::from_ref(c), p)?;
    if c.is_zero() || c.is_sign_negative() || c >= &num(1, 1) {
        return Err(Error::Domain);
    }
    let w = w.max(1 + c.exponent().unwrap().unsigned_abs());
    if w > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Ok((num(1, w) - c) * half(w))
}

/// Central Student t interval for the mean of independent normal observations
/// with unknown variance. Requires at least two values and 0 < confidence < 1.
/// Endpoints are numerical estimates.
pub fn normal_mean_interval(
    xs: &[Float],
    confidence: &Float,
    p: u64,
) -> Result<ConfidenceInterval> {
    if xs.len() < 2 {
        return Err(Error::Domain);
    }
    let q = alpha(confidence, p)?;
    let w = check_samples(xs, p)?.max(q.precision());
    let mu = average(xs, w)?;
    let sem = sample_std_dev(xs, w)?.checked_div(
        &num(xs.len(), w).checked_sqrt(w, Nearest)?,
        w,
        Nearest,
    )?;
    let critical = StudentT::new(num(xs.len() - 1, w))?.isf(&q, w)?;
    let delta = critical.checked_mul(&sem, w, Nearest)?;
    Ok(ConfidenceInterval {
        lower: mu.checked_sub(&delta, p, Down)?,
        upper: mu.checked_add(&delta, p, Up)?,
    })
}

/// Outward-rounded Clopper–Pearson interval for the success probability
/// given successes out of a positive number of independent trials.
/// Requires 0 < confidence < 1. The interval can be conservative.
pub fn binomial_proportion_interval(
    successes: u64,
    trials: u64,
    confidence: &Float,
    p: u64,
) -> Result<ConfidenceInterval> {
    if trials == 0 || successes > trials {
        return Err(Error::Domain);
    }
    let q = alpha(confidence, p)?;
    let (s, f) = (from_count(successes), from_count(trials - successes));
    let one = num(1, 128);
    let lower = if successes == 0 {
        Float::zero(p)
    } else {
        s.checked_regularized_beta_inv(&(&f + &one), &q, p, Down)?
    };
    let upper = if successes == trials {
        num(1, p)
    } else {
        (&s + &one).checked_regularized_beta_complement_inv(&f, &q, p, Up)?
    };
    Ok(ConfidenceInterval { lower, upper })
}

/// Outward-rounded central Garwood interval for a Poisson rate from one
/// count over a known positive exposure. Requires 0 < confidence < 1.
pub fn poisson_rate_interval(
    count: u64,
    exposure: &Float,
    confidence: &Float,
    p: u64,
) -> Result<ConfidenceInterval> {
    let q = alpha(confidence, p)?;
    let w = check_samples(core::slice::from_ref(exposure), p)?;
    if exposure.is_sign_negative() || exposure.is_zero() {
        return Err(Error::Domain);
    }
    let n = from_count(count);
    let lower = if count == 0 {
        Float::zero(p)
    } else {
        n.checked_gamma_p_inv(&q, w, Down)?
            .checked_div(exposure, p, Down)?
    };
    let upper = (n + num(1, 128))
        .checked_gamma_q_inv(&q, w, Up)?
        .checked_div(exposure, p, Up)?;
    Ok(ConfidenceInterval { lower, upper })
}

/// Outward-rounded equal-tail interval for the rate of independent
/// exponential waiting times. Requires a positive total waiting time and
/// 0 < confidence < 1. The pivot λΣxᵢ follows Gamma(n,1).
pub fn exponential_rate_interval(
    xs: &[Float],
    confidence: &Float,
    p: u64,
) -> Result<ConfidenceInterval> {
    let q = alpha(confidence, p)?;
    let w = check_samples(xs, p)?;
    exposure(xs)?;
    let n = num(xs.len(), w);
    let lower = n.checked_gamma_p_inv(&q, w, Down)?.checked_div(
        &Float::checked_sum(xs, w, Up)?,
        p,
        Down,
    )?;
    let upper =
        n.checked_gamma_q_inv(&q, w, Up)?
            .checked_div(&Float::checked_sum(xs, w, Down)?, p, Up)?;
    Ok(ConfidenceInterval { lower, upper })
}
