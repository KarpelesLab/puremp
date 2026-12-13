//! One-sample tests against fully specified continuous distributions.
use super::*;
use crate::RandomSource;

/// One-sample discrepancy and a finite-sample Monte Carlo tail estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct GoodnessOfFit {
    /// Two-sided D or A² for the observed data.
    pub statistic: Float,
    /// Conservative rank estimate (exceedances + 1) / (simulations + 1).
    pub p_value: Float,
    /// Number of simulated statistics greater than or equal to the observed one.
    pub exceedances: usize,
    /// Number of independent null samples drawn.
    pub simulations: usize,
}

fn ks(u: &[Float], w: u64) -> Result<Float> {
    let n = num(u.len(), w);
    let mut d = Float::zero(w);
    // Compare both sides of the empirical step. Equal observations
    // are allowed, since the extrema occur at the ends of each tie.
    let mut left = Float::zero(w);
    for (i, v) in u.iter().enumerate() {
        let right = num(i + 1, w) / &n;
        for e in [v - &left, &right - v] {
            if e > d {
                d = e;
            }
        }
        left = right;
    }
    Ok(d)
}

fn ad(u: &[Float], w: u64) -> Result<Float> {
    if u[0].is_zero() || u[u.len() - 1] == num(1, w) {
        return Ok(Float::infinity(w));
    }
    let n = num(u.len(), w);
    let mut terms = Vec::with_capacity(u.len());
    for (i, (a, b)) in u.iter().zip(u.iter().rev()).enumerate() {
        let pair = a.checked_ln(w, Nearest)? + b.neg().checked_log1p(w, Nearest)?;
        terms.push(num(2 * i + 1, w) * pair);
    }
    let total = Float::checked_sum(&terms, w, Nearest)?;
    (total.neg() - &n * &n).checked_div(&n, w, Nearest)
}

fn test(
    xs: &[Float],
    mut cdf: impl FnMut(&Float, u64) -> Result<Float>,
    simulations: usize,
    bits: u64,
    rng: &mut impl RandomSource,
    statistic: fn(&[Float], u64) -> Result<Float>,
) -> Result<GoodnessOfFit> {
    if xs.is_empty() || simulations == 0 {
        return Err(Error::Domain);
    }
    let w = working(bits, xs)?.max(96);
    let mut ordered: Vec<_> = xs.iter().collect();
    ordered.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let mut probabilities = Vec::with_capacity(xs.len());
    for x in ordered {
        let q = cdf(x, w)?;
        working(w, [&q])?;
        let q = probability(&q, w)?;
        if probabilities.last().is_some_and(|prev| prev > &q) {
            return Err(Error::Domain);
        }
        probabilities.push(q);
    }
    let observed = statistic(&probabilities, w)?;
    let mut exceedances = 0;
    for _ in 0..simulations {
        for x in &mut probabilities {
            *x = sample::open_unit(w, rng);
        }
        probabilities.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        exceedances += usize::from(statistic(&probabilities, w)? >= observed);
    }
    let one = num(1, w);
    let p_value =
        (num(exceedances, w) + &one).checked_div(&(num(simulations, w) + one), bits, Nearest)?;
    Ok(GoodnessOfFit {
        statistic: observed.round(bits, Nearest),
        p_value,
        exceedances,
        simulations,
    })
}

/// Two-sided one-sample Kolmogorov–Smirnov test for independent observations.
/// The callback evaluates a fixed continuous null CDF at the supplied
/// working precision. Its results must be nondecreasing and in `[0, 1]`.
///
/// Calibrates D on uniform draws of the same sample size via the probability
/// integral transform. The tail estimate is stochastic. Increasing the number
/// of simulations improves its resolution. Use a seeded source for a repeatable
/// estimate. At least one observation and one simulation are required.
/// Calibration assumes parameters were specified independently of these data.
pub fn kolmogorov_smirnov_test(
    xs: &[Float],
    cdf: impl FnMut(&Float, u64) -> Result<Float>,
    simulations: usize,
    bits: u64,
    rng: &mut impl RandomSource,
) -> Result<GoodnessOfFit> {
    test(xs, cdf, simulations, bits, rng, ks)
}

/// One-sample Anderson–Darling test. Uses the same continuous null model
/// and Monte Carlo calibration as [`kolmogorov_smirnov_test`]. The A²
/// statistic emphasizes both tails. A CDF value of exactly zero or one
/// gives an infinite statistic, even if caused by rounding. Increase the
/// input and working precision for observations far into a tail.
pub fn anderson_darling_test(
    xs: &[Float],
    cdf: impl FnMut(&Float, u64) -> Result<Float>,
    simulations: usize,
    bits: u64,
    rng: &mut impl RandomSource,
) -> Result<GoodnessOfFit> {
    test(xs, cdf, simulations, bits, rng, ad)
}
