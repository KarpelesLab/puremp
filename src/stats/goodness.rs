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

enum Execution {
    Serial,
    #[cfg(feature = "parallel")]
    Parallel,
}

struct Calibration<'a> {
    w: u64,
    observed: &'a Float,
    statistic: fn(&[Float], u64) -> Result<Float>,
}

impl Calibration<'_> {
    fn simulate(
        &self,
        sample: &mut [Float],
        simulations: usize,
        rng: &mut impl RandomSource,
    ) -> Result<usize> {
        let mut count = 0;
        for _ in 0..simulations {
            for x in &mut *sample {
                *x = sample::open_unit(self.w, rng);
            }
            sample.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
            count += usize::from((self.statistic)(sample, self.w)? >= *self.observed);
        }
        Ok(count)
    }

    #[cfg(feature = "parallel")]
    fn simulate_parallel(
        &self,
        sample: &mut [Float],
        simulations: usize,
        rng: &mut impl RandomSource,
    ) -> Result<usize> {
        use crate::parallel;
        // open_unit requests ceil((w - 1) / 8) bytes per draw. Keep those
        // call boundaries, since some generators discard trailing bytes.
        let width = (self.w - 1).div_ceil(8) as usize;
        let n = sample.len();
        let capacity = simulations.min((8 << 20) / width / n);
        let grain = 64usize.div_ceil(n).clamp(2, 32);
        if parallel::workers(capacity, grain) == 1 {
            return self.simulate(sample, simulations, rng);
        }
        struct Draws<'a>(&'a [u8]);
        impl RandomSource for Draws<'_> {
            fn fill_bytes(&mut self, dst: &mut [u8]) {
                let (head, tail) = self.0.split_at(dst.len());
                dst.copy_from_slice(head);
                self.0 = tail;
            }
        }
        let stride = width * n;
        let mut bytes = alloc::vec![0; capacity * stride];
        let mut count = 0;
        for start in (0..simulations).step_by(capacity) {
            let batch = capacity.min(simulations - start);
            for draw in bytes[..batch * stride].chunks_exact_mut(width) {
                rng.fill_bytes(draw);
            }
            let results = parallel::chunks(batch, grain, |rows| {
                let mut draws = Draws(&bytes[rows.start * stride..rows.end * stride]);
                let mut scratch = alloc::vec![Float::zero(1); n];
                self.simulate(&mut scratch, rows.len(), &mut draws)
            });
            for result in results {
                count += result?;
            }
        }
        Ok(count)
    }
}

fn test(
    xs: &[Float],
    mut cdf: impl FnMut(&Float, u64) -> Result<Float>,
    simulations: usize,
    bits: u64,
    rng: &mut impl RandomSource,
    statistic: fn(&[Float], u64) -> Result<Float>,
    execution: Execution,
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
    let calibration = Calibration {
        w,
        observed: &observed,
        statistic,
    };
    let exceedances = match execution {
        Execution::Serial => calibration.simulate(&mut probabilities, simulations, rng)?,
        #[cfg(feature = "parallel")]
        Execution::Parallel => {
            calibration.simulate_parallel(&mut probabilities, simulations, rng)?
        }
    };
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
    test(xs, cdf, simulations, bits, rng, ks, Execution::Serial)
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
    test(xs, cdf, simulations, bits, rng, ad, Execution::Serial)
}

/// Parallel calibration for [`kolmogorov_smirnov_test`]. The caller
/// evaluates the CDF and reads the random stream in serial order. Workers
/// compute null statistics on independent samples. Successful results and
/// stream positions agree with the serial method at any thread count.
/// Buffers at most 8 MiB of random bytes and one sample per worker.
/// An error may advance the stream to the end of the current batch.
#[cfg(feature = "parallel")]
pub fn kolmogorov_smirnov_test_parallel(
    xs: &[Float],
    cdf: impl FnMut(&Float, u64) -> Result<Float>,
    simulations: usize,
    bits: u64,
    rng: &mut impl RandomSource,
) -> Result<GoodnessOfFit> {
    test(xs, cdf, simulations, bits, rng, ks, Execution::Parallel)
}

/// Parallel calibration for [`anderson_darling_test`]. Uses the same
/// deterministic sampling and storage bounds as [`kolmogorov_smirnov_test_parallel`].
#[cfg(feature = "parallel")]
pub fn anderson_darling_test_parallel(
    xs: &[Float],
    cdf: impl FnMut(&Float, u64) -> Result<Float>,
    simulations: usize,
    bits: u64,
    rng: &mut impl RandomSource,
) -> Result<GoodnessOfFit> {
    test(xs, cdf, simulations, bits, rng, ad, Execution::Parallel)
}
