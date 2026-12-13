//! Fits that reduce to a closed expression or a scalar profile equation.
use super::*;

impl Geometric {
    /// Fits the probability of success from counts of failures before
    /// the first success. An all-zero sample gives probability one.
    pub fn fit_mle(xs: &[u64], p: u64) -> Result<Self> {
        let total = count_sum(xs, p)? + Int::from(xs.len());
        let den = Float::from_int(&total, 128, Nearest);
        Self::new(num(xs.len(), 128).checked_div(&den, p, Nearest)?)
    }
}

impl Hypergeometric {
    /// Fits the number of marked items at known population and draw
    /// sizes. Each independent sample replaces the whole previous
    /// sample before drawing again. The draws within each sample are
    /// without replacement. Chooses the larger maximizer in a tie.
    pub fn fit_mle(population: u64, draws: u64, xs: &[u64]) -> Result<Self> {
        if xs.is_empty() || draws == 0 || draws > population || xs.iter().any(|&x| x > draws) {
            return Err(Error::Domain);
        }
        if xs.len() > 65536 {
            return Err(Error::ResourceLimit);
        }
        let mut lo = *xs.iter().max().unwrap();
        let mut hi = population - draws + *xs.iter().min().unwrap();
        if lo > hi {
            return Err(Error::Domain);
        }
        // The likelihood ratio L(K+1)/L(K) decreases in K. Compare the
        // exact integers after cancelling the binomial coefficients.
        while lo < hi {
            let k = lo + (hi - lo) / 2;
            let mut a = Int::ONE;
            let mut b = Int::ONE;
            for &x in xs {
                a = a.mul_u64(k + 1).mul_u64(population - k - (draws - x));
                b = b.mul_u64(k + 1 - x).mul_u64(population - k);
            }
            if a >= b {
                lo = k + 1;
            } else {
                hi = k;
            }
        }
        Self::new(population, lo, draws)
    }
}

impl Pareto {
    /// Fits the minimum and shape from strictly positive nonconstant
    /// data. Rounds the sample minimum downward to retain all observations.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        let w = fit_work(xs, p)?;
        let xmin = xs.iter().min_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
        if xmin.is_zero() || xmin.is_sign_negative() || xs.iter().all(|x| x == xmin) {
            return Err(Error::Domain);
        }
        let values: Vec<_> = xs
            .iter()
            .map(|x| x.checked_div(xmin, w, Nearest)?.checked_ln(w, Nearest))
            .collect::<Result<_>>()?;
        let shape = num(1, w).checked_div(&average(&values, w)?, p, Nearest)?;
        Self::new(xmin.checked_round(p, Down)?, shape)
    }
}

// Seek a positive-to-negative crossing of the profile derivative,
// then refine the bracket to relative accuracy 2^(-p-16). Absence of
// a finite maximum (e.g. a normal limit for t) needn't manifest until
// the search has exhausted its allowed scale range.
fn profile(
    p: u64,
    w: u64,
    start: Float,
    mut score: impl FnMut(&Float) -> Result<Float>,
) -> Result<Float> {
    let positive = score(&start)? > Float::zero(1);
    let mut x = start;
    let mut bracket = None;
    for _ in 0..(p + 64).min(4096) {
        let next = x.checked_ldexp(if positive { 1 } else { -1 })?;
        let y = score(&next)?;
        if positive == y.is_sign_negative() && !y.is_zero() {
            bracket = Some(if positive { (x, next) } else { (next, x) });
            break;
        }
        x = next;
    }
    let (mut lo, mut hi) = bracket.ok_or(Error::NoConvergence)?;
    for _ in 0..p + 16 {
        let mid = (&lo + &hi) * half(w);
        if score(&mid)? > Float::zero(1) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((hi + lo) * half(w))
}

impl ChiSquared {
    /// Fits a positive real number of degrees of freedom. Requires
    /// positive observations. Solves ψ(df/2) = mean(ln X) − ln 2.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        let w = fit_work(xs, p)?;
        let target = average(&positive_logs(xs, w)?, w)? - num(2, w).checked_ln(w, Nearest)?;
        let start = if target.is_sign_negative() {
            num(1, w) / (num(1, w) - &target)
        } else {
            target.checked_exp(w, Nearest)?
        };
        let a = profile(
            p,
            w,
            start,
            |a| Ok(&target - a.checked_digamma(w, Nearest)?),
        )?;
        Self::new(a.checked_ldexp(1)?.checked_round(p, Nearest)?)
    }
}

impl StudentT {
    /// Fits df at fixed location zero and unit scale. A normal
    /// limit or an unresolved interior optimum
    /// gives [`Error::NoConvergence`]. Fits a finite local maximum.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        let w = fit_work(xs, p)?;
        let squares: Vec<_> = xs.iter().map(|x| x.mul(x, w, Nearest)).collect();
        let one = num(1, w);
        // The limiting score at infinity is proportional to
        // 2 − mean((X²−1)²). Avoid cancellation in a search for a
        // maximum at infinite df.
        let deviations: Vec<_> = squares.iter().map(|x| x - &one).collect();
        if Float::checked_dot(&deviations, &deviations, w, Nearest)? <= num(xs.len(), w) * num(2, w)
        {
            return Err(Error::NoConvergence);
        }
        let v = profile(p, w, num(1, w), |v| {
            let next = v + &one;
            let leading = (&next * half(w)).checked_digamma(w, Nearest)?
                - (v * half(w)).checked_digamma(w, Nearest)?
                - &one / v;
            let terms: Vec<_> = squares
                .iter()
                .map(|x| {
                    let ratio = x / v;
                    Ok::<_, Error>(&next * (&ratio / (v + x)) - ratio.checked_log1p(w, Nearest)?)
                })
                .collect::<Result<_>>()?;
            Ok(leading + average(&terms, w)?)
        })?;
        Self::new(v.checked_round(p, Nearest)?)
    }
}

impl Weibull {
    /// Fits shape and scale from positive nonconstant observations.
    /// Uses a profile score with powers scaled by the sample maximum.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        let w = fit_work(xs, p)?;
        let mut logs = positive_logs(xs, w)?;
        let max = logs
            .iter()
            .max_by(|x, y| x.partial_cmp(y).unwrap())
            .unwrap()
            .clone();
        for x in &mut logs {
            *x = &*x - &max;
        }
        let mean = average(&logs, w)?;
        if mean.is_zero() {
            return Err(Error::Domain);
        }
        let one = num(1, w);
        let weights = |k: &Float| -> Result<Vec<Float>> {
            logs.iter()
                .map(|x| {
                    let t = x * k;
                    if t < -num((w + 128) as usize, w) {
                        Ok(Float::zero(w))
                    } else {
                        t.checked_exp(w, Nearest)
                    }
                })
                .collect()
        };
        let shape = profile(p, w, &one / mean.neg(), |k| {
            let z = weights(k)?;
            let weighted =
                Float::checked_dot(&z, &logs, w, Nearest)? / Float::checked_sum(&z, w, Nearest)?;
            Ok(&one / k + &mean - weighted)
        })?;
        let log_scale = max + average(&weights(&shape)?, w)?.checked_ln(w, Nearest)? / &shape;
        Self::new(
            shape.checked_round(p, Nearest)?,
            log_scale.checked_exp(p, Nearest)?,
        )
    }
}
