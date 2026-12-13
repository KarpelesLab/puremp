//! Dirichlet simplex densities and conjugate updates for independent data.
use super::*;
use crate::RoundingMode::{TowardNegative as Down, TowardPositive as Up};

fn count(n: u64) -> Float {
    Float::from_int(&Int::from(n), 64, Nearest)
}

impl Beta {
    /// Posterior for the success probability after observing a binomial count.
    /// Rounds the two updated shape parameters to nearest at `bits` bits.
    pub fn posterior_binomial(&self, successes: u64, trials: u64, bits: u64) -> Result<Self> {
        working(bits, [self.alpha(), self.beta()])?;
        if successes > trials {
            return Err(Error::Domain);
        }
        Self::new(
            self.alpha().checked_add(&count(successes), bits, Nearest)?,
            self.beta()
                .checked_add(&count(trials - successes), bits, Nearest)?,
        )
    }
}

impl Gamma {
    /// Posterior for a Poisson rate after `events` events in a strictly
    /// positive exposure. Gamma uses the shape and **scale** convention.
    pub fn posterior_poisson(&self, events: u64, exposure: &Float, bits: u64) -> Result<Self> {
        let w = working(bits, [self.shape(), self.scale(), exposure])?;
        if exposure.is_zero() || exposure.is_sign_negative() {
            return Err(Error::Domain);
        }
        let denom = exposure.checked_fma(self.scale(), &num(1, w), w, Nearest)?;
        Self::new(
            self.shape().checked_add(&count(events), bits, Nearest)?,
            self.scale().checked_div(&denom, bits, Nearest)?,
        )
    }
}

impl Normal {
    /// Posterior for a normal mean given observations with a known,
    /// common positive standard deviation. The receiver is the prior
    /// on the unknown mean.
    pub fn posterior_mean(
        &self,
        observations: &[Float],
        std_dev: &Float,
        bits: u64,
    ) -> Result<Self> {
        let w = working(
            bits,
            observations
                .iter()
                .chain([std_dev, self.mean(), self.std_dev()]),
        )?;
        if std_dev.is_zero() || std_dev.is_sign_negative() {
            return Err(Error::Domain);
        }
        let noise = std_dev.checked_mul(std_dev, w, Nearest)?;
        let prior = self.std_dev().checked_mul(self.std_dev(), w, Nearest)?;
        let denominator = prior.checked_fma(&num(observations.len(), w), &noise, w, Nearest)?;
        // Accumulate the prior and all observations together so an
        // opposing prior can cancel even a very large observation.
        let mut values = observations.to_vec();
        values.push(self.mean().clone());
        let mut weights = alloc::vec![prior.clone();observations.len()];
        weights.push(noise.clone());
        let numerator = Float::checked_dot(&values, &weights, w, Nearest)?;
        Self::new(
            numerator.checked_div(&denominator, bits, Nearest)?,
            (prior * noise / denominator).checked_sqrt(bits, Nearest)?,
        )
    }
}

/// Dirichlet law with positive concentrations on an open probability simplex.
/// Densities use the first k−1 components as coordinates and the final
/// component equals one minus their sum.
#[derive(Clone, Debug, PartialEq)]
pub struct Dirichlet(Vec<Float>);

impl Dirichlet {
    /// Constructs a law over at least two categories.
    pub fn new(alpha: Vec<Float>) -> Result<Self> {
        working(1, &alpha)?;
        if alpha.len() < 2 || alpha.iter().any(|x| x.is_zero() || x.is_sign_negative()) {
            return Err(Error::Domain);
        }
        Ok(Self(alpha))
    }
    /// Concentrations in category order.
    pub fn alpha(&self) -> &[Float] {
        &self.0
    }

    /// Posterior distribution of the probabilities after observing
    /// aggregate counts in category order.
    pub fn posterior_multinomial(&self, counts: &[u64], bits: u64) -> Result<Self> {
        working(bits, &self.0)?;
        if counts.len() != self.0.len() {
            return Err(Error::Domain);
        }
        Self::new(
            self.0
                .iter()
                .zip(counts)
                .map(|(a, &k)| a.checked_add(&count(k), bits, Nearest))
                .collect::<Result<_>>()?,
        )
    }

    /// Posterior predictive law for one more categorical observation.
    pub fn predictive(&self) -> Result<Categorical> {
        Categorical::from_weights(&self.0)
    }

    /// Expected category proportions. Values are rounded independently.
    pub fn mean(&self, bits: u64) -> Result<Vec<Float>> {
        let w = working(bits, &self.0)?;
        normalize(&self.0, bits, w)
    }

    fn log_density(&self, x: &[Float], bits: u64, weights: bool) -> Result<Float> {
        let w = working(bits, self.0.iter().chain(x))?.max(96);
        if x.len() != self.0.len() || x.iter().any(|x| x.is_zero() || x.is_sign_negative()) {
            return Err(Error::Domain);
        }
        let one = num(1, w);
        if !weights
            && (Float::checked_sum(x, 1, Down)? != one || Float::checked_sum(x, 1, Up)? != one)
        {
            return Err(Error::Domain);
        }
        let total = Float::checked_sum(&self.0, w, Nearest)?;
        let mut terms = Vec::with_capacity(self.0.len() + 1);
        terms.push(total.checked_ln_gamma(w, Nearest)?);
        let scale = Float::checked_sum(x, w, Nearest)?;
        for (a, xi) in self.0.iter().zip(x) {
            let log = xi.checked_div(&scale, w, Nearest)?.checked_ln(w, Nearest)?;
            terms.push((a - &one).checked_fma(
                &log,
                &a.checked_ln_gamma(w, Nearest)?.neg(),
                w,
                Nearest,
            )?);
        }
        Float::checked_sum(&terms, bits, Nearest)
    }

    /// Estimated log density at strictly positive coordinates summing
    /// exactly to one. See [`Self::logpdf_from_weights`] for rounded draws.
    pub fn logpdf(&self, x: &[Float], bits: u64) -> Result<Float> {
        self.log_density(x, bits, false)
    }
    /// Estimated density at strictly positive coordinates summing exactly to one.
    pub fn pdf(&self, x: &[Float], bits: u64) -> Result<Float> {
        let w = working(bits, x)?;
        self.logpdf(x, w)?.checked_exp(bits, Nearest)
    }
    /// Log density at the proportions obtained by normalizing strictly
    /// positive weights. No change-of-variables factor is applied.
    pub fn logpdf_from_weights(&self, x: &[Float], bits: u64) -> Result<Float> {
        self.log_density(x, bits, true)
    }
    /// Normalizes independent unit-scale gamma draws. Rounded coordinates
    /// can sum slightly above or below one. The gamma sampler's limits apply.
    pub fn sample(&self, bits: u64, rng: &mut impl crate::RandomSource) -> Result<Vec<Float>> {
        let w = working(bits, &self.0)?;
        let draws: Vec<_> = self
            .0
            .iter()
            .map(|a| sample::unit_gamma(a, w, rng))
            .collect::<Result<_>>()?;
        normalize(&draws, bits, w)
    }
}

fn normalize(weights: &[Float], p: u64, w: u64) -> Result<Vec<Float>> {
    let total = Float::checked_sum(weights, w, Nearest)?;
    weights
        .iter()
        .map(|x| x.checked_div(&total, p, Nearest))
        .collect()
}
