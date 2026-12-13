//! Likelihood estimation and access to parameters in JS constructor order.
use super::*;
use puremp::{Int, RoundingMode::Nearest, stats::Multinomial as Counts};

#[wasm_bindgen]
impl Distribution {
    /// Fit independent observations. Use the name of the JS constructor.
    #[wasm_bindgen(js_name=fitMLE)]
    pub fn fit_mle(family: &str, samples: &FloatVector, precision: f64) -> JsResult<Distribution> {
        let xs = &samples.0;
        let p = bits(precision)?;
        Ok(Self(match family {
            "normal" => Law::Normal(Normal::fit_mle(xs, p)?),
            "logNormal" => Law::LogNormal(LogNormal::fit_mle(xs, p)?),
            "uniform" => Law::Uniform(Uniform::fit_mle(xs, p)?),
            "exponential" => Law::Exponential(Exponential::fit_mle(xs, p)?),
            "gamma" => Law::Gamma(Gamma::fit_mle(xs, p)?),
            "beta" => Law::Beta(Beta::fit_mle(xs, p)?),
            "weibull" => Law::Weibull(Weibull::fit_mle(xs, p)?),
            "logistic" => Law::Logistic(Logistic::fit_mle(xs, p)?),
            "cauchy" => Law::Cauchy(Cauchy::fit_mle(xs, p)?),
            "studentT" => Law::Student(StudentT::fit_mle(xs, p)?),
            "chiSquared" => Law::Chi(ChiSquared::fit_mle(xs, p)?),
            "fisherF" => Law::Fisher(FisherF::fit_mle(xs, p)?),
            "pareto" => Law::Pareto(Pareto::fit_mle(xs, p)?),
            _ => return Err(JsError::new("unknown distribution family")),
        }))
    }

    pub fn parameters(&self) -> JsResult<FloatVector> {
        let (a, b) = match &self.0 {
            Law::Normal(v) => (v.mean(), Some(v.std_dev())),
            Law::Uniform(v) => (v.lower(), Some(v.upper())),
            Law::Exponential(v) => (v.rate(), None),
            Law::Student(v) => (v.df(), None),
            Law::Chi(v) => (v.df(), None),
            Law::Fisher(v) => (v.df().0, Some(v.df().1)),
            Law::Gamma(v) => (v.shape(), Some(v.scale())),
            Law::Beta(v) => (v.alpha(), Some(v.beta())),
            Law::Weibull(v) => (v.shape(), Some(v.scale())),
            Law::LogNormal(v) => (v.mu(), Some(v.sigma())),
            Law::Cauchy(v) => (v.location(), Some(v.scale())),
            Law::Logistic(v) => (v.location(), Some(v.scale())),
            Law::Pareto(v) => (v.minimum(), Some(v.shape())),
        };
        let mut values = vec![Float::wrap(a.clone())?.0];
        if let Some(b) = b {
            values.push(Float::wrap(b.clone())?.0);
        }
        Ok(FloatVector(values))
    }
}

#[wasm_bindgen]
impl DiscreteDistribution {
    #[wasm_bindgen(js_name=fitPoisson)]
    pub fn fit_poisson(xs: &[u64], precision: f64) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::Poisson(Poisson::fit_mle(
            xs,
            bits(precision)?,
        )?)))
    }
    #[wasm_bindgen(js_name=fitGeometric)]
    pub fn fit_geometric(xs: &[u64], precision: f64) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::Geometric(Geometric::fit_mle(
            xs,
            bits(precision)?,
        )?)))
    }
    #[wasm_bindgen(js_name=fitBinomial)]
    pub fn fit_binomial(trials: f64, xs: &[u64], precision: f64) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::Binomial(Binomial::fit_mle(
            count(trials)?,
            xs,
            bits(precision)?,
        )?)))
    }
    #[wasm_bindgen(js_name=fitNegativeBinomial)]
    pub fn fit_negative_binomial(
        shape: &Float,
        xs: &[u64],
        precision: f64,
    ) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::NegativeBinomial(NegativeBinomial::fit_mle(
            shape.0.clone(),
            xs,
            bits(precision)?,
        )?)))
    }
    #[wasm_bindgen(js_name=fitHypergeometric)]
    pub fn fit_hypergeometric(
        population: f64,
        draws: f64,
        xs: &[u64],
    ) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::Hypergeometric(Hypergeometric::fit_mle(
            count(population)?,
            count(draws)?,
            xs,
        )?)))
    }

    pub fn parameters(&self) -> FloatVector {
        let n = |x: u64| F::from_int(&Int::from(x), 64, Nearest);
        FloatVector(match &self.0 {
            CountLaw::Poisson(v) => vec![v.rate().clone()],
            CountLaw::Binomial(v) => vec![n(v.trials()), v.probability().clone()],
            CountLaw::NegativeBinomial(v) => vec![v.shape().clone(), v.probability().clone()],
            CountLaw::Geometric(v) => vec![v.probability().clone()],
            CountLaw::Hypergeometric(v) => vec![n(v.population()), n(v.successes()), n(v.draws())],
        })
    }
}

/// A vector of category counts from a fixed number of independent trials.
#[wasm_bindgen]
pub struct Multinomial(pub(super) Counts);

#[wasm_bindgen]
impl Multinomial {
    #[wasm_bindgen(js_name=fromWeights)]
    pub fn from_weights(trials: f64, weights: &FloatVector) -> JsResult<Multinomial> {
        Ok(Self(Counts::from_weights(count(trials)?, &weights.0)?))
    }
    /// Fit a single aggregated count vector.
    #[wasm_bindgen(js_name=fitMLE)]
    pub fn fit_mle(counts: &[u64]) -> JsResult<Multinomial> {
        Ok(Self(Counts::fit_mle(counts)?))
    }
    #[wasm_bindgen(getter)]
    pub fn trials(&self) -> u64 {
        self.0.trials()
    }
    pub fn probabilities(&self, precision: f64) -> JsResult<FloatVector> {
        Ok(FloatVector(self.0.probabilities(bits(precision)?)?))
    }
    pub fn pmf(&self, counts: &[u64], precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .checked_pmf(counts, bits(precision)?, rounding(mode)?)?,
        )
    }
    pub fn logpmf(&self, counts: &[u64], precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .checked_logpmf(counts, bits(precision)?, rounding(mode)?)?,
        )
    }
}
