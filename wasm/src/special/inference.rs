//! Reproducible draws and inference with copied observations.
use super::{fit::Multinomial, *};
use puremp::stats;

/// Reproducible simulation stream. Each draw advances the stream in place.
#[wasm_bindgen]
pub struct SeedRng(puremp::SeedRng);

#[wasm_bindgen]
impl SeedRng {
    /// Accepts a nonnegative safe integer or unsigned 64-bit BigInt.
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] seed: JsValue,
    ) -> JsResult<SeedRng> {
        let number = match seed.as_f64() {
            Some(n) => count(n)?,
            None => u64::try_from(seed)
                .map_err(|_| JsError::new("expected an unsigned 64-bit BigInt seed"))?,
        };
        Ok(Self(puremp::SeedRng::new(number)))
    }
    /// Independent stream starting at this stream's current position.
    #[wasm_bindgen(js_name = clone)]
    pub fn duplicate(&self) -> SeedRng {
        Self(self.0.clone())
    }
}

#[wasm_bindgen]
impl Distribution {
    /// Draw one observation at the requested precision.
    pub fn sample(&self, rng: &mut SeedRng, precision: f64) -> JsResult<Float> {
        let p = bits(precision)?;
        macro_rules! draw {
            ($law:expr) => {
                $law.sample(p, &mut rng.0)
            };
        }
        Float::wrap(evaluate_distribution!(&self.0, draw)?)
    }
}

#[wasm_bindgen]
impl DiscreteDistribution {
    /// Draw a nonnegative BigInt count.
    pub fn sample(&self, rng: &mut SeedRng, precision: f64) -> JsResult<u64> {
        Ok(evaluate_count!(
            &self.0,
            sample,
            bits(precision)?,
            &mut rng.0
        )?)
    }
}

#[wasm_bindgen]
impl Multinomial {
    /// Draw a BigUint64Array of category counts.
    pub fn sample(&self, rng: &mut SeedRng, precision: f64) -> JsResult<Vec<u64>> {
        Ok(self.0.sample(bits(precision)?, &mut rng.0)?)
    }
}

/// Single-variable summary. Push and merge return new summaries.
#[wasm_bindgen]
pub struct StreamingStats(stats::StreamingStats);
/// Paired summary with two single-variable marginal summaries.
#[wasm_bindgen]
pub struct StreamingCovariance(stats::StreamingCovariance);

macro_rules! summary {
    ($name:ident, ($($arg:ident),+), $($query:ident => $js:ident),+) => {
        #[wasm_bindgen]
        impl $name {
            #[wasm_bindgen(constructor)]
            pub fn new(precision:f64) -> JsResult<$name> {
                Ok(Self(stats::$name::new(bits(precision)?)?))
            }
            #[wasm_bindgen(getter)]
            pub fn count(&self) -> u64 {
                self.0.count()
            }
            /// Return a summary including the additional observation.
            pub fn push(&self, $($arg:&Float),+) -> JsResult<$name> {
                let mut result = self.0.clone();
                result.push($(&$arg.0),+)?;
                Ok(Self(result))
            }
            /// Combine summaries of disjoint partitions at the same precision.
            pub fn merge(&self, other: &$name) -> JsResult<$name> {
                let mut result = self.0.clone();
                result.merge(&other.0)?;
                Ok(Self(result))
            }
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $query(&self) -> JsResult<Float> {
                    Float::wrap(self.0.$query()?)
                }
            )+
        }
    };
}
summary!(StreamingStats, (x), mean => mean, variance => variance,
    sample_variance => sampleVariance, std_dev => stdDev, sample_std_dev => sampleStdDev);
summary!(StreamingCovariance, (x,y), covariance => covariance,
    sample_covariance => sampleCovariance, correlation => correlation);

#[wasm_bindgen]
impl StreamingStats {
    pub fn min(&self) -> JsResult<Float> {
        Float::wrap(self.0.min().ok_or(puremp::Error::Domain)?.clone())
    }
    pub fn max(&self) -> JsResult<Float> {
        Float::wrap(self.0.max().ok_or(puremp::Error::Domain)?.clone())
    }
}

#[wasm_bindgen]
impl StreamingCovariance {
    #[wasm_bindgen(getter)]
    pub fn x(&self) -> StreamingStats {
        StreamingStats(self.0.x().clone())
    }
    #[wasm_bindgen(getter)]
    pub fn y(&self) -> StreamingStats {
        StreamingStats(self.0.y().clone())
    }
}

/// A fitted least squares line. The original data can be freed after fitting.
#[wasm_bindgen]
pub struct LinearRegression(stats::LinearRegression);

/// Requires at least two pairs and a nonconstant predictor.
#[wasm_bindgen(js_name=linearRegression)]
pub fn linear_regression(
    xs: &FloatVector,
    ys: &FloatVector,
    precision: f64,
) -> JsResult<LinearRegression> {
    Ok(LinearRegression(stats::linear_regression(
        &xs.0,
        &ys.0,
        bits(precision)?,
    )?))
}

#[wasm_bindgen]
impl LinearRegression {
    #[wasm_bindgen(getter)]
    pub fn slope(&self) -> JsResult<Float> {
        Float::wrap(self.0.slope.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn intercept(&self) -> JsResult<Float> {
        Float::wrap(self.0.intercept.clone())
    }
    #[wasm_bindgen(getter, js_name=rSquared)]
    pub fn r_squared(&self) -> JsResult<Float> {
        Float::wrap(self.0.r_squared.clone())
    }
    #[wasm_bindgen(getter, js_name=residualSumSquares)]
    pub fn residual_sum_squares(&self) -> JsResult<Float> {
        Float::wrap(self.0.residual_sum_squares.clone())
    }
    /// Predict using one final rounding.
    pub fn predict(&self, x: &Float, precision: f64) -> JsResult<Float> {
        Float::wrap(self.0.predict(&x.0, bits(precision)?)?)
    }
}

/// Lower and upper limits of a central confidence interval.
#[wasm_bindgen]
pub struct ConfidenceInterval(stats::ConfidenceInterval);

#[wasm_bindgen]
impl ConfidenceInterval {
    #[wasm_bindgen(getter)]
    pub fn lower(&self) -> JsResult<Float> {
        Float::wrap(self.0.lower.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn upper(&self) -> JsResult<Float> {
        Float::wrap(self.0.upper.clone())
    }
}

/// Estimate a percentile interval for the mean of independent observations.
/// Accepts between 2 and 1,048,576 resamples.
#[wasm_bindgen(js_name=bootstrapMeanInterval)]
pub fn bootstrap_mean_interval(
    observations: &FloatVector,
    confidence: &Float,
    resamples: f64,
    rng: &mut SeedRng,
    precision: f64,
) -> JsResult<ConfidenceInterval> {
    let n = bounded(resamples, 2, 1 << 20, "resamples")?;
    Ok(ConfidenceInterval(stats::bootstrap_mean_interval(
        &observations.0,
        &confidence.0,
        n as usize,
        bits(precision)?,
        &mut rng.0,
    )?))
}
