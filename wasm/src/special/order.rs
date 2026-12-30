//! Rank queries on borrowed sample vectors and sorted empirical distributions.
use super::*;
use puremp::stats::{self, QuantileMethod as Method, TieMethod};

fn rule(method: Option<String>, default: Method) -> JsResult<Method> {
    Ok(match method.as_deref() {
        None => default,
        Some("linear") => Method::Linear,
        Some("lower") => Method::Lower,
        Some("higher") => Method::Higher,
        Some("nearest") => Method::Nearest,
        Some("midpoint") => Method::Midpoint,
        Some("inverted_cdf") => Method::InvertedCdf,
        _ => return Err(JsError::new("unknown quantile method")),
    })
}

fn vector(values: Vec<F>) -> JsResult<FloatVector> {
    Ok(FloatVector(
        values
            .into_iter()
            .map(|x| Float::wrap(x).map(|v| v.0))
            .collect::<JsResult<_>>()?,
    ))
}

#[wasm_bindgen]
impl FloatVector {
    /// Sample quantile, linear by default.
    pub fn quantile(
        &self,
        q: &Float,
        precision: f64,
        method: Option<String>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Float::wrap(stats::checked_quantile(
            &self.0,
            &q.0,
            rule(method, Method::Linear)?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    /// Share rank selection across queries. Preserves the probability order.
    pub fn quantiles(
        &self,
        qs: &FloatVector,
        precision: f64,
        method: Option<String>,
        mode: Option<String>,
    ) -> JsResult<FloatVector> {
        vector(stats::checked_quantiles(
            &self.0,
            &qs.0,
            rule(method, Method::Linear)?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    /// One-based ranks in the original order. Ties default to average ranks.
    #[wasm_bindgen(js_name=rankData)]
    pub fn rank_data(&self, precision: f64, method: Option<String>) -> JsResult<FloatVector> {
        let ties = match method.as_deref().unwrap_or("average") {
            "average" => TieMethod::Average,
            "minimum" => TieMethod::Minimum,
            "maximum" => TieMethod::Maximum,
            "dense" => TieMethod::Dense,
            "ordinal" => TieMethod::Ordinal,
            _ => return Err(JsError::new("unknown tie method")),
        };
        vector(stats::rank_data(&self.0, ties, bits(precision)?)?)
    }
    /// Rank correlation with average ranks for ties.
    #[wasm_bindgen(js_name=spearmanCorrelation)]
    pub fn spearman_correlation(&self, other: &FloatVector, precision: f64) -> JsResult<Float> {
        Float::wrap(stats::spearman_correlation(
            &self.0,
            &other.0,
            bits(precision)?,
        )?)
    }
    /// Count concordances, discordances and ties in O(n log n) time.
    #[wasm_bindgen(js_name=kendallCounts)]
    pub fn kendall_counts(&self, other: &FloatVector) -> JsResult<KendallCounts> {
        Ok(KendallCounts(stats::kendall_counts(&self.0, &other.0)?))
    }
    /// Kendall's tau-b with separate tie corrections.
    #[wasm_bindgen(js_name=kendallTauB)]
    pub fn kendall_tau_b(&self, other: &FloatVector, precision: f64) -> JsResult<Float> {
        Float::wrap(stats::kendall_tau_b(&self.0, &other.0, bits(precision)?)?)
    }
}

/// Exact counts of unordered pairs. Each pair belongs to one category.
#[wasm_bindgen]
pub struct KendallCounts(stats::KendallCounts);

#[wasm_bindgen]
impl KendallCounts {
    // On wasm32 the number of observation pairs always fits in u64.
    #[wasm_bindgen(getter)]
    pub fn concordant(&self) -> u64 {
        self.0.concordant() as u64
    }
    #[wasm_bindgen(getter)]
    pub fn discordant(&self) -> u64 {
        self.0.discordant() as u64
    }
    #[wasm_bindgen(getter, js_name=tiedX)]
    pub fn tied_x(&self) -> u64 {
        self.0.tied_x() as u64
    }
    #[wasm_bindgen(getter, js_name=tiedY)]
    pub fn tied_y(&self) -> u64 {
        self.0.tied_y() as u64
    }
    #[wasm_bindgen(getter, js_name=tiedBoth)]
    pub fn tied_both(&self) -> u64 {
        self.0.tied_both() as u64
    }
    #[wasm_bindgen(js_name=tauA)]
    pub fn tau_a(&self, precision: f64) -> JsResult<Float> {
        Float::wrap(self.0.tau_a(bits(precision)?)?)
    }
    #[wasm_bindgen(js_name=tauB)]
    pub fn tau_b(&self, precision: f64) -> JsResult<Float> {
        Float::wrap(self.0.tau_b(bits(precision)?)?)
    }
    pub fn gamma(&self, precision: f64) -> JsResult<Float> {
        Float::wrap(self.0.gamma(bits(precision)?)?)
    }
}

/// Immutable sorted sample for repeated probability and rank queries.
#[wasm_bindgen]
pub struct Empirical(stats::Empirical);

#[wasm_bindgen]
impl Empirical {
    /// Takes a sorted copy of the input.
    #[wasm_bindgen(constructor)]
    pub fn new(xs: &FloatVector) -> JsResult<Empirical> {
        Ok(Empirical(stats::Empirical::new(&xs.0)?))
    }
    /// A new vector with all the observations in ascending order.
    pub fn values(&self) -> FloatVector {
        FloatVector(self.0.as_slice().to_vec())
    }
    pub fn pmf(&self, x: &Float, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .checked_pmf(&x.0, bits(precision)?, rounding(mode)?)?,
        )
    }
    pub fn cdf(&self, x: &Float, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .checked_cdf(&x.0, bits(precision)?, rounding(mode)?)?,
        )
    }
    pub fn sf(&self, x: &Float, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(self.0.checked_sf(&x.0, bits(precision)?, rounding(mode)?)?)
    }
    pub fn isf(&self, q: &Float, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .checked_isf(&q.0, bits(precision)?, rounding(mode)?)?,
        )
    }
    /// Inverts the empirical step CDF unless another rule is supplied.
    pub fn quantile(
        &self,
        q: &Float,
        precision: f64,
        method: Option<String>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Float::wrap(self.0.checked_quantile_with(
            &q.0,
            rule(method, Method::InvertedCdf)?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    /// Inverse empirical CDF for each input probability, in order.
    pub fn quantiles(
        &self,
        qs: &FloatVector,
        precision: f64,
        method: Option<String>,
        mode: Option<String>,
    ) -> JsResult<FloatVector> {
        vector(self.0.checked_quantiles_with(
            &qs.0,
            rule(method, Method::InvertedCdf)?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    pub fn median(&self, precision: f64) -> JsResult<Float> {
        Float::wrap(self.0.median(bits(precision)?)?)
    }
    #[wasm_bindgen(js_name=fiveNumberSummary)]
    pub fn five_number_summary(&self, precision: f64) -> JsResult<FloatVector> {
        vector(self.0.five_number_summary(bits(precision)?)?.into())
    }
    #[wasm_bindgen(js_name=interquartileRange)]
    pub fn interquartile_range(&self, precision: f64) -> JsResult<Float> {
        Float::wrap(self.0.interquartile_range(bits(precision)?)?)
    }
    #[wasm_bindgen(js_name=medianAbsoluteDeviation)]
    pub fn median_absolute_deviation(&self, precision: f64) -> JsResult<Float> {
        Float::wrap(self.0.median_absolute_deviation(bits(precision)?)?)
    }
    #[wasm_bindgen(js_name=trimmedMean)]
    pub fn trimmed_mean(&self, count: f64, precision: f64) -> JsResult<Float> {
        let count = bounded(count, 0, u32::MAX, "count")?;
        Float::wrap(self.0.trimmed_mean(count as usize, bits(precision)?)?)
    }
}
