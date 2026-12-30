//! Standard and generalized Stieltjes constants.
use crate::{F, Float, FloatVector, JsResult, Rational, bits, bounded, rounding};
use wasm_bindgen::prelude::*;

fn order(n: f64) -> JsResult<u64> {
    Ok(bounded(n, 0, 256, "order")?.into())
}

fn vector(values: Vec<F>) -> JsResult<FloatVector> {
    values
        .into_iter()
        .map(|x| Float::wrap(x).map(|v| v.0))
        .collect::<JsResult<_>>()
        .map(FloatVector)
}

#[wasm_bindgen]
impl Float {
    /// The Stieltjes constant γ_n.
    pub fn stieltjes(n: f64, precision: f64, mode: Option<String>) -> JsResult<Self> {
        Self::wrap(F::checked_stieltjes(
            order(n)?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// γ_0 through γ_n inclusive.
    #[wasm_bindgen(js_name=stieltjesConstants)]
    pub fn stieltjes_constants(
        n: f64,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatVector> {
        vector(F::checked_stieltjes_constants(
            order(n)?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// The generalized constant γ_n(a) at this positive offset a.
    #[wasm_bindgen(js_name=generalizedStieltjes)]
    pub fn generalized_stieltjes(
        &self,
        n: f64,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Self> {
        Self::wrap(self.0.checked_generalized_stieltjes(
            order(n)?,
            self.p(precision)?,
            rounding(mode)?,
        )?)
    }

    /// γ_0(a) through γ_n(a) at this positive offset a.
    #[wasm_bindgen(js_name=generalizedStieltjesConstants)]
    pub fn generalized_stieltjes_constants(
        &self,
        n: f64,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<FloatVector> {
        vector(self.0.checked_generalized_stieltjes_constants(
            order(n)?,
            self.p(precision)?,
            rounding(mode)?,
        )?)
    }

    /// The generalized constant γ_n(a) at a positive exact offset.
    #[wasm_bindgen(js_name=generalizedStieltjesRational)]
    pub fn generalized_stieltjes_rational(
        n: f64,
        offset: &Rational,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<Self> {
        Self::wrap(F::checked_generalized_stieltjes_rational(
            order(n)?,
            &offset.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// γ_0(a) through γ_n(a) at a positive exact offset.
    #[wasm_bindgen(js_name=generalizedStieltjesConstantsRational)]
    pub fn generalized_stieltjes_constants_rational(
        n: f64,
        offset: &Rational,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatVector> {
        vector(F::checked_generalized_stieltjes_constants_rational(
            order(n)?,
            &offset.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
}
