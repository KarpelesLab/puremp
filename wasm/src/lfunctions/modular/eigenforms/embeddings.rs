//! Certified real values of normalized eigenforms.
use super::{HeckeEigenforms, unsigned};
use crate::{Float, FloatVector, JsResult, bits, lfunctions::interval::Interval, rounding};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl HeckeEigenforms {
    /// Cache the ordered real roots and exact table for queries at 1 to 4096 bits.
    #[wasm_bindgen(js_name=realEmbeddings)]
    pub fn real_embeddings(&self, precision: f64) -> JsResult<HeckeEmbeddings> {
        Ok(HeckeEmbeddings(self.0.real_embeddings(bits(precision)?)?))
    }
}

/// Real embeddings indexed from zero in increasing order of the exact T_2 eigenvalues.
#[wasm_bindgen]
pub struct HeckeEmbeddings(puremp::lfunctions::HeckeEmbeddings);

#[wasm_bindgen]
impl HeckeEmbeddings {
    #[wasm_bindgen(getter)]
    pub fn weight(&self) -> u32 {
        self.0.weight()
    }

    #[wasm_bindgen(getter)]
    pub fn dimension(&self) -> usize {
        self.0.dimension()
    }

    #[wasm_bindgen(getter)]
    pub fn through(&self) -> usize {
        self.0.through()
    }

    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> u32 {
        self.0.precision() as u32
    }

    /// Correctly rounded T_2 eigenvalue.
    pub fn eigenvalue(&self, index: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .checked_eigenvalue(unsigned(index, "embedding index")?, rounding(mode)?)?,
        )
    }

    /// Correctly rounded coefficient of q^n in the selected embedding.
    pub fn coefficient(&self, index: f64, n: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(self.0.checked_coefficient(
            unsigned(index, "embedding index")?,
            unsigned(n, "index")?,
            rounding(mode)?,
        )?)
    }

    /// Tight outward enclosure at the plan precision.
    #[wasm_bindgen(js_name=coefficientInterval)]
    pub fn coefficient_interval(&self, index: f64, n: f64) -> JsResult<Interval> {
        Ok(Interval(self.0.coefficient_interval(
            unsigned(index, "embedding index")?,
            unsigned(n, "index")?,
        )?))
    }

    /// Coefficients of q^n in order of increasing T_2 eigenvalue.
    pub fn conjugates(&self, n: f64, mode: Option<String>) -> JsResult<FloatVector> {
        Ok(FloatVector(self.0.checked_conjugates(
            unsigned(n, "index")?,
            rounding(mode)?,
        )?))
    }
}
