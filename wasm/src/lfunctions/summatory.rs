//! Large exact arithmetic sums without allocating all coefficients.
use super::series::DirichletSeries;
use crate::{Int, JsResult, bounded, lattice::IntVector};
use puremp::lfunctions::{DirichletSeries as Series, MertensPlan as Plan};
use wasm_bindgen::prelude::*;

// The largest endpoint in this family fits exactly in a JavaScript
// number, but it can exceed usize on wasm32.
pub(super) fn endpoint(n: f64) -> JsResult<u64> {
    if n.fract() != 0.0 || !(0.0..=(1u64 << 48) as f64).contains(&n) {
        return Err(JsError::new(
            "through must be an integer from 0 through 2^48",
        ));
    }
    Ok(n as u64)
}

#[wasm_bindgen]
impl DirichletSeries {
    /// Sum of the divisor counts through N.
    #[wasm_bindgen(js_name=divisorCountSummatory)]
    pub fn divisor_count_summatory(through: f64) -> JsResult<Int> {
        Ok(Int(Series::divisor_count_summatory(endpoint(through)?)?))
    }

    /// Sum of σ_k(n) through N.
    #[wasm_bindgen(js_name=divisorSigmaSummatory)]
    pub fn divisor_sigma_summatory(k: f64, through: f64) -> JsResult<Int> {
        Ok(Int(Series::divisor_sigma_summatory(
            bounded(k, 0, 512, "exponent")?,
            endpoint(through)?,
        )?))
    }

    /// M(N), the sum of the Möbius function through N.
    pub fn mertens(through: f64) -> JsResult<Int> {
        Ok(Int(Series::mertens(endpoint(through)?)?))
    }

    /// Sum of Euler's totient through N, including φ(1) = 1.
    #[wasm_bindgen(js_name=eulerPhiSummatory)]
    pub fn euler_phi_summatory(through: f64) -> JsResult<Int> {
        Ok(Int(Series::euler_phi_summatory(endpoint(through)?)?))
    }
}

/// Shared Möbius sieve for queries at integer endpoints through N ≤ 2^40.
#[wasm_bindgen]
pub struct MertensPlan(Plan);

#[wasm_bindgen]
impl MertensPlan {
    #[wasm_bindgen(constructor)]
    pub fn new(through: f64) -> JsResult<Self> {
        Ok(Self(Plan::new(endpoint(through)?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn through(&self) -> f64 {
        self.0.through() as f64
    }

    pub fn mertens(&self, n: f64) -> JsResult<Int> {
        Ok(Int(self.0.mertens(endpoint(n)?)?))
    }

    #[wasm_bindgen(js_name=eulerPhiSummatory)]
    pub fn euler_phi_summatory(&self, n: f64) -> JsResult<Int> {
        Ok(Int(self.0.euler_phi_summatory(endpoint(n)?)?))
    }

    /// Return [M(n), sum of φ through n] using one quotient table.
    #[wasm_bindgen(js_name=mertensAndTotient)]
    pub fn mertens_and_totient(&self, n: f64) -> JsResult<IntVector> {
        let (m, t) = self.0.mertens_and_totient(endpoint(n)?)?;
        Ok(IntVector(vec![m, t]))
    }
}
