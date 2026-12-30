//! Traces, Fourier coefficients and normalized eigenforms on the cusp space.
use super::{LevelOneCuspForm, ModularFormBasis, unsigned};
use crate::{
    Int, JsResult, Rational, Z,
    lattice::{IntMatrix, IntVector},
};
use puremp::{Matrix, lfunctions};
use wasm_bindgen::prelude::*;

mod embeddings;

#[wasm_bindgen]
impl ModularFormBasis {
    /// The cusp form with coefficients Tr(T_n) at positive indices.
    #[wasm_bindgen(js_name=cuspTraceForm)]
    pub fn cusp_trace_form(&self) -> JsResult<LevelOneCuspForm> {
        Ok(LevelOneCuspForm(self.0.cusp_trace_form()?))
    }

    /// Trace of the product T_m T_n, with each index in 1..=65536.
    #[wasm_bindgen(js_name=cuspHeckeProductTrace)]
    pub fn cusp_hecke_product_trace(&self, m: f64, n: f64) -> JsResult<Int> {
        Ok(Int(self.0.cusp_hecke_product_trace(
            unsigned(m, "index")?,
            unsigned(n, "index")?,
        )?))
    }

    /// Traces of powers of T_m starting at exponent zero.
    #[wasm_bindgen(js_name=cuspHeckePowerTraces)]
    pub fn cusp_hecke_power_traces(&self, m: f64, through: f64) -> JsResult<IntVector> {
        Ok(IntVector(self.0.cusp_hecke_power_traces(
            unsigned(m, "index")?,
            unsigned(through, "through")?,
        )?))
    }

    /// Normalized eigenforms in a nonzero cusp space, including conjugates.
    #[wasm_bindgen(js_name=cuspEigenforms)]
    pub fn cusp_eigenforms(&self) -> JsResult<HeckeEigenforms> {
        Ok(HeckeEigenforms(self.0.cusp_eigenforms()?))
    }
}

#[wasm_bindgen]
impl LevelOneCuspForm {
    /// One Fourier coefficient at an index with prime divisors at most 65536.
    pub fn coefficient(&self, n: f64) -> JsResult<Rational> {
        Ok(Rational(self.0.coefficient(unsigned(n, "index")?)?))
    }
}

/// At each root a of the T_2 characteristic polynomial chi, the nth
/// Fourier coefficient is N_n(a) / chi'(a). Polynomial order is ascending.
#[wasm_bindgen]
pub struct HeckeEigenforms(lfunctions::HeckeEigenforms);

#[wasm_bindgen]
impl HeckeEigenforms {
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

    /// Coefficients of the characteristic polynomial chi.
    pub fn polynomial(&self) -> IntVector {
        IntVector(self.0.polynomial().coeffs().to_vec())
    }

    /// Common denominator chi', equal to N_1.
    pub fn denominator(&self) -> IntVector {
        IntVector(self.0.denominator().coeffs().to_vec())
    }

    /// One numerator row per cusp basis vector.
    #[wasm_bindgen(js_name=coordinateNumerators)]
    pub fn coordinate_numerators(&self) -> JsResult<IntMatrix> {
        IntMatrix::copy_matrix(self.0.coordinate_numerators())
    }

    /// Numerator rows N_0 through N_through, padded to the cusp dimension.
    #[wasm_bindgen(js_name=coefficientNumerators)]
    pub fn coefficient_numerators(&self) -> JsResult<IntMatrix> {
        let d = self.dimension();
        let rows = self.0.coefficient_numerators();
        let mut data = Vec::with_capacity(rows.len() * d);
        for p in rows {
            let end = data.len() + d;
            data.extend_from_slice(p.coeffs());
            data.resize(end, Z::ZERO);
        }
        IntMatrix::copy_matrix(&Matrix::new(rows.len(), d, data))
    }

    /// N_n for an index with prime divisors at most 65536, padded to the cusp dimension.
    #[wasm_bindgen(js_name=coefficientNumerator)]
    pub fn coefficient_numerator(&self, n: f64) -> JsResult<IntVector> {
        let mut c = self
            .0
            .coefficient_numerator(unsigned(n, "index")?)?
            .coeffs()
            .to_vec();
        c.resize(self.dimension(), Z::ZERO);
        Ok(IntVector(c))
    }
}
