//! Exact critical-value ratios and Manin relations.
use super::{LevelOneCuspForm, RationalMatrix, RationalVector, weight};
use crate::{
    Int, JsResult, Q, Rational, Z, bounded,
    lattice::{IntMatrix, IntVector},
};
use puremp::{Matrix, lfunctions};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl LevelOneCuspForm {
    /// Exact period data for a rational T₂ eigenform.
    #[wasm_bindgen(js_name=criticalPeriods)]
    pub fn critical_periods(&self) -> JsResult<CriticalPeriods> {
        Ok(CriticalPeriods(self.0.critical_periods()?))
    }
}

fn index(s: f64) -> JsResult<u32> {
    bounded(s, 0, u32::MAX, "critical integer")
}

/// Exact same-parity ratios and normalized period polynomials.
#[wasm_bindgen]
pub struct CriticalPeriods(lfunctions::CriticalPeriods);

#[wasm_bindgen]
impl CriticalPeriods {
    #[wasm_bindgen(getter)]
    pub fn weight(&self) -> u32 {
        self.0.weight()
    }

    #[wasm_bindgen(getter,js_name=t2Eigenvalue)]
    pub fn t2_eigenvalue(&self) -> Int {
        Int(self.0.t2_eigenvalue().clone())
    }

    /// All ratios in increasing order starting at s=1.
    pub fn ratios(&self) -> RationalVector {
        RationalVector(self.0.ratios().to_vec())
    }

    /// Λ(f,s) divided by Λ(f,1) or Λ(f,2) according to the parity of s.
    pub fn ratio(&self, s: f64) -> JsResult<Option<Rational>> {
        Ok(self.0.ratio(index(s)?).cloned().map(Rational))
    }

    /// Exact Λ(f,s)/Λ(f,t).
    pub fn quotient(&self, s: f64, t: f64) -> JsResult<Rational> {
        Ok(Rational(self.0.quotient(index(s)?, index(t)?)?))
    }

    /// Exact L(f,s) / ((2π)^(s−t) L(f,t)).
    #[wasm_bindgen(js_name=scaledLQuotient)]
    pub fn scaled_l_quotient(&self, s: f64, t: f64) -> JsResult<Rational> {
        Ok(Rational(self.0.scaled_l_quotient(index(s)?, index(t)?)?))
    }

    /// Ascending coefficients of the normalized even polynomial.
    #[wasm_bindgen(js_name=evenPolynomial)]
    pub fn even_polynomial(&self) -> RationalVector {
        RationalVector(self.0.even_polynomial().coeffs().to_vec())
    }

    /// Ascending coefficients of the normalized odd polynomial.
    #[wasm_bindgen(js_name=oddPolynomial)]
    pub fn odd_polynomial(&self) -> RationalVector {
        RationalVector(self.0.odd_polynomial().coeffs().to_vec())
    }
}

fn int_matrix(a: &Matrix<Z>) -> JsResult<IntMatrix> {
    IntMatrix::new(
        a.rows() as f64,
        a.cols() as f64,
        &IntVector(a.as_slice().to_vec()),
    )
}

fn kernel(vectors: Vec<Vec<Q>>, cols: usize) -> RationalMatrix {
    RationalMatrix(Matrix::new(
        vectors.len(),
        cols,
        vectors.into_iter().flatten().collect(),
    ))
}

/// Relations on completed critical values, grouped by parity of the argument.
#[wasm_bindgen]
pub struct ManinRelations(lfunctions::ManinRelations);

#[wasm_bindgen]
impl ManinRelations {
    #[wasm_bindgen(constructor)]
    pub fn new(k: f64) -> JsResult<Self> {
        Ok(Self(lfunctions::ManinRelations::new(weight(k)?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn weight(&self) -> u32 {
        self.0.weight()
    }

    pub fn odd(&self) -> JsResult<IntMatrix> {
        int_matrix(self.0.odd())
    }

    pub fn even(&self) -> JsResult<IntMatrix> {
        int_matrix(self.0.even())
    }

    /// One rational kernel vector per row.
    #[wasm_bindgen(js_name=oddKernel)]
    pub fn odd_kernel(&self) -> RationalMatrix {
        kernel(self.0.odd_kernel(), self.0.odd().cols())
    }

    /// One rational kernel vector per row.
    #[wasm_bindgen(js_name=evenKernel)]
    pub fn even_kernel(&self) -> RationalMatrix {
        kernel(self.0.even_kernel(), self.0.even().cols())
    }
}

/// Exact relations between critical values and periods of T₂ translates.
#[wasm_bindgen]
pub struct HeckePeriodRelations(lfunctions::HeckePeriodRelations);

#[wasm_bindgen]
impl HeckePeriodRelations {
    #[wasm_bindgen(constructor)]
    pub fn new(k: f64) -> JsResult<Self> {
        Ok(Self(lfunctions::HeckePeriodRelations::new(weight(k)?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn weight(&self) -> u32 {
        self.0.weight()
    }

    /// Dimension of the cusp space.
    #[wasm_bindgen(getter)]
    pub fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// T₂ restricted to the cusp space in the triangular basis.
    #[wasm_bindgen(js_name=t2Matrix)]
    pub fn t2_matrix(&self) -> JsResult<IntMatrix> {
        int_matrix(self.0.t2_matrix())
    }

    /// Row s−1 gives the coefficients in ascending powers of T₂.
    pub fn matrix(&self) -> RationalMatrix {
        RationalMatrix(self.0.matrix().clone())
    }

    /// A copy of row s−1, or undefined outside the critical range.
    pub fn coefficients(&self, s: f64) -> JsResult<Option<RationalVector>> {
        Ok(self
            .0
            .coefficients(index(s)?)
            .map(|c| RationalVector(c.to_vec())))
    }

    /// Return g with Λ(f,s) equal to Λ(g,1) for odd s or Λ(g,2) for even s.
    #[wasm_bindgen(js_name=referenceForm)]
    pub fn reference_form(&self, f: &LevelOneCuspForm, s: f64) -> JsResult<LevelOneCuspForm> {
        Ok(LevelOneCuspForm(self.0.reference_form(&f.0, index(s)?)?))
    }
}
