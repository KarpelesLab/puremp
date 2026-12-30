//! Exact orthogonality and second moments grouped by parity.
use crate::{
    Int, JsResult,
    lattice::IntVector,
    lfunctions::{series::DirichletSeries, unsigned},
};
use puremp::lfunctions::CharacterFamily as Family;
use wasm_bindgen::prelude::*;

/// Dirichlet characters of fixed modulus, optionally restricted by conductor.
#[wasm_bindgen]
pub struct CharacterFamily(Family);

#[wasm_bindgen]
impl CharacterFamily {
    pub fn all(modulus: f64) -> JsResult<Self> {
        Ok(Self(Family::all(unsigned(modulus, "modulus")?)?))
    }

    pub fn primitive(modulus: f64) -> JsResult<Self> {
        Ok(Self(Family::primitive(unsigned(modulus, "modulus")?)?))
    }

    #[wasm_bindgen(js_name=ofConductor)]
    pub fn of_conductor(modulus: f64, conductor: f64) -> JsResult<Self> {
        Ok(Self(Family::of_conductor(
            unsigned(modulus, "modulus")?,
            unsigned(conductor, "conductor")?,
        )?))
    }

    #[wasm_bindgen(getter)]
    pub fn modulus(&self) -> usize {
        self.0.modulus()
    }

    /// Required conductor or undefined for the unrestricted family.
    #[wasm_bindgen(getter)]
    pub fn conductor(&self) -> Option<usize> {
        self.0.conductor()
    }

    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.0.count()
    }

    /// The even count followed by the odd count.
    #[wasm_bindgen(js_name=countsByParity)]
    pub fn counts_by_parity(&self) -> Vec<u32> {
        self.0.counts_by_parity().map(|c| c as u32).to_vec()
    }

    /// Sum of χ(a) conjugate(χ(b)).
    pub fn orthogonality(&self, a: f64, b: f64) -> JsResult<i32> {
        Ok(self
            .0
            .orthogonality(unsigned(a, "index")?, unsigned(b, "index")?))
    }

    /// Even and odd orthogonality sums.
    #[wasm_bindgen(js_name=orthogonalityByParity)]
    pub fn orthogonality_by_parity(&self, a: f64, b: f64) -> JsResult<Vec<i32>> {
        Ok(self
            .0
            .orthogonality_by_parity(unsigned(a, "index")?, unsigned(b, "index")?)
            .to_vec())
    }

    /// Sum of squared absolute values of the twists through n.
    #[wasm_bindgen(js_name=twistedSecondMoment)]
    pub fn twisted_second_moment(&self, series: &DirichletSeries, n: f64) -> JsResult<Int> {
        Ok(Int(self
            .0
            .twisted_second_moment(&series.0, unsigned(n, "index")?)?))
    }

    /// Even and odd second moments of the twists through n.
    #[wasm_bindgen(js_name=twistedSecondMomentByParity)]
    pub fn twisted_second_moment_by_parity(
        &self,
        series: &DirichletSeries,
        n: f64,
    ) -> JsResult<IntVector> {
        let pair = self
            .0
            .twisted_second_moment_by_parity(&series.0, unsigned(n, "index")?)?;
        Ok(IntVector(pair.into()))
    }
}
