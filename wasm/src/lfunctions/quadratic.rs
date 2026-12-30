//! Dedekind zeta functions for quadratic fields.
use super::{
    characters::DirichletCharacter,
    series::{DirichletSeries, EulerFactor},
    signed, unsigned,
};
use crate::{Int, JsResult, Rational};
use puremp::lfunctions::QuadraticZeta as Zeta;
use wasm_bindgen::prelude::*;

/// A quadratic field specified by its fundamental discriminant.
#[wasm_bindgen]
pub struct QuadraticZeta(Zeta);

#[wasm_bindgen]
impl QuadraticZeta {
    #[wasm_bindgen(constructor)]
    pub fn new(discriminant: f64) -> JsResult<Self> {
        Ok(Self(Zeta::new(signed(
            discriminant,
            65536,
            "absolute discriminant",
        )?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn discriminant(&self) -> i32 {
        self.0.discriminant() as i32
    }

    #[wasm_bindgen(getter)]
    pub fn character(&self) -> DirichletCharacter {
        DirichletCharacter(self.0.character().clone())
    }

    #[wasm_bindgen(js_name=eulerFactor)]
    pub fn euler_factor(&self, prime: f64) -> JsResult<EulerFactor> {
        Ok(EulerFactor(self.0.euler_factor(unsigned(prime, "prime")?)?))
    }

    /// Number of integral ideals at each positive norm through N.
    pub fn coefficients(&self, through: f64) -> JsResult<DirichletSeries> {
        Ok(DirichletSeries(
            self.0.coefficients(unsigned(through, "through")?)?,
        ))
    }

    /// Total count through N ≤ 2^48. All such integers are exact JS numbers.
    pub fn summatory(&self, through: f64) -> JsResult<Int> {
        if through.fract() != 0. || !(0.0..=(1u64 << 48) as f64).contains(&through) {
            return Err(JsError::new(
                "through must be an integer from 0 through 2^48",
            ));
        }
        Ok(Int(self.0.summatory(through as u64)?))
    }

    #[wasm_bindgen(js_name=zetaAtNonpositive)]
    pub fn zeta_at_nonpositive(&self, n: f64) -> JsResult<Rational> {
        Ok(Rational(
            self.0.zeta_at_nonpositive(unsigned(n, "index")? as u64)?,
        ))
    }
}
