//! Eisenstein series over primitive real character pairs.
use super::{DirichletCharacter, DirichletSeries, EulerFactor, QExpansion, unsigned, weight};
use crate::{JsResult, Rational};
use puremp::lfunctions::EisensteinSeries as Series;
use wasm_bindgen::prelude::*;

/// E_k(first, second), normalized by a(1) = 1.
#[wasm_bindgen]
pub struct EisensteinSeries(Series);

#[wasm_bindgen]
impl EisensteinSeries {
    /// Weights 1 through 512 with compatible character parities.
    #[wasm_bindgen(constructor)]
    pub fn new(k: f64, first: &DirichletCharacter, second: &DirichletCharacter) -> JsResult<Self> {
        Ok(Self(Series::new(weight(k)?, &first.0, &second.0)?))
    }

    #[wasm_bindgen(getter)]
    pub fn weight(&self) -> u32 {
        self.0.weight()
    }

    /// Product of two conductors up to 65536, exactly representable as a number.
    #[wasm_bindgen(getter)]
    pub fn level(&self) -> f64 {
        self.0.level() as f64
    }

    #[wasm_bindgen(getter,js_name=firstCharacter)]
    pub fn first_character(&self) -> DirichletCharacter {
        DirichletCharacter(self.0.first_character().clone())
    }

    #[wasm_bindgen(getter,js_name=secondCharacter)]
    pub fn second_character(&self) -> DirichletCharacter {
        DirichletCharacter(self.0.second_character().clone())
    }

    #[wasm_bindgen(js_name=isQuasimodular)]
    pub fn is_quasimodular(&self) -> bool {
        self.0.is_quasimodular()
    }

    /// Constant at infinity, symmetric in weight one.
    #[wasm_bindgen(js_name=constantTerm)]
    pub fn constant_term(&self) -> JsResult<Rational> {
        Ok(Rational(self.0.constant_term()?))
    }

    /// Exact coefficient for a nonnegative 32-bit index, including zero.
    pub fn coefficient(&self, n: f64) -> JsResult<Rational> {
        Ok(Rational(self.0.coefficient(unsigned(n, "index")?)?))
    }

    /// Positive integral coefficients through N up to 2^20.
    pub fn coefficients(&self, through: f64) -> JsResult<DirichletSeries> {
        Ok(DirichletSeries(
            self.0.coefficients(unsigned(through, "through")?)?,
        ))
    }

    /// Rational expansion including q^0, through N up to 65536.
    #[wasm_bindgen(js_name=qExpansion)]
    pub fn q_expansion(&self, through: f64) -> JsResult<QExpansion> {
        Ok(QExpansion(
            self.0.q_expansion(unsigned(through, "through")?)?,
        ))
    }

    /// Local Euler factor including primes dividing the level.
    #[wasm_bindgen(js_name=eulerFactor)]
    pub fn euler_factor(&self, prime: f64) -> JsResult<EulerFactor> {
        Ok(EulerFactor(self.0.euler_factor(unsigned(prime, "prime")?)?))
    }
}
