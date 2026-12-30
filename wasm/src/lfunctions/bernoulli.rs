//! Bernoulli and Euler values and exact zeta specializations.
use super::{RationalVector, unsigned};
use crate::{Int, JsResult, Q, Rational, Z};
use wasm_bindgen::prelude::*;

fn degree(n: f64) -> JsResult<u64> {
    Ok(unsigned(n, "degree")? as u64)
}

#[wasm_bindgen]
impl Rational {
    /// Bernoulli number B_n with B_1 = −1/2.
    pub fn bernoulli(n: f64) -> JsResult<Self> {
        Ok(Self(Q::bernoulli(degree(n)?)?))
    }

    /// All Bernoulli numbers from index zero through n.
    #[wasm_bindgen(js_name=bernoulliNumbers)]
    pub fn bernoulli_numbers(n: f64) -> JsResult<RationalVector> {
        Ok(RationalVector(Q::bernoulli_numbers(degree(n)?)?))
    }

    #[wasm_bindgen(js_name=bernoulliPolynomial)]
    pub fn bernoulli_polynomial(&self, n: f64) -> JsResult<Self> {
        Ok(Self(self.0.bernoulli_polynomial(degree(n)?)?))
    }

    #[wasm_bindgen(js_name=eulerPolynomial)]
    pub fn euler_polynomial(&self, n: f64) -> JsResult<Self> {
        Ok(Self(self.0.euler_polynomial(degree(n)?)?))
    }

    /// Exact Riemann zeta at −n.
    #[wasm_bindgen(js_name=riemannZetaAtNonpositive)]
    pub fn riemann_zeta_at_nonpositive(n: f64) -> JsResult<Self> {
        Ok(Self(Q::riemann_zeta_at_nonpositive(degree(n)?)?))
    }

    /// Exact Hurwitz zeta at −n with this positive offset.
    #[wasm_bindgen(js_name=hurwitzZetaAtNonpositive)]
    pub fn hurwitz_zeta_at_nonpositive(&self, n: f64) -> JsResult<Self> {
        Ok(Self(self.0.hurwitz_zeta_at_nonpositive(degree(n)?)?))
    }
}

#[wasm_bindgen]
impl Int {
    /// Signed Euler number E_n.
    #[wasm_bindgen(js_name=eulerNumber)]
    pub fn euler_number(n: f64) -> JsResult<Self> {
        Ok(Self(Z::euler_number(degree(n)?)?))
    }

    /// Sum of kth powers from one through this nonnegative integer.
    #[wasm_bindgen(js_name=powerSum)]
    pub fn power_sum(&self, k: f64) -> JsResult<Self> {
        Ok(Self(self.0.power_sum(degree(k)?)?))
    }
}
