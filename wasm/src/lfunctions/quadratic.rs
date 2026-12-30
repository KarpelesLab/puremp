//! Dedekind zeta functions for quadratic fields.
use super::{
    characters::DirichletCharacter,
    series::{DirichletSeries, EulerFactor, term_index},
    signed,
    summatory::endpoint,
    unsigned,
};
use crate::{Float, Int, JsResult, Rational, bits, complex::ComplexValue, rounding};
use puremp::lfunctions::{QuadraticIdealPlan as Plan, QuadraticZeta as Zeta};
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

    /// Count ideals of one norm given as up to 2^20 consecutive
    /// (prime, exponent) pairs in a BigUint64Array.
    #[wasm_bindgen(js_name=coefficientFromPrimePowers)]
    pub fn coefficient_from_prime_powers(&self, factors: &[u64]) -> JsResult<Int> {
        let (pairs, tail) = factors.as_chunks::<2>();
        if !tail.is_empty() || pairs.len() > 1 << 20 {
            return Err(JsError::new("expected up to 2^20 prime and exponent pairs"));
        }
        let factors: Vec<_> = pairs.iter().map(|&[p, e]| (p, e)).collect();
        Ok(Int(self.0.coefficient_from_prime_powers(&factors)?))
    }

    /// Total count through N ≤ 2^48. All such integers are exact JS numbers.
    pub fn summatory(&self, through: f64) -> JsResult<Int> {
        Ok(Int(self.0.summatory(endpoint(through)?)?))
    }

    #[wasm_bindgen(js_name=zetaAtNonpositive)]
    pub fn zeta_at_nonpositive(&self, n: f64) -> JsResult<Rational> {
        Ok(Rational(
            self.0.zeta_at_nonpositive(unsigned(n, "index")? as u64)?,
        ))
    }
}

#[wasm_bindgen]
impl QuadraticZeta {
    /// Residue at s = 1.
    pub fn residue(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(self.0.checked_residue(bits(precision)?, rounding(mode)?)?)
    }

    /// Constant term of the Laurent expansion at s = 1.
    #[wasm_bindgen(js_name=finitePart)]
    pub fn finite_part(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .checked_finite_part(bits(precision)?, rounding(mode)?)?,
        )
    }

    /// Euler–Kronecker constant, the finite part divided by the residue.
    #[wasm_bindgen(js_name=eulerKronecker)]
    pub fn euler_kronecker(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .checked_euler_kronecker(bits(precision)?, rounding(mode)?)?,
        )
    }
}

analytic_methods! {
    QuadraticZeta,
    zeta => zeta: checked_zeta, Float;
    zeta_derivative => zetaDerivative: checked_zeta_derivative, Float;
    complex_zeta => complexZeta: checked_complex_zeta, ComplexValue;
    complex_zeta_derivative => complexZetaDerivative: checked_complex_zeta_derivative, ComplexValue;
    completed_zeta => completedZeta: checked_completed_zeta, ComplexValue;
    completed_zeta_derivative => completedZetaDerivative: checked_completed_zeta_derivative, ComplexValue;
    xi => xi: checked_xi, ComplexValue;
    xi_derivative => xiDerivative: checked_xi_derivative, ComplexValue;
}

/// Reuse character sums to count integral ideals through a bound ≤ 2^56.
#[wasm_bindgen]
pub struct QuadraticIdealPlan(Plan);

#[wasm_bindgen]
impl QuadraticIdealPlan {
    #[wasm_bindgen(constructor)]
    pub fn new(
        field: &QuadraticZeta,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] through: JsValue,
    ) -> JsResult<Self> {
        Ok(Self(Plan::new(&field.0, term_index(through)?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn discriminant(&self) -> i32 {
        self.0.discriminant() as i32
    }

    /// The bound as a BigInt, even for small values.
    #[wasm_bindgen(getter)]
    pub fn through(&self) -> u64 {
        self.0.through()
    }

    /// Total count at a nonnegative safe integer or BigInt within the plan.
    pub fn summatory(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] n: JsValue,
    ) -> JsResult<Int> {
        Ok(Int(self.0.summatory(term_index(n)?)?))
    }
}
