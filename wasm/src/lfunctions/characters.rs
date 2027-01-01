//! Exact Dirichlet characters and certified evaluations.
use super::{RationalVector, signed, unsigned};
use crate::{
    Float, Int, JsResult, Rational, bits, bounded, complex::ComplexValue, lattice::IntVector,
    rounding,
};
use puremp::lfunctions::DirichletCharacter as Character;
use wasm_bindgen::prelude::*;

mod family;
mod hardy;

/// A periodic Dirichlet character represented by exact roots of unity.
#[wasm_bindgen]
pub struct DirichletCharacter(pub(super) Character);

#[wasm_bindgen]
impl DirichletCharacter {
    /// Use -1 for zero and e for exp(2πi e/order). Supply one full period.
    #[wasm_bindgen(js_name=fromExponents)]
    pub fn from_exponents(order: f64, exponents: &[f64]) -> JsResult<Self> {
        let order = bounded(order, 1, u32::MAX, "order")?;
        if exponents.len() > 65536 {
            return Err(puremp::Error::ResourceLimit.into());
        }
        let values = exponents
            .iter()
            .map(|&e| {
                if e == -1. {
                    Ok(None)
                } else {
                    bounded(e, 0, order - 1, "exponent").map(|e| Some(e as usize))
                }
            })
            .collect::<JsResult<Vec<_>>>()?;
        Ok(Self(Character::from_exponents(
            values.len(),
            order as usize,
            &values,
        )?))
    }

    pub fn principal(modulus: f64) -> JsResult<Self> {
        Ok(Self(Character::principal(unsigned(modulus, "modulus")?)?))
    }

    pub fn quadratic(discriminant: f64) -> JsResult<Self> {
        Ok(Self(Character::quadratic(signed(
            discriminant,
            65536,
            "absolute discriminant",
        )?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn modulus(&self) -> usize {
        self.0.modulus()
    }

    #[wasm_bindgen(getter)]
    pub fn order(&self) -> usize {
        self.0.order()
    }

    #[wasm_bindgen(getter)]
    pub fn parity(&self) -> usize {
        self.0.parity()
    }

    #[wasm_bindgen(getter)]
    pub fn conductor(&self) -> usize {
        self.0.conductor()
    }

    #[wasm_bindgen(js_name=isPrincipal)]
    pub fn is_principal(&self) -> bool {
        self.0.is_principal()
    }

    #[wasm_bindgen(js_name=isReal)]
    pub fn is_real(&self) -> bool {
        self.0.is_real()
    }

    #[wasm_bindgen(js_name=isPrimitive)]
    pub fn is_primitive(&self) -> bool {
        self.0.is_primitive()
    }

    /// The exponent in the normalized period, or undefined for a zero.
    pub fn exponent(&self, n: f64) -> JsResult<Option<usize>> {
        Ok(self.0.exponent(unsigned(n, "index")?))
    }

    #[wasm_bindgen(js_name=realValue)]
    pub fn real_value(&self, n: f64) -> JsResult<i32> {
        Ok(self.0.real_value(unsigned(n, "index")?)?)
    }

    pub fn value(&self, n: f64, precision: f64, mode: Option<String>) -> JsResult<ComplexValue> {
        ComplexValue::wrap(self.0.checked_value(
            unsigned(n, "index")?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    pub fn primitive(&self) -> Self {
        Self(self.0.primitive())
    }

    pub fn induce(&self, modulus: f64) -> JsResult<Self> {
        Ok(Self(self.0.induce(unsigned(modulus, "modulus")?)?))
    }

    pub fn conjugate(&self) -> Self {
        Self(self.0.conjugate())
    }

    pub fn pow(&self, exponent: f64) -> JsResult<Self> {
        Ok(Self(self.0.pow(unsigned(exponent, "exponent")? as u64)))
    }

    pub fn mul(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.checked_mul(&other.0)?))
    }

    /// Exact L(−n, χ) for a real character.
    #[wasm_bindgen(js_name=lAtNonpositive)]
    pub fn l_at_nonpositive(&self, n: f64) -> JsResult<Rational> {
        Ok(Rational(
            self.0.l_at_nonpositive(unsigned(n, "index")? as u64)?,
        ))
    }

    /// Exact L(−n, χ) in powers of exp(2πi/order).
    #[wasm_bindgen(js_name=lAtNonpositiveCoefficients)]
    pub fn l_at_nonpositive_coefficients(&self, n: f64) -> JsResult<RationalVector> {
        Ok(RationalVector(self.0.l_at_nonpositive_coefficients(
            unsigned(n, "index")? as u64,
        )?))
    }

    /// Exact sum through the supplied arbitrary-precision endpoint for a real character.
    pub fn summatory(&self, end: &Int) -> JsResult<Int> {
        Ok(Int(self.0.summatory(&end.0)?))
    }

    /// Counts of powers of exp(2πi/order), including all complete periods.
    #[wasm_bindgen(js_name=summatoryCoefficients)]
    pub fn summatory_coefficients(&self, end: &Int) -> JsResult<IntVector> {
        Ok(IntVector(self.0.summatory_coefficients(&end.0)?))
    }

    /// Exact sum of χ(n) nᵏ over 1 through end for a real character.
    #[wasm_bindgen(js_name=powerSum)]
    pub fn power_sum(&self, end: &Int, k: f64) -> JsResult<Int> {
        let k = u64::from(bounded(k, 0, 512, "exponent")?);
        Ok(Int(self.0.power_sum(&end.0, k)?))
    }

    /// Exact sums of nᵏ over 1 through end grouped by the exponent of χ(n).
    #[wasm_bindgen(js_name=powerSumCoefficients)]
    pub fn power_sum_coefficients(&self, end: &Int, k: f64) -> JsResult<IntVector> {
        let k = u64::from(bounded(k, 0, 512, "exponent")?);
        Ok(IntVector(self.0.power_sum_coefficients(&end.0, k)?))
    }

    /// Sum through the supplied endpoint, rounded in each component.
    #[wasm_bindgen(js_name=complexSummatory)]
    pub fn complex_summatory(
        &self,
        end: &Int,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<ComplexValue> {
        ComplexValue::wrap(
            self.0
                .checked_summatory(&end.0, bits(precision)?, rounding(mode)?)?,
        )
    }

    #[wasm_bindgen(js_name=gaussSum)]
    pub fn gauss_sum(&self, precision: f64, mode: Option<String>) -> JsResult<ComplexValue> {
        ComplexValue::wrap(
            self.0
                .checked_gauss_sum(bits(precision)?, rounding(mode)?)?,
        )
    }

    #[wasm_bindgen(js_name=gaussSumAt)]
    pub fn gauss_sum_at(
        &self,
        frequency: f64,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<ComplexValue> {
        ComplexValue::wrap(self.0.checked_gauss_sum_at(
            signed(frequency, u32::MAX, "absolute frequency")?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    #[wasm_bindgen(js_name=jacobiSum)]
    pub fn jacobi_sum(
        &self,
        other: &Self,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<ComplexValue> {
        ComplexValue::wrap(self.0.checked_jacobi_sum(
            &other.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    #[wasm_bindgen(js_name=jacobiSumCoefficients)]
    pub fn jacobi_sum_coefficients(&self, other: &Self) -> JsResult<Vec<u32>> {
        Ok(self
            .0
            .jacobi_sum_coefficients(&other.0)?
            .into_iter()
            .map(|x| x as u32)
            .collect())
    }

    #[wasm_bindgen(js_name=rootNumber)]
    pub fn root_number(&self, precision: f64, mode: Option<String>) -> JsResult<ComplexValue> {
        ComplexValue::wrap(
            self.0
                .checked_root_number(bits(precision)?, rounding(mode)?)?,
        )
    }
}

analytic_methods! {
    DirichletCharacter,
    hardy_z => hardyZ: checked_hardy_z, Float;
    hardy_z_derivative => hardyZDerivative: checked_hardy_z_derivative, Float;
    l => l: checked_l, Float;
    l_derivative => lDerivative: checked_l_derivative, Float;
    l_log_derivative => lLogDerivative: checked_l_log_derivative, Float;
    complex_l => complexL: checked_complex_l, ComplexValue;
    complex_l_derivative => complexLDerivative: checked_complex_l_derivative, ComplexValue;
    complex_l_log_derivative => complexLLogDerivative: checked_complex_l_log_derivative, ComplexValue;
    completed_l => completedL: checked_completed_l, ComplexValue;
    completed_l_derivative => completedLDerivative: checked_completed_l_derivative, ComplexValue;
}
