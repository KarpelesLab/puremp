//! Complex scalar and vector arithmetic.
use crate::{F, Float, JsResult, bits, matrix::index, rounding};
use puremp::Complex;
use wasm_bindgen::prelude::*;

/// A complex number with finite floating-point components.
#[wasm_bindgen]
pub struct ComplexValue(pub(crate) puremp::Complex<F>);
#[wasm_bindgen]
impl ComplexValue {
    #[wasm_bindgen(getter)]
    pub fn real(&self) -> JsResult<Float> {
        Float::wrap(self.0.re.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn imag(&self) -> JsResult<Float> {
        Float::wrap(self.0.im.clone())
    }
}
impl ComplexValue {
    pub(super) fn wrap(z: Complex<F>) -> JsResult<Self> {
        Ok(Self(Complex::new(
            Float::wrap(z.re)?.0,
            Float::wrap(z.im)?.0,
        )))
    }

    pub(super) fn p(&self, precision: Option<f64>) -> JsResult<u64> {
        precision.map_or_else(
            || Ok(self.0.re.precision().max(self.0.im.precision())),
            bits,
        )
    }
}

#[wasm_bindgen]
impl ComplexValue {
    /// Copy the two components. They can have different precisions.
    #[wasm_bindgen(constructor)]
    pub fn new(real: &Float, imag: &Float) -> Self {
        Self(Complex::new(real.0.clone(), imag.0.clone()))
    }

    /// Larger of the real and imaginary component precisions.
    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> u32 {
        self.0.re.precision().max(self.0.im.precision()) as u32
    }

    pub fn conj(&self) -> Self {
        Self(self.0.conj())
    }

    pub fn abs(&self, precision: Option<f64>, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(
            self.0
                .re
                .checked_hypot(&self.0.im, self.p(precision)?, rounding(mode)?)?,
        )
    }

    pub fn add(&self, b: &Self, precision: Option<f64>, mode: Option<String>) -> JsResult<Self> {
        let p = self.binary_precision(b, precision)?;
        let mode = rounding(mode)?;
        Self::wrap(Complex::new(
            self.0.re.checked_add(&b.0.re, p, mode)?,
            self.0.im.checked_add(&b.0.im, p, mode)?,
        ))
    }

    pub fn sub(&self, b: &Self, precision: Option<f64>, mode: Option<String>) -> JsResult<Self> {
        let p = self.binary_precision(b, precision)?;
        let mode = rounding(mode)?;
        Self::wrap(Complex::new(
            self.0.re.checked_sub(&b.0.re, p, mode)?,
            self.0.im.checked_sub(&b.0.im, p, mode)?,
        ))
    }

    pub fn mul(&self, b: &Self, precision: Option<f64>, mode: Option<String>) -> JsResult<Self> {
        Self::wrap(self.0.checked_mul(
            &b.0,
            self.binary_precision(b, precision)?,
            rounding(mode)?,
        )?)
    }

    pub fn div(&self, b: &Self, precision: Option<f64>, mode: Option<String>) -> JsResult<Self> {
        Self::wrap(self.0.checked_div(
            &b.0,
            self.binary_precision(b, precision)?,
            rounding(mode)?,
        )?)
    }

    /// Fused product and sum with one rounding per component.
    pub fn fma(
        &self,
        b: &Self,
        c: &Self,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Self> {
        let p = match precision {
            Some(p) => bits(p)?,
            None => self.binary_precision(b, None)?.max(c.p(None)?),
        };
        Self::wrap(self.0.checked_fma(&b.0, &c.0, p, rounding(mode)?)?)
    }
}

impl ComplexValue {
    fn binary_precision(&self, b: &Self, precision: Option<f64>) -> JsResult<u64> {
        match precision {
            Some(p) => bits(p),
            None => Ok(self.p(None)?.max(b.p(None)?)),
        }
    }
}

/// A sequence of copied complex values.
#[derive(Default)]
#[wasm_bindgen]
pub struct ComplexVector(pub(crate) Vec<Complex<F>>);

#[wasm_bindgen]
impl ComplexVector {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, value: &ComplexValue) {
        self.0.push(value.0.clone());
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.0.len()
    }

    pub fn get(&self, i: f64) -> JsResult<ComplexValue> {
        let z = self
            .0
            .get(index(i)?)
            .ok_or_else(|| JsError::new("index out of bounds"))?;
        Ok(ComplexValue(z.clone()))
    }

    pub fn copy(&self) -> Self {
        Self(self.0.clone())
    }

    pub fn sum(&self, precision: f64, mode: Option<String>) -> JsResult<ComplexValue> {
        ComplexValue::wrap(Complex::checked_sum(
            &self.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// Bilinear dot product without conjugation.
    pub fn dot(
        &self,
        other: &Self,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<ComplexValue> {
        ComplexValue::wrap(Complex::checked_dot(
            &self.0,
            &other.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// Hermitian inner product, conjugating this vector.
    #[wasm_bindgen(js_name=innerProduct)]
    pub fn inner_product(
        &self,
        other: &Self,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<ComplexValue> {
        ComplexValue::wrap(Complex::checked_inner_product(
            &self.0,
            &other.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    pub fn norm(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(Complex::checked_norm(
            &self.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    #[wasm_bindgen(js_name=squaredNorm)]
    pub fn squared_norm(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(Complex::checked_squared_norm(
            &self.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
}
