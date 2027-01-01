//! Outward real bounds and certified critical-line zeros.
use super::unsigned;
use crate::{Float, JsResult, Rational, bits, rounding};
use puremp::Interval as Bounds;
use wasm_bindgen::prelude::*;

/// Closed interval with finite endpoints. Each getter returns an independent copy.
#[wasm_bindgen]
pub struct Interval(pub(super) Bounds);

#[wasm_bindgen]
impl Interval {
    /// Preserve the supplied endpoints at their original precision.
    #[wasm_bindgen(constructor)]
    pub fn new(lower: &Float, upper: &Float) -> JsResult<Self> {
        if lower.0 > upper.0 {
            return Err(puremp::Error::Domain.into());
        }
        let p = lower.0.precision().max(upper.0.precision());
        Ok(Self(Bounds::new(lower.0.clone(), upper.0.clone(), p)))
    }

    /// Round an exact rational outward in both directions.
    #[wasm_bindgen(js_name=fromRational)]
    pub fn from_rational(x: &Rational, precision: f64) -> JsResult<Self> {
        Ok(Self(Bounds::from_rational(&x.0, bits(precision)?)))
    }

    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> u32 {
        self.0.precision() as u32
    }

    #[wasm_bindgen(getter)]
    pub fn lower(&self) -> JsResult<Float> {
        Float::wrap(self.0.lower().clone())
    }

    #[wasm_bindgen(getter)]
    pub fn upper(&self) -> JsResult<Float> {
        Float::wrap(self.0.upper().clone())
    }

    pub fn contains(&self, x: &Float) -> bool {
        self.0.contains(&x.0)
    }

    #[wasm_bindgen(js_name=containsZero)]
    pub fn contains_zero(&self) -> bool {
        self.0.contains_zero()
    }

    pub fn width(&self) -> JsResult<Float> {
        Float::wrap(self.0.width())
    }

    pub fn midpoint(&self) -> JsResult<Float> {
        Float::wrap(self.0.midpoint())
    }

    /// Return the common rounded value, or undefined if the endpoints disagree.
    #[wasm_bindgen(js_name=uniqueRounding)]
    pub fn unique_rounding(&self, precision: f64, mode: Option<String>) -> JsResult<Option<Float>> {
        self.0
            .unique_rounding(bits(precision)?, rounding(mode)?)?
            .map(Float::wrap)
            .transpose()
    }

    #[wasm_bindgen(js_name=hardyZ)]
    pub fn hardy_z(&self) -> JsResult<Self> {
        Ok(Self(self.0.checked_hardy_z()?))
    }

    #[wasm_bindgen(js_name=hardyZDerivative)]
    pub fn hardy_z_derivative(&self) -> JsResult<Self> {
        Ok(Self(self.0.checked_hardy_z_derivative()?))
    }

    /// Certify a zero inside a bracket whose endpoints have opposite signs.
    #[wasm_bindgen(js_name=hardyZZero)]
    pub fn hardy_z_zero(&self, tolerance: &Float, budget: f64) -> JsResult<CertifiedZero> {
        Ok(CertifiedZero(
            self.0
                .hardy_z_zero(&tolerance.0, unsigned(budget, "budget")?)?,
        ))
    }

    /// Isolate all simple zeros in order, or fail the entire search.
    /// Each interval in the returned array is independently owned.
    #[wasm_bindgen(js_name=hardyZZeros)]
    pub fn hardy_z_zeros(&self, tolerance: &Float, budget: f64) -> JsResult<Vec<Interval>> {
        let roots = self
            .0
            .hardy_z_zeros(&tolerance.0, unsigned(budget, "budget")?)?;
        Ok(roots.into_iter().map(Interval).collect())
    }
}

/// A bracket containing at least one zero.
#[wasm_bindgen]
pub struct CertifiedZero(pub(super) puremp::CertifiedZero);

#[wasm_bindgen]
impl CertifiedZero {
    #[wasm_bindgen(getter)]
    pub fn enclosure(&self) -> Interval {
        Interval(self.0.enclosure.clone())
    }

    /// True when uniqueness is proved inside the returned enclosure.
    #[wasm_bindgen(getter)]
    pub fn unique(&self) -> bool {
        self.0.unique
    }

    /// Number of function and derivative evaluations used.
    #[wasm_bindgen(getter)]
    pub fn evaluations(&self) -> usize {
        self.0.evaluations
    }
}

/// A rectangular enclosure. The real and imaginary getters return owned copies.
#[wasm_bindgen]
pub struct ComplexInterval(pub(super) puremp::Complex<Bounds>);

#[wasm_bindgen]
impl ComplexInterval {
    #[wasm_bindgen(getter)]
    pub fn real(&self) -> Interval {
        Interval(self.0.re.clone())
    }

    #[wasm_bindgen(getter)]
    pub fn imag(&self) -> Interval {
        Interval(self.0.im.clone())
    }
}
