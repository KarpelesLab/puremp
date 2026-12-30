//! Certified digits and exact arctangent identities.
use crate::{F, Float, JsResult, MAX_DECIMAL, Z, bounded, digits, signed_integer};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl Float {
    /// Decimal π truncated after the requested fractional places.
    #[wasm_bindgen(js_name=piDigits)]
    pub fn pi_digits(places: f64) -> JsResult<String> {
        Ok(F::pi_digits(digits(places)?)?)
    }

    /// Lowercase hexadecimal π truncated after the requested fractional places.
    #[wasm_bindgen(js_name=piHexDigits)]
    pub fn pi_hex_digits(places: f64) -> JsResult<String> {
        Ok(F::pi_hex_digits(bounded(
            places,
            0,
            MAX_DECIMAL,
            "hexadecimal places",
        )?)?)
    }

    /// A block of fractional hexadecimal digits starting at a zero-based offset.
    #[wasm_bindgen(js_name=piHexBlock)]
    pub fn pi_hex_block(offset: f64, count: f64) -> JsResult<String> {
        Ok(F::pi_hex_block(
            u64::from(bounded(offset, 0, u32::MAX, "offset")?),
            bounded(count, 0, u32::MAX, "count")?,
        )?)
    }
}

/// Exactly check a₀ π/4 + Σ aᵢ atan(1/nᵢ) = 0, including full turns.
#[wasm_bindgen(js_name=verifyMachin)]
pub fn verify_machin(
    #[wasm_bindgen(unchecked_param_type = "ReadonlyArray<number | bigint>")] denominators: Vec<
        JsValue,
    >,
    #[wasm_bindgen(unchecked_param_type = "ReadonlyArray<number | bigint>")] coefficients: Vec<
        JsValue,
    >,
) -> JsResult<bool> {
    let ns = denominators
        .into_iter()
        .map(|x| signed_integer(x, "denominator"))
        .collect::<JsResult<Vec<_>>>()?;
    let cs = coefficients
        .into_iter()
        .map(|x| signed_integer(x, "coefficient").map(Z::from))
        .collect::<JsResult<Vec<_>>>()?;
    Ok(puremp::pi::verify_machin(&ns, &cs)?)
}
