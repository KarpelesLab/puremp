//! Closest fractions of named constants and their signed errors.
use crate::{Int, JsResult, Q, Rational, Z, signed_integer};
use puremp::RationalApproximation as Approximation;
use wasm_bindgen::{convert::TryFromJsValue, prelude::*};

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "number | bigint | Int")]
    pub type Denominator;

    #[wasm_bindgen(method, structural, catch, js_name=copy)]
    fn copy_integer(this: &Denominator) -> Result<JsValue, JsValue>;

    #[wasm_bindgen(js_name=String)]
    fn decimal(value: &JsValue) -> String;
}

#[wasm_bindgen]
impl Int {
    /// An independent handle for the same integer.
    pub fn copy(&self) -> Int {
        Int(self.0.clone())
    }
}

fn denominator(bound: &Denominator) -> JsResult<Z> {
    let value: &JsValue = bound.as_ref();
    if value.is_bigint() {
        // Check the core's 4096-bit limit before converting to decimal.
        if value.le(&JsValue::from(0u64)) {
            return Err(puremp::Error::Domain.into());
        }
        if value.ge(&(JsValue::from(1u64) << JsValue::from(4096u64))) {
            return Err(puremp::Error::ResourceLimit.into());
        }
        return Ok(decimal(value).parse()?);
    }
    if value.as_f64().is_some() {
        return Ok(Z::from(signed_integer(value.clone(), "denominator")?));
    }
    // Converting a generated class consumes its JS handle. Copy first
    // so callers can continue using the supplied integer.
    let invalid = |_| JsError::new("expected an Int, BigInt or safe integer denominator");
    let copy = bound.copy_integer().map_err(invalid)?;
    Ok(Int::try_from_js_value(copy).map_err(invalid)?.0)
}

/// Closest fraction to π with denominator at most maxDenominator.
#[wasm_bindgen(js_name=bestPi)]
pub fn best_pi(max_denominator: &Denominator) -> JsResult<Rational> {
    Ok(Rational(Q::best_pi(&denominator(max_denominator)?)?))
}

/// Closest fraction to a named constant and bounds on the signed error.
#[wasm_bindgen(js_name=bestRational)]
pub fn best_rational(name: &str, max_denominator: &Denominator) -> JsResult<RationalApproximation> {
    Ok(RationalApproximation(Approximation::for_constant(
        name,
        &denominator(max_denominator)?,
    )?))
}

/// The fraction and inclusive bounds for the constant minus that fraction.
#[wasm_bindgen]
pub struct RationalApproximation(Approximation);

#[wasm_bindgen]
impl RationalApproximation {
    /// An independent copy of the closest fraction.
    #[wasm_bindgen(getter)]
    pub fn value(&self) -> Rational {
        Rational(self.0.value.clone())
    }

    /// Lower bound on the signed error.
    #[wasm_bindgen(getter, js_name=errorLower)]
    pub fn error_lower(&self) -> Rational {
        Rational(self.0.error_lower.clone())
    }

    /// Upper bound on the signed error.
    #[wasm_bindgen(getter, js_name=errorUpper)]
    pub fn error_upper(&self) -> Rational {
        Rational(self.0.error_upper.clone())
    }
}
