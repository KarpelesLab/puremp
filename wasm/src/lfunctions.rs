//! Optional exact and numerical L-function bindings.
use super::{JsResult, Q, Rational, bounded};
use wasm_bindgen::prelude::*;

macro_rules! analytic_methods {
    ($owner:ident, $($name:ident => $js:ident: $method:ident, $value:ident;)*) => {
        #[wasm_bindgen]
        impl $owner {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, s: &$value, precision: Option<f64>, mode: Option<String>) -> JsResult<$value> {
                    $value::wrap(self.0.$method(&s.0, s.p(precision)?, rounding(mode)?)?)
                }
            )*
        }
    }
}

mod bernoulli;
mod characters;
mod interval;
mod modular;
mod periodic;
mod quadratic;
mod series;
mod special;
mod stieltjes;
mod sturm;
mod summatory;

fn unsigned(x: f64, name: &str) -> JsResult<usize> {
    Ok(bounded(x, 0, u32::MAX, name)? as usize)
}

fn signed(x: f64, max: u32, name: &str) -> JsResult<i64> {
    bounded(x.abs(), 0, max, name)?;
    Ok(x as i64)
}

/// An owned sequence of exact rational coefficients.
#[wasm_bindgen]
#[derive(Default)]
pub struct RationalVector(Vec<Q>);

#[wasm_bindgen]
impl RationalVector {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a copy.
    pub fn push(&mut self, x: &Rational) {
        self.0.push(x.0.clone());
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.0.len()
    }

    /// Copy a coefficient at a zero-based index.
    pub fn get(&self, i: f64) -> JsResult<Rational> {
        self.0
            .get(unsigned(i, "index")?)
            .cloned()
            .map(Rational)
            .ok_or_else(|| JsError::new("index out of bounds"))
    }
}
