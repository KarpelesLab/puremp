//! Optional exact and numerical L-function bindings.
use super::{JsResult, bounded, exact_matrix::RationalVector};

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
mod explicit;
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
