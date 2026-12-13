//! Real special functions, expressions and distribution probabilities.
use super::{F, Float, JsResult, Nearest, bits, bounded};
use puremp::{ChiSquared, FisherF, Normal, StudentT};
use wasm_bindgen::prelude::*;

macro_rules! special {
    ($($name:ident => $js:ident: $method:ident $(, $arg:ident)*;)*) => {
        #[wasm_bindgen]
        impl Float {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, $($arg: &Float,)* precision: Option<f64>) -> JsResult<Float> {
                    let p = match precision {
                        Some(n) => bits(n)?,
                        None => self.0.precision()$(.max($arg.0.precision()))*,
                    };
                    Self::wrap(self.0.$method($(&$arg.0,)*p, Nearest)?)
                }
            )*
        }
    }
}

special! {
    erf_inv => erfInv: checked_erf_inv;
    erfc_inv => erfcInv: checked_erfc_inv;
    riemann_zeta => riemannZeta: checked_riemann_zeta;
    hurwitz_zeta => hurwitzZeta: checked_hurwitz_zeta, a;
    digamma => digamma: checked_digamma;
    airy_ai => airyAi: checked_airy_ai;
    airy_bi => airyBi: checked_airy_bi;
    gamma_p => gammaP: checked_gamma_p, x;
    gamma_q => gammaQ: checked_gamma_q, x;
    lower_incomplete_gamma => lowerIncompleteGamma: checked_lower_incomplete_gamma, x;
    upper_incomplete_gamma => upperIncompleteGamma: checked_upper_incomplete_gamma, x;
    incomplete_beta => incompleteBeta: checked_incomplete_beta, b, x;
    regularized_beta => regularizedBeta: checked_regularized_beta, b, x;
    regularized_beta_complement => regularizedBetaComplement: checked_regularized_beta_complement, b, x;
}

macro_rules! ordered {
    ($($name:ident => $js:ident: $method:ident;)*) => {
        #[wasm_bindgen]
        impl Float {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, n:f64, precision: Option<f64>) -> JsResult<Float> {
                    bounded(n.abs(), 0, 65536, "absolute order")?;
                    Self::wrap(self.0.$method(n as i64, self.p(precision)?, Nearest)?)
                }
            )*
        }
    }
}
ordered! {
    bessel_j => besselJ: checked_bessel_j;
    bessel_i => besselI: checked_bessel_i;
    bessel_y => besselY: checked_bessel_y;
    bessel_k => besselK: checked_bessel_k;
    polylog => polylog: checked_polylog;
}

#[wasm_bindgen]
impl Float {
    /// Evaluate a real expression at fixed binary precision.
    pub fn eval(expression: &str, precision: f64) -> JsResult<Float> {
        Self::wrap(F::eval(expression, bits(precision)?, Nearest)?)
    }
    pub fn polygamma(&self, n: f64, precision: Option<f64>) -> JsResult<Float> {
        let n = bounded(n, 0, 65536, "order")?;
        Self::wrap(
            self.0
                .checked_polygamma(n.into(), self.p(precision)?, Nearest)?,
        )
    }
}

enum Law {
    Normal(Normal),
    Student(StudentT),
    Chi(ChiSquared),
    Fisher(FisherF),
}

/// Continuous probability distribution with finite parameters.
#[wasm_bindgen]
pub struct Distribution(Law);

#[wasm_bindgen]
impl Distribution {
    pub fn normal(mean: &Float, sigma: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Normal(Normal::new(
            mean.0.clone(),
            sigma.0.clone(),
        )?)))
    }
    #[wasm_bindgen(js_name=studentT)]
    pub fn student_t(df: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Student(StudentT::new(df.0.clone())?)))
    }
    #[wasm_bindgen(js_name=chiSquared)]
    pub fn chi_squared(df: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Chi(ChiSquared::new(df.0.clone())?)))
    }
    #[wasm_bindgen(js_name=fisherF)]
    pub fn fisher_f(numerator: &Float, denominator: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Fisher(FisherF::new(
            numerator.0.clone(),
            denominator.0.clone(),
        )?)))
    }
}

macro_rules! probability {
    ($($method:ident),*)=>{
        #[wasm_bindgen]
        impl Distribution {
            $(pub fn $method(&self, x:&Float, precision: f64)->JsResult<Float>{
                let p=bits(precision)?;
                Float::wrap(match &self.0 {
                    Law::Normal(law)=>law.$method(&x.0,p),
                    Law::Student(law)=>law.$method(&x.0,p),
                    Law::Chi(law)=>law.$method(&x.0,p),
                    Law::Fisher(law)=>law.$method(&x.0,p),
                }?)
            })*
        }
    }
}
probability!(pdf, cdf, sf, quantile, isf);
