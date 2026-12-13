//! Real special functions, expressions and distribution probabilities.
use super::{F, Float, JsResult, bits, bounded, rounding};
use puremp::{ChiSquared, Exponential, FisherF, Normal, StudentT, Uniform};
use wasm_bindgen::prelude::*;

float_methods! {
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
    gamma_p_inv => gammaPInv: checked_gamma_p_inv, q;
    gamma_q_inv => gammaQInv: checked_gamma_q_inv, q;
    regularized_beta_inv => regularizedBetaInv: checked_regularized_beta_inv, b, q;
    regularized_beta_complement_inv => regularizedBetaComplementInv: checked_regularized_beta_complement_inv, b, q;
    elliptic_k => ellipticK: checked_elliptic_k;
    elliptic_e => ellipticE: checked_elliptic_e;
    elliptic_pi => ellipticPi: checked_elliptic_pi, n;
    elliptic_f => ellipticF: checked_elliptic_f, phi;
    incomplete_elliptic_e => incompleteEllipticE: checked_incomplete_elliptic_e, phi;
    incomplete_elliptic_pi => incompleteEllipticPi: checked_incomplete_elliptic_pi, n, phi;
    jacobi_sn => jacobiSn: checked_jacobi_sn, u;
    jacobi_cn => jacobiCn: checked_jacobi_cn, u;
    jacobi_dn => jacobiDn: checked_jacobi_dn, u;
    ei => ei: checked_ei;
    e1 => e1: checked_e1;
    fresnel_c => fresnelC: checked_fresnel_c;
    fresnel_s => fresnelS: checked_fresnel_s;
    lambert_w => lambertW: checked_lambert_w;
    lambert_wm1 => lambertWm1: checked_lambert_wm1;
}

macro_rules! ordered {
    ($($name:ident => $js:ident: $method:ident;)*) => {
        #[wasm_bindgen]
        impl Float {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, n:f64, precision: Option<f64>, mode: Option<String>) -> JsResult<Float> {
                    bounded(n.abs(), 0, 65536, "absolute order")?;
                    Self::wrap(self.0.$method(n as i64, self.p(precision)?, rounding(mode)?)?)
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
    pub fn eval(expression: &str, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Self::wrap(F::eval(expression, bits(precision)?, rounding(mode)?)?)
    }
    pub fn polygamma(
        &self,
        n: f64,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        let n = bounded(n, 0, 65536, "order")?;
        Self::wrap(
            self.0
                .checked_polygamma(n.into(), self.p(precision)?, rounding(mode)?)?,
        )
    }
}

enum Law {
    Exponential(Exponential),
    Uniform(Uniform),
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
    pub fn exponential(rate: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Exponential(Exponential::new(rate.0.clone())?)))
    }
    pub fn uniform(low: &Float, high: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Uniform(Uniform::new(
            low.0.clone(),
            high.0.clone(),
        )?)))
    }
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
    ($($method:ident => $checked:ident),* $(,)?) => {
        #[wasm_bindgen]
        impl Distribution {
            $(
                /// Omit mode for the fast estimate. An explicit mode requests certified rounding.
                pub fn $method(&self, x: &Float, precision: f64, mode: Option<String>) -> JsResult<Float> {
                    let p = bits(precision)?;
                    let dir = mode.map(|m| rounding(Some(m))).transpose()?;
                    macro_rules! evaluate {
                        ($law:expr) => {
                            match dir {
                                Some(m) => $law.$checked(&x.0, p, m),
                                None => $law.$method(&x.0, p),
                            }
                        }
                    }
                    Float::wrap(match &self.0 {
                        Law::Normal(law) => evaluate!(law),
                        Law::Student(law) => evaluate!(law),
                        Law::Chi(law) => evaluate!(law),
                        Law::Fisher(law) => evaluate!(law),
                        Law::Uniform(law) => evaluate!(law),
                        Law::Exponential(law) => evaluate!(law),
                    }?)
                }
            )*
        }
    }
}
probability! {
    pdf => checked_pdf,
    cdf => checked_cdf,
    sf => checked_sf,
    quantile => checked_quantile,
    isf => checked_isf,
}
