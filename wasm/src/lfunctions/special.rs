//! Certified special functions with real and complex inputs.
use crate::{F, Float, JsResult, Rational, bits, matrix::ComplexValue, rounding};
use puremp::{Complex, lfunctions};
use wasm_bindgen::prelude::*;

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

    pub fn polygamma(
        &self,
        n: f64,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Self> {
        let n = crate::bounded(n, 0, 65536, "order")?;
        Self::wrap(
            self.0
                .checked_polygamma(n.into(), self.p(precision)?, rounding(mode)?)?,
        )
    }
}

macro_rules! archimedean {
    ($($name:ident => $js:ident: $method:ident;)*) => {
        #[wasm_bindgen]
        impl ComplexValue {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, precision: Option<f64>, mode: Option<String>) -> JsResult<Self> {
                    Self::wrap(lfunctions::$method(&self.0, self.p(precision)?, rounding(mode)?)?)
                }
            )*
        }
    }
}

archimedean! {
    gamma_r => gammaR: checked_gamma_r;
    gamma_r_derivative => gammaRDerivative: checked_gamma_r_derivative;
    gamma_c => gammaC: checked_gamma_c;
    gamma_c_derivative => gammaCDerivative: checked_gamma_c_derivative;
    completed_zeta => completedZeta: checked_completed_zeta;
    completed_zeta_derivative => completedZetaDerivative: checked_completed_zeta_derivative;
}

macro_rules! functions {
    ($type:ident, $($name:ident => $js:ident: $method:ident $(, $offset:ident)?;)*) => {
        #[wasm_bindgen]
        impl $type {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, $($offset: &Rational,)? precision: Option<f64>, mode: Option<String>) -> JsResult<Self> {
                    Self::wrap(self.0.$method($(&$offset.0,)? self.p(precision)?, rounding(mode)?)?)
                }
            )*
        }
    }
}

functions! {
    ComplexValue,
    gamma => gamma: checked_gamma;
    ln_gamma => lnGamma: checked_ln_gamma;
    digamma => digamma: checked_digamma;
    riemann_zeta => riemannZeta: checked_riemann_zeta;
}

macro_rules! shared_functions {
    ($type:ident) => {
        functions! {
            $type,
            dirichlet_eta => dirichletEta: checked_dirichlet_eta;
            dirichlet_eta_derivative => dirichletEtaDerivative: checked_dirichlet_eta_derivative;
            dirichlet_beta => dirichletBeta: checked_dirichlet_beta;
            dirichlet_beta_derivative => dirichletBetaDerivative: checked_dirichlet_beta_derivative;
            riemann_xi => riemannXi: checked_riemann_xi;
            riemann_xi_derivative => riemannXiDerivative: checked_riemann_xi_derivative;
            zeta_regularized => zetaRegularized: checked_zeta_regularized;
            zeta_derivative => zetaDerivative: checked_zeta_derivative;
            zeta_log_derivative => zetaLogDerivative: checked_zeta_log_derivative;
            zeta_regularized_derivative => zetaRegularizedDerivative: checked_zeta_regularized_derivative;
            hurwitz_zeta_rational => hurwitzZetaRational: checked_hurwitz_zeta_rational, offset;
            hurwitz_zeta_derivative_rational => hurwitzZetaDerivativeRational: checked_hurwitz_zeta_derivative_rational, offset;
            hurwitz_zeta_regularized_rational => hurwitzZetaRegularizedRational: checked_hurwitz_zeta_regularized_rational, offset;
            hurwitz_zeta_regularized_derivative_rational => hurwitzZetaRegularizedDerivativeRational: checked_hurwitz_zeta_regularized_derivative_rational, offset;
        }
    }
}

shared_functions!(Float);
shared_functions!(ComplexValue);

// An inexact offset also contributes to the default result precision.
macro_rules! hurwitz_functions {
    ($type:ident, $($name:ident => $js:ident: $method:ident;)*) => {
        #[wasm_bindgen]
        impl $type {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, offset: &Float, precision: Option<f64>, mode: Option<String>) -> JsResult<Self> {
                    let p = match precision {
                        Some(p) => bits(p)?,
                        None => self.p(None)?.max(offset.0.precision()),
                    };
                    Self::wrap(self.0.$method(&offset.0, p, rounding(mode)?)?)
                }
            )*
        }
    }
}

hurwitz_functions! {
    ComplexValue,
    hurwitz_zeta => hurwitzZeta: checked_hurwitz_zeta;
    hurwitz_zeta_derivative => hurwitzZetaDerivative: checked_hurwitz_zeta_derivative;
    hurwitz_zeta_regularized => hurwitzZetaRegularized: checked_hurwitz_zeta_regularized;
    hurwitz_zeta_regularized_derivative => hurwitzZetaRegularizedDerivative: checked_hurwitz_zeta_regularized_derivative;
}

hurwitz_functions! {
    Float,
    hurwitz_zeta_derivative => hurwitzZetaDerivative: checked_hurwitz_zeta_derivative;
    hurwitz_zeta_regularized => hurwitzZetaRegularized: checked_hurwitz_zeta_regularized;
    hurwitz_zeta_regularized_derivative => hurwitzZetaRegularizedDerivative: checked_hurwitz_zeta_regularized_derivative;
}

functions! {
    Float,
    riemann_siegel_theta => riemannSiegelTheta: checked_riemann_siegel_theta;
    riemann_siegel_theta_derivative => riemannSiegelThetaDerivative: checked_riemann_siegel_theta_derivative;
    hardy_z => hardyZ: checked_hardy_z;
    hardy_z_derivative => hardyZDerivative: checked_hardy_z_derivative;
}

#[wasm_bindgen]
impl Float {
    /// Increasing-branch solution of θ(t) = nπ for −1 ≤ n ≤ 3,068,616,521.
    #[wasm_bindgen(js_name=gramPoint)]
    pub fn gram_point(n: f64, precision: f64, mode: Option<String>) -> JsResult<Self> {
        Self::wrap(F::checked_gram_point(
            super::signed(n, u32::MAX, "absolute Gram index")?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
}
