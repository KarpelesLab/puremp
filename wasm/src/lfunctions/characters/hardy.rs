//! Signed critical lines of primitive characters and full-strip counts.
use super::{DirichletCharacter, Float, JsResult, rounding, unsigned};
use crate::lfunctions::interval::{CertifiedZero, Interval};
use puremp::lfunctions::DirichletHardyPlan;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl DirichletCharacter {
    /// Z(t) and Z′(t) from a shared progression sum.
    #[wasm_bindgen(js_name=hardyZAndDerivative)]
    pub fn hardy_z_and_derivative(
        &self,
        t: &Float,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Vec<Float>> {
        let (v, d) =
            self.0
                .checked_hardy_z_and_derivative(&t.0, t.p(precision)?, rounding(mode)?)?;
        Ok(vec![Float::wrap(v)?, Float::wrap(d)?])
    }

    /// Continuous phase with the primitive character's root-number correction.
    #[wasm_bindgen(js_name=hardyTheta)]
    pub fn hardy_theta(
        &self,
        t: &Float,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        let plan = DirichletHardyPlan::new(&self.0, t.p(precision)?)?;
        Float::wrap(plan.checked_theta(&t.0, rounding(mode)?)?)
    }

    /// Height derivative of the continuous phase.
    #[wasm_bindgen(js_name=hardyThetaDerivative)]
    pub fn hardy_theta_derivative(
        &self,
        t: &Float,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        let plan = DirichletHardyPlan::new(&self.0, t.p(precision)?)?;
        Float::wrap(plan.checked_theta_derivative(&t.0, rounding(mode)?)?)
    }

    #[wasm_bindgen(js_name=hardyZInterval)]
    pub fn hardy_z_interval(&self, window: &Interval) -> JsResult<Interval> {
        Ok(Interval(self.0.checked_hardy_z_interval(&window.0)?))
    }

    #[wasm_bindgen(js_name=hardyZDerivativeInterval)]
    pub fn hardy_z_derivative_interval(&self, window: &Interval) -> JsResult<Interval> {
        Ok(Interval(
            self.0.checked_hardy_z_derivative_interval(&window.0)?,
        ))
    }

    /// Certify one zero inside a sign-changing bracket.
    #[wasm_bindgen(js_name=hardyZZero)]
    pub fn hardy_z_zero(
        &self,
        window: &Interval,
        tolerance: &Float,
        budget: f64,
    ) -> JsResult<CertifiedZero> {
        Ok(CertifiedZero(self.0.hardy_z_zero(
            &window.0,
            &tolerance.0,
            unsigned(budget, "budget")?,
        )?))
    }

    /// Isolate every zero on the line in a signed window. Results are independently owned.
    #[wasm_bindgen(js_name=hardyZZeros)]
    pub fn hardy_z_zeros(
        &self,
        window: &Interval,
        tolerance: &Float,
        budget: f64,
    ) -> JsResult<Vec<Interval>> {
        let roots = self
            .0
            .hardy_z_zeros(&window.0, &tolerance.0, unsigned(budget, "budget")?)?;
        Ok(roots.into_iter().map(Interval).collect())
    }

    /// Count zeros in the full critical strip, with multiplicity.
    #[wasm_bindgen(js_name=criticalStripZeroCount)]
    pub fn critical_strip_zero_count(&self, window: &Interval, budget: f64) -> JsResult<usize> {
        Ok(self
            .0
            .critical_strip_zero_count(&window.0, unsigned(budget, "budget")?)?)
    }
}

#[wasm_bindgen]
impl Float {
    /// Count positive zeta zeros in the full strip up to this height.
    #[wasm_bindgen(js_name=zetaZeroCount)]
    pub fn zeta_zero_count(&self, budget: f64) -> JsResult<usize> {
        Ok(puremp::lfunctions::zeta_zero_count(
            &self.0,
            unsigned(budget, "budget")?,
        )?)
    }
}
