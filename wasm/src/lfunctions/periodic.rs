//! Periodic Dirichlet series with exact real or complex rational data.
use super::{RationalVector, characters::DirichletCharacter, series::term_index};
use crate::{F, Float, JsResult, Q, bounded, complex::ComplexValue, rounding};
use puremp::{Complex, lfunctions::PeriodicDirichletSeries as Periodic};
use wasm_bindgen::prelude::*;

/// The Dirichlet series of a periodic sequence starting at index 1.
#[wasm_bindgen]
pub struct PeriodicDirichletSeries(Periodic);

fn exact(z: Complex<Q>) -> RationalVector {
    RationalVector(vec![z.re, z.im])
}

fn pair((z, d): (Complex<F>, Complex<F>)) -> JsResult<Vec<ComplexValue>> {
    Ok(vec![ComplexValue::wrap(z)?, ComplexValue::wrap(d)?])
}

fn check_length(v: &RationalVector) -> JsResult<()> {
    if v.length() > 65536 {
        return Err(puremp::Error::ResourceLimit.into());
    }
    Ok(())
}

#[wasm_bindgen]
impl PeriodicDirichletSeries {
    /// Copy a nonempty real period starting at n=1.
    #[wasm_bindgen(constructor)]
    pub fn new(coefficients: &RationalVector) -> JsResult<Self> {
        check_length(coefficients)?;
        Ok(Self(Periodic::from_rationals(coefficients.0.clone())?))
    }

    /// Copy a period given by matching vectors of real and imaginary parts.
    #[wasm_bindgen(js_name=fromComplex)]
    pub fn from_complex(re: &RationalVector, im: &RationalVector) -> JsResult<Self> {
        check_length(re)?;
        if re.length() != im.length() {
            return Err(JsError::new("expected equal lengths for both components"));
        }
        let v =
            re.0.iter()
                .zip(&im.0)
                .map(|(x, y)| Complex::new(x.clone(), y.clone()));
        Ok(Self(Periodic::from_complex(v.collect())?))
    }

    /// Construct the series of a real or quartic character.
    #[wasm_bindgen(js_name=fromCharacter)]
    pub fn from_character(c: &DirichletCharacter) -> JsResult<Self> {
        Ok(Self(Periodic::from_character(&c.0)?))
    }

    /// Least positive period.
    #[wasm_bindgen(getter)]
    pub fn period(&self) -> usize {
        self.0.period()
    }

    #[wasm_bindgen(js_name=isReal)]
    pub fn is_real(&self) -> bool {
        self.0.is_real()
    }

    /// Return [Re a(n), Im a(n)] for a positive safe integer or unsigned 64-bit BigInt.
    pub fn coefficient(&self, n: JsValue) -> JsResult<RationalVector> {
        let n = term_index(n)?
            .checked_sub(1)
            .ok_or_else(|| JsError::new("expected a positive index"))?;
        let i = (n % self.period() as u64) as usize;
        Ok(exact(self.0.coefficients()[i].clone()))
    }

    /// Copy one shortest period as [real parts, imaginary parts].
    pub fn coefficients(&self) -> Vec<RationalVector> {
        let (re, im) = self
            .0
            .coefficients()
            .iter()
            .map(|z| (z.re.clone(), z.im.clone()))
            .unzip();
        vec![RationalVector(re), RationalVector(im)]
    }

    /// Return the exact mean of one period as [real part, imaginary part].
    #[wasm_bindgen(getter)]
    pub fn residue(&self) -> RationalVector {
        exact(self.0.residue().clone())
    }

    /// Return [Re F(-n), Im F(-n)] for integer 0 <= n <= 512.
    #[wasm_bindgen(js_name=valueAtNonpositive)]
    pub fn value_at_nonpositive(&self, n: f64) -> JsResult<RationalVector> {
        let n = bounded(n, 0, 512, "order")?;
        Ok(exact(self.0.value_at_nonpositive(n.into())?))
    }

    /// Return [F(s), F'(s)] in one evaluation.
    #[wasm_bindgen(js_name=complexValueAndDerivative)]
    pub fn complex_value_and_derivative(
        &self,
        s: &ComplexValue,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Vec<ComplexValue>> {
        pair(
            self.0
                .checked_complex_value_and_derivative(&s.0, s.p(precision)?, rounding(mode)?)?,
        )
    }

    /// Return [G(s), G'(s)] with G(s) = F(s) - residue/(s-1), including at s=1.
    #[wasm_bindgen(js_name=complexRegularizedAndDerivative)]
    pub fn complex_regularized_and_derivative(
        &self,
        s: &ComplexValue,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Vec<ComplexValue>> {
        pair(self.0.checked_complex_regularized_and_derivative(
            &s.0,
            s.p(precision)?,
            rounding(mode)?,
        )?)
    }
}

analytic_methods! {
    PeriodicDirichletSeries,
    value => value: checked_value, Float;
    derivative => derivative: checked_derivative, Float;
    regularized => regularized: checked_regularized, Float;
    regularized_derivative => regularizedDerivative: checked_regularized_derivative, Float;
    complex_value => complexValue: checked_complex_value, ComplexValue;
    complex_derivative => complexDerivative: checked_complex_derivative, ComplexValue;
    complex_regularized => complexRegularized: checked_complex_regularized, ComplexValue;
    complex_regularized_derivative => complexRegularizedDerivative: checked_complex_regularized_derivative, ComplexValue;
}
