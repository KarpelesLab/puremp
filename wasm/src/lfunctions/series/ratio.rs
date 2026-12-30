//! Rational local factors and their Euler products.
use super::*;
use puremp::lfunctions::EulerRatio as Ratio;

/// A local rational function A(X)/B(X), with A(0)=B(0)=1.
#[wasm_bindgen]
pub struct EulerRatio(Ratio);

#[wasm_bindgen]
impl EulerFactor {
    /// Divide two Euler factors, retaining the numerator.
    pub fn quotient(&self, divisor: &EulerFactor) -> EulerRatio {
        EulerRatio(self.0.quotient(&divisor.0))
    }
}

#[wasm_bindgen]
impl EulerRatio {
    /// Copy integral polynomials in ascending order.
    #[wasm_bindgen(constructor)]
    pub fn new(numerator: &IntVector, denominator: &IntVector) -> JsResult<Self> {
        if numerator.0.len() > 4097 || denominator.0.len() > 4097 {
            return Err(puremp::Error::ResourceLimit.into());
        }
        Ok(Self(Ratio::new(
            numerator.0.clone(),
            denominator.0.clone(),
        )?))
    }

    /// Return an independent handle.
    pub fn copy(&self) -> Self {
        Self(self.0.clone())
    }

    #[wasm_bindgen(getter)]
    pub fn numerator(&self) -> IntVector {
        IntVector(self.0.numerator().coeffs().to_vec())
    }

    #[wasm_bindgen(getter)]
    pub fn denominator(&self) -> IntVector {
        IntVector(self.0.denominator().coeffs().to_vec())
    }

    /// Recover A/B with degree bounds m and n and check all supplied data.
    #[wasm_bindgen(js_name=fromCoefficients)]
    pub fn from_coefficients(c: &IntVector, m: f64, n: f64) -> JsResult<Self> {
        Ok(Self(Ratio::from_coefficients(
            &c.0,
            unsigned(m, "m")?,
            unsigned(n, "n")?,
        )?))
    }

    /// Recover A/B from signed power sums, including the signed rank at index zero.
    #[wasm_bindgen(js_name=fromPowerSums)]
    pub fn from_power_sums(s: &IntVector, m: f64, n: f64) -> JsResult<Self> {
        Ok(Self(Ratio::from_power_sums(
            &s.0,
            unsigned(m, "m")?,
            unsigned(n, "n")?,
        )?))
    }

    pub fn coefficients(&self, through: f64) -> JsResult<IntVector> {
        Ok(IntVector(
            self.0.coefficients(unsigned(through, "through")?)?,
        ))
    }

    #[wasm_bindgen(js_name=powerSums)]
    pub fn power_sums(&self, through: f64) -> JsResult<IntVector> {
        Ok(IntVector(self.0.power_sums(unsigned(through, "through")?)?))
    }

    pub fn coefficient(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] index: JsValue,
    ) -> JsResult<Int> {
        Ok(Int(self.0.coefficient(term_index(index)?)?))
    }

    #[wasm_bindgen(js_name=powerSum)]
    pub fn power_sum(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] index: JsValue,
    ) -> JsResult<Int> {
        Ok(Int(self.0.power_sum(term_index(index)?)?))
    }

    /// Cancel the polynomial GCD.
    pub fn reduced(&self) -> JsResult<Self> {
        Ok(Self(self.0.reduced()?))
    }

    pub fn reciprocal(&self) -> Self {
        Self(self.0.reciprocal())
    }

    /// Convert to an Euler factor if B/A is a polynomial.
    #[wasm_bindgen(js_name=toEulerFactor)]
    pub fn to_euler_factor(&self) -> JsResult<EulerFactor> {
        Ok(EulerFactor(self.0.to_euler_factor()?))
    }

    pub fn mul(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.mul(&other.0)?))
    }

    pub fn div(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.div(&other.0)?))
    }

    /// Tensor product, multiplying signed power sums pointwise.
    pub fn tensor(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.tensor(&other.0)?))
    }

    #[wasm_bindgen(js_name=baseChange)]
    pub fn base_change(&self, f: f64) -> JsResult<Self> {
        Ok(Self(self.0.base_change(unsigned(f, "degree")?)?))
    }

    #[wasm_bindgen(js_name=substitutePower)]
    pub fn substitute_power(&self, f: f64) -> JsResult<Self> {
        Ok(Self(self.0.substitute_power(unsigned(f, "degree")?)?))
    }

    #[wasm_bindgen(js_name=scaleParameters)]
    pub fn scale_parameters(&self, a: &Int) -> JsResult<Self> {
        Ok(Self(self.0.scale_parameters(&a.0)?))
    }
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "((prime: number) => EulerRatio)")]
    pub type RatioProvider;
    #[wasm_bindgen(method, structural, catch, js_name=call)]
    fn invoke_ratio(
        this: &RatioProvider,
        receiver: &JsValue,
        prime: usize,
    ) -> Result<ProviderResult, JsValue>;
}

fn ratios(
    provider: &RatioProvider,
    run: impl FnOnce(&mut dyn FnMut(usize) -> puremp::Result<Ratio>) -> puremp::Result<Series>,
) -> Result<DirichletSeries, JsValue> {
    with_provider(
        |p| provider.invoke_ratio(&JsValue::UNDEFINED, p),
        |x| {
            EulerRatio::try_from_js_value(x)
                .map(|ratio| ratio.0)
                .map_err(|_| JsError::new("expected an EulerRatio from the callback").into())
        },
        run,
    )
}

#[wasm_bindgen]
impl DirichletSeries {
    /// Copy one rational factor per prime, in increasing prime order.
    #[wasm_bindgen(js_name=fromEulerRatios)]
    pub fn from_euler_ratios(through: f64, provider: &RatioProvider) -> Result<Self, JsValue> {
        let n = unsigned(through, "through")?;
        ratios(provider, |f| Series::from_euler_ratios(n, f))
    }
}

#[wasm_bindgen]
impl EulerProductPlan {
    /// Copy a rational factor per prime, reusing this plan.
    #[wasm_bindgen(js_name=expandRatios)]
    pub fn expand_ratios(&self, provider: &RatioProvider) -> Result<DirichletSeries, JsValue> {
        ratios(provider, |f| self.0.expand_ratios(f))
    }
}
