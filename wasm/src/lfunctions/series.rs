//! Exact local factors and finite Dirichlet coefficient tables.
use super::{
    characters::DirichletCharacter,
    interval::{ComplexInterval, Interval},
    signed, unsigned,
};
use crate::{
    Float, Int, JsResult, Rational, bounded,
    complex::ComplexValue,
    lattice::{IntMatrix, IntVector},
    rounding,
};
use puremp::{
    Matrix,
    lfunctions::{DirichletSeries as Series, EulerFactor as Factor, EulerProductPlan as Plan},
};
use wasm_bindgen::{convert::TryFromJsValue, prelude::*};

mod ratio;

fn signed_index(x: f64, name: &str) -> JsResult<i32> {
    if x.fract() != 0.0 || !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&x) {
        return Err(JsError::new(&format!(
            "{name} must be a signed 32-bit integer"
        )));
    }
    Ok(x as i32)
}

pub(super) fn term_index(x: JsValue) -> JsResult<u64> {
    match x.as_f64() {
        Some(n) if n.fract() == 0.0 && (0.0..=9_007_199_254_740_991.0).contains(&n) => Ok(n as u64),
        Some(_) => Err(JsError::new("index must be a nonnegative safe integer")),
        None => {
            u64::try_from(x).map_err(|_| JsError::new("expected an unsigned 64-bit BigInt index"))
        }
    }
}

// Take a Float64Array so a fractional or negative row length cannot
// silently become an unsigned WebAssembly index.
fn partition(rows: &[f64]) -> JsResult<Vec<usize>> {
    rows.iter()
        .map(|&x| unsigned(x, "partition row length"))
        .collect()
}

/// A local Euler factor 1/P(X) with P(0) = 1.
#[wasm_bindgen]
pub struct EulerFactor(pub(super) Factor);

#[wasm_bindgen]
impl EulerFactor {
    /// Copy the integer denominator coefficients in ascending degree.
    #[wasm_bindgen(constructor)]
    pub fn new(denominator: &IntVector) -> JsResult<Self> {
        Ok(Self(Factor::new(denominator.0.clone())?))
    }

    #[wasm_bindgen(js_name=fromParameters)]
    pub fn from_parameters(parameters: &IntVector) -> JsResult<Self> {
        Ok(Self(Factor::from_parameters(&parameters.0)?))
    }

    /// Recover the degree-d denominator from [d, p₁, ..., p_d] by Newton's identities.
    #[wasm_bindgen(js_name=fromPowerSums)]
    pub fn from_power_sums(sums: &IntVector) -> JsResult<Self> {
        Ok(Self(Factor::from_power_sums(&sums.0)?))
    }

    /// Denominator det(I − XA) for a square integer matrix.
    #[wasm_bindgen(js_name=fromMatrix)]
    pub fn from_matrix(matrix: &IntMatrix) -> JsResult<Self> {
        let n = matrix.rows();
        if matrix.cols() != n {
            return Err(puremp::Error::Domain.into());
        }
        if n > 128 {
            return Err(puremp::Error::ResourceLimit.into());
        }
        let mut entries = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                entries.push(matrix.get(i as f64, j as f64)?.0);
            }
        }
        Ok(Self(Factor::from_matrix(&Matrix::new(n, n, entries))?))
    }

    pub fn hecke(weight: f64, prime: f64, eigenvalue: &Int) -> JsResult<Self> {
        Ok(Self(Factor::hecke(
            bounded(weight, 1, 512, "weight")?,
            unsigned(prime, "prime")?,
            eigenvalue.0.clone(),
        )?))
    }

    pub fn ramanujan(prime: f64) -> JsResult<Self> {
        Ok(Self(Factor::ramanujan(unsigned(prime, "prime")?)?))
    }

    pub fn copy(&self) -> Self {
        Self(self.0.clone())
    }

    #[wasm_bindgen(getter)]
    pub fn degree(&self) -> usize {
        self.0.degree()
    }

    #[wasm_bindgen(getter)]
    pub fn denominator(&self) -> IntVector {
        IntVector(self.0.polynomial().coeffs().to_vec())
    }

    /// Coefficients from degree zero through the requested bound.
    pub fn coefficients(&self, through: f64) -> JsResult<IntVector> {
        Ok(IntVector(
            self.0.coefficients(unsigned(through, "through")?)?,
        ))
    }

    #[wasm_bindgen(js_name=powerSums)]
    pub fn power_sums(&self, through: f64) -> JsResult<IntVector> {
        Ok(IntVector(self.0.power_sums(unsigned(through, "through")?)?))
    }

    /// One coefficient of 1/P(X), including the constant at index zero.
    pub fn coefficient(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] index: JsValue,
    ) -> JsResult<Int> {
        Ok(Int(self.0.coefficient(term_index(index)?)?))
    }

    /// One power sum, with the degree at index zero.
    #[wasm_bindgen(js_name=powerSum)]
    pub fn power_sum(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] index: JsValue,
    ) -> JsResult<Int> {
        Ok(Int(self.0.power_sum(term_index(index)?)?))
    }

    /// Replace each parameter α by α^f for positive residue degree f.
    #[wasm_bindgen(js_name=baseChange)]
    pub fn base_change(&self, f: f64) -> JsResult<Self> {
        Ok(Self(self.0.base_change(unsigned(f, "residue degree")?)?))
    }

    /// Substitute X^f for X.
    #[wasm_bindgen(js_name=substitutePower)]
    pub fn substitute_power(&self, f: f64) -> JsResult<Self> {
        Ok(Self(self.0.substitute_power(unsigned(f, "power")?)?))
    }

    /// Multiply all parameters by a, substituting aX for X.
    #[wasm_bindgen(js_name=scaleParameters)]
    pub fn scale_parameters(&self, a: &Int) -> JsResult<Self> {
        Ok(Self(self.0.scale_parameters(&a.0)?))
    }

    /// Product of the nonzero parameters.
    pub fn determinant(&self) -> Int {
        Int(self.0.determinant())
    }

    #[wasm_bindgen(js_name=exactQuotient)]
    pub fn exact_quotient(&self, summand: &Self) -> JsResult<Self> {
        Ok(Self(self.0.exact_quotient(&summand.0)?))
    }

    /// Multiplication by a rational scale requires an integral result.
    #[wasm_bindgen(js_name=scaleParametersRational)]
    pub fn scale_parameters_rational(&self, a: &Rational) -> JsResult<Self> {
        Ok(Self(self.0.scale_parameters_rational(&a.0)?))
    }

    #[wasm_bindgen(js_name=scaledDual)]
    pub fn scaled_dual(&self, q: &Int) -> JsResult<Self> {
        Ok(Self(self.0.scaled_dual(&q.0)?))
    }

    #[wasm_bindgen(js_name=scaledAdjoint)]
    pub fn scaled_adjoint(&self, q: &Int) -> JsResult<Self> {
        Ok(Self(self.0.scaled_adjoint(&q.0)?))
    }

    /// True when every parameter has squared absolute value q.
    #[wasm_bindgen(js_name=isPure)]
    pub fn is_pure(&self, q: &Int) -> JsResult<bool> {
        Ok(self.0.is_pure(&q.0)?)
    }

    #[wasm_bindgen(js_name=realWeilPolynomial)]
    pub fn real_weil_polynomial(&self, q: &Int) -> JsResult<IntVector> {
        Ok(IntVector(self.0.real_weil_polynomial(&q.0)?.into_coeffs()))
    }

    #[wasm_bindgen(js_name=fromRealWeilPolynomial)]
    pub fn from_real_weil_polynomial(h: &IntVector, q: &Int) -> JsResult<Self> {
        if h.0.len() > 513 {
            return Err(puremp::Error::ResourceLimit.into());
        }
        let h = puremp::Poly::new(h.0.clone());
        Ok(Self(Factor::from_real_weil_polynomial(&h, &q.0)?))
    }

    #[wasm_bindgen(js_name=directSum)]
    pub fn direct_sum(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.direct_sum(&other.0)?))
    }

    pub fn tensor(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.tensor(&other.0)?))
    }

    /// Evaluate the Schur polynomial on the local parameters.
    #[wasm_bindgen(js_name=schurTrace)]
    pub fn schur_trace(&self, rows: &[f64]) -> JsResult<Int> {
        Ok(Int(self.0.schur_trace(&partition(rows)?)?))
    }

    /// Apply the Schur functor with weakly decreasing partition row lengths.
    #[wasm_bindgen(js_name=schurFunctor)]
    pub fn schur_functor(&self, rows: &[f64]) -> JsResult<Self> {
        Ok(Self(self.0.schur_functor(&partition(rows)?)?))
    }

    /// Repeated direct sum, with zero copies giving the unit factor.
    #[wasm_bindgen(js_name=directSumPower)]
    pub fn direct_sum_power(&self, copies: f64) -> JsResult<Self> {
        Ok(Self(self.0.direct_sum_power(unsigned(copies, "copies")?)?))
    }

    #[wasm_bindgen(js_name=symmetricPower)]
    pub fn symmetric_power(&self, k: f64) -> JsResult<Self> {
        Ok(Self(self.0.symmetric_power(unsigned(k, "power")?)?))
    }

    #[wasm_bindgen(js_name=exteriorPower)]
    pub fn exterior_power(&self, k: f64) -> JsResult<Self> {
        Ok(Self(self.0.exterior_power(unsigned(k, "power")?)?))
    }

    pub fn twist(&self, chi: &DirichletCharacter, prime: f64) -> JsResult<Self> {
        Ok(Self(self.0.twist(&chi.0, unsigned(prime, "prime")?)?))
    }
}

#[wasm_bindgen]
impl DirichletCharacter {
    #[wasm_bindgen(js_name=eulerFactor)]
    pub fn euler_factor(&self, prime: f64) -> JsResult<EulerFactor> {
        Ok(EulerFactor(self.0.euler_factor(unsigned(prime, "prime")?)?))
    }
}

/// Integer coefficients a(1), …, a(N) of a Dirichlet series.
#[wasm_bindgen]
pub struct DirichletSeries(pub(super) Series);

#[wasm_bindgen]
impl DirichletSeries {
    #[wasm_bindgen(constructor)]
    pub fn new(coefficients: &IntVector) -> JsResult<Self> {
        Ok(Self(Series::new(coefficients.0.clone())?))
    }

    pub fn unit(through: f64) -> JsResult<Self> {
        Ok(Self(Series::unit(unsigned(through, "through")?)?))
    }

    pub fn zeta(through: f64) -> JsResult<Self> {
        Ok(Self(Series::zeta(unsigned(through, "through")?)?))
    }

    #[wasm_bindgen(js_name=ramanujanTau)]
    pub fn ramanujan_tau(through: f64) -> JsResult<Self> {
        Ok(Self(Series::ramanujan_tau(unsigned(through, "through")?)?))
    }

    #[wasm_bindgen(js_name=divisorSigma)]
    pub fn divisor_sigma(k: f64, through: f64) -> JsResult<Self> {
        Ok(Self(Series::divisor_sigma(
            bounded(k, 0, 512, "exponent")?,
            unsigned(through, "through")?,
        )?))
    }

    #[wasm_bindgen(js_name=fromCharacter)]
    pub fn from_character(chi: &DirichletCharacter, through: f64) -> JsResult<Self> {
        Ok(Self(Series::from_character(
            &chi.0,
            unsigned(through, "through")?,
        )?))
    }

    /// Call the provider once per prime in ascending order.
    #[wasm_bindgen(js_name=fromEulerProduct)]
    pub fn from_euler_product(through: f64, provider: &FactorProvider) -> Result<Self, JsValue> {
        let n = unsigned(through, "through")?;
        expand(provider, |f| Series::from_euler_product(n, f))
    }

    #[wasm_bindgen(getter)]
    pub fn through(&self) -> usize {
        self.0.through()
    }

    pub fn truncate(&self, through: f64) -> JsResult<Self> {
        Ok(Self(self.0.truncate(unsigned(through, "through")?)?))
    }

    /// One-based lookup. Zero and unknown indices give undefined.
    pub fn coefficient(&self, n: f64) -> JsResult<Option<Int>> {
        Ok(self.0.coefficient(unsigned(n, "index")?).cloned().map(Int))
    }

    pub fn coefficients(&self) -> IntVector {
        IntVector(self.0.coefficients().to_vec())
    }

    #[wasm_bindgen(js_name=isMultiplicative)]
    pub fn is_multiplicative(&self) -> bool {
        self.0.is_multiplicative()
    }

    #[wasm_bindgen(js_name=eulerFactor)]
    pub fn euler_factor(&self, prime: f64) -> JsResult<EulerFactor> {
        Ok(EulerFactor(self.0.euler_factor(unsigned(prime, "prime")?)?))
    }

    /// Prime-power coefficients of −F′/F with log(p) omitted.
    #[wasm_bindgen(js_name=logDerivativeCoefficients)]
    pub fn log_derivative_coefficients(&self) -> JsResult<IntVector> {
        Ok(IntVector(self.0.log_derivative_coefficients()?))
    }

    /// Recover the normalized multiplicative series from its prime-power traces.
    #[wasm_bindgen(js_name=fromLogDerivativeCoefficients)]
    pub fn from_log_derivative_coefficients(coefficients: &IntVector) -> JsResult<Self> {
        Ok(Self(Series::from_log_derivative_coefficients(
            &coefficients.0,
        )?))
    }

    pub fn convolve(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.convolve(&other.0)?))
    }

    pub fn inverse(&self) -> JsResult<Self> {
        Ok(Self(self.0.inverse()?))
    }

    /// Exact normalized convolution root through the known bound.
    pub fn root(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] degree: JsValue,
    ) -> JsResult<Self> {
        Ok(Self(self.0.root(term_index(degree)?)?))
    }

    /// Exact normalized rational convolution power through the known bound.
    #[wasm_bindgen(js_name=powRatio)]
    pub fn pow_ratio(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] numerator: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] denominator: JsValue,
    ) -> JsResult<Self> {
        Ok(Self(self.0.pow_ratio(
            crate::signed_exponent(numerator)?,
            term_index(denominator)?,
        )?))
    }

    pub fn pow(&self, exponent: f64) -> JsResult<Self> {
        Ok(Self(self.0.pow(signed(
            exponent,
            u32::MAX,
            "absolute exponent",
        )?)?))
    }

    pub fn twist(&self, chi: &DirichletCharacter) -> JsResult<Self> {
        Ok(Self(self.0.twist(&chi.0)?))
    }

    pub fn summatory(&self, through: f64) -> JsResult<Int> {
        Ok(Int(self.0.summatory(unsigned(through, "through")?)?))
    }

    /// Exact finite sum of a(n) n^(−s) at a signed 32-bit integer s.
    #[wasm_bindgen(js_name=partialSumAtInteger)]
    pub fn partial_sum_at_integer(&self, s: f64) -> JsResult<Rational> {
        Ok(Rational(
            self.0.partial_sum_at_integer(signed_index(s, "s")?)?,
        ))
    }

    #[wasm_bindgen(js_name=partialSums)]
    pub fn partial_sums(&self) -> JsResult<IntVector> {
        Ok(IntVector(self.0.partial_sums()?))
    }

    #[wasm_bindgen(js_name=twistedSummatory)]
    pub fn twisted_summatory(&self, chi: &DirichletCharacter, through: f64) -> JsResult<IntVector> {
        Ok(IntVector(self.0.twisted_summatory(
            &chi.0,
            unsigned(through, "through")?,
        )?))
    }
}

macro_rules! enclosures {
    ($($name:ident => $js:ident: $input:ident -> $output:ident;)*) => {
        #[wasm_bindgen]
        impl DirichletSeries {
            $(
                /// Assumes |a(n)| ≤ bound · n^growth at all omitted indices.
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(
                    &self,
                    s: &$input,
                    bound: &Rational,
                    growth: Option<f64>,
                    precision: Option<f64>,
                ) -> JsResult<$output> {
                    let k = signed_index(growth.unwrap_or(0.), "growth")?;
                    Ok($output(self.0.$name(&s.0, &bound.0, k, s.p(precision)?)?))
                }
            )*
        }
    }
}

enclosures! {
    enclose_sum => encloseSum: Float -> Interval;
    enclose_complex_sum => encloseComplexSum: ComplexValue -> ComplexInterval;
    enclose_sum_derivative => encloseSumDerivative: Float -> Interval;
    enclose_complex_sum_derivative => encloseComplexSumDerivative: ComplexValue -> ComplexInterval;
}

analytic_methods! {
    DirichletSeries,
    partial_sum_derivative => partialSumDerivative: checked_partial_sum_derivative, Float;
    complex_partial_sum_derivative => complexPartialSumDerivative: checked_complex_partial_sum_derivative, ComplexValue;
    partial_sum => partialSum: checked_partial_sum, Float;
    complex_partial_sum => complexPartialSum: checked_complex_partial_sum, ComplexValue;
}

/// Cache the factorizations of the indices 1 through N for repeated products.
#[wasm_bindgen]
pub struct EulerProductPlan(Plan);

#[wasm_bindgen]
impl EulerProductPlan {
    #[wasm_bindgen(constructor)]
    pub fn new(through: f64) -> JsResult<Self> {
        Ok(Self(Plan::new(unsigned(through, "through")?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn through(&self) -> usize {
        self.0.through()
    }

    pub fn expand(&self, provider: &FactorProvider) -> Result<DirichletSeries, JsValue> {
        expand(provider, |f| self.0.expand(f))
    }
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "((prime: number) => EulerFactor)")]
    pub type FactorProvider;

    #[wasm_bindgen(method, structural, catch, js_name=call)]
    fn invoke(
        this: &FactorProvider,
        receiver: &JsValue,
        prime: usize,
    ) -> Result<ProviderResult, JsValue>;

    pub type ProviderResult;
    #[wasm_bindgen(method, structural, catch, js_name=copy)]
    fn copy_factor(this: &ProviderResult) -> Result<JsValue, JsValue>;
}

fn expand(
    provider: &FactorProvider,
    run: impl FnOnce(&mut dyn FnMut(usize) -> puremp::Result<Factor>) -> puremp::Result<Series>,
) -> Result<DirichletSeries, JsValue> {
    with_provider(
        |p| provider.invoke(&JsValue::UNDEFINED, p),
        |x| {
            EulerFactor::try_from_js_value(x)
                .map(|factor| factor.0)
                .map_err(|_| JsError::new("expected an EulerFactor from the callback").into())
        },
        run,
    )
}

fn with_provider<T>(
    invoke: impl Fn(usize) -> Result<ProviderResult, JsValue>,
    convert: impl Fn(JsValue) -> Result<T, JsValue>,
    run: impl FnOnce(&mut dyn FnMut(usize) -> puremp::Result<T>) -> puremp::Result<Series>,
) -> Result<DirichletSeries, JsValue> {
    let mut error = None;
    let result = run(&mut |p| {
        // Conversion consumes the JS wrapper. Take a copy so a callback
        // can return a shared constant for every prime.
        invoke(p)
            .and_then(|x| x.copy_factor())
            .and_then(&convert)
            .map_err(|e| {
                error = Some(e);
                puremp::Error::Domain
            })
    });
    if let Some(e) = error {
        return Err(e);
    }
    Ok(DirichletSeries(result.map_err(JsError::from)?))
}
