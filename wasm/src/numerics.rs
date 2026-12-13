//! Synchronous scalar quadrature and initial value problems.
use super::{F, Float, FloatVector, JsResult, bits, bounded, matrix::FloatMatrix};
use puremp::{Matrix, numerics};
use wasm_bindgen::{convert::TryFromJsValue, prelude::*};

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "((t: Float, y: Float) => Float)")]
    pub type ScalarFunction;

    #[wasm_bindgen(method, structural, catch, js_name=call)]
    fn invoke(
        this: &ScalarFunction,
        receiver: &JsValue,
        t: Float,
        y: Option<Float>,
    ) -> Result<CallbackValue, JsValue>;

    #[wasm_bindgen(typescript_type = "((t: Float, y: FloatVector) => FloatVector)")]
    pub type SystemFunction;

    #[wasm_bindgen(method, structural, catch, js_name=call)]
    fn invoke_system(
        this: &SystemFunction,
        receiver: &JsValue,
        t: Float,
        y: FloatVector,
    ) -> Result<CallbackValue, JsValue>;

    #[wasm_bindgen(typescript_type = "((t: Float, y: FloatVector) => FloatMatrix)")]
    pub type SystemJacobian;

    #[wasm_bindgen(method, structural, catch, js_name=call)]
    fn invoke_jacobian(
        this: &SystemJacobian,
        receiver: &JsValue,
        t: Float,
        y: FloatVector,
    ) -> Result<CallbackValue, JsValue>;

    pub type CallbackValue;
    // Converting a JS class back to its Rust type consumes the JS handle.
    // Copy first so a callback can safely return a shared constant or input.
    #[wasm_bindgen(method, structural, catch, js_name=copy)]
    fn duplicate(this: &CallbackValue) -> Result<JsValue, JsValue>;
}

#[wasm_bindgen]
impl Float {
    /// An independent handle for the same finite float.
    pub fn copy(&self) -> Float {
        Float(self.0.clone())
    }
}

/// Value, empirical absolute error and evaluation count.
#[wasm_bindgen]
pub struct Estimate(numerics::Estimate<F>);

#[wasm_bindgen]
impl Estimate {
    #[wasm_bindgen(getter)]
    pub fn value(&self) -> JsResult<Float> {
        Float::wrap(self.0.value.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn error(&self) -> JsResult<Float> {
        Float::wrap(self.0.error.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn evaluations(&self) -> usize {
        self.0.evaluations
    }
}

#[derive(Default)]
struct Calls(Option<JsValue>);

impl Calls {
    // A callback failure returns a sentinel to stop the native solver.
    // Preserve the original JS exception for the caller.
    fn run<T>(&mut self, f: impl FnOnce() -> Result<T, JsValue>) -> Option<T> {
        if self.0.is_some() {
            return None;
        }
        f().map_err(|e| self.0 = Some(e)).ok()
    }
    fn call(&mut self, f: &ScalarFunction, t: &F, y: Option<&F>) -> F {
        self.run(|| {
            let x = Float::wrap(t.clone())?;
            let y = y.cloned().map(Float::wrap).transpose()?;
            let result = f.invoke(&JsValue::UNDEFINED, x, y)?;
            let copy = result.duplicate()?;
            let value = Float::try_from_js_value(copy)
                .map_err(|_| JsError::new("expected a Float from the callback"))?;
            Ok(value.0)
        })
        .unwrap_or_else(|| F::nan(1))
    }
    fn finish<T>(self, result: Result<T, numerics::NumericalError>) -> Result<T, JsValue> {
        if let Some(error) = self.0 {
            return Err(error);
        }
        Ok(result.map_err(JsError::from)?)
    }
}

fn budget(limit: Option<f64>) -> JsResult<usize> {
    Ok(bounded(limit.unwrap_or(10000.), 1, u32::MAX, "evaluation budget")? as usize)
}

/// Integrate f(x) with absolute tolerance.
#[wasm_bindgen]
pub fn integrate(
    #[wasm_bindgen(unchecked_param_type = "(x: Float) => Float")] f: &ScalarFunction,
    a: &Float,
    b: &Float,
    precision: f64,
    tolerance: &Float,
    max_evaluations: Option<f64>,
) -> Result<Estimate, JsValue> {
    let mut calls = Calls::default();
    let result = numerics::integrate(
        |x| calls.call(f, x, None),
        &a.0,
        &b.0,
        bits(precision)?,
        &tolerance.0,
        budget(max_evaluations)?,
    );
    calls.finish(result).map(Estimate)
}

/// Solve y' = f(t, y) with y(a) = initial. Implicit methods require df/dy.
#[wasm_bindgen(js_name=solveIVP)]
#[allow(clippy::too_many_arguments)]
pub fn solve_ivp(
    f: &ScalarFunction,
    a: &Float,
    b: &Float,
    initial: &Float,
    precision: f64,
    tolerance: &Float,
    method: Option<String>,
    jacobian: Option<ScalarFunction>,
    max_evaluations: Option<f64>,
) -> Result<Estimate, JsValue> {
    let mut calls = Calls::default();
    let (p, n) = (bits(precision)?, budget(max_evaluations)?);
    let (a, b, y0, tol) = (&a.0, &b.0, &initial.0, &tolerance.0);
    let result = match (method.as_deref().unwrap_or("dopri5"), jacobian) {
        ("dopri5", None) => {
            numerics::ode_dopri5(|t, y| calls.call(f, t, Some(y)), a, b, y0, p, tol, n)
        }
        (kind @ ("sdirk2" | "bdf2"), Some(jac)) => {
            let both = |t: &F, y: &F| (calls.call(f, t, Some(y)), calls.call(&jac, t, Some(y)));
            if kind == "bdf2" {
                numerics::ode_bdf2(both, a, b, y0, p, tol, n)
            } else {
                numerics::ode_sdirk2(both, a, b, y0, p, tol, n)
            }
        }
        _ => return Err(JsError::new("expected dopri5 alone or sdirk2/bdf2 with Jacobian").into()),
    };
    calls.finish(result).map(Estimate)
}

fn state(y: &[F]) -> JsResult<FloatVector> {
    y.iter()
        .map(|x| Float::wrap(x.clone()).map(|v| v.0))
        .collect::<JsResult<_>>()
        .map(FloatVector)
}

fn derivative(f: &SystemFunction, t: &F, y: &[F]) -> Result<Vec<F>, JsValue> {
    let value = f.invoke_system(&JsValue::UNDEFINED, Float::wrap(t.clone())?, state(y)?)?;
    let result = FloatVector::try_from_js_value(value.duplicate()?)
        .map_err(|_| JsError::new("expected a FloatVector from the derivative"))?;
    if result.0.len() != y.len() {
        return Err(JsError::new("derivative length does not match the state").into());
    }
    Ok(result.0)
}

/// Endpoint state, estimated absolute error and derivative evaluation count.
#[wasm_bindgen]
pub struct SystemEstimate(numerics::Estimate<Vec<F>>);

#[wasm_bindgen]
impl SystemEstimate {
    #[wasm_bindgen(getter)]
    pub fn value(&self) -> JsResult<FloatVector> {
        state(&self.0.value)
    }
    #[wasm_bindgen(getter)]
    pub fn error(&self) -> JsResult<Float> {
        Float::wrap(self.0.error.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn evaluations(&self) -> usize {
        self.0.evaluations
    }
}

/// Solve y' = f(t, y) for a nonempty vector. Implicit methods require
/// the square Jacobian with entry (i, j) equal to ∂fᵢ/∂yⱼ.
#[wasm_bindgen(js_name=solveSystem)]
#[allow(clippy::too_many_arguments)]
pub fn solve_system(
    f: &SystemFunction,
    a: &Float,
    b: &Float,
    initial: &FloatVector,
    precision: f64,
    tolerance: &Float,
    method: Option<String>,
    jacobian: Option<SystemJacobian>,
    max_evaluations: Option<f64>,
) -> Result<SystemEstimate, JsValue> {
    let mut calls = Calls::default();
    let (p, n) = (bits(precision)?, budget(max_evaluations)?);
    let (a, b, y0, tol) = (&a.0, &b.0, &initial.0, &tolerance.0);
    let result = match (method.as_deref().unwrap_or("dopri5"), jacobian) {
        ("dopri5", None) => numerics::ode_dopri5_system(
            |t, y| calls.run(|| derivative(f, t, y)).unwrap_or_default(),
            a,
            b,
            y0,
            p,
            tol,
            n,
        ),
        (kind @ ("sdirk2" | "bdf2"), Some(jac)) => {
            super::matrix::shape(y0.len(), y0.len())?;
            let both = |t: &F, y: &[F]| {
                calls
                    .run(|| {
                        let dy = derivative(f, t, y)?;
                        let value = jac.invoke_jacobian(
                            &JsValue::UNDEFINED,
                            Float::wrap(t.clone())?,
                            state(y)?,
                        )?;
                        let j =
                            FloatMatrix::try_from_js_value(value.duplicate()?).map_err(|_| {
                                JsError::new("expected a FloatMatrix from the Jacobian")
                            })?;
                        Ok((dy, j.0))
                    })
                    .unwrap_or_else(|| (vec![], Matrix::new(0, 0, vec![])))
            };
            if kind == "bdf2" {
                numerics::ode_bdf2_system(both, a, b, y0, p, tol, n)
            } else {
                numerics::ode_sdirk2_system(both, a, b, y0, p, tol, n)
            }
        }
        _ => return Err(JsError::new("expected dopri5 alone or sdirk2/bdf2 with Jacobian").into()),
    };
    calls.finish(result).map(SystemEstimate)
}
