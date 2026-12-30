//! Dense matrix wrappers. Construction and result accessors copy inputs.
use super::{F, Float, FloatVector, JsResult, MAX_EXPANSION, bits, bounded, rounding};
use puremp::{Matrix, linalg};
use wasm_bindgen::prelude::*;

type M = Matrix<F>;
pub(crate) const MAX_ENTRIES: u32 = 1 << 20;

pub(crate) fn index(x: f64) -> JsResult<usize> {
    Ok(bounded(x, 0, u32::MAX, "index")? as usize)
}

fn limit(x: Option<f64>, default: usize) -> JsResult<usize> {
    x.map_or(Ok(default), |v| {
        Ok(bounded(v, 0, u32::MAX, "iteration limit")? as usize)
    })
}

pub(crate) fn shape(rows: usize, cols: usize) -> JsResult<usize> {
    rows.checked_mul(cols)
        .filter(|&n| n <= MAX_ENTRIES as usize)
        .ok_or_else(|| JsError::new("matrix size limit exceeded"))
}

fn entry(value: Option<&F>) -> JsResult<Float> {
    Float::wrap(
        value
            .ok_or_else(|| JsError::new("index out of bounds"))?
            .clone(),
    )
}

#[wasm_bindgen]
impl FloatVector {
    /// An independent handle containing a copy of every entry.
    pub fn copy(&self) -> FloatVector {
        FloatVector(self.0.clone())
    }

    /// Copy an entry with a zero-based index.
    pub fn get(&self, i: f64) -> JsResult<Float> {
        entry(self.0.get(index(i)?))
    }
}

/// A row-major matrix of finite binary floats.
#[wasm_bindgen]
pub struct FloatMatrix(pub(crate) M);

impl FloatMatrix {
    fn wrap(a: M) -> JsResult<Self> {
        if a.as_slice().iter().any(|x| {
            !x.is_finite()
                || x.exponent()
                    .is_some_and(|e| e.unsigned_abs() > MAX_EXPANSION)
        }) {
            return Err(JsError::new("matrix entry out of range"));
        }
        Ok(Self(a))
    }
    fn p(&self, precision: Option<f64>) -> JsResult<u64> {
        precision.map_or_else(|| Ok(self.precision().max(1) as u64), bits)
    }
    fn pair(&self, rhs: &Self, precision: Option<f64>) -> JsResult<u64> {
        precision.map_or_else(
            || {
                let p = self.precision().max(rhs.precision());
                Ok(if p == 0 { 53 } else { p as u64 })
            },
            bits,
        )
    }
}

#[wasm_bindgen]
impl FloatMatrix {
    /// An independent handle containing a copy of every entry.
    pub fn copy(&self) -> FloatMatrix {
        FloatMatrix(self.0.clone())
    }

    /// Copy a row-major vector. The input retains ownership of its entries.
    #[wasm_bindgen(constructor)]
    pub fn new(rows: f64, cols: f64, data: &FloatVector) -> JsResult<FloatMatrix> {
        let m = bounded(rows, 0, MAX_ENTRIES, "rows")? as usize;
        let n = bounded(cols, 0, MAX_ENTRIES, "columns")? as usize;
        if shape(m, n)? != data.0.len() {
            return Err(JsError::new("matrix dimensions do not match entries"));
        }
        Ok(Self(M::new(m, n, data.0.clone())))
    }
    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.0.rows()
    }
    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.0.cols()
    }
    /// Largest entry precision, or zero for an empty matrix.
    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> u32 {
        self.0
            .as_slice()
            .iter()
            .map(F::precision)
            .max()
            .unwrap_or(0) as u32
    }
    /// Copy an entry at zero-based coordinates.
    pub fn get(&self, i: f64, j: f64) -> JsResult<Float> {
        entry(self.0.try_get(index(i)?, index(j)?))
    }
    pub fn transpose(&self) -> FloatMatrix {
        Self(self.0.transpose())
    }

    pub fn add(
        &self,
        b: &FloatMatrix,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        Self::wrap(
            self.0
                .checked_add(&b.0, self.pair(b, precision)?, rounding(mode)?)?,
        )
    }

    pub fn sub(
        &self,
        b: &FloatMatrix,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        Self::wrap(
            self.0
                .checked_sub(&b.0, self.pair(b, precision)?, rounding(mode)?)?,
        )
    }

    /// Round each dot product once, including in directed modes.
    pub fn matmul(
        &self,
        b: &FloatMatrix,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(self.rows(), b.cols())?;
        Self::wrap(
            self.0
                .checked_mul(&b.0, self.pair(b, precision)?, rounding(mode)?)?,
        )
    }
    pub fn exp(&self, precision: Option<f64>) -> JsResult<FloatMatrix> {
        Self::wrap(linalg::matrix_exp(&self.0, self.p(precision)?)?)
    }
    pub fn log(&self, precision: Option<f64>, max_steps: Option<f64>) -> JsResult<FloatMatrix> {
        Self::wrap(linalg::matrix_log(
            &self.0,
            self.p(precision)?,
            limit(max_steps, 256)?,
        )?)
    }
    pub fn sqrt(&self, precision: Option<f64>, max_steps: Option<f64>) -> JsResult<FloatMatrix> {
        Self::wrap(linalg::matrix_sqrt(
            &self.0,
            self.p(precision)?,
            limit(max_steps, 256)?,
        )?)
    }
    pub fn pow(
        &self,
        exponent: &Float,
        precision: Option<f64>,
        max_steps: Option<f64>,
    ) -> JsResult<FloatMatrix> {
        let p = precision.map_or_else(|| Ok(self.p(None)?.max(exponent.0.precision())), bits)?;
        Self::wrap(linalg::matrix_pow(
            &self.0,
            &exponent.0,
            p,
            limit(max_steps, 256)?,
        )?)
    }
    #[wasm_bindgen(js_name=solveSylvester)]
    pub fn solve_sylvester(
        &self,
        b: &FloatMatrix,
        c: &FloatMatrix,
        precision: Option<f64>,
        max_steps: Option<f64>,
    ) -> JsResult<FloatMatrix> {
        let p =
            precision.map_or_else(|| Ok(self.pair(b, None)?.max(c.precision() as u64)), bits)?;
        Self::wrap(linalg::solve_sylvester(
            &self.0,
            &b.0,
            &c.0,
            p,
            limit(max_steps, 256)?,
        )?)
    }
    pub fn qr(&self, precision: Option<f64>) -> JsResult<Qr> {
        Ok(Qr(linalg::qr(&self.0, self.p(precision)?)?))
    }
    pub fn svd(&self, precision: Option<f64>, max_sweeps: Option<f64>) -> JsResult<Svd> {
        Ok(Svd(linalg::svd(
            &self.0,
            self.p(precision)?,
            limit(max_sweeps, 64)?,
        )?))
    }
    /// Return the descending singular values without computing singular vectors.
    #[wasm_bindgen(js_name=singularValues)]
    pub fn singular_values(
        &self,
        precision: Option<f64>,
        max_sweeps: Option<f64>,
    ) -> JsResult<FloatVector> {
        Ok(FloatVector(linalg::singular_values(
            &self.0,
            self.p(precision)?,
            limit(max_sweeps, 64)?,
        )?))
    }
    /// Minimum-norm least-squares fits for the columns of b, sharing one SVD.
    #[wasm_bindgen(js_name=leastSquares)]
    pub fn least_squares(
        &self,
        b: &FloatMatrix,
        precision: Option<f64>,
        max_sweeps: Option<f64>,
    ) -> JsResult<FloatMatrix> {
        shape(self.cols(), b.cols())?;
        Self::wrap(linalg::least_squares_matrix(
            &self.0,
            &b.0,
            self.pair(b, precision)?,
            limit(max_sweeps, 64)?,
        )?)
    }
    /// Minimize ‖Ax − bⱼ‖² + λ² ‖x‖² per column with a single SVD.
    /// A nonnegative Float lambda is required. Zero gives leastSquares.
    #[wasm_bindgen(js_name=ridgeLeastSquares)]
    pub fn ridge_least_squares(
        &self,
        b: &FloatMatrix,
        lambda: &Float,
        precision: Option<f64>,
        max_sweeps: Option<f64>,
    ) -> JsResult<FloatMatrix> {
        shape(self.cols(), b.cols())?;
        let p =
            precision.map_or_else(|| Ok(self.pair(b, None)?.max(lambda.0.precision())), bits)?;
        Self::wrap(linalg::ridge_least_squares_matrix(
            &self.0,
            &b.0,
            p,
            limit(max_sweeps, 64)?,
            &lambda.0,
        )?)
    }
    pub fn eigen(&self, precision: Option<f64>, max_steps: Option<f64>) -> JsResult<Eigen> {
        Ok(Eigen(linalg::eigen(
            &self.0,
            self.p(precision)?,
            limit(max_steps, 256)?,
        )?))
    }
    /// Solve using a single column b with verified infinity-norm bounds.
    #[wasm_bindgen(js_name=solveRefined)]
    pub fn solve_refined(
        &self,
        b: &FloatMatrix,
        precision: Option<f64>,
        max_iterations: Option<f64>,
    ) -> JsResult<RefinedSolution> {
        if b.cols() != 1 {
            return Err(JsError::new("expected one right-hand side column"));
        }
        Ok(RefinedSolution(linalg::solve_refined(
            &self.0,
            b.0.as_slice(),
            self.pair(b, precision)?,
            limit(max_iterations, 4)?,
        )?))
    }
}

#[wasm_bindgen]
pub struct Qr(linalg::Qr);
#[wasm_bindgen]
impl Qr {
    #[wasm_bindgen(getter)]
    pub fn q(&self) -> JsResult<FloatMatrix> {
        FloatMatrix::wrap(self.0.q.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn r(&self) -> JsResult<FloatMatrix> {
        FloatMatrix::wrap(self.0.r.clone())
    }
}

#[wasm_bindgen]
pub struct Svd(linalg::Svd);
#[wasm_bindgen]
impl Svd {
    #[wasm_bindgen(getter)]
    pub fn u(&self) -> JsResult<FloatMatrix> {
        FloatMatrix::wrap(self.0.u.clone())
    }
    #[wasm_bindgen(getter,js_name=singularValues)]
    pub fn singular_values(&self) -> FloatVector {
        FloatVector(self.0.singular_values.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn vt(&self) -> JsResult<FloatMatrix> {
        FloatMatrix::wrap(self.0.vt.clone())
    }
}

/// A complex number with finite floating-point components.
#[wasm_bindgen]
pub struct ComplexValue(pub(crate) puremp::Complex<F>);
#[wasm_bindgen]
impl ComplexValue {
    #[wasm_bindgen(getter)]
    pub fn real(&self) -> JsResult<Float> {
        Float::wrap(self.0.re.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn imag(&self) -> JsResult<Float> {
        Float::wrap(self.0.im.clone())
    }
}
#[wasm_bindgen]
pub struct Eigen(linalg::Eigen);
#[wasm_bindgen]
impl Eigen {
    pub fn value(&self, j: f64) -> JsResult<ComplexValue> {
        Ok(ComplexValue(
            self.0
                .values
                .get(index(j)?)
                .ok_or_else(|| JsError::new("index out of bounds"))?
                .clone(),
        ))
    }
    /// Entry i of the right eigenvector corresponding to value(j).
    pub fn vector(&self, i: f64, j: f64) -> JsResult<ComplexValue> {
        Ok(ComplexValue(
            self.0
                .vectors
                .try_get(index(i)?, index(j)?)
                .ok_or_else(|| JsError::new("index out of bounds"))?
                .clone(),
        ))
    }
}

#[wasm_bindgen]
pub struct RefinedSolution(linalg::RefinedSolution);
#[wasm_bindgen]
impl RefinedSolution {
    #[wasm_bindgen(getter)]
    pub fn solution(&self) -> JsResult<FloatMatrix> {
        FloatMatrix::wrap(M::new(self.0.solution.len(), 1, self.0.solution.clone()))
    }
    #[wasm_bindgen(getter,js_name=residualBound)]
    pub fn residual_bound(&self) -> JsResult<Float> {
        Float::wrap(self.0.residual_bound.clone())
    }
    #[wasm_bindgen(getter,js_name=errorBound)]
    pub fn error_bound(&self) -> JsResult<Float> {
        Float::wrap(self.0.error_bound.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> usize {
        self.0.iterations
    }
}
