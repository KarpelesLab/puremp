//! Exact linear systems, projections and regression in JavaScript.
use crate::{
    JsResult, Q, Rational, bounded,
    matrix::{MAX_ENTRIES, index, shape},
};
use puremp::{Matrix, Poly};
use wasm_bindgen::prelude::*;

/// An owned sequence of exact rational coefficients.
#[wasm_bindgen]
#[derive(Default)]
pub struct RationalVector(pub(crate) Vec<Q>);

#[wasm_bindgen]
impl RationalVector {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a copy.
    pub fn push(&mut self, x: &Rational) {
        self.0.push(x.0.clone());
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.0.len()
    }

    /// Copy a coefficient at a zero-based index.
    pub fn get(&self, i: f64) -> JsResult<Rational> {
        self.0
            .get(index(i)?)
            .cloned()
            .map(Rational)
            .ok_or_else(|| JsError::new("index out of bounds"))
    }
}

/// An exact matrix with zero-based entry access.
#[wasm_bindgen]
pub struct RationalMatrix(pub(crate) Matrix<Q>);

#[wasm_bindgen]
impl RationalMatrix {
    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.0.rows()
    }

    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.0.cols()
    }

    pub fn get(&self, i: f64, j: f64) -> JsResult<Rational> {
        self.0
            .try_get(index(i)?, index(j)?)
            .cloned()
            .map(Rational)
            .ok_or_else(|| JsError::new("index out of bounds"))
    }
}

fn pair((a, b): (Matrix<Q>, Matrix<Q>)) -> Vec<RationalMatrix> {
    vec![RationalMatrix(a), RationalMatrix(b)]
}

fn unique(x: Option<Matrix<Q>>) -> JsResult<RationalMatrix> {
    x.map(RationalMatrix)
        .ok_or_else(|| JsError::new("invalid dimensions or no unique solution"))
}

fn invalid() -> JsError {
    JsError::new("invalid dimensions, weights or penalty")
}

#[wasm_bindgen]
impl RationalMatrix {
    /// Copy a flat row-major vector.
    #[wasm_bindgen(constructor)]
    pub fn new(rows: f64, cols: f64, data: &RationalVector) -> JsResult<RationalMatrix> {
        let m = bounded(rows, 0, MAX_ENTRIES, "rows")? as usize;
        let n = bounded(cols, 0, MAX_ENTRIES, "columns")? as usize;
        if shape(m, n)? != data.0.len() {
            return Err(invalid());
        }
        Ok(Self(Matrix::new(m, n, data.0.clone())))
    }

    pub fn copy(&self) -> Self {
        Self(self.0.clone())
    }

    pub fn transpose(&self) -> Self {
        Self(self.0.transpose())
    }

    pub fn add(&self, other: &Self) -> JsResult<Self> {
        if self.rows() != other.rows() || self.cols() != other.cols() {
            return Err(invalid());
        }
        Ok(Self(self.0.add(&other.0)))
    }

    pub fn sub(&self, other: &Self) -> JsResult<Self> {
        if self.rows() != other.rows() || self.cols() != other.cols() {
            return Err(invalid());
        }
        Ok(Self(self.0.sub(&other.0)))
    }

    pub fn mul(&self, other: &Self) -> JsResult<Self> {
        if self.cols() != other.rows() {
            return Err(invalid());
        }
        shape(self.rows(), other.cols())?;
        Ok(Self(self.0.mul(&other.0)))
    }

    pub fn determinant(&self) -> JsResult<Rational> {
        if !self.0.is_square() {
            return Err(invalid());
        }
        Ok(Rational(self.0.determinant()))
    }

    pub fn inverse(&self) -> JsResult<Self> {
        if !self.0.is_square() {
            return Err(invalid());
        }
        self.0
            .inverse()
            .map(Self)
            .ok_or_else(|| JsError::new("singular matrix"))
    }

    pub fn rank(&self) -> usize {
        self.0.rank()
    }

    /// Reduced row echelon form.
    pub fn rref(&self) -> Self {
        Self(self.0.rref().0)
    }

    /// Zero-based (row, column) pairs selecting a maximal minor.
    #[wasm_bindgen(js_name=skeletonIndices)]
    pub fn skeleton_indices(&self) -> Vec<u32> {
        let (rows, cols) = self.0.skeleton_indices();
        rows.into_iter()
            .zip(cols)
            .flat_map(|(i, j)| [i as u32, j as u32])
            .collect()
    }

    /// [C, R] with A = C R and C the first independent columns.
    #[wasm_bindgen(js_name=rankFactorization)]
    pub fn rank_factorization(&self) -> Vec<RationalMatrix> {
        pair(self.0.rank_factorization())
    }

    /// Image and right kernel bases from a single elimination.
    #[wasm_bindgen(js_name=imageAndKernel)]
    pub fn image_and_kernel(&self) -> JsResult<Vec<RationalMatrix>> {
        if shape(self.cols(), self.cols()).is_err() {
            shape(self.cols(), self.cols() - self.rank())?;
        }
        Ok(pair(self.0.image_and_kernel()))
    }

    /// Block lengths in ascending order.
    #[wasm_bindgen(js_name=jordanBlockLengths)]
    pub fn jordan_block_lengths(&self, eigenvalue: &Rational) -> JsResult<Vec<u32>> {
        Ok(self
            .0
            .jordan_block_lengths(&eigenvalue.0)
            .ok_or_else(invalid)?
            .into_iter()
            .map(|k| k as u32)
            .collect())
    }

    /// One column per chain element, eigenvector first.
    #[wasm_bindgen(js_name=jordanBasis)]
    pub fn jordan_basis(&self, eigenvalue: &Rational) -> JsResult<Self> {
        Ok(Self(
            self.0.jordan_chains(&eigenvalue.0).ok_or_else(invalid)?.0,
        ))
    }

    #[wasm_bindgen(js_name=spectralProjector)]
    pub fn spectral_projector(&self, eigenvalue: &Rational) -> JsResult<Self> {
        self.0
            .spectral_projector(&eigenvalue.0)
            .map(Self)
            .ok_or_else(invalid)
    }

    #[wasm_bindgen(js_name=drazinInverse)]
    pub fn drazin_inverse(&self) -> JsResult<Self> {
        Ok(Self(self.0.drazin_inverse().ok_or_else(invalid)?.0))
    }

    #[wasm_bindgen(js_name=drazinIndex)]
    pub fn drazin_index(&self) -> JsResult<usize> {
        Ok(self
            .0
            .jordan_block_lengths(&Q::ZERO)
            .ok_or_else(invalid)?
            .pop()
            .unwrap_or(0))
    }

    /// Solve AX + XB = C. Require a unique solution.
    #[wasm_bindgen(js_name=solveSylvester)]
    pub fn solve_sylvester(&self, b: &Self, c: &Self) -> JsResult<Self> {
        unique(self.0.solve_sylvester(&b.0, &c.0))
    }

    /// Solve X − AXB = C. Require a unique solution.
    #[wasm_bindgen(js_name=solveStein)]
    pub fn solve_stein(&self, b: &Self, c: &Self) -> JsResult<Self> {
        unique(self.0.solve_stein(&b.0, &c.0))
    }

    /// Solve AX + XAᵀ + Q = 0. Require a unique solution.
    #[wasm_bindgen(js_name=solveContinuousLyapunov)]
    pub fn solve_continuous_lyapunov(&self, q: &Self) -> JsResult<Self> {
        unique(self.0.solve_continuous_lyapunov(&q.0))
    }

    /// Solve X = AXAᵀ + Q. Require a unique solution.
    #[wasm_bindgen(js_name=solveDiscreteLyapunov)]
    pub fn solve_discrete_lyapunov(&self, q: &Self) -> JsResult<Self> {
        unique(self.0.solve_discrete_lyapunov(&q.0))
    }

    /// Coefficients of det(x I − A) for a nonempty square matrix.
    #[wasm_bindgen(js_name=characteristicPolynomial)]
    pub fn characteristic_polynomial(&self) -> JsResult<RationalVector> {
        if !self.0.is_square() || self.rows() == 0 {
            return Err(invalid());
        }
        Ok(RationalVector(
            self.0.characteristic_polynomial().into_coeffs(),
        ))
    }

    /// Monic polynomial of least degree annihilating A.
    #[wasm_bindgen(js_name=minimalPolynomial)]
    pub fn minimal_polynomial(&self) -> JsResult<RationalVector> {
        Ok(RationalVector(
            self.0
                .minimal_polynomial()
                .ok_or_else(invalid)?
                .into_coeffs(),
        ))
    }

    /// Shortest common recurrence of B, AB, A²B, … .
    #[wasm_bindgen(js_name=minimalPolynomialOn)]
    pub fn minimal_polynomial_on(&self, b: &Self) -> JsResult<RationalVector> {
        Ok(RationalVector(
            self.0
                .minimal_polynomial_on(&b.0)
                .ok_or_else(invalid)?
                .into_coeffs(),
        ))
    }

    /// Evaluate p(A), with constants acting as scalar matrices.
    #[wasm_bindgen(js_name=evaluatePolynomial)]
    pub fn evaluate_polynomial(&self, p: &RationalVector) -> JsResult<Self> {
        self.0
            .evaluate_polynomial(&Poly::new(p.0.clone()))
            .map(Self)
            .ok_or_else(invalid)
    }

    /// Apply p(A) to B without forming p(A).
    #[wasm_bindgen(js_name=applyPolynomial)]
    pub fn apply_polynomial(&self, p: &RationalVector, b: &Self) -> JsResult<Self> {
        self.0
            .apply_polynomial(&Poly::new(p.0.clone()), &b.0)
            .map(Self)
            .ok_or_else(invalid)
    }

    /// Solve q(A) X = p(A). A singular q(A) is an error.
    #[wasm_bindgen(js_name=evaluateRationalFunction)]
    pub fn evaluate_rational_function(
        &self,
        p: &RationalVector,
        q: &RationalVector,
    ) -> JsResult<Self> {
        self.0
            .evaluate_rational_function(&Poly::new(p.0.clone()), &Poly::new(q.0.clone()))
            .map(Self)
            .ok_or_else(|| JsError::new("invalid dimensions or singular denominator"))
    }

    /// Directional derivative of p(A) in direction E.
    #[wasm_bindgen(js_name=polynomialJvp)]
    pub fn polynomial_jvp(&self, p: &RationalVector, e: &Self) -> JsResult<Self> {
        self.0
            .polynomial_jvp(&Poly::new(p.0.clone()), &e.0)
            .map(Self)
            .ok_or_else(invalid)
    }

    /// Frobenius adjoint of the derivative of p(A) applied to G.
    #[wasm_bindgen(js_name=polynomialVjp)]
    pub fn polynomial_vjp(&self, p: &RationalVector, g: &Self) -> JsResult<Self> {
        self.0
            .polynomial_vjp(&Poly::new(p.0.clone()), &g.0)
            .map(Self)
            .ok_or_else(invalid)
    }

    /// Directional derivative of p(A) / q(A) in direction E.
    #[wasm_bindgen(js_name=rationalFunctionJvp)]
    pub fn rational_function_jvp(
        &self,
        p: &RationalVector,
        q: &RationalVector,
        e: &Self,
    ) -> JsResult<Self> {
        self.0
            .rational_function_jvp(&Poly::new(p.0.clone()), &Poly::new(q.0.clone()), &e.0)
            .map(Self)
            .ok_or_else(|| JsError::new("invalid dimensions or singular denominator"))
    }

    /// Frobenius adjoint of the derivative of p(A) / q(A) applied to G.
    #[wasm_bindgen(js_name=rationalFunctionVjp)]
    pub fn rational_function_vjp(
        &self,
        p: &RationalVector,
        q: &RationalVector,
        g: &Self,
    ) -> JsResult<Self> {
        self.0
            .rational_function_vjp(&Poly::new(p.0.clone()), &Poly::new(q.0.clone()), &g.0)
            .map(Self)
            .ok_or_else(|| JsError::new("invalid dimensions or singular denominator"))
    }

    #[wasm_bindgen(js_name=groupInverse)]
    pub fn group_inverse(&self) -> JsResult<Self> {
        self.0
            .group_inverse()
            .map(Self)
            .ok_or_else(|| JsError::new("expected square matrix of index at most one"))
    }

    #[wasm_bindgen(js_name=imageBasis)]
    pub fn image_basis(&self) -> Self {
        Self(self.0.image_basis())
    }

    #[wasm_bindgen(js_name=rightKernelBasis)]
    pub fn right_kernel_basis(&self) -> JsResult<Self> {
        shape(self.cols(), self.cols() - self.rank())?;
        Ok(Self(self.0.right_kernel_basis()))
    }

    #[wasm_bindgen(js_name=solveColumns)]
    pub fn solve_columns(&self, rhs: &Self) -> JsResult<Self> {
        shape(self.cols(), rhs.cols())?;
        self.0
            .solve_columns(&rhs.0)
            .map(Self)
            .ok_or_else(|| JsError::new("no unique solution"))
    }

    /// [P, K] representing every solution as P + K Z.
    #[wasm_bindgen(js_name=solveAffine)]
    pub fn solve_affine(&self, rhs: &Self) -> JsResult<Vec<RationalMatrix>> {
        shape(self.cols(), rhs.cols())?;
        shape(self.cols(), self.cols() - self.rank())?;
        self.0
            .solve_affine(&rhs.0)
            .map(pair)
            .ok_or_else(|| JsError::new("inconsistent system"))
    }

    pub fn pseudoinverse(&self) -> Self {
        Self(self.0.pseudoinverse())
    }

    #[wasm_bindgen(js_name=columnProjector)]
    pub fn column_projector(&self) -> JsResult<Self> {
        shape(self.rows(), self.rows())?;
        Ok(Self(self.0.column_projector()))
    }

    #[wasm_bindgen(js_name=rowProjector)]
    pub fn row_projector(&self) -> JsResult<Self> {
        shape(self.cols(), self.cols())?;
        Ok(Self(self.0.row_projector()))
    }

    #[wasm_bindgen(js_name=leverageScores)]
    pub fn leverage_scores(&self) -> RationalVector {
        RationalVector(self.0.leverage_scores())
    }

    #[wasm_bindgen(js_name=leastSquares)]
    pub fn least_squares(&self, rhs: &Self) -> JsResult<Self> {
        shape(self.cols(), rhs.cols())?;
        self.0.least_squares(&rhs.0).map(Self).ok_or_else(invalid)
    }

    #[wasm_bindgen(js_name=ridgeLeastSquares)]
    pub fn ridge_least_squares(&self, rhs: &Self, lambda: &Rational) -> JsResult<Self> {
        shape(self.cols(), rhs.cols())?;
        self.0
            .ridge_least_squares(&rhs.0, &lambda.0)
            .map(Self)
            .ok_or_else(invalid)
    }

    #[wasm_bindgen(js_name=weightedLeastSquares)]
    pub fn weighted_least_squares(&self, rhs: &Self, weights: &RationalVector) -> JsResult<Self> {
        shape(self.cols(), rhs.cols())?;
        self.0
            .weighted_least_squares(&rhs.0, &weights.0)
            .map(Self)
            .ok_or_else(invalid)
    }

    #[wasm_bindgen(js_name=weightedRidgeLeastSquares)]
    pub fn weighted_ridge_least_squares(
        &self,
        rhs: &Self,
        weights: &RationalVector,
        lambda: &Rational,
    ) -> JsResult<Self> {
        shape(self.cols(), rhs.cols())?;
        self.0
            .weighted_ridge_least_squares(&rhs.0, &weights.0, &lambda.0)
            .map(Self)
            .ok_or_else(invalid)
    }
}
