//! Dense matrix factorizations at arbitrary binary precision.
//!
//! * [`lu`] and [`cholesky`] factor square matrices for repeated solves.
//! * [`tridiagonal_lu`] factors three bands in linear work and storage.
//! * [`inverse`] computes a real square inverse with guarded pivoted LU.
//! * [`solve_refined`] verifies residual and forward error bounds after refinement.
//! * [`qr`] computes a thin Householder QR factorization.
//! * [`pivoted_qr`] stores reflectors for reuse and estimates column rank.
//! * [`qr_least_squares`] fits full-column-rank systems using pivoted QR.
//! * [`svd`] computes a thin singular value decomposition by one-sided Jacobi
//!   rotations. Use [`singular_values`] if you do not need the vectors.
//! * [`schur`] reduces a general square matrix to real Schur form.
//! * With `complex`, `eigen` returns complex right eigenvectors of a real matrix.
//!   For complex input use `complex_qr`, `complex_cholesky`, `complex_svd`,
//!   `complex_schur`, `complex_eigenvalues` and `complex_eigen`.
//!   Use `complex_singular_values` for the spectrum alone and
//!   `complex_least_squares` or `ComplexSvd::solve` for fitting complex data.
//!   `complex_matrix_exp`, `complex_matrix_log` and `complex_matrix_sqrt`
//!   evaluate functions of complex square matrices.
//! * [`matrix_exp`], [`matrix_log`], [`matrix_sqrt`], [`matrix_pow`] and
//!   [`matrix_powi`] compute real matrix functions.
//! * [`matrix_sin_cos`] and [`matrix_sinh_cosh`] compute pairs of matrix
//!   functions. [`matrix_frechet`] differentiates a primary matrix function
//!   along a perturbation direction.
//! * [`solve_sylvester`] solves `AX + XB = C` using real Schur forms.
//! * [`symmetric_eigen`] computes the eigenvalues and eigenvectors of an
//!   exactly symmetric real matrix by two-sided Jacobi rotations.
//!   [`tridiagonal_eigen`] and [`tridiagonal_eigenvalues`] use two bands directly.
//!   [`generalized_symmetric_eigen`] accepts a positive definite metric.
//!   Enable `complex` for `hermitian_eigen`, `generalized_hermitian_eigen`,
//!   `generalized_eigen` and `complex_generalized_eigen`.
//! * [`least_squares`], [`pseudoinverse`] and [`condition_number`] use
//!   the thin SVD with a configurable numerical rank threshold.
//!   [`ridge_least_squares`] applies a quadratic penalty. Reuse [`Svd`]
//!   to change the right-hand side, cutoff or penalty without refactoring.
//!
//! The precision argument is the number of bits in each output entry.
//! Calculations use nearest-even rounding with guard bits. The results are
//! approximations. Ill-conditioning can cost relative accuracy, particularly
//! for small eigenvalues and individual vectors in clustered eigenspaces.
//! Increase the precision to check the stability of a result. Signs of
//! individual vectors and bases of repeated eigenspaces are not unique.
//!
//! All factorizations accept empty matrices. They return [`Error::Domain`]
//! for nonfinite inputs or zero precision and [`Error::Overflow`] if the
//! working precision cannot be represented. Working precision above
//! `2^30 − 1` bits, including guards, yields [`Error::ResourceLimit`].
//! Inputs whose leading binary exponent exceeds `2^59 − 1` in magnitude
//! yield [`Error::Overflow`], leaving room for squared norms, rotations and
//! precision changes. Intermediate exponents must still fit in `i64`.
//!
//! ```
//! use puremp::{Float, Int, Matrix, RoundingMode::Nearest, linalg::symmetric_eigen};
//! let entries = [2, 1, 1, 2].map(|x| Float::from_int(&Int::from(x), 128, Nearest));
//! let a = Matrix::new(2, 2, entries.to_vec());
//! let eigen = symmetric_eigen(&a, 128, 16)?;
//! assert_eq!(eigen.values, [1, 3].map(|x| Float::from_int(&Int::from(x), 128, Nearest)));
//! # Ok::<(), puremp::Error>(())
//! ```

use alloc::vec::Vec;

use crate::{Error, Float, Int, Matrix, Result, RoundingMode::Nearest};

/// Thin QR factors of an `m × n` matrix, with `k = min(m,n)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Qr {
    /// An `m × k` matrix with orthonormal columns.
    pub q: Matrix<Float>,
    /// A `k × n` upper trapezoidal matrix.
    pub r: Matrix<Float>,
}

/// Thin singular value decomposition of an `m × n` matrix, with `k = min(m,n)`.
///
/// Reuse [`Self::solve`], [`Self::solve_matrix`] and [`Self::solve_ridge`]
/// to fit additional data. Stored precision limits the accuracy of solves.
/// The methods validate dimensions and the descending nonnegative spectrum.
/// They assume orthonormal singular vectors.
#[doc = include_str!("../docs/svd.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    /// An `m × k` matrix of orthonormal left singular vectors as columns.
    pub u: Matrix<Float>,
    /// The `k` nonnegative singular values, largest first.
    pub singular_values: Vec<Float>,
    /// A `k × n` matrix of orthonormal right singular vectors as rows.
    pub vt: Matrix<Float>,
}

/// Spectral decomposition of a real symmetric matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues in ascending order, including multiplicities.
    pub values: Vec<Float>,
    /// Orthonormal eigenvectors as columns, in the same order as the values.
    pub vectors: Matrix<Float>,
}

fn one(p: u64) -> Float {
    Float::from_int(&Int::ONE, p, Nearest)
}

fn extreme_exponent(x: &Float) -> bool {
    x.exponent()
        .is_some_and(|e| (i128::from(e) + i128::from(x.precision()) - 1).abs() >= 1 << 59)
}

fn validate(values: &[Float]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::Domain);
    }
    if values.iter().any(extreme_exponent) {
        return Err(Error::Overflow);
    }
    Ok(())
}

fn working_precision(a: &Matrix<Float>, precision: u64) -> Result<u64> {
    if a.as_slice().iter().any(|x| !x.is_finite()) {
        return Err(Error::Domain);
    }
    let w = guarded_precision(a.rows().max(a.cols()), precision)?;
    if a.as_slice().iter().any(extreme_exponent) {
        return Err(Error::Overflow);
    }
    Ok(w)
}

fn guarded_precision(dim: usize, precision: u64) -> Result<u64> {
    if precision == 0 {
        return Err(Error::Domain);
    }
    let dim_bits = u64::from(usize::BITS - dim.leading_zeros());
    let w = precision
        .checked_add(32 + dim_bits)
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

// The sweeps target a relative tolerance 24 bits above the working
// rounding unit, leaving at least 8 extra bits after accumulation.
fn tolerance(w: u64) -> Float {
    Float::from_int_exp(&Int::ONE, 24 - w as i64, w, Nearest)
}

fn rounded(a: &Matrix<Float>, p: u64) -> Matrix<Float> {
    Matrix::new(
        a.rows(),
        a.cols(),
        a.as_slice()
            .iter()
            .map(|v| {
                // Common in banded systems and triangular factors.
                if v.is_zero() && !v.is_sign_negative() {
                    Float::zero(p)
                } else {
                    v.round(p, Nearest)
                }
            })
            .collect(),
    )
}

fn norm<'a>(values: impl Iterator<Item = &'a Float>, w: u64) -> Float {
    values
        .fold(Float::zero(w), |sum, v| sum + v * v)
        .sqrt(w, Nearest)
}

// Apply I - 2vvᵀ from the left on rows start.. and columns first_col...
fn reflect(a: &mut Matrix<Float>, v: &[Float], start: usize, first_col: usize) {
    let Some(first) = v.first() else { return };
    for col in first_col..a.cols() {
        let mut dot = Float::zero(first.precision());
        for (k, x) in v.iter().enumerate() {
            dot = dot + x * a.get(start + k, col);
        }
        let scale = &dot + &dot;
        for (k, x) in v.iter().enumerate() {
            let y = a.get(start + k, col) - &(x * &scale);
            a.set(start + k, col, y);
        }
    }
}

// Estimate active entries per row. In a triangular update or a
// reverse chain of reflectors later rows are much more expensive.
enum RowCost {
    Uniform(usize),
    Increasing(usize),
}

// A dependent column may keep shrinking across Jacobi sweeps without
// any single rotation cancelling it. Bound the size of a *nonzero*
// singular value from the exact dyadic inputs, including their scale.
//
// Every entry is divisible by d = 2^low over the (Gaussian) integers.
// At rank r, some r-by-r minor has magnitude at least d^r, bounded
// above by the product of the r largest singular values. Each singular
// value is at most the Frobenius norm, below 2^height. Thus even with
// r replaced by the maximum possible rank k, the last nonzero singular
// value is at least 2^(low - (k-1)(height-low)). Leave p+24 extra bits
// and allow for all real components when testing individual entries.
fn svd_noise_floor<'a>(values: impl Iterator<Item = &'a Float>, k: usize, p: u64) -> i128 {
    let (mut low, mut high) = (i128::MAX, i128::MIN);
    let mut count = 0usize;
    for x in values {
        count += 1;
        if let (Some(e), Some(s)) = (x.exponent(), x.significand()) {
            low = low.min(i128::from(e) + i128::from(s.trailing_zeros()));
            high = high.max(i128::from(e) + i128::from(x.precision()));
        }
    }
    if low == i128::MAX {
        return 0;
    }
    let extra = i128::from((usize::BITS - (count - 1).leading_zeros()).div_ceil(2));
    let height = high + extra;
    low - (k - 1) as i128 * (height - low) - extra - i128::from(p) - 24
}

// Divide contiguous rows (or transposed columns) between workers.
// Keep errors in row order. One small trailing block runs locally.
fn update_blocks<const PAR: bool, T: Send>(
    data: &mut [T],
    width: usize,
    cost: RowCost,
    grain: usize,
    run: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let (RowCost::Uniform(work_per_row) | RowCost::Increasing(work_per_row)) = cost;
    #[cfg(feature = "parallel")]
    if PAR {
        let rows = data.len() / width;
        let grain = if crate::parallel::pooled() {
            grain.div_ceil(4)
        } else {
            grain
        };
        let workers = crate::parallel::workers(rows, grain.div_ceil(work_per_row.max(1)));
        if workers > 1 {
            let mut blocks = Vec::with_capacity(workers);
            let mut start = 0;
            let mut rest = &mut *data;
            for i in 1..=workers {
                // Cumulative work for increasing rows is approximately
                // quadratic. Split the area, keeping contiguous ranges.
                let end = match cost {
                    // Both increasing shapes have rows² <= input length.
                    RowCost::Increasing(_) => {
                        let target = (rows as u128 * rows as u128 * i as u128) / workers as u128;
                        (target.isqrt() as usize).clamp(start + 1, rows - (workers - i))
                    }
                    RowCost::Uniform(_) => (rows / workers) * i + i.min(rows % workers),
                };
                let (block, tail) = rest.split_at_mut((end - start) * width);
                blocks.push((start, block, Ok(())));
                start = end;
                rest = tail;
            }
            crate::parallel::for_each_chunk_mut(&mut blocks, 1, |_, part| {
                let (offset, block, status) = &mut part[0];
                *status = run(*offset, block);
            });
            return blocks.into_iter().try_for_each(|(_, _, status)| status);
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (width, work_per_row, grain);
    run(0, data)
}

mod householder;
pub use householder::{PivotedQr, pivoted_qr, qr, qr_least_squares};
#[cfg(feature = "parallel")]
pub use householder::{pivoted_qr_parallel, qr_parallel};

struct Rotation {
    cos: Float,
    sin: Float,
    tan: Float,
}

impl Rotation {
    // Diagonalize [[a,c],[c,b]] using the tangent with magnitude ≤ 1.
    // The rationalized form avoids subtracting two nearly equal numbers.
    fn new(a: &Float, b: &Float, c: &Float) -> Self {
        let w = a.precision();
        let delta = b - a;
        let twice = c + c;
        let radius = (&delta * &delta + &twice * &twice).sqrt(w, Nearest);
        let mut tan = twice / (delta.abs() + radius);
        if delta.is_sign_negative() {
            tan = -tan;
        }
        let cos = one(w) / (one(w) + &tan * &tan).sqrt(w, Nearest);
        let sin = &cos * &tan;
        Self { cos, sin, tan }
    }
}

// Reuse both product buffers and both destinations across a complete
// sequence of planar rotations. Products still round before addition.
struct RotationWork {
    mul: crate::FloatScratch,
    add: crate::FloatScratch,
    a: Float,
    b: Float,
    first: Float,
    second: Float,
}

impl RotationWork {
    fn new(w: u64) -> Self {
        Self {
            mul: crate::FloatScratch::new(),
            add: crate::FloatScratch::new(),
            a: Float::zero(w),
            b: Float::zero(w),
            first: Float::zero(w),
            second: Float::zero(w),
        }
    }
    fn apply(&mut self, v: &mut [Float], i: usize, j: usize, r: &Rotation) -> Result<()> {
        self.apply_pair(v, i, j, &r.cos, &r.sin)
    }
    fn apply_pair(
        &mut self,
        v: &mut [Float],
        i: usize,
        j: usize,
        cos: &Float,
        sin: &Float,
    ) -> Result<()> {
        self.mul.mul_into(&mut self.a, cos, &v[i], Nearest)?;
        self.mul.mul_into(&mut self.b, sin, &v[j], Nearest)?;
        self.add
            .sub_into(&mut self.first, &self.a, &self.b, Nearest)?;
        self.mul.mul_into(&mut self.a, sin, &v[i], Nearest)?;
        self.mul.mul_into(&mut self.b, cos, &v[j], Nearest)?;
        self.add
            .add_into(&mut self.second, &self.a, &self.b, Nearest)?;
        core::mem::swap(&mut v[i], &mut self.first);
        core::mem::swap(&mut v[j], &mut self.second);
        Ok(())
    }
}

// The evolving matrix determines the cyclic pivot order. Accumulating
// rotations into the orthogonal factor is independent of the next pivot.
// Replay bounded batches in order on disjoint rows of the factor.
fn apply_rotations<const PAR: bool>(
    vectors: &mut Matrix<Float>,
    rotations: &[(usize, usize, Rotation)],
) -> Result<()> {
    let n = vectors.cols();
    let w = rotations[0].2.cos.precision();
    update_blocks::<PAR, _>(
        vectors.as_mut_slice(),
        n,
        RowCost::Uniform(rotations.len()),
        512,
        |_, block| {
            let mut work = RotationWork::new(w);
            for row in block.chunks_exact_mut(n) {
                for (i, j, rot) in rotations {
                    work.apply(row, *i, *j, rot)?;
                }
            }
            Ok(())
        },
    )
}

// The last pass only tests convergence, so an already diagonal input
// needs a budget of zero.
fn sweeps<const PAR: bool>(
    vectors: &mut Matrix<Float>,
    limit: usize,
    mut visit: impl FnMut(usize, usize, bool) -> Result<Option<Rotation>>,
) -> Result<()> {
    let n = vectors.cols();
    let mut pending = Vec::new();
    for sweep in 0..=limit {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                if let Some(rotation) = visit(i, j, sweep < limit)? {
                    changed = true;
                    pending.push((i, j, rotation));
                    if pending.len() == 512 {
                        apply_rotations::<PAR>(vectors, &pending)?;
                        pending.clear();
                    }
                }
            }
        }
        if !changed {
            if !pending.is_empty() {
                apply_rotations::<PAR>(vectors, &pending)?;
            }
            return Ok(());
        }
    }
    unreachable!()
}

/// Diagonalizes `a ≈ V diag(values) Vᵀ` by cyclic Jacobi rotations.
/// Returns [`Error::Domain`] for a nonsquare or nonsymmetric input. Symmetry
/// is checked at the original precision, before rounding.
///
/// Each sweep visits all pairs of coordinates. Convergence requires every
/// off-diagonal entry to be at most the geometric mean of its corresponding
/// diagonal magnitudes times a relative tolerance of at most
/// `2^(-precision-8)`. This comparison is local to each pair, preserving
/// small blocks when independent blocks differ widely in scale.
/// Returns [`Error::NoConvergence`] if this has not happened after
/// `max_sweeps` sweeps. A diagonal input needs no sweeps.
pub fn symmetric_eigen(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
) -> Result<SymmetricEigen> {
    symmetric_impl::<false>(a, precision, max_sweeps)
}

/// As [`symmetric_eigen`], applying ordered batches of rotations to
/// independent eigenvector rows in parallel. The sweep order is unchanged.
#[cfg(feature = "parallel")]
pub fn symmetric_eigen_parallel(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
) -> Result<SymmetricEigen> {
    symmetric_impl::<true>(a, precision, max_sweeps)
}

fn symmetric_impl<const PAR: bool>(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
) -> Result<SymmetricEigen> {
    let w = working_precision(a, precision)?;
    let n = a.rows();
    if !a.is_square() || (0..n).any(|i| (0..i).any(|j| a.get(i, j) != a.get(j, i))) {
        return Err(Error::Domain);
    }
    let mut d = rounded(a, w);
    let mut vectors = Matrix::identity_like(&one(w), n);
    let eps = tolerance(w);
    let mut work = RotationWork::new(w);
    sweeps::<PAR>(&mut vectors, max_sweeps, |i, j, rotate| {
        let c = d.get(i, j);
        let (a, b) = (d.get(i, i), d.get(j, j));
        if c.is_zero() || c.abs() <= &eps * &(a * b).abs().sqrt(w, Nearest) {
            return Ok(None);
        }
        if !rotate {
            return Err(Error::NoConvergence);
        }
        let rot = Rotation::new(a, b, c);
        let shift = &rot.tan * c;
        let (ai, bj) = (a - &shift, b + &shift);
        d.set(i, i, ai);
        d.set(j, j, bj);
        d.set(i, j, Float::zero(w));
        // Only read and update the upper triangle. Symmetry gives the
        // other half of each column without duplicating its significands.
        for k in 0..n {
            if k != i && k != j {
                let index = |col: usize| k.min(col) * n + k.max(col);
                work.apply(d.as_mut_slice(), index(i), index(j), &rot)?;
            }
        }
        Ok(Some(rot))
    })?;
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| d.get(i, i).partial_cmp(d.get(j, j)).unwrap());
    let mut sorted = Vec::with_capacity(n * n);
    for row in 0..n {
        sorted.extend(
            order
                .iter()
                .map(|&j| vectors.get(row, j).round(precision, Nearest)),
        );
    }
    Ok(SymmetricEigen {
        values: order
            .iter()
            .map(|&j| d.get(j, j).round(precision, Nearest))
            .collect(),
        vectors: Matrix::new(n, n, sorted),
    })
}

mod singular;
pub use singular::{singular_values, svd};
#[cfg(feature = "parallel")]
pub use singular::{singular_values_parallel, svd_parallel};

fn relative_cutoff(rcond: Option<&Float>, precision: u64, w: u64) -> Result<Float> {
    let relative = if let Some(r) = rcond {
        check_rcond(r)?;
        r.round(w, Nearest)
    } else {
        Float::from_int_exp(&Int::ONE, -(precision as i64), w, Nearest)
    };
    Ok(relative)
}

fn check_rcond(r: &Float) -> Result<()> {
    if !r.is_finite() || (r.is_sign_negative() && !r.is_zero()) || r > &one(1) {
        return Err(Error::Domain);
    }
    if extreme_exponent(r) {
        return Err(Error::Overflow);
    }
    Ok(())
}

mod svd_solve;
pub use svd_solve::{
    condition_number, condition_number_with_rcond, least_squares, least_squares_matrix,
    least_squares_with_rcond, pseudoinverse, pseudoinverse_with_rcond, ridge_least_squares,
    ridge_least_squares_matrix,
};

mod tridiagonal;
pub use crate::{TridiagonalLu, tridiagonal_lu};
pub use tridiagonal::{tridiagonal_eigen, tridiagonal_eigenvalues};

mod direct;
pub use direct::{Cholesky, Lu, cholesky, inverse, lu};
#[cfg(feature = "parallel")]
pub use direct::{cholesky_parallel, inverse_parallel, lu_parallel};

mod schur;
#[cfg(feature = "complex")]
pub use schur::eigenvalues;
pub use schur::{Schur, schur};

mod functions;
pub use functions::{
    matrix_exp, matrix_log, matrix_pow, matrix_powi, matrix_sqrt, solve_sylvester,
};

mod refine;
pub use refine::{RefinedSolution, solve_refined};

#[cfg(feature = "complex")]
mod complex;
#[cfg(feature = "complex")]
pub use complex::{ComplexCholesky, ComplexQr, complex_cholesky, complex_qr};

#[cfg(feature = "complex")]
mod eigen;
#[cfg(all(feature = "complex", feature = "parallel"))]
pub use eigen::eigen_parallel;
#[cfg(feature = "complex")]
pub use eigen::{Eigen, eigen};

mod calculus;
pub use calculus::{
    matrix_cos, matrix_cosh, matrix_exp_frechet, matrix_frechet, matrix_log_frechet, matrix_sin,
    matrix_sin_cos, matrix_sinh, matrix_sinh_cosh, matrix_sqrt_frechet, matrix_tan, matrix_tanh,
};

#[cfg(feature = "complex")]
mod complex_svd;
#[cfg(feature = "complex")]
pub use complex_svd::{ComplexSvd, complex_singular_values, complex_svd};
#[cfg(feature = "complex")]
pub use svd_solve::complex::{
    complex_condition_number, complex_condition_number_with_rcond, complex_least_squares,
    complex_least_squares_matrix, complex_least_squares_with_rcond, complex_pseudoinverse,
    complex_pseudoinverse_with_rcond, complex_ridge_least_squares,
    complex_ridge_least_squares_matrix,
};

#[cfg(feature = "complex")]
mod complex_schur;
#[cfg(feature = "complex")]
pub use complex_schur::{ComplexSchur, complex_eigen, complex_eigenvalues, complex_schur};

#[cfg(feature = "complex")]
mod complex_functions;
#[cfg(feature = "complex")]
pub use complex_functions::{complex_matrix_exp, complex_matrix_log, complex_matrix_sqrt};

mod generalized;
pub use generalized::generalized_symmetric_eigen;

#[cfg(feature = "complex")]
mod hermitian;
#[cfg(feature = "complex")]
pub use hermitian::{
    HermitianEigen, complex_generalized_eigen, generalized_eigen, generalized_hermitian_eigen,
    hermitian_eigen,
};

#[cfg(feature = "complex")]
mod qz;
#[cfg(feature = "complex")]
pub use qz::{GeneralizedSchur, complex_generalized_schur, generalized_schur};
