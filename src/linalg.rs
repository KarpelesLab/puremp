//! Dense matrix factorizations at arbitrary binary precision.
//!
//! * [`lu`] and [`cholesky`] factor square matrices for repeated solves.
//! * [`tridiagonal_lu`] factors three bands in linear work and storage.
//! * [`inverse`] computes a real square inverse with guarded pivoted LU.
//! * [`solve_refined`] verifies residual and forward error bounds after refinement.
//! * [`qr`] computes a thin Householder QR factorization.
//! * [`svd`] computes a thin singular value decomposition by one-sided Jacobi
//!   rotations.
//! * [`schur`] reduces a general square matrix to real Schur form.
//! * With `complex`, `eigen` returns complex right eigenvectors of a real matrix.
//!   For complex input use `complex_qr`, `complex_cholesky`, `complex_svd`,
//!   `complex_schur`, `complex_eigenvalues` and `complex_eigen`.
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

fn working_precision(a: &Matrix<Float>, precision: u64) -> Result<u64> {
    if precision == 0 || a.as_slice().iter().any(|x| !x.is_finite()) {
        return Err(Error::Domain);
    }
    let dim_bits = u64::from(usize::BITS - a.rows().max(a.cols()).leading_zeros());
    let w = precision
        .checked_add(32 + dim_bits)
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    if a.as_slice().iter().any(extreme_exponent) {
        return Err(Error::Overflow);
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
        a.as_slice().iter().map(|v| v.round(p, Nearest)).collect(),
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

// Divide contiguous rows (or transposed columns) between workers.
// Keep errors in row order. One small trailing block runs locally.
fn update_blocks<const PAR: bool>(
    data: &mut [Float],
    width: usize,
    cost: RowCost,
    grain: usize,
    run: impl Fn(usize, &mut [Float]) -> Result<()> + Sync,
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

// Two independent workspaces keep the full products and the narrower
// sums at their respective capacities. Each update has exactly the
// same two rounding points as the original multiply then add.
struct ReflectorWork {
    mul: crate::FloatScratch,
    add: crate::FloatScratch,
    product: Float,
    value: Float,
}
impl ReflectorWork {
    fn new(w: u64) -> Self {
        Self {
            mul: crate::FloatScratch::new(),
            add: crate::FloatScratch::new(),
            product: Float::zero(w),
            value: Float::zero(w),
        }
    }
    fn apply(&mut self, column: &mut [Float], v: &[Float]) -> Result<()> {
        if v.is_empty() {
            return Ok(());
        }
        let mut scale = Float::zero(self.value.precision());
        for (x, y) in v.iter().zip(column.iter()) {
            self.mul.mul_into(&mut self.product, x, y, Nearest)?;
            self.add
                .add_into(&mut self.value, &scale, &self.product, Nearest)?;
            core::mem::swap(&mut scale, &mut self.value);
        }
        scale.checked_ldexp_assign(1)?;
        for (x, y) in v.iter().zip(column) {
            self.mul.mul_into(&mut self.product, x, &scale, Nearest)?;
            self.add
                .sub_into(&mut self.value, y, &self.product, Nearest)?;
            core::mem::swap(y, &mut self.value);
        }
        Ok(())
    }
}

/// Factors `a ≈ Q R` using Householder reflections without pivoting.
/// Works for rectangular and rank-deficient matrices. The diagonal of
/// `R` may contain either sign. The algorithm requires
/// `O(m n min(m,n))` arithmetic operations and `O(m n)` space.
pub fn qr(a: &Matrix<Float>, precision: u64) -> Result<Qr> {
    qr_impl::<false>(a, precision)
}

/// As [`qr`], distributing independent columns between workers.
/// Each column sees the same sequence of Householder reflections.
#[cfg(feature = "parallel")]
pub fn qr_parallel(a: &Matrix<Float>, precision: u64) -> Result<Qr> {
    qr_impl::<true>(a, precision)
}

fn qr_impl<const PAR: bool>(a: &Matrix<Float>, precision: u64) -> Result<Qr> {
    let w = working_precision(a, precision)?;
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    if k == 0 {
        return Ok(Qr {
            q: Matrix::new(m, k, Vec::new()),
            r: Matrix::new(k, n, Vec::new()),
        });
    }
    // Store the trailing columns contiguously, including for tall inputs.
    let mut r = Vec::with_capacity(a.as_slice().len());
    for j in 0..n {
        r.extend(
            a.as_slice()[j..]
                .iter()
                .step_by(n)
                .map(|x| x.round(w, Nearest)),
        );
    }
    let mut reflectors = Vec::with_capacity(k);
    for col in 0..k {
        let (head, tail) = r.split_at_mut((col + 1) * m);
        let mut v = head[col * m + col..].to_vec();
        let length = norm(v.iter(), w);
        if length.is_zero() {
            reflectors.push(Vec::new());
            continue;
        }
        // Choose the sign that avoids cancellation in the leading entry.
        let alpha = if v[0].is_sign_negative() {
            length
        } else {
            -length
        };
        v[0] = &v[0] - &alpha;
        let scale = one(w) / norm(v.iter(), w);
        for x in &mut v {
            *x = &*x * &scale;
        }
        update_blocks::<PAR>(tail, m, RowCost::Uniform(m - col), 768, |_, block| {
            let mut work = ReflectorWork::new(w);
            for column in block.chunks_exact_mut(m) {
                work.apply(&mut column[col..], &v)?;
            }
            Ok(())
        })?;
        head[col * m + col] = alpha;
        head[col * m + col + 1..col * m + k].fill(Float::zero(w));
        reflectors.push(v);
    }

    // Each column of Q can apply its complete chain independently,
    // avoiding a worker launch per reflector in the reverse pass.
    let mut q = alloc::vec![Float::zero(w); m*k];
    update_blocks::<PAR>(
        &mut q,
        m,
        RowCost::Increasing(m * k),
        1024,
        |start, block| {
            let mut work = ReflectorWork::new(w);
            for (j, column) in (start..).zip(block.chunks_exact_mut(m)) {
                column[j] = one(w);
                for i in (0..=j).rev() {
                    work.apply(&mut column[i..], &reflectors[i])?;
                }
            }
            Ok(())
        },
    )?;
    let unpack = |mut columns: Vec<Float>, rows, cols| -> Result<Matrix<Float>> {
        let mut output = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for column in columns.chunks_exact_mut(m) {
                let mut entry = core::mem::replace(&mut column[i], Float::zero(precision));
                entry.round_assign(precision, Nearest)?;
                output.push(entry);
            }
        }
        Ok(Matrix::new(rows, cols, output))
    };
    Ok(Qr {
        q: unpack(q, m, k)?,
        r: unpack(r, k, n)?,
    })
}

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

    // Exactly dependent columns can leave tiny parallel residuals that
    // never pass a relative orthogonality test. Deflate only when every
    // component cancels into the guard bits relative to its own old value.
    // A small but independent component must survive, even if its entire
    // column is tiny relative to the matrix norm.
    fn svd_columns(
        &mut self,
        a: &mut Matrix<Float>,
        i: usize,
        j: usize,
        p: u64,
        rot: &Rotation,
    ) -> Result<()> {
        let canceled = |new: &Float, old: Option<i64>| {
            new.is_zero()
                || old
                    .zip(new.exponent())
                    .is_some_and(|(a, b)| a.saturating_sub(b) > p as i64 + 24)
        };
        let (mut drop_i, mut drop_j) = (true, true);
        let n = a.cols();
        for row in a.as_mut_slice().chunks_exact_mut(n) {
            let (x, y) = (row[i].exponent(), row[j].exponent());
            self.apply(row, i, j, rot)?;
            drop_i = drop_i && canceled(&row[i], x);
            drop_j = drop_j && canceled(&row[j], y);
        }
        for (col, drop) in [(i, drop_i), (j, drop_j)] {
            if drop {
                for row in 0..a.rows() {
                    a.set(row, col, Float::zero(rot.cos.precision()));
                }
            }
        }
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
    update_blocks::<PAR>(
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

fn dot(a: &Matrix<Float>, i: usize, j: usize, w: u64) -> Float {
    (0..a.rows()).fold(Float::zero(w), |s, k| s + a.get(k, i) * a.get(k, j))
}

// A zero singular value leaves the left vector undetermined. Choose the
// coordinate axis with the largest projection onto the orthogonal complement,
// then project twice to remove roundoff along previous columns.
fn complete_column(u: &mut Matrix<Float>, j: usize, w: u64) -> Result<()> {
    let mut axis = 0;
    let mut best = one(w);
    for row in 0..u.rows() {
        let used = (0..j).fold(Float::zero(w), |s, k| s + u.get(row, k) * u.get(row, k));
        if used < best {
            axis = row;
            best = used;
            if best.is_zero() {
                break;
            }
        }
    }
    u.set(axis, j, one(w));
    for _ in 0..2 {
        for k in 0..j {
            let proj = dot(u, k, j, w);
            if !proj.is_zero() {
                for row in 0..u.rows() {
                    let x = u.get(row, j) - &(&proj * u.get(row, k));
                    u.set(row, j, x);
                }
            }
        }
    }
    let length = dot(u, j, j, w).sqrt(w, Nearest);
    if length.is_zero() {
        return Err(Error::NoConvergence);
    }
    for row in 0..u.rows() {
        u.set(row, j, u.get(row, j) / &length);
    }
    Ok(())
}

/// Computes `a ≈ U diag(singular_values) Vᵀ` by cyclic one-sided Jacobi
/// rotations. For a wide matrix the algorithm operates on the transpose.
/// Each sweep costs `O(m n min(m,n))` arithmetic operations.
///
/// Convergence requires the absolute inner product of each pair of columns
/// to be at most the product of their norms times a relative tolerance
/// no larger than `2^(-precision-8)`. Returns [`Error::NoConvergence`] if
/// `max_sweeps` does not suffice or a null space basis cannot be completed.
/// A rotated column is treated as zero if each component vanishes or
/// loses more than `precision + 24` binary orders of magnitude through
/// cancellation relative to its own previous value. There is no global
/// cutoff for small singular values. An exact rank deficiency may still
/// appear numerically as very small positive values.
pub fn svd(a: &Matrix<Float>, precision: u64, max_sweeps: usize) -> Result<Svd> {
    svd_impl::<false>(a, precision, max_sweeps)
}

/// As [`svd`], parallelizing the accumulation of the orthogonal factor
/// while preserving the serial convergence test and rotation order.
#[cfg(feature = "parallel")]
pub fn svd_parallel(a: &Matrix<Float>, precision: u64, max_sweeps: usize) -> Result<Svd> {
    svd_impl::<true>(a, precision, max_sweeps)
}

fn svd_impl<const PAR: bool>(a: &Matrix<Float>, precision: u64, max_sweeps: usize) -> Result<Svd> {
    let w = working_precision(a, precision)?;
    // An empty matrix may have an arbitrarily large other dimension.
    // Form the thin factors directly, without iterating over empty rows.
    if a.as_slice().is_empty() {
        return Ok(Svd {
            u: Matrix::new(a.rows(), 0, Vec::new()),
            singular_values: Vec::new(),
            vt: Matrix::new(0, a.cols(), Vec::new()),
        });
    }
    let transpose = a.rows() < a.cols();
    let mut b = if transpose {
        rounded(&a.transpose(), w)
    } else {
        rounded(a, w)
    };
    let (m, n) = (b.rows(), b.cols());
    let mut v = Matrix::identity_like(&one(w), n);
    let eps = tolerance(w);
    let mut work = RotationWork::new(w);
    sweeps::<PAR>(&mut v, max_sweeps, |i, j, rotate| {
        let c = dot(&b, i, j, w);
        if c.is_zero() {
            return Ok(None);
        }
        let ai = dot(&b, i, i, w);
        let bj = dot(&b, j, j, w);
        if c.abs() <= &eps * &(&ai * &bj).sqrt(w, Nearest) {
            return Ok(None);
        }
        if !rotate {
            return Err(Error::NoConvergence);
        }
        let rot = Rotation::new(&ai, &bj, &c);
        work.svd_columns(&mut b, i, j, precision, &rot)?;
        Ok(Some(rot))
    })?;

    let mut norms: Vec<_> = (0..n)
        .map(|j| (j, dot(&b, j, j, w).sqrt(w, Nearest)))
        .collect();
    norms.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
    let mut u = Matrix::filled(Float::zero(w), m, n);
    let mut vt = Vec::with_capacity(n * n);
    let mut singular_values = Vec::with_capacity(n);
    for (col, (j, s)) in norms.into_iter().enumerate() {
        if s.is_zero() {
            complete_column(&mut u, col, w)?;
        } else {
            for row in 0..m {
                u.set(row, col, b.get(row, j) / &s);
            }
        }
        singular_values.push(s.round(precision, Nearest));
        vt.extend((0..n).map(|k| v.get(k, j).round(precision, Nearest)));
    }
    let u = rounded(&u, precision);
    let vt = Matrix::new(n, n, vt);
    if transpose {
        Ok(Svd {
            u: vt.transpose(),
            singular_values,
            vt: u.transpose(),
        })
    } else {
        Ok(Svd {
            u,
            singular_values,
            vt,
        })
    }
}

// Perform the inverse calculations at a higher precision than the final
// result. A second set of guards is used inside the Jacobi sweeps.
fn truncated_svd(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
    rcond: Option<&Float>,
) -> Result<(Svd, usize, u64)> {
    let w = working_precision(a, precision)?;
    let relative = if let Some(r) = rcond {
        if !r.is_finite() || (r.is_sign_negative() && !r.is_zero()) || r > &one(w) {
            return Err(Error::Domain);
        }
        if extreme_exponent(r) {
            return Err(Error::Overflow);
        }
        r.round(w, Nearest)
    } else {
        Float::from_int_exp(&Int::ONE, -(precision as i64), w, Nearest)
    };
    let factors = svd(a, w, max_sweeps)?;
    let rank = match factors.singular_values.first() {
        None => 0,
        Some(largest) => {
            let cutoff = largest * &relative;
            factors.singular_values.partition_point(|s| s > &cutoff)
        }
    };
    Ok((factors, rank, w))
}

// Neumaier compensation preserves small terms in projections such as
// [1,1,1]·[2^k,1,-2^k]. Only accumulate a residual for inexact additions.
fn projection(terms: impl Iterator<Item = Float>, w: u64) -> Float {
    let mut sum = Float::zero(w);
    let mut low = Float::zero(w);
    for x in terms {
        let (next, rounding) = sum.add_ternary(&x, w, Nearest);
        if !rounding.is_eq() {
            let residual = if sum.cmp_abs(&x).is_some_and(|v| v.is_ge()) {
                (&sum - &next) + x
            } else {
                (&x - &next) + sum
            };
            low = low + residual;
        }
        sum = next;
    }
    sum + low
}

/// Returns the minimum Euclidean norm solution minimizing `‖A x − b‖₂`
/// for the numerical rank of `A`. Handles rectangular and rank-deficient
/// matrices without forming the normal equations. The relative singular
/// value cutoff is `2^(-precision)`. See [`least_squares_with_rcond`] for
/// a custom threshold. Returns [`Error::Domain`] for a length mismatch or
/// nonfinite data. The other errors are those of [`svd`].
///
/// ```
/// use puremp::{Float, Int, Matrix, RoundingMode::Nearest, linalg::least_squares};
/// let f = |x: i64| Float::from_int(&Int::from(x),100,Nearest);
/// let a = Matrix::new(1,2,vec![f(1),f(1)]);
/// assert_eq!(least_squares(&a,&[f(6)],100,16)?, [f(3),f(3)]);
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn least_squares(
    a: &Matrix<Float>,
    b: &[Float],
    precision: u64,
    max_sweeps: usize,
) -> Result<Vec<Float>> {
    solve(a, b, precision, max_sweeps, None)
}

/// As [`least_squares`], with a specified relative cutoff. Singular values
/// at most `rcond * σ_max` are treated as zero. The finite cutoff must be
/// in `[0,1]`. Zero retains every computed positive singular value, including
/// any roundoff residuals from exact dependencies.
pub fn least_squares_with_rcond(
    a: &Matrix<Float>,
    b: &[Float],
    precision: u64,
    max_sweeps: usize,
    rcond: &Float,
) -> Result<Vec<Float>> {
    solve(a, b, precision, max_sweeps, Some(rcond))
}

fn solve(
    a: &Matrix<Float>,
    b: &[Float],
    precision: u64,
    max_sweeps: usize,
    rcond: Option<&Float>,
) -> Result<Vec<Float>> {
    if b.len() != a.rows() || b.iter().any(|x| !x.is_finite()) {
        return Err(Error::Domain);
    }
    if b.iter().any(extreme_exponent) {
        return Err(Error::Overflow);
    }
    let (f, rank, w) = truncated_svd(a, precision, max_sweeps, rcond)?;
    // Project onto each retained left singular vector before scaling.
    // This needs only O(k + n) space beyond the thin factors.
    let mut weights = Vec::with_capacity(rank);
    for k in 0..rank {
        let dot = projection(
            b.iter()
                .enumerate()
                .map(|(row, y)| f.u.get(row, k).mul(y, w, Nearest)),
            w,
        );
        weights.push(&dot / &f.singular_values[k]);
    }
    let mut solution = Vec::new();
    solution
        .try_reserve_exact(a.cols())
        .map_err(|_| Error::ResourceLimit)?;
    for col in 0..a.cols() {
        let sum = projection(
            weights
                .iter()
                .enumerate()
                .map(|(k, x)| x * f.vt.get(k, col)),
            w,
        );
        solution.push(sum.round(precision, Nearest));
    }
    Ok(solution)
}

/// Moore–Penrose pseudoinverse of the numerical rank approximation of `a`.
/// Returns an `n × m` matrix for an `m × n` input. Uses the same relative
/// cutoff `2^(-precision)` and convergence budget as [`least_squares`].
/// Calling [`least_squares`] directly saves the cost of forming this matrix.
pub fn pseudoinverse(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
) -> Result<Matrix<Float>> {
    pinv(a, precision, max_sweeps, None)
}

/// As [`pseudoinverse`], with the relative singular value threshold described
/// in [`least_squares_with_rcond`].
pub fn pseudoinverse_with_rcond(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
    rcond: &Float,
) -> Result<Matrix<Float>> {
    pinv(a, precision, max_sweeps, Some(rcond))
}

fn pinv(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
    rcond: Option<&Float>,
) -> Result<Matrix<Float>> {
    let (mut f, rank, w) = truncated_svd(a, precision, max_sweeps, rcond)?;
    if rank == 0 {
        return Ok(Matrix::filled(Float::zero(precision), a.cols(), a.rows()));
    }
    // Scale Vᵀ in place and contract only retained columns of U.
    for k in 0..rank {
        let reciprocal = &one(w) / &f.singular_values[k];
        for row in 0..a.cols() {
            f.vt.set(k, row, f.vt.get(k, row) * &reciprocal);
        }
    }
    let mut data = Vec::with_capacity(a.as_slice().len());
    for row in 0..a.cols() {
        for col in 0..a.rows() {
            let sum = projection((0..rank).map(|k| f.vt.get(k, row) * f.u.get(col, k)), w);
            data.push(sum.round(precision, Nearest));
        }
    }
    Ok(Matrix::new(a.cols(), a.rows(), data))
}

/// Spectral (2-norm) condition number `σ_max / σ_min`. Returns positive
/// infinity when the numerical rank is below `min(rows, cols)`, using
/// the same relative cutoff as [`least_squares`]. Empty matrices return
/// [`Error::Domain`]. Other errors are those of [`svd`].
pub fn condition_number(a: &Matrix<Float>, precision: u64, max_sweeps: usize) -> Result<Float> {
    condition(a, precision, max_sweeps, None)
}

/// As [`condition_number`], with the relative threshold described in
/// [`least_squares_with_rcond`]. Use a zero cutoff to distinguish a very
/// small positive singular value from an exactly zero one.
pub fn condition_number_with_rcond(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
    rcond: &Float,
) -> Result<Float> {
    condition(a, precision, max_sweeps, Some(rcond))
}

fn condition(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
    rcond: Option<&Float>,
) -> Result<Float> {
    if a.as_slice().is_empty() {
        return Err(Error::Domain);
    }
    let (f, rank, _) = truncated_svd(a, precision, max_sweeps, rcond)?;
    if rank < f.singular_values.len() {
        return Ok(Float::infinity(precision));
    }
    f.singular_values[0].checked_div(&f.singular_values[rank - 1], precision, Nearest)
}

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
pub use complex_svd::{ComplexSvd, complex_svd};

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
