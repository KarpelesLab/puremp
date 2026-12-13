//! Sparse symmetric factorizations in the original index order.

use super::{SparseMatrix, factor::work};
use crate::{Error, Float, Result, RoundingMode::Nearest};
use alloc::{collections::BTreeMap, vec, vec::Vec};

type M = SparseMatrix<Float>;

/// Lower triangular factor of a sparse positive definite matrix, or
/// of an incomplete Cholesky approximation to it.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseCholesky {
    lower: M,
}

/// Symmetric successive over-relaxation preconditioner.
#[derive(Clone, Debug, PartialEq)]
pub struct Ssor {
    lower: M,
    omega: Float,
}

pub(super) fn validate(a: &M) -> Result<()> {
    if a.rows() != a.cols()
        || a.nnz() < a.rows()
        || (0..a.rows()).any(|i| a.get(i, i).is_none_or(Float::is_sign_negative))
        || a.entries().any(|(i, j, v)| a.get(j, i) != Some(v))
    {
        return Err(Error::Domain);
    }
    Ok(())
}

/// Sparse Cholesky factorization without reordering. Computes a lower
/// triangular factor `L` with `A ≈ L Lᵀ` by sparse rank-one updates. Fill
/// can be quadratic in the matrix order. A narrow band stays narrow.
///
/// The input must be finite, square and exactly symmetric with positive
/// diagonal entries. This is a numerical positive definiteness test.
/// A nonpositive computed pivot gives [`Error::Domain`]. A positive pivot
/// too small to distinguish from rounding noise gives [`Error::NoConvergence`].
/// Precision and exponent limits follow [`super::sparse_lu`].
pub fn sparse_cholesky(a: &M, precision: u64) -> Result<SparseCholesky> {
    factor(a, precision, true)
}

/// Incomplete Cholesky preconditioner with zero fill, also known as IC(0).
/// Updates only positions stored in the input lower triangle. Even when
/// `A` is positive definite, dropping entries can produce a nonpositive
/// pivot and [`Error::NoConvergence`]. Input requirements otherwise follow
/// [`sparse_cholesky`].
///
/// ```
/// use puremp::{Float, SparseMatrix, RoundingMode::Nearest,
///     sparse::{ichol0, conjugate_gradient_preconditioned}};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let a = SparseMatrix::new(2, 2, [
///     (0,0,f(4.)), (0,1,f(2.)), (1,0,f(2.)), (1,1,f(5.)),
/// ]);
/// let m = ichol0(&a, 96)?;
/// let x = conjugate_gradient_preconditioned(&a, &[f(6.), f(7.)],
///     96, &f(1e-20), 1, |r,p| m.solve(r,p))?;
/// assert_eq!(x.solution, [f(1.), f(1.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn ichol0(a: &M, precision: u64) -> Result<SparseCholesky> {
    factor(a, precision, false)
}

fn factor(a: &M, p: u64, fill: bool) -> Result<SparseCholesky> {
    let n = a.rows();
    let w = work(n, p, a.entries.values())?;
    validate(a)?;
    let mut lower = M::zeros(n, n);
    let mut columns = vec![BTreeMap::new(); n];
    for (i, j, x) in a.entries() {
        if i >= j {
            columns[j].insert(i, x.round(w, Nearest));
        }
    }
    let zero = Float::zero(w);
    for k in 0..n {
        let mut column = core::mem::take(&mut columns[k]);
        let d = column.remove(&k).unwrap_or_else(|| zero.clone());
        if d.is_zero() || d.is_sign_negative() {
            return Err(if fill {
                Error::Domain
            } else {
                Error::NoConvergence
            });
        }
        // The downdates subtract nonnegative squares from the diagonal.
        // Compare the remaining pivot to its original magnitude.
        let original = a.get(k, k).unwrap();
        let loss = i128::from(original.exponent().unwrap()) + i128::from(original.precision())
            - i128::from(d.exponent().unwrap())
            - i128::from(w);
        if loss >= i128::from(w) - 8 {
            return Err(Error::NoConvergence);
        }
        let root = d.checked_sqrt(w, Nearest)?;
        lower.set(k, k, root.round(p, Nearest));
        let mut tail = Vec::with_capacity(column.len());
        for (i, x) in column {
            if !x.is_zero() {
                let v = x.checked_div(&root, w, Nearest)?;
                lower.set(i, k, v.round(p, Nearest));
                tail.push((i, v));
            }
        }
        for (index, (j, lj)) in tail.iter().enumerate() {
            let col = &mut columns[*j];
            let neg = lj.neg();
            for (i, li) in &tail[index..] {
                let x = col.get(i);
                if !fill && x.is_none() {
                    continue;
                }
                let y = neg.checked_fma(li, x.unwrap_or(&zero), w, Nearest)?;
                if fill && y.is_zero() {
                    col.remove(i);
                } else {
                    // IC(0) needs the original pattern even after exact cancellation.
                    col.insert(*i, y);
                }
            }
        }
    }
    Ok(SparseCholesky { lower })
}

// Apply L⁻ᵀ L⁻¹. In SSOR mode L is D + ω strict_lower(A) and a
// multiplication by ω(2−ω)D is inserted between the two solves.
fn substitute(
    lower: &M,
    omega: Option<&Float>,
    rhs: &[Float],
    precision: u64,
) -> Result<Vec<Float>> {
    let n = rhs.len();
    if n != lower.rows() {
        return Err(Error::Domain);
    }
    let w = work(
        n,
        precision,
        rhs.iter().chain(lower.entries.values()).chain(omega),
    )?;
    let off_diagonal = |x: &Float| match omega {
        Some(v) => x.checked_mul(v, w, Nearest).map(|z| z.neg()),
        None => Ok(x.neg()),
    };
    let mut x = rhs.to_vec();
    for i in 0..n {
        for (j, l) in lower.row(i).take_while(|(j, _)| *j < i) {
            x[i] = off_diagonal(l)?.checked_fma(&x[j], &x[i], w, Nearest)?;
        }
        x[i] = x[i].checked_div(lower.get(i, i).unwrap(), w, Nearest)?;
    }
    if let Some(omega) = omega {
        let scale = omega.checked_mul(&(Float::from_f64(2., w, Nearest) - omega), w, Nearest)?;
        for (i, v) in x.iter_mut().enumerate() {
            *v = v
                .checked_mul(lower.get(i, i).unwrap(), w, Nearest)?
                .checked_mul(&scale, w, Nearest)?;
        }
    }
    // Scatter to earlier rows so the transpose needs no separate storage.
    for i in (0..n).rev() {
        x[i] = x[i].checked_div(lower.get(i, i).unwrap(), w, Nearest)?;
        for (j, l) in lower.row(i).take_while(|(j, _)| *j < i) {
            x[j] = off_diagonal(l)?.checked_fma(&x[i], &x[j], w, Nearest)?;
        }
        x[i] = x[i].round(precision, Nearest);
    }
    Ok(x)
}

impl SparseCholesky {
    /// Lower triangular matrix with positive diagonal.
    pub fn lower(&self) -> &M {
        &self.lower
    }
    /// Solves `L Lᵀ x = rhs` with the stored factor. An incomplete factor
    /// applies the inverse of the approximation. Factor precision can
    /// limit result accuracy. A length mismatch gives [`Error::Domain`].
    pub fn solve(&self, rhs: &[Float], precision: u64) -> Result<Vec<Float>> {
        substitute(&self.lower, None, rhs, precision)
    }
}

impl Ssor {
    /// Constructs the SSOR preconditioner for `A = D + L + Lᵀ` with `D`
    /// diagonal and `L` strictly lower triangular. Stores only the lower
    /// triangle. Requires a finite, square, exactly symmetric matrix with
    /// positive diagonal and finite relaxation parameter `0 < omega < 2`.
    /// Invalid parameters yield [`Error::Domain`]. At `omega = 1` this is
    /// the symmetric Gauss–Seidel preconditioner.
    pub fn new(a: &M, omega: &Float) -> Result<Self> {
        work(a.rows(), 1, a.entries.values().chain([omega]))?;
        validate(a)?;
        if omega.is_zero() || omega.is_sign_negative() || omega >= &Float::from_f64(2., 2, Nearest)
        {
            return Err(Error::Domain);
        }
        let mut lower = M::zeros(a.rows(), a.cols());
        for (i, j, x) in a.entries() {
            if i >= j {
                lower.set(i, j, x.clone());
            }
        }
        Ok(Self {
            lower,
            omega: omega.clone(),
        })
    }
    /// Applies the inverse of `(D + ωL) D⁻¹ (D + ωLᵀ) / (ω(2−ω))`.
    /// Two sparse triangular solves use linear temporary vector storage.
    /// A length mismatch or nonfinite input yields [`Error::Domain`].
    pub fn solve(&self, rhs: &[Float], precision: u64) -> Result<Vec<Float>> {
        substitute(&self.lower, Some(&self.omega), rhs, precision)
    }
}
