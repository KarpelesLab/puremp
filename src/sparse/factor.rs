//! Sparse triangular and diagonal solves for arbitrary-precision systems.

use super::SparseMatrix;
use crate::{Error, Float, Result, RoundingMode::Nearest};
use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec,
    vec::Vec,
};

/// Packed sparse factors with `P A ≈ L U`. Obtained from [`sparse_lu`] or
/// [`ilu0`]. The latter is an approximate factorization for preconditioning.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseLu {
    factors: SparseMatrix<Float>,
    permutation: Vec<usize>,
}

/// Diagonal (Jacobi) preconditioner for a square matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Jacobi {
    diagonal: Vec<Float>,
}

pub(super) fn work<'a>(
    n: usize,
    precision: u64,
    values: impl Iterator<Item = &'a Float>,
) -> Result<u64> {
    if precision == 0 {
        return Err(Error::Domain);
    }
    let mut p = precision;
    for v in values {
        if !v.is_finite() {
            return Err(Error::Domain);
        }
        if v.exponent().is_some_and(|e| e.unsigned_abs() >= 1 << 58) {
            return Err(Error::Overflow);
        }
        p = p.max(v.precision());
    }
    let w = p
        .checked_add(32 + u64::from(usize::BITS - n.leading_zeros()))
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

impl Jacobi {
    /// Copies the diagonal. A missing diagonal entry, nonfinite value or
    /// nonsquare input yields [`Error::Domain`].
    pub fn new(a: &SparseMatrix<Float>) -> Result<Self> {
        if a.rows() != a.cols() || a.nnz() < a.rows() {
            return Err(Error::Domain);
        }
        work(a.rows(), 1, a.entries.values())?;
        let diagonal = (0..a.rows())
            .map(|i| a.get(i, i).cloned().ok_or(Error::Domain))
            .collect::<Result<_>>()?;
        Ok(Self { diagonal })
    }

    /// Applies the inverse diagonal. Uses one rounded division per entry.
    pub fn solve(&self, rhs: &[Float], precision: u64) -> Result<Vec<Float>> {
        if rhs.len() != self.diagonal.len() {
            return Err(Error::Domain);
        }
        work(rhs.len(), precision, rhs.iter())?;
        rhs.iter()
            .zip(&self.diagonal)
            .map(|(x, d)| x.checked_div(d, precision, Nearest))
            .collect()
    }
}

/// Sparse LU decomposition with partial row pivoting. The active rows of
/// each column are indexed to avoid scanning the full matrix. Memory grows
/// with the actual fill, which can be quadratic for an unfavorable ordering.
/// Factorization and solves are numerical. A near-singular matrix can lose
/// accuracy, so check residuals against the original equations.
///
/// Requires `sparse` and `float`. Nonfinite values, nonsquare shapes and
/// zero precision yield [`Error::Domain`]. A missing or zero computed
/// pivot, or a pivot below the rounding noise of its original column,
/// yields [`Error::NoConvergence`]. Input exponent magnitudes must
/// be below `2^58`, and working precision including guards below `2^30`.
pub fn sparse_lu(a: &SparseMatrix<Float>, precision: u64) -> Result<SparseLu> {
    factor(a, precision, true)
}

/// Incomplete LU with zero fill and no pivoting. Updates only positions
/// stored in the original matrix. Suitable as a reusable preconditioner
/// with `gmres_preconditioned`. A zero pivot can occur for a nonsingular
/// matrix. Errors and precision requirements follow [`sparse_lu`].
pub fn ilu0(a: &SparseMatrix<Float>, precision: u64) -> Result<SparseLu> {
    factor(a, precision, false)
}

fn factor(a: &SparseMatrix<Float>, p: u64, fill: bool) -> Result<SparseLu> {
    let n = a.rows();
    if n != a.cols() {
        return Err(Error::Domain);
    }
    let w = work(n, p, a.entries.values())?;
    if a.nnz() < n {
        return Err(Error::NoConvergence);
    }
    let mut scale = vec![i128::MIN; n];
    let mut rows = vec![BTreeMap::new(); n];
    let mut active = vec![BTreeSet::new(); n];
    for (i, j, x) in a.entries() {
        let entry = x.round(w, Nearest);
        scale[j] = scale[j].max(i128::from(entry.exponent().ok_or(Error::Domain)?));
        rows[i].insert(j, entry);
        active[j].insert(i);
    }
    // Row identifiers stay fixed in the column index. Only the order and
    // its inverse change when a pivot is selected.
    let mut order: Vec<_> = (0..n).collect();
    let mut position = order.clone();
    let zero = Float::zero(w);
    for k in 0..n {
        let mut pivot = order[k];
        if fill {
            pivot = active[k]
                .iter()
                .copied()
                .max_by(|&i, &j| rows[i][&k].abs().partial_cmp(&rows[j][&k].abs()).unwrap())
                .ok_or(Error::NoConvergence)?;
            let old = order[k];
            order.swap(k, position[pivot]);
            position.swap(pivot, old);
        }
        let diag = rows[pivot]
            .get(&k)
            .filter(|d| !d.is_zero())
            .ok_or(Error::NoConvergence)?
            .clone();
        // A rounded multiplier (for example 1/3) can leave a tiny nonzero
        // residual for dependent rows. Avoid using a pivot so small that
        // even its sign is unresolved at working precision.
        if i128::from(diag.exponent().ok_or(Error::NoConvergence)?) + i128::from(w) - 8 <= scale[k]
        {
            return Err(Error::NoConvergence);
        }
        for (&j, _) in rows[pivot].range(k..) {
            active[j].remove(&pivot);
        }
        for i in core::mem::take(&mut active[k]) {
            let [row, upper] = rows.get_disjoint_mut([i, pivot]).unwrap();
            let l = row[&k].checked_div(&diag, w, Nearest)?;
            if l.is_zero() {
                continue;
            }
            let multiplier = l.neg();
            row.insert(k, l);
            for (&j, v) in upper.range(k + 1..) {
                let old = row.get(&j);
                if !fill && old.is_none() {
                    continue;
                }
                let new = multiplier.checked_fma(v, old.unwrap_or(&zero), w, Nearest)?;
                // Preserve a symbolic zero in ILU(0) so a later update
                // can refill an original entry after cancellation.
                if fill && new.is_zero() {
                    row.remove(&j);
                    active[j].remove(&i);
                } else {
                    if old.is_none() {
                        active[j].insert(i);
                    }
                    row.insert(j, new);
                }
            }
        }
    }
    let mut factors = SparseMatrix::zeros(n, n);
    for (k, &i) in order.iter().enumerate() {
        for (j, x) in core::mem::take(&mut rows[i]) {
            factors.set(k, j, x.round(p, Nearest));
        }
    }
    Ok(SparseLu {
        factors,
        permutation: order,
    })
}

impl SparseLu {
    /// Strict lower entries are `L` with implicit unit diagonal. The
    /// diagonal and all upper entries are `U`.
    pub fn packed(&self) -> &SparseMatrix<Float> {
        &self.factors
    }

    /// Row `i` of `P A` is row `permutation()[i]` of the input.
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }

    /// Applies `U⁻¹ L⁻¹ P` to a right-hand side of matching length.
    /// Incomplete factors solve the approximate system. Reusing low
    /// precision factors limits the attainable accuracy even if the
    /// requested solve precision is higher.
    pub fn solve(&self, rhs: &[Float], precision: u64) -> Result<Vec<Float>> {
        let n = rhs.len();
        if n != self.permutation.len() {
            return Err(Error::Domain);
        }
        let w = work(
            n,
            precision,
            rhs.iter().chain(self.factors.entries.values()),
        )?;
        let mut y: Vec<_> = self
            .permutation
            .iter()
            .map(|&i| rhs[i].round(w, Nearest))
            .collect();
        for i in 0..n {
            for (j, v) in self.factors.row(i).take_while(|(j, _)| *j < i) {
                y[i] = v.neg().checked_fma(&y[j], &y[i], w, Nearest)?;
            }
        }
        for i in (0..n).rev() {
            for (j, v) in self.factors.row(i).filter(|(j, _)| *j > i) {
                y[i] = v.neg().checked_fma(&y[j], &y[i], w, Nearest)?;
            }
            let diag = self.factors.get(i, i).ok_or(Error::NoConvergence)?;
            y[i] = y[i].checked_div(diag, w, Nearest)?;
        }
        Ok(y.iter().map(|v| v.round(precision, Nearest)).collect())
    }
}
