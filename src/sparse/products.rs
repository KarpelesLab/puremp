//! Single-rounding sparse products and solves with multiple right-hand sides.
use super::{SparseCholesky, SparseLu, SparseMatrix, factor::work};
use crate::{Error, Float, Matrix, Result, RoundingMode};
use alloc::{collections::BTreeMap, vec::Vec};

fn validate<'a>(p: u64, mut values: impl Iterator<Item = &'a Float>) -> Result<()> {
    if p == 0 || values.any(|v| !v.is_finite()) {
        return Err(Error::Domain);
    }
    if p >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

impl SparseMatrix<Float> {
    /// Sparse matrix product with one rounding of each exact dot product.
    /// Works only on matching nonzeros. Scratch stores references to the
    /// products contributing to one row, independent of the declared width.
    /// Exact cancellation removes the entry.
    ///
    /// Incompatible shapes, nonfinite values or zero precision give
    /// [`Error::Domain`]. The output precision must be below 2³⁰ bits.
    /// The exponent limit applies only to the rounded entries.
    pub fn checked_mul(&self, rhs: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(Error::Domain);
        }
        validate(p, self.entries.values().chain(rhs.entries.values()))?;
        let mut result = Self::zeros(self.rows, rhs.cols);
        let mut left = self.entries().peekable();
        while let Some(&(i, _, _)) = left.peek() {
            let mut terms = BTreeMap::new();
            while let Some((_, k, a)) = left.next_if(|&(row, _, _)| row == i) {
                for (j, b) in rhs.row(k) {
                    let (xs, ys) = terms.entry(j).or_insert_with(|| (Vec::new(), Vec::new()));
                    xs.push(a);
                    ys.push(b);
                }
            }
            for (j, (xs, ys)) in terms {
                let value = Float::reduce(&xs, Some(&ys), p, mode, true)?.0;
                if !value.is_zero() {
                    result.entries.insert((i, j), value);
                }
            }
        }
        Ok(result)
    }

    /// Multiplies by a dense column vector. Rounds each sum of products
    /// once, ignoring implicit zeros. Empty rows give positive zeros.
    /// See [`Self::checked_mul`] for precision and finiteness requirements.
    pub fn checked_mul_vec(&self, rhs: &[Float], p: u64, mode: RoundingMode) -> Result<Vec<Float>> {
        if rhs.len() != self.cols {
            return Err(Error::Domain);
        }
        validate(p, self.entries.values().chain(rhs))?;
        let mut y = Vec::new();
        y.try_reserve_exact(self.rows)
            .map_err(|_| Error::ResourceLimit)?;
        y.resize_with(self.rows, || Float::zero(p));
        let mut left = self.entries().peekable();
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        while let Some(&(i, _, _)) = left.peek() {
            xs.clear();
            ys.clear();
            while let Some((_, j, a)) = left.next_if(|&(row, _, _)| row == i) {
                xs.push(a);
                ys.push(&rhs[j]);
            }
            y[i] = Float::reduce(&xs, Some(&ys), p, mode, true)?.0;
        }
        Ok(y)
    }
}

fn solve_columns(
    n: usize,
    rhs: &Matrix<Float>,
    p: u64,
    solve: impl Fn(&[Float]) -> Result<Vec<Float>>,
) -> Result<Matrix<Float>> {
    if rhs.rows() != n {
        return Err(Error::Domain);
    }
    work(n, p, rhs.as_slice().iter())?;
    if rhs.as_slice().is_empty() {
        return Ok(Matrix::new(n, rhs.cols(), Vec::new()));
    }
    let mut out = Matrix::filled(Float::zero(p), n, rhs.cols());
    let mut column = Vec::with_capacity(n);
    for j in 0..rhs.cols() {
        column.clear();
        column.extend((0..n).map(|i| rhs.get(i, j).clone()));
        for (i, x) in solve(&column)?.into_iter().enumerate() {
            out.set(i, j, x);
        }
    }
    Ok(out)
}

impl SparseLu {
    /// Solves for all columns of a dense right-hand side with one stored
    /// factorization. See [`Self::solve`] for incomplete factors and precision.
    pub fn solve_matrix(&self, rhs: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
        solve_columns(self.packed().rows(), rhs, precision, |b| {
            self.solve(b, precision)
        })
    }
}

impl SparseCholesky {
    /// Solves for all columns of a dense right-hand side with one stored
    /// factorization. See [`Self::solve`] for incomplete factors and precision.
    pub fn solve_matrix(&self, rhs: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
        solve_columns(self.lower().rows(), rhs, precision, |b| {
            self.solve(b, precision)
        })
    }
}
