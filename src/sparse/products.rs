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
    /// products contributing to one row, with a bounded index for nearby
    /// columns and sparse storage for the rest.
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
        matrix_rows(self.entries(), rhs, p, mode, |key, value| {
            result.entries.insert(key, value);
        })?;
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
        vector_rows(self.entries(), rhs, p, mode, |i, x| y[i] = x)?;
        Ok(y)
    }
}

fn matrix_rows<'a>(
    entries: impl Iterator<Item = (usize, usize, &'a Float)>,
    rhs: &SparseMatrix<Float>,
    p: u64,
    mode: RoundingMode,
    mut emit: impl FnMut((usize, usize), Float),
) -> Result<()> {
    let mut left = entries.peekable();
    // A bounded column-to-slot map avoids a tree lookup per product.
    // Reuse each slot's contribution buffers across successive rows.
    // For very wide matrices index only the columns seen in this row.
    let width = rhs.cols.min(rhs.nnz().saturating_mul(2)).min(1 << 14);
    let mut slots = alloc::vec![usize::MAX; width];
    let mut distant = BTreeMap::new();
    let mut columns = Vec::new();
    let mut terms = Vec::new();
    while let Some(&(i, _, _)) = left.peek() {
        while let Some((_, k, a)) = left.next_if(|&(row, _, _)| row == i) {
            for (j, b) in rhs.row(k) {
                let slot = if let Some(s) = slots.get_mut(j) {
                    s
                } else {
                    distant.entry(j).or_insert(usize::MAX)
                };
                if *slot == usize::MAX {
                    *slot = columns.len();
                    columns.push((j, *slot));
                    if *slot == terms.len() {
                        terms.push((Vec::new(), Vec::new()));
                    }
                }
                let (xs, ys) = &mut terms[*slot];
                xs.push(a);
                ys.push(b);
            }
        }
        // Emit in lexicographic order, including the first rounding error.
        columns.sort_unstable();
        for (j, slot) in columns.drain(..) {
            if let Some(x) = slots.get_mut(j) {
                *x = usize::MAX;
            }
            let (xs, ys) = &mut terms[slot];
            let value = Float::reduce(xs, Some(ys), p, mode, true)?.0;
            if !value.is_zero() {
                emit((i, j), value);
            }
            // A single long dot can occur at a different slot on
            // every row. Bound retained capacity per slot.
            if xs.len() > 64 {
                *xs = Vec::new();
                *ys = Vec::new();
            } else {
                xs.clear();
                ys.clear();
            }
        }
        distant.clear();
    }
    Ok(())
}

fn vector_rows<'a>(
    entries: impl Iterator<Item = (usize, usize, &'a Float)>,
    rhs: &[Float],
    p: u64,
    mode: RoundingMode,
    mut emit: impl FnMut(usize, Float),
) -> Result<()> {
    let mut left = entries.peekable();
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    while let Some(&(i, _, _)) = left.peek() {
        xs.clear();
        ys.clear();
        while let Some((_, j, a)) = left.next_if(|&(row, _, _)| row == i) {
            xs.push(a);
            ys.push(&rhs[j]);
        }
        emit(i, Float::reduce(&xs, Some(&ys), p, mode, true)?.0);
    }
    Ok(())
}

#[cfg(feature = "parallel")]
impl SparseMatrix<Float> {
    // Split only between rows. Counting stored entries avoids visiting
    // potentially billions of empty rows on matrices with wide gaps.
    fn blocks(&self, min_entries: usize) -> Vec<usize> {
        let block = self
            .nnz()
            .div_ceil(crate::parallel::threads().saturating_mul(4))
            .max(min_entries);
        let mut bounds = alloc::vec![0];
        let mut previous = None;
        let mut count = 0;
        for &(i, _) in self.entries.keys() {
            if count >= block && previous != Some(i) {
                bounds.push(i);
                count = 0;
            }
            previous = Some(i);
            count += 1;
        }
        bounds.push(self.rows);
        bounds
    }
    fn block(&self, start: usize, end: usize) -> impl Iterator<Item = (usize, usize, &Float)> {
        self.entries
            .range((start, 0)..(end, 0))
            .map(|(&(i, j), v)| (i, j, v))
    }

    /// As [`Self::checked_mul`], evaluating independent bands of rows in
    /// parallel. The work is divided by stored left-hand entries. Each
    /// dot product retains its original order and rounds only once.
    pub fn checked_mul_parallel(&self, rhs: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        if crate::parallel::threads() == 1 || self.nnz() < 64 {
            return self.checked_mul(rhs, p, mode);
        }
        if self.cols != rhs.rows {
            return Err(Error::Domain);
        }
        validate(p, self.entries.values().chain(rhs.entries.values()))?;
        let bounds = self.blocks(32);
        let chunks = crate::parallel::map_indices(bounds.len() - 1, 1, |k| {
            let mut values = Vec::new();
            matrix_rows(
                self.block(bounds[k], bounds[k + 1]),
                rhs,
                p,
                mode,
                |key, x| values.push((key, x)),
            )?;
            Ok::<_, Error>(values)
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            rows: self.rows,
            cols: rhs.cols,
            entries: chunks.into_iter().flatten().collect(),
        })
    }

    /// As [`Self::checked_mul_vec`], evaluating disjoint rows in parallel.
    /// Empty rows still produce positive zeros at precision `p`.
    pub fn checked_mul_vec_parallel(
        &self,
        rhs: &[Float],
        p: u64,
        mode: RoundingMode,
    ) -> Result<Vec<Float>> {
        if crate::parallel::threads() == 1 || self.nnz() < 512 {
            return self.checked_mul_vec(rhs, p, mode);
        }
        if self.cols != rhs.len() {
            return Err(Error::Domain);
        }
        validate(p, self.entries.values().chain(rhs))?;
        let mut y = Vec::new();
        y.try_reserve_exact(self.rows)
            .map_err(|_| Error::ResourceLimit)?;
        let bounds = self.blocks(256);
        let chunks = crate::parallel::map_indices(bounds.len() - 1, 1, |k| {
            let mut values = Vec::new();
            vector_rows(
                self.block(bounds[k], bounds[k + 1]),
                rhs,
                p,
                mode,
                |i, x| values.push((i, x)),
            )?;
            Ok::<_, Error>(values)
        });
        for chunk in chunks {
            for (i, value) in chunk? {
                y.resize_with(i, || Float::zero(p));
                y.push(value);
            }
        }
        y.resize_with(self.rows, || Float::zero(p));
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

#[cfg(feature = "parallel")]
macro_rules! parallel_solve {
    ($factor:ty, $matrix:ident) => {
        impl $factor {
            /// Applies [`Self::solve`] to independent columns in parallel,
            /// sharing the sparse factors. Matches [`Self::solve_matrix`].
            pub fn solve_matrix_parallel(
                &self,
                rhs: &Matrix<Float>,
                precision: u64,
            ) -> Result<Matrix<Float>> {
                let factors = self.$matrix();
                if rhs.rows() != factors.rows() {
                    return Err(Error::Domain);
                }
                work(rhs.rows(), precision, rhs.as_slice().iter())?;
                crate::parallel::solve::columns(rhs, factors.nnz(), |column| {
                    self.solve(column, precision)
                })
            }
        }
    };
}
#[cfg(feature = "parallel")]
parallel_solve!(SparseLu, packed);
#[cfg(feature = "parallel")]
parallel_solve!(SparseCholesky, lower);
