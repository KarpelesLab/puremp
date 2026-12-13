//! Sparse matrices and univariate polynomials over a [`Ring`].
//!
//! Only nonzero entries are stored. Constructors sum repeated coordinates,
//! including cancellations. Storage is proportional to the number of nonzero
//! entries, even for a matrix with billions of empty rows.
//!
//! With `float`, use `lsqr` or `lsmr` for rectangular least squares and
//! `sparse_solve_refined` for sparse LU with a verified residual bound.
//! `checked_mul` and `checked_mul_vec` round each sparse dot product once.
//! `SparseRefiner` reuses a factorization for repeated refined solves.
//! Solving requires dense vectors and a factorization can add fill.
//!
//! ```
//! use puremp::{Int, SparseMatrix, SparsePoly};
//! let a = SparseMatrix::new(2, 3, [(0, 2, Int::from(4)), (1, 0, Int::ONE)]);
//! assert_eq!(a.mul_vec(&[Int::ONE, Int::ZERO, Int::from(3)]), [Int::from(12), Int::ONE]);
//!
//! let f = SparsePoly::new([(0, Int::ONE), (1_000_000, Int::MINUS_ONE)]);
//! assert_eq!(f.eval(&Int::ONE), Int::ZERO);
//! assert_eq!(f.mul(&f).nnz(), 3);
//! ```

use alloc::collections::{BTreeMap, btree_map::Entry};
use alloc::vec::Vec;

use crate::{Field, Matrix, Poly, Ring};

/// Add a contribution to an entry, maintaining the nonzero invariant.
pub(crate) fn accumulate<K: Ord, T: Ring>(map: &mut BTreeMap<K, T>, key: K, value: T) {
    if value.is_zero() {
        return;
    }
    match map.entry(key) {
        Entry::Vacant(e) => {
            e.insert(value);
        }
        Entry::Occupied(mut e) => {
            let sum = e.get().clone() + value;
            if sum.is_zero() {
                e.remove();
            } else {
                e.insert(sum);
            }
        }
    }
}

pub(crate) fn combine<K: Ord + Clone, T: Ring>(
    a: &BTreeMap<K, T>,
    b: &BTreeMap<K, T>,
    subtract: bool,
) -> BTreeMap<K, T> {
    let mut out = a.clone();
    for (key, value) in b {
        let term = if subtract {
            -value.clone()
        } else {
            value.clone()
        };
        accumulate(&mut out, key.clone(), term);
    }
    out
}

/// A sparse matrix indexed by (row, column) in a balanced tree.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SparseMatrix<T> {
    rows: usize,
    cols: usize,
    entries: BTreeMap<(usize, usize), T>,
}

impl<T: Ring> SparseMatrix<T> {
    /// Builds a matrix from zero-based `(row, column, value)` triples.
    /// Repeated entries are added. Panics on out-of-bounds coordinates.
    pub fn new(
        rows: usize,
        cols: usize,
        entries: impl IntoIterator<Item = (usize, usize, T)>,
    ) -> Self {
        Self::try_new(rows, cols, entries).expect("SparseMatrix: coordinate out of bounds")
    }

    /// Like [`Self::new`], returning `None` on an invalid coordinate.
    pub fn try_new(
        rows: usize,
        cols: usize,
        entries: impl IntoIterator<Item = (usize, usize, T)>,
    ) -> Option<Self> {
        let mut out = Self::zeros(rows, cols);
        for (i, j, value) in entries {
            if i >= rows || j >= cols {
                return None;
            }
            accumulate(&mut out.entries, (i, j), value);
        }
        Some(out)
    }

    /// An all-zero matrix, with no backing allocation.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            entries: BTreeMap::new(),
        }
    }

    /// Converts a dense matrix, dropping zero entries.
    pub fn from_dense(matrix: &Matrix<T>) -> Self {
        let mut out = Self::zeros(matrix.rows(), matrix.cols());
        for (k, value) in matrix.as_slice().iter().enumerate() {
            if !value.is_zero() {
                out.entries
                    .insert((k / out.cols, k % out.cols), value.clone());
            }
        }
        out
    }

    /// Expands to a dense matrix, taking the additive identity from `sample`.
    /// Panics if the dimensions overflow when multiplied.
    pub fn to_dense_like(&self, sample: &T) -> Matrix<T> {
        let mut out = Matrix::zeros_like(sample, self.rows, self.cols);
        for (i, j, value) in self.entries() {
            out.set(i, j, value.clone());
        }
        out
    }

    /// Expands to a dense matrix for context-free rings. For rings with a
    /// runtime context use [`Self::to_dense_like`].
    pub fn to_dense(&self) -> Matrix<T>
    where
        T: Default,
    {
        self.to_dense_like(&T::default())
    }

    /// Row count.
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Column count.
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Number of nonzero entries.
    pub fn nnz(&self) -> usize {
        self.entries.len()
    }

    /// Nonzero entries in row-major order.
    pub fn entries(&self) -> impl Iterator<Item = (usize, usize, &T)> {
        self.entries.iter().map(|(&(i, j), v)| (i, j, v))
    }

    /// Nonzero entries of a row in increasing column order. Panics for
    /// an invalid row.
    pub fn row(&self, row: usize) -> impl Iterator<Item = (usize, &T)> {
        assert!(row < self.rows, "SparseMatrix: row out of bounds");
        self.entries
            .range((row, 0)..=(row, usize::MAX))
            .map(|(&(_, j), v)| (j, v))
    }

    /// Returns a stored entry, or `None` for an implicit zero. Panics for
    /// out-of-bounds coordinates.
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        assert!(
            row < self.rows && col < self.cols,
            "SparseMatrix: coordinate out of bounds"
        );
        self.entries.get(&(row, col))
    }

    /// Sets an entry, removing it if zero. Panics for invalid coordinates.
    pub fn set(&mut self, row: usize, col: usize, value: T) {
        assert!(
            row < self.rows && col < self.cols,
            "SparseMatrix: coordinate out of bounds"
        );
        if value.is_zero() {
            self.entries.remove(&(row, col));
        } else {
            self.entries.insert((row, col), value);
        }
    }

    /// Returns the transpose.
    pub fn transpose(&self) -> Self {
        Self::new(
            self.cols,
            self.rows,
            self.entries().map(|(i, j, v)| (j, i, v.clone())),
        )
    }

    fn combine(&self, rhs: &Self, subtract: bool) -> Self {
        assert_eq!(
            (self.rows, self.cols),
            (rhs.rows, rhs.cols),
            "SparseMatrix: shape mismatch"
        );
        Self {
            rows: self.rows,
            cols: self.cols,
            entries: combine(&self.entries, &rhs.entries, subtract),
        }
    }

    /// Sum. Panics on a shape mismatch.
    pub fn add(&self, rhs: &Self) -> Self {
        self.combine(rhs, false)
    }

    /// Difference. Panics on a shape mismatch.
    pub fn sub(&self, rhs: &Self) -> Self {
        self.combine(rhs, true)
    }

    /// Sparse product. For each nonzero `a[i,k]`, visits only the nonzero
    /// entries of row `k` in `rhs`. Panics if the inner dimensions differ.
    pub fn mul(&self, rhs: &Self) -> Self {
        self.try_mul(rhs)
            .expect("SparseMatrix: inner dimension mismatch")
    }

    /// Sparse product, returning `None` for incompatible dimensions.
    ///
    /// Each active output row accumulates contributions in column slots,
    /// visiting only active columns when emitting that row. For very wide
    /// inputs a tree keeps storage independent of the declared dimensions.
    pub fn try_mul(&self, rhs: &Self) -> Option<Self> {
        if self.cols != rhs.rows {
            return None;
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        if self.nnz() == 0 || rhs.nnz() == 0 {
            return Some(out);
        }
        if rhs.cols > rhs.nnz().saturating_mul(2) || self.nnz() < 16 {
            for (i, k, a) in self.entries() {
                for (j, b) in rhs.row(k) {
                    accumulate(&mut out.entries, (i, j), a.clone() * b.clone());
                }
            }
            return Some(out);
        }
        let mut row: Vec<Option<T>> = alloc::vec![None;rhs.cols];
        let mut touched = Vec::new();
        let mut left = self.entries().peekable();
        while let Some(&(i, _, _)) = left.peek() {
            while let Some((_, k, a)) = left.next_if(|&(index, _, _)| index == i) {
                for (j, b) in rhs.row(k) {
                    let term = a.clone() * b.clone();
                    row[j] = Some(match row[j].take() {
                        Some(old) => old + term,
                        None => {
                            touched.push(j);
                            term
                        }
                    });
                }
            }
            for j in touched.drain(..) {
                let entry = row[j].take().unwrap();
                if !entry.is_zero() {
                    out.entries.insert((i, j), entry);
                }
            }
        }
        Some(out)
    }

    /// Computes a dense product with a dense right operand in
    /// `O(nnz * rhs.cols())` ring operations. Returns `None` on shape mismatch
    /// or if the result storage cannot be reserved.
    pub fn mul_dense(&self, rhs: &Matrix<T>) -> Option<Matrix<T>>
    where
        T: Default,
    {
        self.mul_dense_like(rhs, &T::default())
    }

    /// As [`Self::mul_dense`], using `sample` for the additive identity.
    pub fn mul_dense_like(&self, rhs: &Matrix<T>, sample: &T) -> Option<Matrix<T>> {
        if self.cols != rhs.rows() {
            return None;
        }
        let mut out = dense_zeros(self.rows, rhs.cols(), sample)?;
        for (i, k, a) in self.entries() {
            for j in 0..rhs.cols() {
                out.set(
                    i,
                    j,
                    out.get(i, j).clone() + a.clone() * rhs.get(k, j).clone(),
                );
            }
        }
        Some(out)
    }

    /// Multiplies by a dense column vector in `O(rows + nnz)` ring operations.
    /// Panics if the vector length differs from the column count or a
    /// nonempty output requires a zero from an empty input vector.
    pub fn mul_vec(&self, x: &[T]) -> Vec<T> {
        assert_eq!(x.len(), self.cols, "SparseMatrix: vector length mismatch");
        if self.rows == 0 {
            return Vec::new();
        }
        self.mul_vec_like(
            x,
            x.first()
                .expect("SparseMatrix: use mul_vec_like for an empty vector"),
        )
    }

    /// Like [`Self::mul_vec`], with a ring sample for empty vectors.
    pub fn mul_vec_like(&self, x: &[T], sample: &T) -> Vec<T> {
        assert_eq!(x.len(), self.cols, "SparseMatrix: vector length mismatch");
        let mut out = alloc::vec![sample.zero(); self.rows];
        for (i, j, a) in self.entries() {
            out[i] = out[i].clone() + a.clone() * x[j].clone();
        }
        out
    }
}

/// Positive integer power by squaring, for gaps between exponents.
pub(crate) fn power<T: Ring>(x: &T, mut n: usize) -> T {
    debug_assert!(n > 0);
    let mut base = x.clone();
    while n.is_multiple_of(2) {
        base = base.clone() * base;
        n >>= 1;
    }
    let mut result = base.clone();
    while n > 1 {
        n >>= 1;
        base = base.clone() * base;
        if n & 1 != 0 {
            result = result * base.clone();
        }
    }
    result
}

/// Multiplication by a natural number via doubling, valid in any characteristic.
pub(crate) fn times_nat<T: Ring>(x: &T, mut n: usize) -> T {
    let mut base = x.clone();
    let mut result = x.zero();
    while n > 0 {
        if n & 1 != 0 {
            result = result + base.clone();
        }
        n >>= 1;
        if n > 0 {
            base = base.clone() + base;
        }
    }
    result
}

/// A univariate polynomial with only nonzero coefficients stored.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SparsePoly<T> {
    terms: BTreeMap<usize, T>,
}

impl<T: Ring> SparsePoly<T> {
    /// Builds a polynomial from `(exponent, coefficient)` pairs, adding
    /// repeated coefficients and omitting zeros.
    pub fn new(terms: impl IntoIterator<Item = (usize, T)>) -> Self {
        let mut out = Self::zero();
        for (i, c) in terms {
            accumulate(&mut out.terms, i, c);
        }
        out
    }

    /// The zero polynomial.
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    /// Drops zero coefficients from a dense polynomial.
    pub fn from_dense(poly: &Poly<T>) -> Self {
        Self::new(
            poly.coeffs()
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
                .map(|(i, c)| (i, c.clone())),
        )
    }

    /// Expands to a dense polynomial. Requires space proportional to the
    /// degree and panics if the coefficient count overflows.
    pub fn to_dense(&self) -> Poly<T> {
        let Some((&degree, lead)) = self.terms.last_key_value() else {
            return Poly::zero();
        };
        let mut coeffs =
            alloc::vec![lead.zero(); degree.checked_add(1).expect("SparsePoly: degree too large")];
        for (i, c) in self.terms() {
            coeffs[i] = c.clone();
        }
        Poly::new(coeffs)
    }

    /// Nonzero coefficients in increasing exponent order.
    pub fn terms(&self) -> impl DoubleEndedIterator<Item = (usize, &T)> {
        self.terms.iter().map(|(&i, c)| (i, c))
    }

    /// Number of nonzero terms.
    pub fn nnz(&self) -> usize {
        self.terms.len()
    }
    /// Whether the polynomial is zero.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }
    /// Degree, or `None` for zero.
    pub fn degree(&self) -> Option<usize> {
        self.terms.last_key_value().map(|(&i, _)| i)
    }
    /// Leading coefficient, or `None` for zero.
    pub fn leading(&self) -> Option<&T> {
        self.terms.last_key_value().map(|(_, c)| c)
    }
    /// Coefficient at an exponent, or `None` for an implicit zero.
    pub fn coeff(&self, exponent: usize) -> Option<&T> {
        self.terms.get(&exponent)
    }

    /// Sum.
    pub fn add(&self, rhs: &Self) -> Self {
        Self {
            terms: combine(&self.terms, &rhs.terms, false),
        }
    }

    /// Difference.
    pub fn sub(&self, rhs: &Self) -> Self {
        Self {
            terms: combine(&self.terms, &rhs.terms, true),
        }
    }

    /// Product. Panics if an exponent overflows.
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for (i, a) in self.terms() {
            for (j, b) in rhs.terms() {
                let degree = i.checked_add(j).expect("SparsePoly: exponent overflow");
                accumulate(&mut out.terms, degree, a.clone() * b.clone());
            }
        }
        out
    }

    /// Scalar multiplication.
    pub fn scalar_mul(&self, scalar: &T) -> Self {
        Self::new(self.terms().map(|(i, c)| (i, c.clone() * scalar.clone())))
    }

    /// Evaluates by Horner's rule with binary powering across gaps.
    pub fn eval(&self, x: &T) -> T {
        let mut terms = self.terms().rev();
        let Some((mut prev, lead)) = terms.next() else {
            return x.zero();
        };
        let mut value = lead.clone();
        for (i, c) in terms {
            value = value * power(x, prev - i) + c.clone();
            prev = i;
        }
        if prev > 0 {
            value = value * power(x, prev);
        }
        value
    }

    /// Formal derivative, using logarithmically many additions per exponent.
    pub fn derivative(&self) -> Self {
        Self::new(
            self.terms()
                .filter(|(i, _)| *i > 0)
                .map(|(i, c)| (i - 1, times_nat(c, i))),
        )
    }
}

impl<T: Field> SparsePoly<T> {
    /// Long division over an exact field. Panics for a zero divisor or
    /// inexact coefficient type. A sparse dividend can have a dense quotient.
    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        assert!(T::EXACT, "SparsePoly: division requires an exact field");
        let (&d, lead) = divisor
            .terms
            .last_key_value()
            .expect("SparsePoly: division by zero");
        let mut rem = self.clone();
        let mut quotient = Self::zero();
        while let Some((&i, c)) = rem.terms.last_key_value() {
            if i < d {
                break;
            }
            let shift = i - d;
            let factor = c.clone() / lead.clone();
            rem.terms.pop_last();
            for (&j, value) in divisor.terms.range(..d) {
                accumulate(&mut rem.terms, shift + j, -(factor.clone() * value.clone()));
            }
            quotient.terms.insert(shift, factor);
        }
        (quotient, rem)
    }
}

fn dense_zeros<T: Ring>(m: usize, n: usize, sample: &T) -> Option<Matrix<T>> {
    let count = m.checked_mul(n)?;
    let mut data = Vec::new();
    data.try_reserve_exact(count).ok()?;
    data.resize(count, sample.zero());
    Some(Matrix::new(m, n, data))
}

impl<T: Ring> Matrix<T> {
    /// Computes a dense product with a sparse right operand in
    /// `O(self.rows() * rhs.nnz())` ring operations. Returns `None` on shape
    /// mismatch or if the result storage cannot be reserved.
    pub fn mul_sparse(&self, rhs: &SparseMatrix<T>) -> Option<Matrix<T>>
    where
        T: Default,
    {
        self.mul_sparse_like(rhs, &T::default())
    }

    /// As [`Self::mul_sparse`], taking the additive identity from `sample`.
    pub fn mul_sparse_like(&self, rhs: &SparseMatrix<T>, sample: &T) -> Option<Matrix<T>> {
        if self.cols() != rhs.rows {
            return None;
        }
        let mut out = dense_zeros(self.rows(), rhs.cols, sample)?;
        for (k, j, b) in rhs.entries() {
            for i in 0..self.rows() {
                out.set(
                    i,
                    j,
                    out.get(i, j).clone() + self.get(i, k).clone() * b.clone(),
                );
            }
        }
        Some(out)
    }
}

#[cfg(feature = "float")]
mod iterative;
#[cfg(feature = "float")]
pub use iterative::{
    IterativeSolution, bicgstab, conjugate_gradient, conjugate_gradient_preconditioned, gmres,
    gmres_preconditioned,
};

#[cfg(feature = "float")]
mod factor;
#[cfg(feature = "float")]
pub use factor::{Jacobi, SparseLu, ilu0, sparse_lu};

#[cfg(feature = "float")]
mod positive;
#[cfg(feature = "float")]
pub use positive::{SparseCholesky, Ssor, ichol0, sparse_cholesky};

#[cfg(feature = "float")]
mod least;
#[cfg(feature = "float")]
pub use least::{
    SparseLeastSquares, SparseRefinedSolution, SparseRefiner, lsmr, lsqr, sparse_solve_refined,
};
#[cfg(feature = "linalg")]
mod lanczos;
#[cfg(feature = "float")]
mod products;
#[cfg(all(feature = "linalg", feature = "parallel"))]
pub use lanczos::lanczos_parallel;
#[cfg(feature = "linalg")]
pub use lanczos::{LanczosSolution, lanczos};
