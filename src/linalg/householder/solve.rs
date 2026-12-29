//! Full-column-rank least squares using compact reflectors.

use super::{PivotedQr, ReflectorWork, RowCost, pivoted_qr, update_blocks, validate};
use crate::{Error, Float, Matrix, Result, RoundingMode::Nearest};
use alloc::{vec, vec::Vec};
use core::mem::swap;

/// Minimize `‖A x − b‖₂` by column-pivoted QR. Requires at least as many
/// rows as columns and full numerical column rank at the default cutoff.
/// See [`PivotedQr::rank`] for the rank estimate. Returns [`Error::Domain`]
/// for invalid dimensions, a failed rank check or nonfinite inputs.
///
/// Use [`pivoted_qr`] once and [`PivotedQr::solve`] for repeated fits.
/// Use [`crate::linalg::least_squares`] for a minimum-norm solution of
/// underdetermined or rank-deficient systems.
pub fn qr_least_squares(a: &Matrix<Float>, b: &[Float], precision: u64) -> Result<Vec<Float>> {
    if a.rows() < a.cols() || a.rows() != b.len() {
        return Err(Error::Domain);
    }
    validate(b)?;
    pivoted_qr(a, precision)?.solve(b)
}

impl PivotedQr {
    /// Fit a right-hand side of length `rows()`, returning `cols()`
    /// coefficients in the original column order. Uses the factor's
    /// output precision and requires full numerical column rank.
    pub fn solve(&self, b: &[Float]) -> Result<Vec<Float>> {
        self.solve_vector(b, self.rank(), None)
    }

    /// Also return the norm of the trailing coordinates of `Qᵀ b`.
    /// This estimates the minimum residual norm before output rounding.
    /// For a square matrix it is zero, even when roundoff leaves a
    /// nonzero residual in the original coordinates.
    pub fn solve_with_residual_norm(&self, b: &[Float]) -> Result<(Vec<Float>, Float)> {
        let mut norm = Float::zero(self.precision());
        let x = self.solve_vector(b, self.rank(), Some(&mut norm))?;
        Ok((x, norm))
    }

    /// As [`Self::solve`] with a relative cutoff in `[0,1]`. Returns
    /// [`Error::Domain`] if [`Self::rank_with_rcond`] is below `cols()`.
    /// A smaller cutoff can retain poorly determined coefficients.
    pub fn solve_with_rcond(&self, b: &[Float], rcond: &Float) -> Result<Vec<Float>> {
        self.solve_vector(b, self.rank_with_rcond(rcond)?, None)
    }

    fn solve_vector(
        &self,
        b: &[Float],
        rank: usize,
        norm: Option<&mut Float>,
    ) -> Result<Vec<Float>> {
        if b.len() != self.rows() || rank != self.cols() {
            return Err(Error::Domain);
        }
        validate(b)?;
        if self.cols() == 0 {
            if let Some(out) = norm {
                *out = Float::checked_norm(b, self.precision(), Nearest)?;
            }
            return Ok(Vec::new());
        }
        let w = self.packed.work;
        let mut scratch = ReflectorWork::new(w);
        let mut column: Vec<_> = b.iter().map(|x| x.round(w, Nearest)).collect();
        let mut x = vec![Float::zero(self.precision()); self.cols()];
        self.solve_column(&mut column, &mut x, &mut scratch)?;
        if let Some(out) = norm {
            scratch
                .mul
                .norm_into(out, &column[self.cols()..], Nearest)?;
        }
        Ok(x)
    }

    // Solve R z = (Qᵀ b)[:n] by updating earlier rows with a column of R.
    // Each coefficient is used at guard precision, then rounded into its
    // original position. Leave the remaining m-n entries of Qᵀ b intact.
    fn solve_column(
        &self,
        column: &mut [Float],
        out: &mut [Float],
        scratch: &mut ReflectorWork,
    ) -> Result<()> {
        self.transform(column, true, scratch)?;
        let m = self.rows();
        for j in (0..self.cols()).rev() {
            let diag = &self.packed.diagonal[j];
            scratch
                .mul
                .div_into(&mut scratch.product, &column[j], diag, Nearest)?;
            scratch.product.neg_assign();
            let r = &self.packed.data[m * j..m * j + j];
            for (y, a) in column[..j].iter_mut().zip(r) {
                if !a.is_zero() {
                    scratch
                        .add
                        .fma_into(&mut scratch.value, a, &scratch.product, y, Nearest)?;
                    swap(&mut scratch.value, y);
                }
            }
            scratch.product.neg_assign();
            out[self.permutation[j]] = scratch.product.checked_round(self.precision(), Nearest)?;
        }
        Ok(())
    }

    /// Solve for each column of an `m × s` right-hand side, returning
    /// the `n × s` coefficient matrix in the original column order.
    /// Requires full column rank, even for an empty batch.
    pub fn solve_matrix(&self, rhs: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.solve_batch::<false>(rhs, self.rank())
    }

    /// As [`Self::solve_matrix`], using [`Self::rank_with_rcond`] to
    /// check full column rank.
    pub fn solve_matrix_with_rcond(
        &self,
        rhs: &Matrix<Float>,
        rcond: &Float,
    ) -> Result<Matrix<Float>> {
        self.solve_batch::<false>(rhs, self.rank_with_rcond(rcond)?)
    }

    /// Solve independent right-hand sides in parallel with the same
    /// order of arithmetic within each column as [`Self::solve_matrix`].
    #[cfg(feature = "parallel")]
    pub fn solve_matrix_parallel(&self, rhs: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.solve_batch::<true>(rhs, self.rank())
    }

    fn solve_batch<const PAR: bool>(
        &self,
        rhs: &Matrix<Float>,
        rank: usize,
    ) -> Result<Matrix<Float>> {
        let (m, n, s) = (self.rows(), self.cols(), rhs.cols());
        if rhs.rows() != m || rank != n {
            return Err(Error::Domain);
        }
        validate(rhs.as_slice())?;
        if n == 0 || s == 0 {
            return Ok(Matrix::new(n, s, Vec::new()));
        }
        // Full column rank implies n <= m. The input and the packed
        // factors already contain m*s and m*n entries respectively.
        let mut columns = vec![Float::zero(self.precision()); n * s];
        let w = self.packed.work;
        update_blocks::<PAR>(
            &mut columns,
            n,
            RowCost::Uniform(m * n),
            768,
            |start, block| {
                let mut scratch = ReflectorWork::new(w);
                let mut column = vec![Float::zero(w); m];
                for (j, out) in (start..).zip(block.chunks_exact_mut(n)) {
                    // A single-term sum re-rounds into the existing
                    // significand, reusing storage across right-hand sides.
                    for (target, x) in column.iter_mut().zip(rhs.as_slice()[j..].iter().step_by(s))
                    {
                        scratch
                            .mul
                            .sum_into(target, core::slice::from_ref(x), Nearest)?;
                    }
                    self.solve_column(&mut column, out, &mut scratch)?;
                }
                Ok(())
            },
        )?;
        if n == 1 || s == 1 {
            return Ok(Matrix::new(n, s, columns));
        }
        let mut output = Vec::with_capacity(n * s);
        for i in 0..n {
            for column in columns.chunks_exact_mut(n) {
                output.push(core::mem::replace(
                    &mut column[i],
                    Float::zero(self.precision()),
                ));
            }
        }
        Ok(Matrix::new(n, s, output))
    }
}
