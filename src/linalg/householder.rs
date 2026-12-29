//! Compact Householder QR with optional column pivoting.

use super::{
    Qr, RowCost, extreme_exponent, one, relative_cutoff, update_blocks, working_precision,
};
use crate::{Error, Float, FloatScratch, Matrix, Result, RoundingMode::Nearest};
use alloc::{vec, vec::Vec};
use core::mem::swap;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Reflection {
    Identity,
    Swap { offset: usize, negate: bool },
    Dense,
}

// Keep independent reduction and update buffers. Each projection is
// accumulated exactly, rounded once and applied with fused multiply-adds.
struct ReflectorWork {
    mul: FloatScratch,
    add: FloatScratch,
    product: Float,
    value: Float,
}
impl ReflectorWork {
    fn new(w: u64) -> Self {
        Self {
            mul: FloatScratch::new(),
            add: FloatScratch::new(),
            product: Float::zero(w),
            value: Float::zero(w),
        }
    }
    fn apply(&mut self, column: &mut [Float], v: &[Float], kind: Reflection) -> Result<()> {
        match kind {
            Reflection::Identity => return Ok(()),
            Reflection::Swap { offset, negate } => {
                column.swap(0, offset);
                if negate {
                    column[0].neg_assign();
                    if offset != 0 {
                        column[offset].neg_assign();
                    }
                }
                return Ok(());
            }
            Reflection::Dense => {}
        }
        self.mul.dot_into(&mut self.product, v, column, Nearest)?;
        self.product.checked_ldexp_assign(1)?;
        self.product.neg_assign();
        for (x, y) in v.iter().zip(column) {
            self.add
                .fma_into(&mut self.value, x, &self.product, y, Nearest)?;
            swap(y, &mut self.value);
        }
        Ok(())
    }

    // Replace the active part of a column by its normalized reflector.
    // Return the associated diagonal entry of R, or zero for the identity.
    fn normalize(&mut self, column: &mut [Float]) -> Result<(Float, Reflection)> {
        let mut active = column.iter().enumerate().filter(|(_, x)| !x.is_zero());
        let Some((offset, value)) = active.next() else {
            return Ok((column[0].clone(), Reflection::Identity));
        };
        // If only one coordinate is nonzero, the reflector is exactly a
        // signed swap. Rounding a pair of 1/√2 entries instead can mix
        // wildly different scales and erase a small right-hand side.
        if active.next().is_none() {
            let negate = value.is_sign_negative() == column[0].is_sign_negative();
            let alpha = if negate {
                -value.clone()
            } else {
                value.clone()
            };
            return Ok((alpha, Reflection::Swap { offset, negate }));
        }
        let w = self.value.precision();
        let mut alpha = Float::zero(w);
        self.mul.norm_into(&mut alpha, column, Nearest)?;
        if !column[0].is_sign_negative() {
            alpha.neg_assign();
        }
        self.add
            .sub_into(&mut self.value, &column[0], &alpha, Nearest)?;
        swap(&mut column[0], &mut self.value);
        self.mul.norm_into(&mut self.value, column, Nearest)?;
        let scale = one(w).checked_div(&self.value, w, Nearest)?;
        for x in column {
            self.mul.mul_into(&mut self.product, x, &scale, Nearest)?;
            swap(x, &mut self.product);
        }
        Ok((alpha, Reflection::Dense))
    }
}

// Track squared trailing norms. The exponent at the most recent full
// measurement bounds the loss from successive subtractive updates.
struct ColumnNorm {
    squared: Float,
    reference: Option<i64>,
}

impl ColumnNorm {
    fn measure(column: &[Float], work: &mut ReflectorWork) -> Result<Self> {
        let mut squared = Float::zero(work.value.precision());
        work.mul.dot_into(&mut squared, column, column, Nearest)?;
        Ok(Self {
            reference: squared.exponent(),
            squared,
        })
    }

    fn remove_first(&mut self, column: &[Float], work: &mut ReflectorWork) -> Result<()> {
        if column[0].is_zero() {
            return Ok(());
        }
        work.mul
            .square_into(&mut work.product, &column[0], Nearest)?;
        work.add
            .sub_into(&mut work.value, &self.squared, &work.product, Nearest)?;
        // Recompute from the trailing entries after losing half the
        // working bits, or if cancellation makes the estimate nonpositive.
        if work.value.is_sign_negative()
            || !self
                .reference
                .zip(work.value.exponent())
                .is_some_and(|(old, new)| old - new < (work.value.precision() / 2) as i64)
        {
            *self = Self::measure(&column[1..], work)?;
        } else {
            swap(&mut self.squared, &mut work.value);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Packed {
    rows: usize,
    cols: usize,
    precision: u64,
    work: u64,
    // Column-major. Above the diagonal are entries of R. The rest of
    // each column with a dense reflection holds its unit vector.
    data: Vec<Float>,
    diagonal: Vec<Float>,
    reflections: Vec<Reflection>,
}

impl Packed {
    fn factor<const PAR: bool>(
        a: &Matrix<Float>,
        precision: u64,
        w: u64,
        mut permutation: Option<&mut [usize]>,
    ) -> Result<Self> {
        let (m, n) = (a.rows(), a.cols());
        let k = m.min(n);
        let mut data = Vec::with_capacity(a.as_slice().len());
        let mut diagonal = Vec::with_capacity(k);
        let mut reflections = Vec::with_capacity(k);
        let mut work = ReflectorWork::new(w);
        let mut norms = Vec::new();
        if k != 0 {
            for j in 0..n {
                data.extend(
                    a.as_slice()[j..]
                        .iter()
                        .step_by(n)
                        .map(|x| x.round(w, Nearest)),
                );
                if permutation.is_some() {
                    norms.push(ColumnNorm::measure(&data[j * m..], &mut work)?);
                }
            }
        }
        for col in 0..k {
            if let Some(order) = &mut permutation {
                let mut pivot = col;
                for j in col + 1..n {
                    if norms[j].squared > norms[pivot].squared {
                        pivot = j;
                    }
                }
                if pivot != col {
                    let (left, right) = data.split_at_mut(pivot * m);
                    left[col * m..(col + 1) * m].swap_with_slice(&mut right[..m]);
                    norms.swap(col, pivot);
                    order.swap(col, pivot);
                }
            }
            let (head, tail) = data.split_at_mut((col + 1) * m);
            let v = &mut head[col * m + col..];
            let (alpha, kind) = work.normalize(v)?;
            diagonal.push(alpha);
            reflections.push(kind);
            if kind != Reflection::Identity {
                update_blocks::<PAR>(tail, m, RowCost::Uniform(m - col), 768, |_, block| {
                    let mut scratch = ReflectorWork::new(w);
                    for column in block.chunks_exact_mut(m) {
                        scratch.apply(&mut column[col..], v, kind)?;
                    }
                    Ok(())
                })?;
            }
            if permutation.is_some() && col + 1 < k {
                for (norm, column) in norms[col + 1..].iter_mut().zip(tail.chunks_exact(m)) {
                    norm.remove_first(&column[col..], &mut work)?;
                }
            }
        }
        Ok(Self {
            rows: m,
            cols: n,
            precision,
            work: w,
            data,
            diagonal,
            reflections,
        })
    }

    fn reflect(&self, j: usize, column: &mut [Float], work: &mut ReflectorWork) -> Result<()> {
        let v = &self.data[j * self.rows + j..(j + 1) * self.rows];
        work.apply(&mut column[j..], v, self.reflections[j])
    }

    fn q<const PAR: bool>(&self) -> Result<Matrix<Float>> {
        let (m, k, w) = (self.rows, self.diagonal.len(), self.work);
        if k == 0 {
            return Ok(Matrix::new(m, k, Vec::new()));
        }
        let mut columns = vec![Float::zero(w); m * k];
        update_blocks::<PAR>(
            &mut columns,
            m,
            RowCost::Increasing(m * k),
            1024,
            |start, block| {
                let mut work = ReflectorWork::new(w);
                for (j, column) in (start..).zip(block.chunks_exact_mut(m)) {
                    column[j] = one(w);
                    for i in (0..=j).rev() {
                        self.reflect(i, column, &mut work)?;
                    }
                }
                Ok(())
            },
        )?;
        let mut output = Vec::with_capacity(m * k);
        for i in 0..m {
            for column in columns.chunks_exact_mut(m) {
                let mut entry = core::mem::replace(&mut column[i], Float::zero(self.precision));
                entry.round_assign(self.precision, Nearest)?;
                output.push(entry);
            }
        }
        Ok(Matrix::new(m, k, output))
    }

    fn r(&self) -> Matrix<Float> {
        let k = self.diagonal.len();
        let mut output = Vec::with_capacity(k * self.cols);
        for i in 0..k {
            output.resize(output.len() + i, Float::zero(self.precision));
            output.push(self.diagonal[i].round(self.precision, Nearest));
            for j in i + 1..self.cols {
                output.push(self.data[j * self.rows + i].round(self.precision, Nearest));
            }
        }
        Matrix::new(k, self.cols, output)
    }

    fn rank(&self, relative: &Float) -> usize {
        let Some(first) = self.diagonal.first() else {
            return 0;
        };
        let cutoff = first * relative;
        self.diagonal
            .iter()
            .take_while(|x| x.cmp_abs(&cutoff).is_some_and(|c| c.is_gt()))
            .count()
    }
}

/// Factors `a ≈ Q R` using Householder reflections without pivoting.
/// Works for rectangular and rank-deficient matrices. The diagonal of
/// `R` may contain either sign. The algorithm requires
/// `O(m n min(m,n))` arithmetic operations and `O(m n)` space.
/// Each reflection uses a single-rounded projection and fused updates.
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
    let factors = Packed::factor::<PAR>(a, precision, w, None)?;
    Ok(Qr {
        q: factors.q::<PAR>()?,
        r: factors.r(),
    })
}

/// Compact Householder factors satisfying `A[:, permutation] ≈ Q R`.
/// The factor retains guard bits and returns results at the precision
/// passed to [`pivoted_qr`]. Constructing a dense Q is optional.
#[doc = include_str!("../../docs/qr.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct PivotedQr {
    packed: Packed,
    permutation: Vec<usize>,
    rank: usize,
}

/// Factor a rectangular real matrix using Householder reflections with
/// column pivoting. Each pivot is chosen by the largest remaining column
/// norm. Supports rank-deficient inputs. The storage is `O(m n + n)`.
/// See [`PivotedQr::rank`] for the numerical rank convention.
pub fn pivoted_qr(a: &Matrix<Float>, precision: u64) -> Result<PivotedQr> {
    pivoted::<false>(a, precision)
}

/// As [`pivoted_qr`], updating independent columns in parallel.
/// Pivot choices and the order of arithmetic within a column are unchanged.
#[cfg(feature = "parallel")]
pub fn pivoted_qr_parallel(a: &Matrix<Float>, precision: u64) -> Result<PivotedQr> {
    pivoted::<true>(a, precision)
}

fn pivoted<const PAR: bool>(a: &Matrix<Float>, precision: u64) -> Result<PivotedQr> {
    let w = working_precision(a, precision)?;
    let mut permutation = Vec::new();
    permutation
        .try_reserve_exact(a.cols())
        .map_err(|_| Error::ResourceLimit)?;
    permutation.extend(0..a.cols());
    let packed = Packed::factor::<PAR>(a, precision, w, Some(&mut permutation))?;
    let rank = if packed.diagonal.is_empty() {
        0
    } else {
        packed.rank(&relative_cutoff(None, precision, w)?)
    };
    Ok(PivotedQr {
        packed,
        permutation,
        rank,
    })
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

impl PivotedQr {
    /// Row count of the original matrix.
    pub fn rows(&self) -> usize {
        self.packed.rows
    }
    /// Column count of the original matrix.
    pub fn cols(&self) -> usize {
        self.packed.cols
    }
    /// Output precision in bits.
    pub fn precision(&self) -> u64 {
        self.packed.precision
    }
    /// Original column indices in pivot order, starting at zero.
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }
    /// Materialize the thin orthogonal factor with `min(m,n)` columns.
    pub fn q(&self) -> Result<Matrix<Float>> {
        self.packed.q::<false>()
    }
    /// Materialize the upper trapezoidal factor with `min(m,n)` rows.
    pub fn r(&self) -> Matrix<Float> {
        self.packed.r()
    }
    /// Length of the leading diagonal block of R with entries larger
    /// in magnitude than `2^(-precision) |R[0,0]|`. This estimates the
    /// numerical rank. It may differ from a singular-value threshold.
    pub fn rank(&self) -> usize {
        self.rank
    }
    /// As [`Self::rank`], with a finite relative cutoff in `[0,1]`.
    /// Zero counts even nonzero roundoff residuals.
    pub fn rank_with_rcond(&self, rcond: &Float) -> Result<usize> {
        let relative = relative_cutoff(Some(rcond), self.precision(), self.packed.work)?;
        Ok(self.packed.rank(&relative))
    }
    /// Apply the full `m × m` orthogonal matrix to a vector of length m.
    pub fn apply_q(&self, b: &[Float]) -> Result<Vec<Float>> {
        self.apply(b, false)
    }
    /// Apply the transpose of the full orthogonal matrix to a vector of
    /// length m. The first `min(m,n)` outputs use the thin factor.
    pub fn apply_q_transpose(&self, b: &[Float]) -> Result<Vec<Float>> {
        self.apply(b, true)
    }

    fn apply(&self, b: &[Float], transpose: bool) -> Result<Vec<Float>> {
        if b.len() != self.rows() {
            return Err(Error::Domain);
        }
        validate(b)?;
        let mut out: Vec<_> = b
            .iter()
            .map(|x| x.round(self.packed.work, Nearest))
            .collect();
        let mut scratch = ReflectorWork::new(self.packed.work);
        self.transform(&mut out, transpose, &mut scratch)?;
        for x in &mut out {
            x.round_assign(self.precision(), Nearest)?;
        }
        Ok(out)
    }

    fn transform(
        &self,
        out: &mut [Float],
        transpose: bool,
        scratch: &mut ReflectorWork,
    ) -> Result<()> {
        let k = self.packed.diagonal.len();
        for step in 0..k {
            let i = if transpose { step } else { k - 1 - step };
            self.packed.reflect(i, out, scratch)?;
        }
        Ok(())
    }
}

mod solve;
pub use solve::qr_least_squares;
