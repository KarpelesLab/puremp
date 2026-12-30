//! Thin real SVD and values-only one-sided Jacobi sweeps.

use super::{Svd, one, working_precision};
use crate::{Error, Float, FloatScratch, Matrix, Result, RoundingMode::Nearest};
use alloc::vec::Vec;
use core::mem::swap;

// Working columns of B = A V (or Aᵀ V for wide inputs). A values-only
// calculation leaves the vector empty. Keep the squared norm until the
// column changes, especially during the last few sweeps.
struct Column {
    data: Vec<Float>,
    vector: Vec<Float>,
    squared: Float,
}

struct Jacobi {
    mul: FloatScratch,
    add: FloatScratch,
    a: Float,
    b: Float,
    tan: Float,
    cos: Float,
    unit: Float,
    cross: Float,
    precision: u64,
}

impl Jacobi {
    fn new(precision: u64, w: u64) -> Self {
        Self {
            mul: FloatScratch::new(),
            add: FloatScratch::new(),
            a: Float::zero(w),
            b: Float::zero(w),
            tan: Float::zero(w),
            cos: Float::zero(w),
            unit: one(w),
            cross: Float::zero(w),
            precision,
        }
    }

    // t = 2c / (delta + sign(delta) hypot(delta, 2c)), where
    // delta is the difference of the squared norms. This root has
    // |t| <= 1. Use the positive sign when both norms are equal.
    fn angle(&mut self, a: &Float, b: &Float) -> Result<()> {
        self.mul.sub_into(&mut self.a, b, a, Nearest)?;
        self.cross.checked_ldexp_assign(1)?;
        self.mul
            .hypot_into(&mut self.b, &self.a, &self.cross, Nearest)?;
        if self.a.is_sign_negative() {
            self.b.neg_assign();
        }
        self.add
            .add_into(&mut self.cos, &self.a, &self.b, Nearest)?;
        self.mul
            .div_into(&mut self.tan, &self.cross, &self.cos, Nearest)?;
        self.mul
            .hypot_into(&mut self.a, &self.unit, &self.tan, Nearest)?;
        self.mul
            .div_into(&mut self.cos, &self.unit, &self.a, Nearest)?;
        Ok(())
    }

    // Factor out cos. Each subtraction then takes place in a single
    // FMA, before the common scale rounds either product.
    fn rotate(&mut self, x: &mut Float, y: &mut Float) -> Result<()> {
        self.mul.fma_into(&mut self.b, &self.tan, x, y, Nearest)?;
        self.tan.neg_assign();
        self.mul.fma_into(&mut self.a, &self.tan, y, x, Nearest)?;
        self.tan.neg_assign();
        self.add.mul_into(x, &self.cos, &self.a, Nearest)?;
        self.add.mul_into(y, &self.cos, &self.b, Nearest)?;
        Ok(())
    }

    fn pair(&mut self, a: &mut Column, b: &mut Column, rotate: bool) -> Result<bool> {
        if a.squared.is_zero() || b.squared.is_zero() {
            return Ok(false);
        }

        let w = self.cross.precision();
        self.mul
            .dot_into(&mut self.cross, &a.data, &b.data, Nearest)?;
        if self.cross.is_zero() {
            return Ok(false);
        }
        // Compare squared quantities to avoid a square root per pair.
        // The tolerance 2^(24-w) is the same as for symmetric Jacobi.
        self.mul.square_into(&mut self.a, &self.cross, Nearest)?;
        self.mul
            .mul_into(&mut self.b, &a.squared, &b.squared, Nearest)?;
        self.b.checked_ldexp_assign(2 * (24 - i128::from(w)))?;
        if self.a <= self.b {
            return Ok(false);
        }
        if !rotate {
            return Err(Error::NoConvergence);
        }
        self.angle(&a.squared, &b.squared)?;
        let precision = self.precision;

        // Deflate a parallel roundoff residual only if *every* component
        // cancels relative to its own old value. Preserve a tiny but
        // independent component regardless of the global matrix norm.
        let canceled = |new: &Float, old: Option<i64>| {
            new.is_zero()
                || old
                    .zip(new.exponent())
                    .is_some_and(|(old, new)| old.saturating_sub(new) > precision as i64 + 24)
        };
        let (mut drop_a, mut drop_b) = (true, true);
        for (x, y) in a.data.iter_mut().zip(&mut b.data) {
            if x.is_zero() && y.is_zero() {
                continue;
            }
            let (ex, ey) = (x.exponent(), y.exponent());
            self.rotate(x, y)?;
            drop_a = drop_a && canceled(x, ex);
            drop_b = drop_b && canceled(y, ey);
        }
        for (x, y) in a.vector.iter_mut().zip(&mut b.vector) {
            if !x.is_zero() || !y.is_zero() {
                self.rotate(x, y)?;
            }
        }
        for (column, drop) in [(a, drop_a), (b, drop_b)] {
            if drop {
                column.data.fill(Float::zero(w));
                column.squared = Float::zero(w);
            } else {
                self.mul
                    .dot_into(&mut column.squared, &column.data, &column.data, Nearest)?;
            }
        }
        Ok(true)
    }

    fn pairs(&mut self, left: &mut [Column], right: &mut [Column], rotate: bool) -> Result<bool> {
        let mut changed = false;
        for (a, b) in left.iter_mut().zip(right.iter_mut().rev()) {
            changed |= self.pair(a, b, rotate)?;
        }
        Ok(changed)
    }
}

// In cyclic order the pairs touching any one column k are (0,k), ...,
// (k-1,k), (k,k+1), ..., (k,n-1). Their index sums increase strictly.
// Grouping by i+j thus only reorders disjoint pairs. Each group is two
// contiguous slices, paired from the outside in.
fn sweeps<const PAR: bool>(
    columns: &mut [Column],
    precision: u64,
    w: u64,
    limit: usize,
    floor: i128,
) -> Result<()> {
    let n = columns.len();
    let mut work = Jacobi::new(precision, w);
    #[cfg(feature = "parallel")]
    let grain = if crate::parallel::pooled() {
        96usize
    } else {
        768usize
    }
    .div_ceil(columns[0].data.len() + columns[0].vector.len());
    for sweep in 0..=limit {
        let mut changed = false;
        for sum in 1..2 * n - 2 {
            let lo = sum.saturating_sub(n - 1);
            let hi = sum - lo;
            let count = (hi - lo).div_ceil(2);
            let (left, right) = columns.split_at_mut(hi + 1 - count);
            let left = &mut left[lo..lo + count];
            let right = &mut right[..count];
            #[cfg(feature = "parallel")]
            if PAR && let workers @ 2.. = crate::parallel::workers(count, grain) {
                let chunk = count.div_ceil(workers);
                let mut jobs: Vec<_> = left
                    .chunks_mut(chunk)
                    .zip(right.rchunks_mut(chunk))
                    .map(|(a, b)| (a, b, Ok(false)))
                    .collect();
                crate::parallel::for_each_chunk_mut(&mut jobs, 1, |_, job| {
                    let (a, b, status) = &mut job[0];
                    *status = Jacobi::new(precision, w).pairs(a, b, sweep < limit);
                });
                for (_, _, status) in jobs {
                    changed |= status?;
                }
                continue;
            }
            changed |= work.pairs(left, right, sweep < limit)?;
        }
        if !changed {
            return Ok(());
        }
        // A column below the floor in norm is below it in every entry.
        for column in &mut *columns {
            if column
                .squared
                .exponent()
                .is_some_and(|e| i128::from(e) + i128::from(w) - 1 < 2 * floor)
            {
                column.data.fill(Float::zero(w));
                column.squared = Float::zero(w);
            }
        }
    }
    unreachable!()
}

fn decompose<const PAR: bool>(
    a: &Matrix<Float>,
    precision: u64,
    w: u64,
    limit: usize,
    vectors: bool,
) -> Result<Vec<Column>> {
    let (m, n) = (a.rows().max(a.cols()), a.rows().min(a.cols()));
    let mut columns = Vec::with_capacity(n);
    let mut scratch = FloatScratch::new();
    for j in 0..n {
        let data: Vec<_> = (0..m)
            .map(|i| {
                let x = if a.rows() < a.cols() {
                    a.get(j, i)
                } else {
                    a.get(i, j)
                };
                x.round(w, Nearest)
            })
            .collect();
        let mut squared = Float::zero(w);
        scratch.dot_into(&mut squared, &data, &data, Nearest)?;
        let mut vector = Vec::new();
        if vectors {
            vector.resize(n, Float::zero(w));
            vector[j] = one(w);
        }
        columns.push(Column {
            data,
            vector,
            squared,
        });
    }
    if n > 1 {
        let floor = super::svd_noise_floor(a.as_slice().iter(), n, precision);
        sweeps::<PAR>(&mut columns, precision, w, limit, floor)?;
    }
    columns.sort_by(|a, b| b.squared.partial_cmp(&a.squared).unwrap());
    Ok(columns)
}

/// Return the `min(rows, cols)` singular values in descending order,
/// including zeros. Uses the sweeps and convergence test of [`svd`],
/// skipping the rotations of the right singular vectors and completion
/// of the null-space basis.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::singular_values};
/// let f = |x| Float::from_f64(x, 100, Nearest);
/// let a = Matrix::new(3, 2, [3., 0., 4., 0., 0., -8.].map(f).to_vec());
/// assert_eq!(singular_values(&a, 100, 0)?, [f(8.), f(5.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn singular_values(a: &Matrix<Float>, precision: u64, max_sweeps: usize) -> Result<Vec<Float>> {
    values::<false>(a, precision, max_sweeps)
}

/// As [`singular_values`], rotating disjoint column pairs in parallel.
/// Every column sees the same sequence of rotations as in serial.
#[cfg(feature = "parallel")]
pub fn singular_values_parallel(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
) -> Result<Vec<Float>> {
    values::<true>(a, precision, max_sweeps)
}

fn values<const PAR: bool>(a: &Matrix<Float>, precision: u64, limit: usize) -> Result<Vec<Float>> {
    let w = working_precision(a, precision)?;
    decompose::<PAR>(a, precision, w, limit, false)?
        .into_iter()
        .map(|column| column.squared.checked_sqrt(precision, Nearest))
        .collect()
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
/// cancellation relative to its own previous value. After a sweep the
/// solver can also remove a residual far below the lower bound on
/// nonzero singular values obtained from the input's dyadic scale.
/// Exact rank deficiencies may still appear as tiny positive values.
pub fn svd(a: &Matrix<Float>, precision: u64, max_sweeps: usize) -> Result<Svd> {
    svd_impl::<false>(a, precision, max_sweeps)
}

/// As [`svd`], rotating disjoint column pairs in parallel
/// while preserving the serial convergence test and rotation order.
#[cfg(feature = "parallel")]
pub fn svd_parallel(a: &Matrix<Float>, precision: u64, max_sweeps: usize) -> Result<Svd> {
    svd_impl::<true>(a, precision, max_sweeps)
}

// For a zero singular value take the coordinate axis with the largest
// projection onto the orthogonal complement. Reorthogonalize twice.
fn complete(prev: &[Column], data: &mut [Float], work: &mut Jacobi, w: u64) -> Result<()> {
    let mut axis = 0;
    let mut best = one(w);
    for i in 0..data.len() {
        let mut used = Float::zero(w);
        for column in prev {
            let x = &column.data[i];
            if !x.is_zero() {
                work.mul.fma_into(&mut work.a, x, x, &used, Nearest)?;
                swap(&mut work.a, &mut used);
            }
        }
        if used < best {
            axis = i;
            best = used;
            if best.is_zero() {
                break;
            }
        }
    }
    data[axis] = one(w);
    if best.is_zero() {
        return Ok(());
    }
    for _ in 0..2 {
        for column in prev {
            work.mul
                .dot_into(&mut work.a, data, &column.data, Nearest)?;
            if !work.a.is_zero() {
                work.a.neg_assign();
                for (x, y) in data.iter_mut().zip(&column.data) {
                    work.add.fma_into(&mut work.b, &work.a, y, x, Nearest)?;
                    swap(&mut work.b, x);
                }
            }
        }
    }
    Ok(())
}

fn svd_impl<const PAR: bool>(a: &Matrix<Float>, precision: u64, limit: usize) -> Result<Svd> {
    let w = working_precision(a, precision)?;
    if a.as_slice().is_empty() {
        return Ok(Svd {
            u: Matrix::new(a.rows(), 0, Vec::new()),
            singular_values: Vec::new(),
            vt: Matrix::new(0, a.cols(), Vec::new()),
        });
    }
    let mut columns = decompose::<PAR>(a, precision, w, limit, true)?;
    let n = columns.len();
    let mut singular_values = Vec::with_capacity(n);
    let mut work = Jacobi::new(precision, w);

    for i in 0..n {
        let (prev, tail) = columns.split_at_mut(i);
        let c = &mut tail[0];
        singular_values.push(c.squared.checked_sqrt(precision, Nearest)?);
        if c.squared.is_zero() {
            complete(prev, &mut c.data, &mut work, w)?;
            work.mul.norm_into(&mut work.a, &c.data, Nearest)?;
            if work.a.is_zero() {
                return Err(Error::NoConvergence);
            }
        } else {
            work.mul.sqrt_into(&mut work.a, &c.squared, Nearest)?;
        }
        work.mul
            .div_into(&mut work.b, &work.unit, &work.a, Nearest)?;
        for x in &mut c.data {
            work.mul.mul_into(&mut work.a, x, &work.b, Nearest)?;
            swap(x, &mut work.a);
        }
    }

    // The vectors are already columns of U and rows of Vᵀ in sorted
    // order. For a wide input exchange their roles before scattering.
    let mut u = Matrix::zeros_with_precision(a.rows(), n, precision);
    let mut vt = Vec::with_capacity(n * a.cols());
    for (j, c) in columns.into_iter().enumerate() {
        let (left, right) = if a.rows() < a.cols() {
            (c.vector, c.data)
        } else {
            (c.data, c.vector)
        };
        for (i, mut x) in left.into_iter().enumerate() {
            x.round_assign(precision, Nearest)?;
            u.set(i, j, x);
        }
        for mut x in right {
            x.round_assign(precision, Nearest)?;
            vt.push(x);
        }
    }
    Ok(Svd {
        u,
        singular_values,
        vt: Matrix::new(n, a.cols(), vt),
    })
}
