//! Least squares, regularization and diagnostics from a thin complex SVD.
use super::{Filter, rank, ratio, spectrum};
use crate::{
    Error, Float, Matrix, Result,
    RoundingMode::Nearest,
    linalg::{
        ComplexSvd, RowCost, check_rcond,
        complex::{C, validate_inputs, work, zero},
        complex_singular_values, complex_svd, guarded_precision, update_blocks,
    },
};
use alloc::vec::Vec;

type M = Matrix<C>;

fn zeros(rows: usize, cols: usize, p: u64) -> Result<Vec<C>> {
    let count = rows.checked_mul(cols).ok_or(Error::Overflow)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::ResourceLimit)?;
    values.resize_with(count, || zero(p));
    Ok(values)
}

fn scale(z: &C, x: &Float, w: u64) -> Result<C> {
    Ok(C::new(
        z.re.checked_mul(x, w, Nearest)?,
        z.im.checked_mul(x, w, Nearest)?,
    ))
}

struct Solve<'a> {
    f: &'a ComplexSvd,
    scales: Vec<Float>,
    p: u64,
    w: u64,
}

impl Solve<'_> {
    // A^+ b = V diag(scales) U^H b. Keep projected columns contiguous.
    // Both inner products conjugate the first argument, including the
    // second stage where V^H is stored instead of V.
    fn apply<const PAR: bool>(&self, b: &[C], count: usize) -> Result<Vec<C>> {
        let (u, vh) = (&self.f.u, &self.f.vh);
        let (m, n, r) = (u.rows(), vh.cols(), self.scales.len());
        let mut out = zeros(n, count, self.p)?;
        if r == 0 || count == 0 {
            return Ok(out);
        }
        let mut reduced = zeros(count, r, self.w)?;
        update_blocks::<PAR, _>(
            &mut reduced,
            r,
            RowCost::Uniform(m * r),
            1024,
            |start, block| {
                for (col, weights) in (start..).zip(block.chunks_exact_mut(r)) {
                    for (j, weight) in weights.iter_mut().enumerate() {
                        let pairs = u.as_slice()[j..]
                            .iter()
                            .step_by(u.cols())
                            .zip(b[col..].iter().step_by(count));
                        let dot = C::dot_pairs::<true>(pairs, self.w, Nearest)?;
                        *weight = scale(&dot, &self.scales[j], self.w)?;
                    }
                }
                Ok(())
            },
        )?;
        update_blocks::<PAR, _>(
            &mut out,
            count,
            RowCost::Uniform(r * count),
            1024,
            |start, block| {
                for (i, row) in (start..).zip(block.chunks_exact_mut(count)) {
                    for (x, weights) in row.iter_mut().zip(reduced.chunks_exact(r)) {
                        let pairs = vh.as_slice()[i..].iter().step_by(n).zip(weights);
                        *x = C::dot_pairs::<true>(pairs, self.p, Nearest)?;
                    }
                }
                Ok(())
            },
        )?;
        Ok(out)
    }

    // Entry (i,j) is the conjugate of the bilinear product of the
    // scaled column i of V^H and row j of U. Nearest rounding commutes
    // with conjugation. Only one scaled column is needed at a time.
    fn pinv(&self) -> Result<M> {
        let (u, vh) = (&self.f.u, &self.f.vh);
        let (m, n, r) = (u.rows(), vh.cols(), self.scales.len());
        let mut out = zeros(n, m, self.p)?;
        if r != 0 {
            let mut scaled = Vec::with_capacity(r);
            for (i, row) in out.chunks_exact_mut(m).enumerate() {
                scaled.clear();
                for (k, s) in self.scales.iter().enumerate() {
                    scaled.push(scale(vh.get(k, i), s, self.w)?);
                }
                for (z, ur) in row.iter_mut().zip(u.as_slice().chunks_exact(u.cols())) {
                    *z = C::checked_dot(&scaled, &ur[..r], self.p, Nearest)?;
                    z.im.neg_assign();
                }
            }
        }
        Ok(M::new(n, m, out))
    }
}

impl ComplexSvd {
    fn spectrum(&self) -> Result<&[Float]> {
        spectrum(&self.u, &self.singular_values, &self.vh)
    }

    fn dimension(&self) -> usize {
        self.u.rows().max(self.vh.cols())
    }

    /// Count singular values strictly greater than `2^(-precision) σ_max`.
    /// This is the rank used by [`Self::solve`].
    pub fn rank(&self, precision: u64) -> Result<usize> {
        guarded_precision(self.dimension(), precision)?;
        rank(self.spectrum()?, precision, None)
    }

    /// Count singular values strictly greater than `rcond σ_max`, for
    /// finite `rcond` in `[0,1]`. Zero keeps every positive singular value.
    pub fn rank_with_rcond(&self, rcond: &Float) -> Result<usize> {
        check_rcond(rcond)?;
        super::relative_rank(self.spectrum()?, rcond)
    }

    /// Spectral condition number. A deficient [rank](Self::rank) gives
    /// positive infinity. An empty spectrum gives [`Error::Domain`].
    pub fn condition_number(&self, precision: u64) -> Result<Float> {
        guarded_precision(self.dimension(), precision)?;
        ratio(self.spectrum()?, precision, None)
    }

    /// As [`Self::condition_number`] with the cutoff of [`Self::rank_with_rcond`].
    pub fn condition_number_with_rcond(&self, precision: u64, rcond: &Float) -> Result<Float> {
        guarded_precision(self.dimension(), precision)?;
        check_rcond(rcond)?;
        ratio(self.spectrum()?, precision, Some(rcond))
    }

    fn prepare(&self, p: u64, filter: Filter<'_>) -> Result<Solve<'_>> {
        let values = self.spectrum()?;
        filter.check()?;
        let w = work(
            self.u.as_slice().iter().chain(self.vh.as_slice()),
            self.dimension(),
            p,
        )?;
        let scales = filter.scales(values, p, w)?;
        Ok(Solve {
            f: self,
            scales,
            p,
            w,
        })
    }

    fn vector(&self, b: &[C], p: u64, filter: Filter<'_>) -> Result<Vec<C>> {
        if b.len() != self.u.rows() {
            return Err(Error::Domain);
        }
        validate_inputs(b.iter())?;
        self.prepare(p, filter)?.apply::<false>(b, 1)
    }

    /// Minimum-norm least-squares solution from the stored factors.
    /// For extra accuracy, factor at higher precision than requested here.
    /// Uses [`Self::rank`]. A length mismatch, malformed factor dimensions,
    /// nonfinite data or zero precision gives [`Error::Domain`].
    pub fn solve(&self, b: &[C], precision: u64) -> Result<Vec<C>> {
        self.vector(b, precision, Filter::Truncate(None))
    }

    /// As [`Self::solve`] with the cutoff of [`Self::rank_with_rcond`].
    pub fn solve_with_rcond(&self, b: &[C], precision: u64, rcond: &Float) -> Result<Vec<C>> {
        self.vector(b, precision, Filter::Truncate(Some(rcond)))
    }

    /// Minimize `‖A x − b‖₂² + λ² ‖x‖₂²` for finite nonnegative λ.
    /// Positive λ uses `σ/(σ²+λ²)` for every positive singular value.
    /// Zero λ gives [`Self::solve`].
    pub fn solve_ridge(&self, b: &[C], precision: u64, lambda: &Float) -> Result<Vec<C>> {
        self.vector(b, precision, Filter::Ridge(lambda))
    }

    fn batch<const PAR: bool>(&self, b: &M, p: u64, filter: Filter<'_>) -> Result<M> {
        if b.rows() != self.u.rows() {
            return Err(Error::Domain);
        }
        validate_inputs(b.as_slice().iter())?;
        let data = self
            .prepare(p, filter)?
            .apply::<PAR>(b.as_slice(), b.cols())?;
        Ok(M::new(self.vh.cols(), b.cols(), data))
    }

    /// Apply [`Self::solve`] to all columns of an `m × s` matrix at once.
    /// Returns an `n × s` matrix of solutions.
    pub fn solve_matrix(&self, b: &M, precision: u64) -> Result<M> {
        self.batch::<false>(b, precision, Filter::Truncate(None))
    }

    /// As [`Self::solve_matrix`] with the cutoff of [`Self::rank_with_rcond`].
    pub fn solve_matrix_with_rcond(&self, b: &M, precision: u64, rcond: &Float) -> Result<M> {
        self.batch::<false>(b, precision, Filter::Truncate(Some(rcond)))
    }

    /// Apply [`Self::solve_ridge`] to each column with the same penalty.
    pub fn solve_matrix_ridge(&self, b: &M, precision: u64, lambda: &Float) -> Result<M> {
        self.batch::<false>(b, precision, Filter::Ridge(lambda))
    }

    /// Parallel version of [`Self::solve_matrix`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn solve_matrix_parallel(&self, b: &M, precision: u64) -> Result<M> {
        self.batch::<true>(b, precision, Filter::Truncate(None))
    }

    /// Parallel version of [`Self::solve_matrix_with_rcond`].
    #[cfg(feature = "parallel")]
    pub fn solve_matrix_with_rcond_parallel(
        &self,
        b: &M,
        precision: u64,
        rcond: &Float,
    ) -> Result<M> {
        self.batch::<true>(b, precision, Filter::Truncate(Some(rcond)))
    }

    /// Parallel version of [`Self::solve_matrix_ridge`].
    #[cfg(feature = "parallel")]
    pub fn solve_matrix_ridge_parallel(&self, b: &M, precision: u64, lambda: &Float) -> Result<M> {
        self.batch::<true>(b, precision, Filter::Ridge(lambda))
    }

    /// Moore–Penrose pseudoinverse of the numerical rank approximation.
    /// Returns an `n × m` matrix. See [`Self::rank`].
    pub fn pseudoinverse(&self, precision: u64) -> Result<M> {
        self.prepare(precision, Filter::Truncate(None))?.pinv()
    }

    /// As [`Self::pseudoinverse`] with the cutoff of [`Self::rank_with_rcond`].
    pub fn pseudoinverse_with_rcond(&self, precision: u64, rcond: &Float) -> Result<M> {
        self.prepare(precision, Filter::Truncate(Some(rcond)))?
            .pinv()
    }
}

// One-shot fits retain extra bits in the factors. Validate parameters
// before starting the Jacobi sweeps, even when the budget is zero.
fn factor(a: &M, p: u64, limit: usize, filter: Filter<'_>) -> Result<ComplexSvd> {
    filter.check()?;
    let w = work(a.as_slice().iter(), a.rows().max(a.cols()), p)?;
    complex_svd(a, w, limit)
}

fn solve(a: &M, b: &[C], count: usize, p: u64, limit: usize, filter: Filter<'_>) -> Result<Vec<C>> {
    if a.rows().checked_mul(count) != Some(b.len()) {
        return Err(Error::Domain);
    }
    validate_inputs(b.iter())?;
    factor(a, p, limit, filter)?
        .prepare(p, filter)?
        .apply::<false>(b, count)
}

fn batch(a: &M, b: &M, p: u64, limit: usize, filter: Filter<'_>) -> Result<M> {
    if b.rows() != a.rows() {
        return Err(Error::Domain);
    }
    let data = solve(a, b.as_slice(), b.cols(), p, limit, filter)?;
    Ok(M::new(a.cols(), b.cols(), data))
}

/// Minimum-norm complex least-squares solution via a guarded thin SVD.
/// Minimizes `‖A x − b‖₂` at the numerical rank of A. Singular values
/// at or below `2^(-precision) σ_max` are discarded. A length mismatch
/// or nonfinite input gives [`Error::Domain`]. For the sweep budget and
/// accuracy limits see [`complex_svd`]. For repeated fits use [`ComplexSvd::solve`].
///
/// ```
/// use puremp::{Complex, Float, Matrix, RoundingMode::Nearest, linalg::complex_least_squares};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let z = |a,b| Complex::new(f(a),f(b));
/// let a = Matrix::new(1, 2, vec![z(1.,0.), z(0.,1.)]);
/// let x = complex_least_squares(&a, &[z(6.,0.)], 96, 16)?;
/// assert_eq!(x, [z(3.,0.), z(0.,-3.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn complex_least_squares(a: &M, b: &[C], precision: u64, max_sweeps: usize) -> Result<Vec<C>> {
    solve(a, b, 1, precision, max_sweeps, Filter::Truncate(None))
}

/// As [`complex_least_squares`] with the relative cutoff of [`ComplexSvd::rank_with_rcond`].
pub fn complex_least_squares_with_rcond(
    a: &M,
    b: &[C],
    precision: u64,
    max_sweeps: usize,
    rcond: &Float,
) -> Result<Vec<C>> {
    solve(
        a,
        b,
        1,
        precision,
        max_sweeps,
        Filter::Truncate(Some(rcond)),
    )
}

/// Apply [`complex_least_squares`] to all columns of `b` with one guarded SVD.
pub fn complex_least_squares_matrix(a: &M, b: &M, precision: u64, max_sweeps: usize) -> Result<M> {
    batch(a, b, precision, max_sweeps, Filter::Truncate(None))
}

/// Complex ridge regression via a guarded SVD. Minimizes
/// `‖A x − b‖₂² + λ² ‖x‖₂²`. See [`ComplexSvd::solve_ridge`].
pub fn complex_ridge_least_squares(
    a: &M,
    b: &[C],
    precision: u64,
    max_sweeps: usize,
    lambda: &Float,
) -> Result<Vec<C>> {
    solve(a, b, 1, precision, max_sweeps, Filter::Ridge(lambda))
}

/// Apply [`complex_ridge_least_squares`] to all columns with one guarded SVD.
pub fn complex_ridge_least_squares_matrix(
    a: &M,
    b: &M,
    precision: u64,
    max_sweeps: usize,
    lambda: &Float,
) -> Result<M> {
    batch(a, b, precision, max_sweeps, Filter::Ridge(lambda))
}

/// Moore–Penrose pseudoinverse at the numerical rank used by
/// [`complex_least_squares`]. Returns an `n × m` matrix for `m × n` input.
pub fn complex_pseudoinverse(a: &M, precision: u64, max_sweeps: usize) -> Result<M> {
    factor(a, precision, max_sweeps, Filter::Truncate(None))?.pseudoinverse(precision)
}

/// As [`complex_pseudoinverse`] with the cutoff of [`ComplexSvd::rank_with_rcond`].
pub fn complex_pseudoinverse_with_rcond(
    a: &M,
    precision: u64,
    max_sweeps: usize,
    rcond: &Float,
) -> Result<M> {
    factor(a, precision, max_sweeps, Filter::Truncate(Some(rcond)))?
        .pseudoinverse_with_rcond(precision, rcond)
}

fn condition(a: &M, p: u64, limit: usize, rcond: Option<&Float>) -> Result<Float> {
    if a.as_slice().is_empty() {
        return Err(Error::Domain);
    }
    Filter::Truncate(rcond).check()?;
    let w = work(a.as_slice().iter(), a.rows().max(a.cols()), p)?;
    ratio(&complex_singular_values(a, w, limit)?, p, rcond)
}

/// Spectral condition number `σ_max / σ_min` without forming singular vectors.
/// A deficient rank at the cutoff of [`complex_least_squares`] gives
/// positive infinity. Empty input gives [`Error::Domain`].
pub fn complex_condition_number(a: &M, precision: u64, max_sweeps: usize) -> Result<Float> {
    condition(a, precision, max_sweeps, None)
}

/// As [`complex_condition_number`] with the cutoff of [`ComplexSvd::rank_with_rcond`].
pub fn complex_condition_number_with_rcond(
    a: &M,
    precision: u64,
    max_sweeps: usize,
    rcond: &Float,
) -> Result<Float> {
    condition(a, precision, max_sweeps, Some(rcond))
}
