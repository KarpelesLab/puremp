//! Least squares, regularization and diagnostics from a thin real SVD.

use super::{
    RowCost, Svd, check_rcond, guarded_precision, one, singular_values, svd, update_blocks,
    validate, working_precision,
};
use crate::{
    Error, Float, FloatScratch, Matrix, Result,
    RoundingMode::{Nearest, TowardNegative},
};
use alloc::vec::Vec;

#[cfg(feature = "complex")]
pub(super) mod complex;

// Round down to the widest stored nonzero precision. No stored value
// can lie strictly between this number and the exact cutoff. A zero
// needs no significand and can carry an arbitrarily large precision.
fn relative_rank(values: &[Float], rcond: &Float) -> Result<usize> {
    let Some(bits) = values
        .iter()
        .take_while(|s| !s.is_zero())
        .map(Float::precision)
        .max()
    else {
        return Ok(0);
    };
    if bits >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    let cutoff = values[0].checked_mul(rcond, bits, TowardNegative)?;
    Ok(values.partition_point(|s| s > &cutoff))
}

fn rank(values: &[Float], p: u64, rcond: Option<&Float>) -> Result<usize> {
    if let Some(r) = rcond {
        return relative_rank(values, r);
    }
    let Some(largest) = values.first() else {
        return Ok(0);
    };
    let cutoff = largest.checked_ldexp(-i128::from(p))?;
    Ok(values.partition_point(|s| s > &cutoff))
}

fn ratio(values: &[Float], p: u64, rcond: Option<&Float>) -> Result<Float> {
    let smallest = values.last().ok_or(Error::Domain)?;
    if rank(values, p, rcond)? < values.len() {
        return Ok(Float::infinity(p));
    }
    values[0].checked_div(smallest, p, Nearest)
}

#[derive(Clone, Copy)]
enum Filter<'a> {
    Truncate(Option<&'a Float>),
    Ridge(&'a Float),
}

impl Filter<'_> {
    fn check(self) -> Result<()> {
        match self {
            Self::Truncate(None) => Ok(()),
            Self::Truncate(Some(r)) => check_rcond(r),
            Self::Ridge(lambda) => {
                if lambda.is_sign_negative() && !lambda.is_zero() {
                    return Err(Error::Domain);
                }
                validate(core::slice::from_ref(lambda))
            }
        }
    }

    // Use the same singular directions for every right-hand side.
    fn scales(self, values: &[Float], p: u64, w: u64) -> Result<Vec<Float>> {
        let rcond = match self {
            Self::Truncate(r) => r,
            Self::Ridge(lambda) if lambda.is_zero() => None,
            Self::Ridge(lambda) => {
                let penalty = lambda.checked_mul(lambda, w, Nearest)?;
                return values
                    .iter()
                    .take_while(|s| !s.is_zero())
                    .map(|s| {
                        let denom = s.checked_fma(s, &penalty, w, Nearest)?;
                        s.checked_div(&denom, w, Nearest)
                    })
                    .collect();
            }
        };
        let retained = rank(values, p, rcond)?;
        let unit = one(1);
        values[..retained]
            .iter()
            .map(|s| unit.checked_div(s, w, Nearest))
            .collect()
    }
}

fn zeros(count: usize, p: u64) -> Result<Vec<Float>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| Error::ResourceLimit)?;
    out.resize(count, Float::zero(p));
    Ok(out)
}

struct Solve<'a> {
    f: &'a Svd,
    scales: Vec<Float>,
    p: u64,
    w: u64,
}

impl<'a> Solve<'a> {
    fn new(f: &'a Svd, filter: Filter<'_>, p: u64, w: u64) -> Result<Self> {
        Ok(Self {
            f,
            scales: filter.scales(&f.singular_values, p, w)?,
            p,
            w,
        })
    }

    // Store the reduced coordinates by right-hand side. Each projection
    // rounds just once, including cancellation between very distant terms.
    // The final multiplication by V writes directly to row-major output.
    fn apply<const PAR: bool>(&self, rhs: &[Float], count: usize) -> Result<Vec<Float>> {
        let (m, n, k, r) = (
            self.f.u.rows(),
            self.f.vt.cols(),
            self.f.u.cols(),
            self.scales.len(),
        );
        let mut out = zeros(n.checked_mul(count).ok_or(Error::Overflow)?, self.p)?;
        if r == 0 || count == 0 {
            return Ok(out);
        }
        // r <= m and the input has m * count elements.
        let mut reduced = Float::zeros(r * count, self.w);
        update_blocks::<PAR, _>(
            &mut reduced,
            r,
            RowCost::Uniform(m * r),
            2048,
            |start, block| {
                let mut work = FloatScratch::new();
                let mut dot = Float::zero(self.w);
                let mut column = Vec::with_capacity(m);
                let mut temp = Vec::new();
                for (j, weights) in (start..).zip(block.chunks_exact_mut(r)) {
                    let b = if count == 1 {
                        rhs
                    } else {
                        temp.clear();
                        temp.extend(rhs[j..].iter().step_by(count).cloned());
                        &temp
                    };
                    for (i, weight) in weights.iter_mut().enumerate() {
                        column.clear();
                        column.extend(self.f.u.as_slice()[i..].iter().step_by(k));
                        work.dot_column_into(&mut dot, b, &column, Nearest)?;
                        work.mul_into(weight, &dot, &self.scales[i], Nearest)?;
                    }
                }
                Ok(())
            },
        )?;
        update_blocks::<PAR, _>(
            &mut out,
            count,
            RowCost::Uniform(r * count),
            2048,
            |start, block| {
                let mut work = FloatScratch::new();
                let mut column = Vec::with_capacity(r);
                for (i, row) in (start..).zip(block.chunks_exact_mut(count)) {
                    column.clear();
                    column.extend(self.f.vt.as_slice()[i..].iter().step_by(n).take(r));
                    for (value, weights) in row.iter_mut().zip(reduced.chunks_exact(r)) {
                        work.dot_column_into(value, weights, &column, Nearest)?;
                    }
                }
                Ok(())
            },
        )?;
        Ok(out)
    }

    fn pinv(&self) -> Result<Matrix<Float>> {
        let (m, n, k, r) = (
            self.f.u.rows(),
            self.f.vt.cols(),
            self.f.u.cols(),
            self.scales.len(),
        );
        let mut out = Matrix::zeros_with_precision(n, m, self.p);
        if r == 0 {
            return Ok(out);
        }
        let mut work = FloatScratch::new();
        let mut scaled = Float::zeros(r, self.w);
        for (i, row) in out.as_mut_slice().chunks_exact_mut(m).enumerate() {
            for (j, x) in scaled.iter_mut().enumerate() {
                work.mul_into(x, &self.scales[j], self.f.vt.get(j, i), Nearest)?;
            }
            for (x, u) in row.iter_mut().zip(self.f.u.as_slice().chunks_exact(k)) {
                work.dot_into(x, &scaled, &u[..r], Nearest)?;
            }
        }
        Ok(out)
    }
}

/// Returns the minimum Euclidean norm solution minimizing `‖A x − b‖₂`
/// for the numerical rank of `A`. Handles rectangular and rank-deficient
/// matrices without forming the normal equations. The relative singular
/// value cutoff is `2^(-precision)`. See [`least_squares_with_rcond`] for
/// a custom threshold. Returns [`Error::Domain`] for a length mismatch or
/// nonfinite data. The other errors are those of [`svd`]. For repeated
/// fits, factor once at higher precision and call [`Svd::solve`].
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
    solve(a, b, 1, precision, max_sweeps, Filter::Truncate(None))
}

/// Minimum-norm fits for all columns of `b` using one guarded SVD.
/// For an `m × n` design and `m × s` observations, returns an `n × s`
/// matrix. Each column agrees with [`least_squares`] on that right-hand side.
pub fn least_squares_matrix(
    a: &Matrix<Float>,
    b: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
) -> Result<Matrix<Float>> {
    solve_batch(a, b, precision, max_sweeps, Filter::Truncate(None))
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
    solve(
        a,
        b,
        1,
        precision,
        max_sweeps,
        Filter::Truncate(Some(rcond)),
    )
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

/// Minimize `‖A x − b‖₂² + λ² ‖x‖₂²` with a finite, nonnegative `lambda`.
/// The penalty coefficient is the **square** of `lambda`. Each positive
/// singular value σ contributes with weight `σ/(σ² + λ²)` when λ is positive.
/// Zero λ uses the minimum-norm solution and cutoff of [`least_squares`].
/// Reuse [`Svd::solve_ridge`] for additional penalties or observations.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::ridge_least_squares};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let a = Matrix::new(2, 1, [3., 4.].map(f).to_vec());
/// let x = ridge_least_squares(&a, &[f(6.), f(8.)], 96, 0, &f(5.))?;
/// assert_eq!(x, [f(1.)]);
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn ridge_least_squares(
    a: &Matrix<Float>,
    b: &[Float],
    precision: u64,
    max_sweeps: usize,
    lambda: &Float,
) -> Result<Vec<Float>> {
    solve(a, b, 1, precision, max_sweeps, Filter::Ridge(lambda))
}

/// Apply [`ridge_least_squares`] to every column of `b` with a single
/// guarded SVD. Each fit minimizes `‖A x − bⱼ‖₂² + λ² ‖x‖₂²` with the
/// same finite nonnegative λ. Zero λ gives [`least_squares_matrix`].
pub fn ridge_least_squares_matrix(
    a: &Matrix<Float>,
    b: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
    lambda: &Float,
) -> Result<Matrix<Float>> {
    solve_batch(a, b, precision, max_sweeps, Filter::Ridge(lambda))
}

fn solve_batch(
    a: &Matrix<Float>,
    b: &Matrix<Float>,
    p: u64,
    limit: usize,
    filter: Filter<'_>,
) -> Result<Matrix<Float>> {
    if a.rows() != b.rows() {
        return Err(Error::Domain);
    }
    let data = solve(a, b.as_slice(), b.cols(), p, limit, filter)?;
    Ok(Matrix::new(a.cols(), b.cols(), data))
}

// One-shot operations keep guard bits in the factors as well as the
// Jacobi sweeps. Reusable factors have already rounded to their precision.
fn solve(
    a: &Matrix<Float>,
    b: &[Float],
    count: usize,
    p: u64,
    limit: usize,
    filter: Filter<'_>,
) -> Result<Vec<Float>> {
    if a.rows().checked_mul(count) != Some(b.len()) {
        return Err(Error::Domain);
    }
    validate(b)?;
    let w = working_precision(a, p)?;
    filter.check()?;
    Solve::new(&svd(a, w, limit)?, filter, p, w)?.apply::<false>(b, count)
}

fn pinv(a: &Matrix<Float>, p: u64, limit: usize, rcond: Option<&Float>) -> Result<Matrix<Float>> {
    let w = working_precision(a, p)?;
    let filter = Filter::Truncate(rcond);
    filter.check()?;
    Solve::new(&svd(a, w, limit)?, filter, p, w)?.pinv()
}

fn condition(a: &Matrix<Float>, p: u64, limit: usize, rcond: Option<&Float>) -> Result<Float> {
    if a.as_slice().is_empty() {
        return Err(Error::Domain);
    }
    let w = working_precision(a, p)?;
    Filter::Truncate(rcond).check()?;
    ratio(&singular_values(a, w, limit)?, p, rcond)
}

// The stored shape, ordering and sign rules apply to both real and complex factors.
fn spectrum<'a, T>(u: &Matrix<T>, values: &'a [Float], vt: &Matrix<T>) -> Result<&'a [Float]> {
    let k = values.len();
    if u.cols() != k || vt.rows() != k || u.rows().min(vt.cols()) != k {
        return Err(Error::Domain);
    }
    validate(values)?;
    if values.windows(2).any(|s| s[0] < s[1])
        || values
            .last()
            .is_some_and(|s| s.is_sign_negative() && !s.is_zero())
    {
        return Err(Error::Domain);
    }
    Ok(values)
}

impl Svd {
    fn spectrum(&self) -> Result<&[Float]> {
        spectrum(&self.u, &self.singular_values, &self.vt)
    }

    fn work(&self, p: u64) -> Result<u64> {
        guarded_precision(self.u.rows().max(self.vt.cols()), p)
    }

    /// Number of singular values strictly above `2^(-precision) σ_max`.
    /// Use the same precision as in [`Self::solve`] to predict its rank.
    pub fn rank(&self, precision: u64) -> Result<usize> {
        self.work(precision)?;
        rank(self.spectrum()?, precision, None)
    }

    /// Count stored singular values strictly greater than `rcond σ_max`.
    /// The finite relative threshold must be in `[0, 1]`.
    pub fn rank_with_rcond(&self, rcond: &Float) -> Result<usize> {
        check_rcond(rcond)?;
        relative_rank(self.spectrum()?, rcond)
    }

    /// Spectral condition number of the stored spectrum. Returns positive
    /// infinity for deficient [rank](Self::rank) and [`Error::Domain`] for
    /// an empty spectrum.
    pub fn condition_number(&self, precision: u64) -> Result<Float> {
        self.work(precision)?;
        ratio(self.spectrum()?, precision, None)
    }

    /// As [`Self::condition_number`] with the cutoff of [`Self::rank_with_rcond`].
    pub fn condition_number_with_rcond(&self, precision: u64, rcond: &Float) -> Result<Float> {
        self.work(precision)?;
        check_rcond(rcond)?;
        ratio(self.spectrum()?, precision, Some(rcond))
    }

    fn prepare(&self, p: u64, filter: Filter<'_>) -> Result<Solve<'_>> {
        let w = self.work(p)?;
        self.spectrum()?;
        filter.check()?;
        validate(self.u.as_slice())?;
        validate(self.vt.as_slice())?;
        Solve::new(self, filter, p, w)
    }

    fn vector(&self, b: &[Float], p: u64, filter: Filter<'_>) -> Result<Vec<Float>> {
        if b.len() != self.u.rows() {
            return Err(Error::Domain);
        }
        validate(b)?;
        self.prepare(p, filter)?.apply::<false>(b, 1)
    }

    /// Minimum-norm least-squares solution using [`Self::rank`] and the
    /// stored factors. For extra accuracy, compute [`svd`] with more bits
    /// than requested here. Returns [`Error::Domain`] for a length mismatch,
    /// malformed factors, nonfinite entries or zero output precision.
    ///
    /// ```
    /// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::svd};
    /// let f = |x| Float::from_f64(x, 160, Nearest);
    /// let a = Matrix::new(1, 2, vec![f(1.), f(1.)]);
    /// let factors = svd(&a, 160, 16)?;
    /// assert_eq!(factors.solve(&[f(6.)], 96)?, [f(3.), f(3.)]);
    /// assert_eq!(factors.solve_ridge(&[f(6.)], 96, &f(2.))?, [f(1.), f(1.)]);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn solve(&self, b: &[Float], precision: u64) -> Result<Vec<Float>> {
        self.vector(b, precision, Filter::Truncate(None))
    }

    /// As [`Self::solve`] with the cutoff of [`Self::rank_with_rcond`].
    pub fn solve_with_rcond(
        &self,
        b: &[Float],
        precision: u64,
        rcond: &Float,
    ) -> Result<Vec<Float>> {
        self.vector(b, precision, Filter::Truncate(Some(rcond)))
    }

    /// Minimize `‖A x − b‖₂² + λ² ‖x‖₂²` with finite `lambda ≥ 0`.
    /// Positive λ weights every positive singular value by `σ/(σ² + λ²)`,
    /// without truncation. Zero λ gives [`Self::solve`].
    pub fn solve_ridge(&self, b: &[Float], precision: u64, lambda: &Float) -> Result<Vec<Float>> {
        self.vector(b, precision, Filter::Ridge(lambda))
    }

    fn batch<const PAR: bool>(
        &self,
        rhs: &Matrix<Float>,
        p: u64,
        filter: Filter<'_>,
    ) -> Result<Matrix<Float>> {
        if rhs.rows() != self.u.rows() {
            return Err(Error::Domain);
        }
        validate(rhs.as_slice())?;
        let data = self
            .prepare(p, filter)?
            .apply::<PAR>(rhs.as_slice(), rhs.cols())?;
        Ok(Matrix::new(self.vt.cols(), rhs.cols(), data))
    }

    /// Solve for every column of an `m × s` matrix of observations.
    /// Returns the `n × s` matrix of [`Self::solve`] results.
    pub fn solve_matrix(&self, rhs: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
        self.batch::<false>(rhs, precision, Filter::Truncate(None))
    }

    /// As [`Self::solve_matrix`] with the cutoff of [`Self::rank_with_rcond`].
    pub fn solve_matrix_with_rcond(
        &self,
        rhs: &Matrix<Float>,
        precision: u64,
        rcond: &Float,
    ) -> Result<Matrix<Float>> {
        self.batch::<false>(rhs, precision, Filter::Truncate(Some(rcond)))
    }

    /// Apply [`Self::solve_ridge`] to each column with the same λ² penalty.
    pub fn solve_matrix_ridge(
        &self,
        rhs: &Matrix<Float>,
        precision: u64,
        lambda: &Float,
    ) -> Result<Matrix<Float>> {
        self.batch::<false>(rhs, precision, Filter::Ridge(lambda))
    }

    /// As [`Self::solve_matrix`], projecting independent right-hand sides
    /// and evaluating independent output rows in parallel.
    #[cfg(feature = "parallel")]
    pub fn solve_matrix_parallel(
        &self,
        rhs: &Matrix<Float>,
        precision: u64,
    ) -> Result<Matrix<Float>> {
        self.batch::<true>(rhs, precision, Filter::Truncate(None))
    }

    /// Parallel version of [`Self::solve_matrix_with_rcond`].
    #[cfg(feature = "parallel")]
    pub fn solve_matrix_with_rcond_parallel(
        &self,
        rhs: &Matrix<Float>,
        precision: u64,
        rcond: &Float,
    ) -> Result<Matrix<Float>> {
        self.batch::<true>(rhs, precision, Filter::Truncate(Some(rcond)))
    }

    /// Parallel version of [`Self::solve_matrix_ridge`].
    #[cfg(feature = "parallel")]
    pub fn solve_matrix_ridge_parallel(
        &self,
        rhs: &Matrix<Float>,
        precision: u64,
        lambda: &Float,
    ) -> Result<Matrix<Float>> {
        self.batch::<true>(rhs, precision, Filter::Ridge(lambda))
    }

    /// Form the `n × m` Moore–Penrose pseudoinverse at [`Self::rank`].
    pub fn pseudoinverse(&self, precision: u64) -> Result<Matrix<Float>> {
        self.prepare(precision, Filter::Truncate(None))?.pinv()
    }

    /// As [`Self::pseudoinverse`] with the cutoff of [`Self::rank_with_rcond`].
    pub fn pseudoinverse_with_rcond(&self, precision: u64, rcond: &Float) -> Result<Matrix<Float>> {
        self.prepare(precision, Filter::Truncate(Some(rcond)))?
            .pinv()
    }
}
