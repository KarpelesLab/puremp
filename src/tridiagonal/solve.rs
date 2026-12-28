//! Partial pivoting on three bands with at most one extra fill diagonal.

use alloc::{vec, vec::Vec};
use core::mem::swap;

use crate::{Error, Float, FloatScratch, Int, Result, RoundingMode::Nearest};

fn working(n: usize, p: u64) -> Result<u64> {
    if p == 0 {
        return Err(Error::Domain);
    }
    let w = p
        .checked_add(32 + u64::from(usize::BITS - n.leading_zeros()))
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

fn check(x: &Float) -> Result<()> {
    if !x.is_finite() {
        return Err(Error::Domain);
    }
    if x.exponent()
        .is_some_and(|e| (i128::from(e) + i128::from(x.precision()) - 1).abs() >= 1 << 59)
    {
        return Err(Error::Overflow);
    }
    Ok(())
}

/// Pivoted factors of a real tridiagonal matrix. Construct with
/// [`tridiagonal_lu`]. The factors retain guard bits across solves.
#[derive(Clone, Debug, PartialEq)]
pub struct TridiagonalLu {
    // Negated multipliers and upper bands allow fused updates of the RHS.
    lower: Vec<Float>,
    diag: Vec<Float>,
    upper: Vec<Float>,
    second: Vec<Float>,
    swaps: Vec<bool>,
    precision: u64,
    work: u64,
}

/// Factor a real tridiagonal matrix with partial row pivoting in linear
/// time and storage. For a diagonal of length n, supply n−1 entries each
/// immediately below and above it. All three slices may be empty.
///
/// The output of [`TridiagonalLu::solve`] uses `precision` bits. The
/// factorization retains the greater of the input and output precisions
/// plus guard bits. Severe cancellation in a pivot triggers one retry
/// with extra bits. The result is numerical and accuracy depends on
/// conditioning. Increase precision to check a sensitive solve.
///
/// Returns [`Error::Domain`] for bad dimensions, zero precision, nonfinite
/// inputs or a singular or numerically unresolved pivot. A leading binary
/// exponent of magnitude at least 2⁵⁹ gives [`Error::Overflow`]. Working
/// precision above 2³⁰−1 bits gives [`Error::ResourceLimit`].
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, tridiagonal_lu};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let a = tridiagonal_lu(&[f(1.)], &[f(0.), f(2.)], &[f(3.)], 96)?;
/// assert_eq!(a.solve(&[f(6.), f(5.)])?, [f(1.), f(2.)]);
/// assert_eq!(a.determinant()?, f(-3.));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn tridiagonal_lu(
    lower: &[Float],
    diagonal: &[Float],
    upper: &[Float],
    precision: u64,
) -> Result<TridiagonalLu> {
    let n = diagonal.len();
    if lower.len() != n.saturating_sub(1) || upper.len() != lower.len() || precision == 0 {
        return Err(Error::Domain);
    }
    let mut bits = precision;
    for x in lower.iter().chain(diagonal).chain(upper) {
        check(x)?;
        bits = bits.max(x.precision());
    }
    let w = working(n, bits)?;
    let attempt = |w| TridiagonalLu::factor(lower, diagonal, upper, precision, w);
    match attempt(w) {
        Err(Error::NoConvergence) => {
            let retry = working(n, 2 * bits)?;
            match attempt(retry) {
                Err(Error::NoConvergence) => Err(Error::Domain),
                result => result,
            }
        }
        result => result,
    }
}

impl TridiagonalLu {
    fn factor(l: &[Float], d: &[Float], u: &[Float], precision: u64, w: u64) -> Result<Self> {
        let n = d.len();
        let copy = |xs: &[Float]| -> Result<Vec<_>> {
            xs.iter().map(|v| v.checked_round(w, Nearest)).collect()
        };
        let (mut lower, mut diag, mut upper) = (copy(l)?, copy(d)?, copy(u)?);
        let mut second = vec![Float::zero(w); n.saturating_sub(2)];
        let mut swaps = vec![false; lower.len()];
        let mut scratch = FloatScratch::new();
        let mut tmp = Float::zero(w);
        // All nonzero significands now have w bits. Compare magnitudes
        // without allocating copies, treating zero as the smallest.
        fn magnitude(x: &Float) -> (Option<i64>, Option<&crate::Nat>) {
            (x.exponent(), x.significand())
        }
        for i in 0..lower.len() {
            // No other row can contain a nonzero entry in column i.
            if magnitude(&lower[i]) > magnitude(&diag[i]) {
                swaps[i] = true;
                swap(&mut lower[i], &mut diag[i]);
                swap(&mut upper[i], &mut diag[i + 1]);
                if i < second.len() {
                    swap(&mut second[i], &mut upper[i + 1]);
                }
            }
            if diag[i].is_zero() {
                return Err(Error::Domain);
            }
            if lower[i].is_zero() {
                continue;
            }
            scratch.div_into(&mut tmp, &lower[i], &diag[i], Nearest)?;
            tmp.neg_assign();
            swap(&mut lower[i], &mut tmp);
            scratch.fma_into(&mut tmp, &lower[i], &upper[i], &diag[i + 1], Nearest)?;
            // A rounded multiplier can give a spurious nonzero pivot
            // on a dependent row. Allow an adjacent row to rescue it.
            if let Some(e) = diag[i + 1].exponent() {
                let threshold = e - (w - precision - 8) as i64;
                let small = |x: &Float| x.exponent().is_none_or(|v| v < threshold);
                if small(&tmp) && lower.get(i + 1).is_none_or(small) {
                    return Err(Error::NoConvergence);
                }
            }
            swap(&mut diag[i + 1], &mut tmp);
            if swaps[i] && i < second.len() {
                upper[i + 1] = lower[i].checked_mul(&second[i], w, Nearest)?;
            }
        }
        if diag.last().is_some_and(Float::is_zero) {
            return Err(Error::Domain);
        }
        for x in upper.iter_mut().chain(&mut second) {
            x.neg_assign();
        }
        Ok(Self {
            lower,
            diag,
            upper,
            second,
            swaps,
            precision,
            work: w,
        })
    }

    /// Matrix order.
    pub fn order(&self) -> usize {
        self.diag.len()
    }

    /// Output precision of solutions and determinants, in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Determinant from the pivot signs and diagonal of U.
    pub fn determinant(&self) -> Result<Float> {
        let mut det = Float::from_int(&Int::ONE, self.work, Nearest);
        // Keep an independent scale so that a prefix of the product
        // can overflow the binary exponent range and later cancel.
        let mut scale = 0i128;
        let mut tmp = Float::zero(self.work);
        let mut scratch = FloatScratch::new();
        for value in &self.diag {
            scratch.mul_into(&mut tmp, &det, value, Nearest)?;
            swap(&mut det, &mut tmp);
            let e = i128::from(det.exponent().unwrap()) + i128::from(self.work) - 1;
            scale += e;
            det.checked_ldexp_assign(-e)?;
        }
        if self.swaps.iter().filter(|&&x| x).count() % 2 == 1 {
            det.neg_assign();
        }
        det.round_assign(self.precision, Nearest)?;
        det.checked_ldexp_assign(scale)?;
        Ok(det)
    }

    /// Solve A x = b in linear time. The right-hand side must be finite
    /// and match the matrix order or [`Error::Domain`] is returned.
    pub fn solve(&self, b: &[Float]) -> Result<Vec<Float>> {
        self.apply(b, 1, false)
    }

    /// Solve Aᵀ x = b with the same factors and input rules as [`Self::solve`].
    pub fn solve_transpose(&self, b: &[Float]) -> Result<Vec<Float>> {
        self.apply(b, 1, true)
    }

    fn apply(&self, b: &[Float], width: usize, transpose: bool) -> Result<Vec<Float>> {
        let n = self.order();
        if b.len() != n * width {
            return Err(Error::Domain);
        }
        if b.is_empty() {
            return Ok(Vec::new());
        }
        let mut x = Vec::with_capacity(b.len());
        for v in b {
            check(v)?;
            x.push(v.checked_round(self.work, Nearest)?);
        }
        let mut temp = Float::zero(self.work);
        let mut scratch = FloatScratch::new();
        // Each row stores the same unknown across all right-hand sides.
        // Visit those entries together and reuse the scalar temporaries.
        let exchange = |x: &mut [Float], i: usize| {
            let (before, after) = x.split_at_mut((i + 1) * width);
            before[i * width..].swap_with_slice(&mut after[..width]);
        };
        let mut update = |x: &mut [Float], i: usize, j: usize, c: &Float| -> Result<()> {
            if !c.is_zero() {
                for k in 0..width {
                    let (a, b) = (i * width + k, j * width + k);
                    if !x[b].is_zero() {
                        scratch.fma_into(&mut temp, c, &x[b], &x[a], Nearest)?;
                        swap(&mut x[a], &mut temp);
                    }
                }
            }
            Ok(())
        };
        // The elimination is a product of alternating swaps and shears.
        // Transposing reverses the order of *both* operations.
        if !transpose {
            for i in 0..self.lower.len() {
                if self.swaps[i] {
                    exchange(&mut x, i);
                }
                update(&mut x, i + 1, i, &self.lower[i])?;
            }
        }
        let mut div = FloatScratch::new();
        let mut quotient = Float::zero(self.work);
        for j in 0..n {
            let i = if transpose { j } else { n - 1 - j };
            if j > 0 {
                let k = if transpose { i - 1 } else { i + 1 };
                update(&mut x, i, k, &self.upper[i.min(k)])?;
            }
            if j > 1 {
                let k = if transpose { i - 2 } else { i + 2 };
                update(&mut x, i, k, &self.second[i.min(k)])?;
            }
            for v in &mut x[i * width..(i + 1) * width] {
                div.div_into(&mut quotient, v, &self.diag[i], Nearest)?;
                swap(&mut quotient, v);
            }
        }
        if transpose {
            for i in (0..self.lower.len()).rev() {
                update(&mut x, i, i + 1, &self.lower[i])?;
                if self.swaps[i] {
                    exchange(&mut x, i);
                }
            }
        }
        for v in &mut x {
            v.round_assign(self.precision, Nearest)?;
        }
        Ok(x)
    }
}

#[cfg(feature = "linalg")]
impl TridiagonalLu {
    fn batch(&self, b: &crate::Matrix<Float>, transpose: bool) -> Result<crate::Matrix<Float>> {
        if b.rows() != self.order() {
            return Err(Error::Domain);
        }
        let data = self.apply(b.as_slice(), b.cols(), transpose)?;
        Ok(crate::Matrix::new(b.rows(), b.cols(), data))
    }

    /// Solve A X = B with one shared factorization. The right-hand sides
    /// are columns of B and the result has the same shape as B.
    pub fn solve_matrix(&self, b: &crate::Matrix<Float>) -> Result<crate::Matrix<Float>> {
        self.batch(b, false)
    }

    /// Solve Aᵀ X = B with one shared factorization.
    pub fn solve_transpose_matrix(&self, b: &crate::Matrix<Float>) -> Result<crate::Matrix<Float>> {
        self.batch(b, true)
    }

    /// Solve independent columns concurrently with serial rounding order.
    #[cfg(feature = "parallel")]
    pub fn solve_matrix_parallel(&self, b: &crate::Matrix<Float>) -> Result<crate::Matrix<Float>> {
        if b.rows() != self.order() {
            return Err(Error::Domain);
        }
        crate::parallel::solve::columns(b, 3 * b.rows(), |v| self.solve(v))
    }

    /// Parallel version of [`Self::solve_transpose_matrix`].
    #[cfg(feature = "parallel")]
    pub fn solve_transpose_matrix_parallel(
        &self,
        b: &crate::Matrix<Float>,
    ) -> Result<crate::Matrix<Float>> {
        if b.rows() != self.order() {
            return Err(Error::Domain);
        }
        crate::parallel::solve::columns(b, 3 * b.rows(), |v| self.solve_transpose(v))
    }
}
