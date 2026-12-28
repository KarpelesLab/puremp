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
        for i in 0..lower.len() {
            // No other row can contain a nonzero entry in column i.
            if lower[i].abs() > diag[i].abs() {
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
            lower[i] = -lower[i].checked_div(&diag[i], w, Nearest)?;
            let y = lower[i].checked_fma(&upper[i], &diag[i + 1], w, Nearest)?;
            // A rounded multiplier can give a spurious nonzero pivot
            // on a dependent row. Allow an adjacent row to rescue it.
            if let Some(e) = diag[i + 1].exponent() {
                let threshold = e - (w - precision - 8) as i64;
                let small = |x: &Float| x.exponent().is_none_or(|v| v < threshold);
                if small(&y) && lower.get(i + 1).is_none_or(small) {
                    return Err(Error::NoConvergence);
                }
            }
            diag[i + 1] = y;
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
        for value in &self.diag {
            det.mul_assign_round(value, Nearest)?;
        }
        if self.swaps.iter().filter(|&&x| x).count() % 2 == 1 {
            det.neg_assign();
        }
        det.checked_round(self.precision, Nearest)
    }

    /// Solve A x = b in linear time. The right-hand side must be finite
    /// and match the matrix order or [`Error::Domain`] is returned.
    pub fn solve(&self, b: &[Float]) -> Result<Vec<Float>> {
        self.apply(b, false)
    }

    /// Solve Aᵀ x = b with the same factors and input rules as [`Self::solve`].
    pub fn solve_transpose(&self, b: &[Float]) -> Result<Vec<Float>> {
        self.apply(b, true)
    }

    fn apply(&self, b: &[Float], transpose: bool) -> Result<Vec<Float>> {
        let n = self.order();
        if b.len() != n {
            return Err(Error::Domain);
        }
        let mut x = Vec::with_capacity(n);
        for v in b {
            check(v)?;
            x.push(v.checked_round(self.work, Nearest)?);
        }
        let mut temp = Float::zero(self.work);
        let mut scratch = FloatScratch::new();
        let mut update = |x: &mut [Float], i: usize, j: usize, c: &Float| -> Result<()> {
            if !c.is_zero() && !x[j].is_zero() {
                scratch.fma_into(&mut temp, c, &x[j], &x[i], Nearest)?;
                swap(&mut x[i], &mut temp);
            }
            Ok(())
        };
        // The elimination is a product of alternating swaps and shears.
        // Transposing reverses the order of *both* operations.
        if !transpose {
            for i in 0..self.lower.len() {
                if self.swaps[i] {
                    x.swap(i, i + 1);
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
            div.div_into(&mut quotient, &x[i], &self.diag[i], Nearest)?;
            swap(&mut quotient, &mut x[i]);
        }
        if transpose {
            for i in (0..self.lower.len()).rev() {
                update(&mut x, i, i + 1, &self.lower[i])?;
                if self.swaps[i] {
                    x.swap(i, i + 1);
                }
            }
        }
        for v in &mut x {
            v.round_assign(self.precision, Nearest)?;
        }
        Ok(x)
    }

    /// Solve all columns of a dense right-hand side with one factorization.
    #[cfg(feature = "linalg")]
    pub fn solve_matrix(&self, b: &crate::Matrix<Float>) -> Result<crate::Matrix<Float>> {
        if b.rows() != self.order() {
            return Err(Error::Domain);
        }
        let mut result = b.clone();
        if !b.as_slice().is_empty() {
            let mut column = Vec::with_capacity(b.rows());
            for j in 0..b.cols() {
                column.clear();
                column.extend((0..b.rows()).map(|i| b.get(i, j).clone()));
                for (i, value) in self.solve(&column)?.into_iter().enumerate() {
                    result.set(i, j, value);
                }
            }
        }
        Ok(result)
    }

    /// Solve independent columns concurrently with serial rounding order.
    #[cfg(all(feature = "linalg", feature = "parallel"))]
    pub fn solve_matrix_parallel(&self, b: &crate::Matrix<Float>) -> Result<crate::Matrix<Float>> {
        if b.rows() != self.order() {
            return Err(Error::Domain);
        }
        crate::parallel::solve::columns(b, 3 * b.rows(), |v| self.solve(v))
    }
}
