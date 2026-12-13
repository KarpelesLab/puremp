//! Direct factorizations and triangular solves.

use super::{
    Error, Float, Matrix, Nearest, Result, Vec, extreme_exponent, one, rounded, working_precision,
};

/// LU factors with partial row pivoting, satisfying `P A ≈ L U`.
#[derive(Clone, Debug, PartialEq)]
pub struct Lu {
    /// Unit lower triangular matrix.
    pub l: Matrix<Float>,
    /// Upper triangular matrix.
    pub u: Matrix<Float>,
    /// Row `i` of `P A` is row `permutation[i]` of `A`.
    pub permutation: Vec<usize>,
}

/// Cholesky factor of a symmetric positive definite matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Cholesky {
    /// Lower triangular matrix with positive diagonal, `A ≈ L Lᵀ`.
    pub l: Matrix<Float>,
}

fn work(a: &Matrix<Float>, p: u64) -> Result<u64> {
    if p == 0 || !a.is_square() {
        return Err(Error::Domain);
    }
    let max = a.as_slice().iter().map(Float::precision).max().unwrap_or(0);
    working_precision(a, p.max(max))
}

fn swap_rows(a: &mut Matrix<Float>, i: usize, j: usize, cols: core::ops::Range<usize>) {
    for col in cols {
        let x = a.get(i, col).clone();
        a.set(i, col, a.get(j, col).clone());
        a.set(j, col, x);
    }
}

/// Factors a square matrix with partial row pivoting in cubic time.
///
/// Selects the largest absolute entry remaining in the pivot column.
/// A nonsquare matrix or zero computed pivot gives [`Error::Domain`].
/// A small nonzero pivot is retained. Rounding may conceal exact singularity
/// or make a nearly singular matrix appear singular. Use [`super::svd`]
/// for numerical rank decisions.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::lu};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let a = Matrix::new(2, 2, [0., 1., 2., 3.].map(f).to_vec());
/// let factors = lu(&a, 96)?;
/// assert_eq!(factors.permutation, [1, 0]);
/// assert_eq!(factors.solve(&[f(1.), f(7.)], 96)?, [f(2.), f(1.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn lu(a: &Matrix<Float>, precision: u64) -> Result<Lu> {
    let w = work(a, precision)?;
    let n = a.rows();
    let mut u = rounded(a, w);
    let mut l = Matrix::identity_like(&one(w), n);
    let mut permutation: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut pivot = k;
        for i in k + 1..n {
            if u.get(i, k).abs() > u.get(pivot, k).abs() {
                pivot = i;
            }
        }
        if u.get(pivot, k).is_zero() {
            return Err(Error::Domain);
        }
        if k != pivot {
            swap_rows(&mut u, k, pivot, k..n);
            swap_rows(&mut l, k, pivot, 0..k);
            permutation.swap(k, pivot);
        }
        for i in k + 1..n {
            if u.get(i, k).is_zero() {
                continue;
            }
            let factor = u.get(i, k).checked_div(u.get(k, k), w, Nearest)?;
            let neg = factor.neg();
            l.set(i, k, factor);
            u.set(i, k, Float::zero(w));
            for j in k + 1..n {
                let update = neg.checked_fma(u.get(k, j), u.get(i, j), w, Nearest)?;
                u.set(i, j, update);
            }
        }
    }
    Ok(Lu {
        l: rounded(&l, precision),
        u: rounded(&u, precision),
        permutation,
    })
}

/// Factors an exactly symmetric positive definite real matrix in cubic time.
///
/// Uses lower-triangular updates to form the Schur complements, then scales
/// each column by the square root of its pivot. Checks symmetry at the
/// original input precision. A nonsquare, nonsymmetric input or a nonpositive
/// computed pivot gives [`Error::Domain`]. Near the boundary, finite
/// precision can affect the sign of a pivot. This is a numerical test.
pub fn cholesky(a: &Matrix<Float>, precision: u64) -> Result<Cholesky> {
    let w = work(a, precision)?;
    let n = a.rows();
    if (0..n).any(|i| (0..i).any(|j| a.get(i, j) != a.get(j, i))) {
        return Err(Error::Domain);
    }
    let mut s = rounded(a, w);
    let mut l = Matrix::filled(Float::zero(w), n, n);
    for k in 0..n {
        let d = s.get(k, k).clone();
        if d.is_sign_negative() || d.is_zero() {
            return Err(Error::Domain);
        }
        let diag = d.checked_sqrt(w, Nearest)?;
        l.set(k, k, diag.clone());
        for i in k + 1..n {
            if s.get(i, k).is_zero() {
                continue;
            }
            let factor = s.get(i, k).checked_div(&d, w, Nearest)?;
            l.set(i, k, factor.checked_mul(&diag, w, Nearest)?);
            let neg = -factor;
            for j in k + 1..=i {
                let update = neg.checked_fma(s.get(j, k), s.get(i, j), w, Nearest)?;
                s.set(i, j, update);
            }
        }
    }
    Ok(Cholesky {
        l: rounded(&l, precision),
    })
}

// The lower triangle is always L. The upper triangle is U or Lᵀ.
fn substitute(
    l: &Matrix<Float>,
    u: Option<&Matrix<Float>>,
    mut x: Vec<Float>,
    p: u64,
) -> Result<Vec<Float>> {
    if x.len() != l.rows() || x.iter().any(|v| !v.is_finite()) {
        return Err(Error::Domain);
    }
    if x.iter().any(extreme_exponent) {
        return Err(Error::Overflow);
    }
    let mut w = work(l, p)?;
    if let Some(u) = u {
        if u.rows() != l.rows() {
            return Err(Error::Domain);
        }
        w = w.max(work(u, p)?);
    }
    for i in 0..x.len() {
        let diag = l.get(i, i);
        if diag.is_zero() || diag.is_sign_negative() || u.is_some_and(|u| u.get(i, i).is_zero()) {
            return Err(Error::Domain);
        }
        let mut y = x[i].round(w, Nearest);
        for (j, v) in x[..i].iter().enumerate() {
            y = l.get(i, j).neg().checked_fma(v, &y, w, Nearest)?;
        }
        x[i] = y.checked_div(diag, w, Nearest)?;
    }
    for i in (0..x.len()).rev() {
        let mut y = x[i].clone();
        for (j, v) in x.iter().enumerate().skip(i + 1) {
            let a = u.map_or_else(|| l.get(j, i), |u| u.get(i, j));
            y = a.neg().checked_fma(v, &y, w, Nearest)?;
        }
        x[i] = y.checked_div(u.unwrap_or(l).get(i, i), w, Nearest)?;
    }
    Ok(x.into_iter().map(|x| x.round(p, Nearest)).collect())
}

impl Lu {
    /// Solves `A x = b` using the stored factors in quadratic time.
    /// Returns [`Error::Domain`] on a length mismatch, nonfinite data,
    /// invalid permutation, malformed factor dimensions or zero diagonal.
    /// Factor precision can limit accuracy even when requesting more bits.
    pub fn solve(&self, b: &[Float], precision: u64) -> Result<Vec<Float>> {
        if self.permutation.len() != b.len() {
            return Err(Error::Domain);
        }
        let mut seen = alloc::vec![false;b.len()];
        let mut x = Vec::with_capacity(b.len());
        for &i in &self.permutation {
            if i >= b.len() || seen[i] {
                return Err(Error::Domain);
            }
            seen[i] = true;
            x.push(b[i].clone());
        }
        substitute(&self.l, Some(&self.u), x, precision)
    }
}

impl Cholesky {
    /// Solves `A x = b` with two triangular substitutions in quadratic time.
    /// Returns [`Error::Domain`] for inconsistent dimensions, nonfinite data
    /// or nonpositive factor diagonal. Accuracy depends on factor precision.
    pub fn solve(&self, b: &[Float], precision: u64) -> Result<Vec<Float>> {
        substitute(&self.l, None, b.to_vec(), precision)
    }
}
