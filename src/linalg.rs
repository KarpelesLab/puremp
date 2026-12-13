//! Dense real matrix factorizations at arbitrary binary precision.
//!
//! * [`qr`] computes a thin Householder QR factorization.
//! * [`svd`] computes a thin singular value decomposition by one-sided Jacobi
//!   rotations.
//! * [`symmetric_eigen`] computes the eigenvalues and eigenvectors of an
//!   exactly symmetric real matrix by two-sided Jacobi rotations.
//!
//! The precision argument is the number of bits in each output entry.
//! Calculations use nearest-even rounding with guard bits. The results are
//! approximations. Ill-conditioning can cost relative accuracy, particularly
//! for small eigenvalues and individual vectors in clustered eigenspaces.
//! Increase the precision to check the stability of a result. Signs of
//! individual vectors and bases of repeated eigenspaces are not unique.
//!
//! All three routines accept empty matrices. They return [`Error::Domain`]
//! for nonfinite inputs or zero precision and [`Error::Overflow`] if the
//! working precision cannot be represented. As with [`Float`] arithmetic,
//! the exponents of all intermediates must fit in `i64`.
//!
//! ```
//! use puremp::{Float, Int, Matrix, RoundingMode::Nearest, linalg::symmetric_eigen};
//! let entries = [2, 1, 1, 2].map(|x| Float::from_int(&Int::from(x), 128, Nearest));
//! let a = Matrix::new(2, 2, entries.to_vec());
//! let eigen = symmetric_eigen(&a, 128, 16)?;
//! assert_eq!(eigen.values, [1, 3].map(|x| Float::from_int(&Int::from(x), 128, Nearest)));
//! # Ok::<(), puremp::Error>(())
//! ```

use alloc::vec::Vec;

use crate::{Error, Float, Int, Matrix, Result, RoundingMode::Nearest};

/// Thin QR factors of an `m × n` matrix, with `k = min(m,n)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Qr {
    /// An `m × k` matrix with orthonormal columns.
    pub q: Matrix<Float>,
    /// A `k × n` upper trapezoidal matrix.
    pub r: Matrix<Float>,
}

/// Thin singular value decomposition of an `m × n` matrix, with `k = min(m,n)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    /// An `m × k` matrix of orthonormal left singular vectors as columns.
    pub u: Matrix<Float>,
    /// The `k` nonnegative singular values, largest first.
    pub singular_values: Vec<Float>,
    /// A `k × n` matrix of orthonormal right singular vectors as rows.
    pub vt: Matrix<Float>,
}

/// Spectral decomposition of a real symmetric matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues in ascending order, including multiplicities.
    pub values: Vec<Float>,
    /// Orthonormal eigenvectors as columns, in the same order as the values.
    pub vectors: Matrix<Float>,
}

fn one(p: u64) -> Float {
    Float::from_int(&Int::ONE, p, Nearest)
}

fn working_precision(a: &Matrix<Float>, precision: u64) -> Result<u64> {
    if precision == 0 || a.as_slice().iter().any(|x| !x.is_finite()) {
        return Err(Error::Domain);
    }
    let dim_bits = u64::from(usize::BITS - a.rows().max(a.cols()).leading_zeros());
    precision
        .checked_add(32 + dim_bits)
        .filter(|&w| w <= i64::MAX as u64 / 2)
        .ok_or(Error::Overflow)
}

// The sweeps target a relative tolerance 24 bits above the working
// rounding unit, leaving at least 8 extra bits after accumulation.
fn tolerance(w: u64) -> Float {
    Float::from_int_exp(&Int::ONE, 24 - w as i64, w, Nearest)
}

fn rounded(a: &Matrix<Float>, p: u64) -> Matrix<Float> {
    Matrix::new(
        a.rows(),
        a.cols(),
        a.as_slice().iter().map(|v| v.round(p, Nearest)).collect(),
    )
}

fn norm<'a>(values: impl Iterator<Item = &'a Float>, w: u64) -> Float {
    values
        .fold(Float::zero(w), |sum, v| sum + v * v)
        .sqrt(w, Nearest)
}

// Apply I - 2vvᵀ from the left on rows start.. and columns first_col...
fn reflect(a: &mut Matrix<Float>, v: &[Float], start: usize, first_col: usize) {
    let Some(first) = v.first() else { return };
    for col in first_col..a.cols() {
        let mut dot = Float::zero(first.precision());
        for (k, x) in v.iter().enumerate() {
            dot = dot + x * a.get(start + k, col);
        }
        let scale = &dot + &dot;
        for (k, x) in v.iter().enumerate() {
            let y = a.get(start + k, col) - &(x * &scale);
            a.set(start + k, col, y);
        }
    }
}

/// Factors `a ≈ Q R` using Householder reflections without pivoting.
/// Works for rectangular and rank-deficient matrices. The diagonal of
/// `R` may contain either sign. The algorithm requires
/// `O(m n min(m,n))` arithmetic operations and `O(m n)` space.
pub fn qr(a: &Matrix<Float>, precision: u64) -> Result<Qr> {
    let w = working_precision(a, precision)?;
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    let mut r = rounded(a, w);
    let mut reflectors = Vec::with_capacity(k);
    for col in 0..k {
        let mut v: Vec<Float> = (col..m).map(|i| r.get(i, col).clone()).collect();
        let length = norm(v.iter(), w);
        if length.is_zero() {
            reflectors.push(Vec::new());
            continue;
        }
        // Choose the sign that avoids cancellation in the leading entry.
        let alpha = if v[0].is_sign_negative() {
            length
        } else {
            -length
        };
        v[0] = &v[0] - &alpha;
        let scale = one(w) / norm(v.iter(), w);
        for x in &mut v {
            *x = &*x * &scale;
        }
        reflect(&mut r, &v, col, col + 1);
        r.set(col, col, alpha);
        for row in col + 1..k {
            r.set(row, col, Float::zero(w));
        }
        reflectors.push(v);
    }

    // Only form the first k columns of the orthogonal factor.
    let mut q = Matrix::filled(Float::zero(w), m, k);
    for col in (0..k).rev() {
        q.set(col, col, one(w));
        reflect(&mut q, &reflectors[col], col, col);
    }
    Ok(Qr {
        q: rounded(&q, precision),
        r: Matrix::new(
            k,
            n,
            r.as_slice()[..k * n]
                .iter()
                .map(|x| x.round(precision, Nearest))
                .collect(),
        ),
    })
}

struct Rotation {
    cos: Float,
    sin: Float,
    tan: Float,
}

impl Rotation {
    // Diagonalize [[a,c],[c,b]] using the tangent with magnitude ≤ 1.
    // The rationalized form avoids subtracting two nearly equal numbers.
    fn new(a: &Float, b: &Float, c: &Float) -> Self {
        let w = a.precision();
        let delta = b - a;
        let twice = c + c;
        let radius = (&delta * &delta + &twice * &twice).sqrt(w, Nearest);
        let mut tan = twice / (delta.abs() + radius);
        if delta.is_sign_negative() {
            tan = -tan;
        }
        let cos = one(w) / (one(w) + &tan * &tan).sqrt(w, Nearest);
        let sin = &cos * &tan;
        Self { cos, sin, tan }
    }

    fn pair(&self, x: &Float, y: &Float) -> (Float, Float) {
        (&self.cos * x - &self.sin * y, &self.sin * x + &self.cos * y)
    }

    fn columns(&self, a: &mut Matrix<Float>, i: usize, j: usize) {
        for row in 0..a.rows() {
            let (x, y) = self.pair(a.get(row, i), a.get(row, j));
            a.set(row, i, x);
            a.set(row, j, y);
        }
    }
}

// A sweep visits every unordered pair once. The last pass only tests
// convergence, so an already diagonal input needs a budget of zero.
fn sweeps(n: usize, limit: usize, mut visit: impl FnMut(usize, usize, bool) -> bool) -> Result<()> {
    for sweep in 0..=limit {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                if visit(i, j, sweep < limit) {
                    if sweep == limit {
                        return Err(Error::NoConvergence);
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            return Ok(());
        }
    }
    unreachable!()
}

/// Diagonalizes `a ≈ V diag(values) Vᵀ` by cyclic Jacobi rotations.
/// Returns [`Error::Domain`] for a nonsquare or nonsymmetric input. Symmetry
/// is checked at the original precision, before rounding.
///
/// Each sweep visits all pairs of coordinates. Convergence requires every
/// off-diagonal entry to be smaller in magnitude than the largest input
/// entry times the relative tolerance (at most `2^(-precision-8)`), or zero.
/// Returns [`Error::NoConvergence`] if this has not happened after
/// `max_sweeps` sweeps. A diagonal input needs no sweeps.
pub fn symmetric_eigen(
    a: &Matrix<Float>,
    precision: u64,
    max_sweeps: usize,
) -> Result<SymmetricEigen> {
    let w = working_precision(a, precision)?;
    let n = a.rows();
    if !a.is_square() || (0..n).any(|i| (0..i).any(|j| a.get(i, j) != a.get(j, i))) {
        return Err(Error::Domain);
    }
    let mut d = rounded(a, w);
    let mut vectors = Matrix::identity_like(&one(w), n);
    let scale = d
        .as_slice()
        .iter()
        .map(Float::abs)
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap_or_else(|| Float::zero(w));
    let threshold = tolerance(w) * scale;
    sweeps(n, max_sweeps, |i, j, rotate| {
        let c = d.get(i, j);
        if c.abs() <= threshold {
            return false;
        }
        if rotate {
            let (a, b) = (d.get(i, i), d.get(j, j));
            let rot = Rotation::new(a, b, c);
            let shift = &rot.tan * c;
            let (ai, bj) = (a - &shift, b + &shift);
            d.set(i, i, ai);
            d.set(j, j, bj);
            d.set(i, j, Float::zero(w));
            d.set(j, i, Float::zero(w));
            for k in 0..n {
                if k == i || k == j {
                    continue;
                }
                let (x, y) = rot.pair(d.get(k, i), d.get(k, j));
                d.set(k, i, x.clone());
                d.set(i, k, x);
                d.set(k, j, y.clone());
                d.set(j, k, y);
            }
            rot.columns(&mut vectors, i, j);
        }
        true
    })?;
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| d.get(i, i).partial_cmp(d.get(j, j)).unwrap());
    let mut sorted = Vec::with_capacity(n * n);
    for row in 0..n {
        sorted.extend(
            order
                .iter()
                .map(|&j| vectors.get(row, j).round(precision, Nearest)),
        );
    }
    Ok(SymmetricEigen {
        values: order
            .iter()
            .map(|&j| d.get(j, j).round(precision, Nearest))
            .collect(),
        vectors: Matrix::new(n, n, sorted),
    })
}

fn dot(a: &Matrix<Float>, i: usize, j: usize, w: u64) -> Float {
    (0..a.rows()).fold(Float::zero(w), |s, k| s + a.get(k, i) * a.get(k, j))
}

// A zero singular value leaves the left vector undetermined. Choose the
// coordinate axis with the largest projection onto the orthogonal complement,
// then project twice to remove roundoff along previous columns.
fn complete_column(u: &mut Matrix<Float>, j: usize, w: u64) -> Result<()> {
    let mut axis = 0;
    let mut best = one(w);
    for row in 0..u.rows() {
        let used = (0..j).fold(Float::zero(w), |s, k| s + u.get(row, k) * u.get(row, k));
        if used < best {
            axis = row;
            best = used;
            if best.is_zero() {
                break;
            }
        }
    }
    u.set(axis, j, one(w));
    for _ in 0..2 {
        for k in 0..j {
            let proj = dot(u, k, j, w);
            if !proj.is_zero() {
                for row in 0..u.rows() {
                    let x = u.get(row, j) - &(&proj * u.get(row, k));
                    u.set(row, j, x);
                }
            }
        }
    }
    let length = dot(u, j, j, w).sqrt(w, Nearest);
    if length.is_zero() {
        return Err(Error::NoConvergence);
    }
    for row in 0..u.rows() {
        u.set(row, j, u.get(row, j) / &length);
    }
    Ok(())
}

/// Computes `a ≈ U diag(singular_values) Vᵀ` by cyclic one-sided Jacobi
/// rotations. For a wide matrix the algorithm operates on the transpose.
/// Each sweep costs `O(m n min(m,n))` arithmetic operations.
///
/// Convergence requires the absolute inner product of each pair of columns
/// to be at most the product of their norms times a relative tolerance
/// no larger than `2^(-precision-8)`. Returns [`Error::NoConvergence`] if
/// `max_sweeps` does not suffice or a null space basis cannot be completed.
/// Singular values are never cut off at a fixed threshold. An exact rank
/// deficiency may appear numerically as very small positive values.
pub fn svd(a: &Matrix<Float>, precision: u64, max_sweeps: usize) -> Result<Svd> {
    let w = working_precision(a, precision)?;
    // An empty matrix may have an arbitrarily large other dimension.
    // Form the thin factors directly, without iterating over empty rows.
    if a.as_slice().is_empty() {
        return Ok(Svd {
            u: Matrix::new(a.rows(), 0, Vec::new()),
            singular_values: Vec::new(),
            vt: Matrix::new(0, a.cols(), Vec::new()),
        });
    }
    let transpose = a.rows() < a.cols();
    let mut b = if transpose {
        rounded(&a.transpose(), w)
    } else {
        rounded(a, w)
    };
    let (m, n) = (b.rows(), b.cols());
    let mut v = Matrix::identity_like(&one(w), n);
    let eps = tolerance(w);
    sweeps(n, max_sweeps, |i, j, rotate| {
        let c = dot(&b, i, j, w);
        if c.is_zero() {
            return false;
        }
        let ai = dot(&b, i, i, w);
        let bj = dot(&b, j, j, w);
        if c.abs() <= &eps * &(&ai * &bj).sqrt(w, Nearest) {
            return false;
        }
        if rotate {
            let rot = Rotation::new(&ai, &bj, &c);
            rot.columns(&mut b, i, j);
            rot.columns(&mut v, i, j);
        }
        true
    })?;

    let mut norms: Vec<_> = (0..n)
        .map(|j| (j, dot(&b, j, j, w).sqrt(w, Nearest)))
        .collect();
    norms.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
    let mut u = Matrix::filled(Float::zero(w), m, n);
    let mut vt = Vec::with_capacity(n * n);
    let mut singular_values = Vec::with_capacity(n);
    for (col, (j, s)) in norms.into_iter().enumerate() {
        if s.is_zero() {
            complete_column(&mut u, col, w)?;
        } else {
            for row in 0..m {
                u.set(row, col, b.get(row, j) / &s);
            }
        }
        singular_values.push(s.round(precision, Nearest));
        vt.extend((0..n).map(|k| v.get(k, j).round(precision, Nearest)));
    }
    let u = rounded(&u, precision);
    let vt = Matrix::new(n, n, vt);
    if transpose {
        Ok(Svd {
            u: vt.transpose(),
            singular_values,
            vt: u.transpose(),
        })
    } else {
        Ok(Svd {
            u,
            singular_values,
            vt,
        })
    }
}
