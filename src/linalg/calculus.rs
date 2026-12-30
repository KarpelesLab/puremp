//! Matrix functions evaluated using block identities.
use super::{
    Error, Float, Matrix, Nearest, Result,
    functions::{diagonal, solve, work},
    matrix_exp, matrix_log, matrix_sqrt, rounded, solve_sylvester,
};

type M = Matrix<Float>;

// Check the element count before forming a 2n × 2n matrix.
fn doubled(n: usize, p: u64) -> Result<M> {
    let m = n.checked_mul(2).ok_or(Error::ResourceLimit)?;
    if m.checked_mul(m).ok_or(Error::ResourceLimit)? > isize::MAX as usize / size_of::<Float>() {
        return Err(Error::ResourceLimit);
    }
    Ok(Matrix::zeros_with_precision(m, m, p))
}

fn upper_block(a: &M, col: usize, p: u64) -> Result<M> {
    let n = a.rows() / 2;
    let mut out = Matrix::zeros_with_precision(n, n, p);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, a.get(i, col + j).checked_round(p, Nearest)?);
        }
    }
    Ok(out)
}

fn pair(a: &M, p: u64, hyperbolic: bool) -> Result<(M, M)> {
    let w = work(a, p)?;
    let n = a.rows();
    if diagonal(a) {
        let mut s = Matrix::zeros_with_precision(n, n, p);
        let mut c = s.clone();
        for i in 0..n {
            let x = a.get(i, i);
            let (u, v) = if hyperbolic {
                (x.checked_sinh(p, Nearest)?, x.checked_cosh(p, Nearest)?)
            } else {
                x.checked_sin_cos(p, Nearest)?
            };
            s.set(i, i, u);
            c.set(i, i, v);
        }
        return Ok((s, c));
    }
    // Even powers of [0,A; ±A,0] have only diagonal blocks, odd
    // powers have only off-diagonal blocks. The sign selects sin or sinh.
    let mut b = doubled(n, w)?;
    for i in 0..n {
        for j in 0..n {
            let x = a.get(i, j);
            b.set(i, j + n, x.clone());
            b.set(i + n, j, if hyperbolic { x.clone() } else { -x });
        }
    }
    let e = matrix_exp(&b, w)?;
    Ok((upper_block(&e, n, p)?, upper_block(&e, 0, p)?))
}

/// Computes the real matrix sine and cosine together, in that order.
/// Uses one exponential of a real block matrix of twice the dimension.
/// A diagonal input uses scalar functions. The approximations have the
/// working limits and sensitivity to conditioning of [`matrix_exp`].
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::matrix_sin_cos};
/// let f = |x| Float::from_f64(x, 80, Nearest);
/// let a = Matrix::new(2,2,[0.,2.,0.,0.].map(f).to_vec());
/// let (s,c) = matrix_sin_cos(&a,80)?;
/// assert_eq!(s, a);
/// assert_eq!(c, Matrix::identity_like(&f(1.),2));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn matrix_sin_cos(a: &M, precision: u64) -> Result<(M, M)> {
    pair(a, precision, false)
}

/// Matrix sine. See [`matrix_sin_cos`] to obtain both results together.
pub fn matrix_sin(a: &M, precision: u64) -> Result<M> {
    matrix_sin_cos(a, precision).map(|x| x.0)
}

/// Matrix cosine. See [`matrix_sin_cos`] for limits.
pub fn matrix_cos(a: &M, precision: u64) -> Result<M> {
    matrix_sin_cos(a, precision).map(|x| x.1)
}

/// Matrix hyperbolic sine and cosine from one block exponential. See
/// [`matrix_sin_cos`] for the corresponding circular functions and limits.
pub fn matrix_sinh_cosh(a: &M, precision: u64) -> Result<(M, M)> {
    pair(a, precision, true)
}

/// Matrix hyperbolic sine. See [`matrix_sinh_cosh`].
pub fn matrix_sinh(a: &M, precision: u64) -> Result<M> {
    matrix_sinh_cosh(a, precision).map(|x| x.0)
}

/// Matrix hyperbolic cosine. See [`matrix_sinh_cosh`].
pub fn matrix_cosh(a: &M, precision: u64) -> Result<M> {
    matrix_sinh_cosh(a, precision).map(|x| x.1)
}

fn tangent(a: &M, p: u64, hyperbolic: bool) -> Result<M> {
    let w = work(a, p)?;
    if diagonal(a) {
        let mut y = Matrix::zeros_with_precision(a.rows(), a.rows(), p);
        for i in 0..a.rows() {
            let x = a.get(i, i);
            let t = if hyperbolic {
                x.checked_tanh(p, Nearest)?
            } else {
                x.checked_tan(p, Nearest)?
            };
            y.set(i, i, t);
        }
        return Ok(y);
    }
    let (s, c) = pair(a, w, hyperbolic)?;
    Ok(rounded(&solve(&c, &s, w)?, p))
}

/// Matrix tangent via `cos(A) X = sin(A)`. A singular computed cosine
/// gives an error. Accuracy can degrade near poles.
pub fn matrix_tan(a: &M, precision: u64) -> Result<M> {
    tangent(a, precision, false)
}

/// Matrix hyperbolic tangent via `cosh(A) X = sinh(A)`. A singular
/// computed hyperbolic cosine gives an error.
pub fn matrix_tanh(a: &M, precision: u64) -> Result<M> {
    tangent(a, precision, true)
}

fn validate(a: &M, e: &M, p: u64) -> Result<u64> {
    if a.rows() != e.rows() {
        return Err(Error::Domain);
    }
    Ok(work(a, p)?.max(work(e, p)?))
}

/// Fréchet derivative of a primary matrix function at `a` in the direction
/// `e`. Both inputs must be square with equal dimensions. The callback
/// evaluates the matrix function on the block matrix `[A,E; 0,A]` at a
/// supplied working precision. For a function analytic on a neighborhood
/// of the spectrum, the upper-right block equals its directional derivative
/// even if `A` and `E` do not commute. Entrywise callbacks do not satisfy
/// this identity.
///
/// Returns [`Error::Domain`] on shape mismatch or nonfinite values.
/// The callback controls the accuracy and domain of the matrix function.
/// The block construction doubles the order of the input.
pub fn matrix_frechet(
    a: &M,
    e: &M,
    precision: u64,
    function: impl FnOnce(&M, u64) -> Result<M>,
) -> Result<M> {
    let w = validate(a, e, precision)?;
    let n = a.rows();
    let mut b = doubled(n, w)?;
    for i in 0..n {
        for j in 0..n {
            b.set(i, j, a.get(i, j).clone());
            b.set(i + n, j + n, a.get(i, j).clone());
            b.set(i, j + n, e.get(i, j).clone());
        }
    }
    let f = function(&b, w)?;
    if f.rows() != 2 * n || f.cols() != 2 * n || f.as_slice().iter().any(|v| !v.is_finite()) {
        return Err(Error::Domain);
    }
    upper_block(&f, n, precision)
}

/// Directional derivative of the matrix exponential. See [`matrix_frechet`].
pub fn matrix_exp_frechet(a: &M, e: &M, precision: u64) -> Result<M> {
    matrix_frechet(a, e, precision, matrix_exp)
}

/// Directional derivative of the principal real logarithm. `max_steps`
/// applies to the doubled matrix in [`matrix_log`].
pub fn matrix_log_frechet(a: &M, e: &M, precision: u64, max_steps: usize) -> Result<M> {
    matrix_frechet(a, e, precision, |b, w| matrix_log(b, w, max_steps))
}

/// Directional derivative of the principal square root. Solves `S X + X S = E`
/// for `S = sqrt(A)`. The spectrum must avoid the nonpositive real axis.
/// See [`matrix_sqrt`] and [`solve_sylvester`] for the individual step limits.
pub fn matrix_sqrt_frechet(a: &M, e: &M, precision: u64, max_steps: usize) -> Result<M> {
    let w = validate(a, e, precision)?;
    let s = matrix_sqrt(a, w, max_steps)?;
    solve_sylvester(&s, &s, e, precision, max_steps)
}
