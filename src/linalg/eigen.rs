//! Complex right eigenvectors of real Schur forms by block substitution.

use super::{
    Error, Float, Matrix, Nearest, Result, Vec,
    complex::{C, accumulate, normalize, real, round, zero},
    functions::blocks,
    one,
    schur::{compute, extract},
    tolerance,
};

/// Numerical right eigenpairs of a real or complex square matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Eigen {
    /// Eigenvalues in the order returned by `eigenvalues` or `complex_eigenvalues`.
    pub values: Vec<C>,
    /// Column `j` is a unit right eigenvector for `values[j]`.
    pub vectors: Matrix<C>,
}

fn is_zero(x: &C) -> bool {
    x.re.is_zero() && x.im.is_zero()
}

fn quotient(x: &C, d: &C, w: u64) -> Result<C> {
    if is_zero(d) {
        return Err(Error::NoConvergence);
    }
    x.checked_div(d, w, Nearest)
}

// Solve (T − λI) x = 0 from the selected diagonal block upwards.
// Rows after that block are zero. Each preceding block needs a complex
// solve of order one or two.
fn back_substitute(
    t: &Matrix<Float>,
    before: &[(usize, usize)],
    (end, width): (usize, usize),
    lambda: &C,
    w: u64,
) -> Result<Vec<C>> {
    let mut x = alloc::vec![zero(w);t.rows()];
    let shifted = |i| C::new(t.get(i, i) - &lambda.re, lambda.im.neg());
    if width == 1 {
        x[end] = real(one(w));
    } else {
        // [b, λ−a] and [λ−d, c] span the same complex line.
        let b = t.get(end, end + 1);
        let c = t.get(end + 1, end);
        if b.cmp_abs(c).is_some_and(|v| v.is_ge()) {
            x[end] = real(b.clone());
            x[end + 1] = shifted(end).neg();
        } else {
            x[end] = shifted(end + 1).neg();
            x[end + 1] = real(c.clone());
        }
    }
    for &(i, n) in before.iter().rev() {
        let rhs = |r: usize| {
            let mut sum = zero(w);
            for (j, z) in x[..end + width].iter().enumerate().skip(i + n) {
                let a = t.get(r, j);
                sum.re = a.neg().checked_fma(&z.re, &sum.re, w, Nearest)?;
                sum.im = a.neg().checked_fma(&z.im, &sum.im, w, Nearest)?;
            }
            Result::Ok(sum)
        };
        let u = rhs(i)?;
        let a = shifted(i);
        if n == 1 {
            if !is_zero(&u) {
                x[i] = quotient(&u, &a, w)?;
            }
        } else {
            let v = rhs(i + 1)?;
            if is_zero(&u) && is_zero(&v) {
                continue;
            }
            let b = real(t.get(i, i + 1).neg());
            let c = real(t.get(i + 1, i).neg());
            let d = shifted(i + 1);
            let mul = |l: &C, r: &C| accumulate(&zero(w), l, r, w);
            let det = accumulate(&mul(&b, &c)?.neg(), &a, &d, w)?;
            x[i] = quotient(&accumulate(&mul(&b, &v)?, &d, &u, w)?, &det, w)?;
            x[i + 1] = quotient(&accumulate(&mul(&c, &u)?, &a, &v, w)?, &det, w)?;
        }
    }
    normalize(&mut x, w)?;
    Ok(x)
}

fn apply(a: &Matrix<Float>, x: &[C], w: u64) -> Result<Vec<C>> {
    let mut out = alloc::vec![zero(w);a.rows()];
    for (i, y) in out.iter_mut().enumerate() {
        for (j, z) in x.iter().enumerate() {
            y.re = a.get(i, j).checked_fma(&z.re, &y.re, w, Nearest)?;
            y.im = a.get(i, j).checked_fma(&z.im, &y.im, w, Nearest)?;
        }
    }
    Ok(out)
}

/// Right eigenvalues and eigenvectors of a general real square matrix.
/// First computes a real Schur decomposition, then solves quasi-triangular
/// systems for the eigenvectors and applies the orthogonal basis. The
/// columns have unit Euclidean norm up to rounding. Conjugate pairs are
/// consecutive, with the positive imaginary eigenvalue first.
///
/// The method needs `O(n³)` work after [`super::schur`]. It checks
/// normwise residuals before rounding the outputs. A failed residual check
/// or a singular back substitution, as for a defective Jordan block,
/// returns [`Error::NoConvergence`]. Numerical eigenvectors of nearly
/// defective matrices can be nearly parallel. Repeated eigenvalues need
/// not produce independent eigenvectors. See [`super::schur`] for the step
/// budget, precision limits and other errors. Requires `complex`.
///
/// ```
/// use puremp::{Float,Matrix,RoundingMode::Nearest,linalg::eigen};
/// let f=|x|Float::from_f64(x,96,Nearest);
/// let a=Matrix::new(2,2,[0.,-1.,1.,0.].map(f).to_vec());
/// let e=eigen(&a,96,0)?;
/// assert_eq!(e.values[0].im,f(1.));
/// assert_eq!(e.vectors.get(0,1), &e.vectors.get(0,0).conj());
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn eigen(a: &Matrix<Float>, precision: u64, max_steps: usize) -> Result<Eigen> {
    eigen_impl::<false>(a, precision, max_steps)
}

/// As [`eigen`], solving for independent real or conjugate-pair
/// eigenvectors in parallel after the real Schur decomposition.
#[cfg(feature = "parallel")]
pub fn eigen_parallel(a: &Matrix<Float>, precision: u64, max_steps: usize) -> Result<Eigen> {
    eigen_impl::<true>(a, precision, max_steps)
}

fn eigen_impl<const PAR: bool>(
    a: &Matrix<Float>,
    precision: u64,
    max_steps: usize,
) -> Result<Eigen> {
    let s = compute(a, precision, max_steps, true)?;
    let n = a.rows();
    let values = extract(&s.t, precision)?;
    let mut vectors = Matrix::filled(zero(precision), n, n);
    if n == 0 {
        return Ok(Eigen { values, vectors });
    }
    let w = s.t.get(0, 0).precision();
    let working = extract(&s.t, w)?;
    let shape = blocks(&s.t);
    let mut scale = Float::zero(w);
    for row in a.as_slice().chunks_exact(n) {
        let mut sum = Float::zero(w);
        for v in row {
            sum = sum.checked_add(&v.abs(), w, Nearest)?;
        }
        if sum > scale {
            scale = sum;
        }
    }
    let limit = scale.checked_mul(&tolerance(w), w, Nearest)?;
    let solve = |ix: usize| -> Result<Vec<C>> {
        let (col, width) = shape[ix];
        let lambda = &working[col];
        let x = back_substitute(&s.t, &shape[..ix], (col, width), lambda, w)?;
        let mut v = apply(&s.q, &x, w)?;
        normalize(&mut v, w)?;
        let av = apply(a, &v, w)?;
        for i in 0..n {
            let residual = accumulate(&av[i], &lambda.neg(), &v[i], w)?;
            if residual.re.abs() > limit || residual.im.abs() > limit {
                return Err(Error::NoConvergence);
            }
            v[i] = round(&v[i], precision)?;
        }
        Ok(v)
    };
    let mut place = |ix: usize, values: Vec<C>| {
        let (col, width) = shape[ix];
        for (i, z) in values.into_iter().enumerate() {
            if width == 2 {
                vectors.set(i, col + 1, z.conj());
            }
            vectors.set(i, col, z);
        }
    };
    #[cfg(feature = "parallel")]
    if PAR && crate::parallel::workers(shape.len(), 128usize.div_ceil(n * n)) > 1 {
        let columns = crate::parallel::map_indices(shape.len(), 128usize.div_ceil(n * n), solve);
        for (ix, col) in columns.into_iter().enumerate() {
            place(ix, col?);
        }
        return Ok(Eigen { values, vectors });
    }
    for ix in 0..shape.len() {
        place(ix, solve(ix)?);
    }
    Ok(Eigen { values, vectors })
}
