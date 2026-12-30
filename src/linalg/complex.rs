//! Complex dense factorizations at arbitrary binary precision.

use super::{Error, Float, Matrix, Nearest, Result, Vec, cholesky, extreme_exponent, one};
use crate::Complex;

pub(super) type C = Complex<Float>;
type M = Matrix<C>;

/// Thin QR decomposition of an `m × n` complex matrix with `k = min(m,n)`.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexQr {
    /// An `m × k` matrix with orthonormal columns.
    pub q: M,
    /// A `k × n` upper trapezoidal matrix.
    pub r: M,
}

/// Cholesky factorization of a complex Hermitian positive definite matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexCholesky {
    /// Lower triangular factor with positive real diagonal, `A ≈ L L*`.
    pub l: M,
}

pub(super) fn work<'a>(values: impl Iterator<Item = &'a C>, n: usize, p: u64) -> Result<u64> {
    if p == 0 {
        return Err(Error::Domain);
    }
    let mut w = p;
    for x in values.flat_map(|z| [&z.re, &z.im]) {
        if !x.is_finite() {
            return Err(Error::Domain);
        }
        if extreme_exponent(x) {
            return Err(Error::Overflow);
        }
        w = w.max(x.precision());
    }
    w = w
        .checked_add(32 + u64::from(usize::BITS - n.leading_zeros()))
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

pub(super) fn zero(p: u64) -> C {
    C::new(Float::zero(p), Float::zero(p))
}

pub(super) fn real(x: Float) -> C {
    let p = x.precision();
    C::new(x, Float::zero(p))
}

pub(super) fn round(x: &C, p: u64) -> Result<C> {
    Ok(C::new(
        x.re.checked_round(p, Nearest)?,
        x.im.checked_round(p, Nearest)?,
    ))
}

pub(super) fn rounded(a: &M, p: u64) -> Result<M> {
    let data = a
        .as_slice()
        .iter()
        .map(|z| round(z, p))
        .collect::<Result<_>>()?;
    Ok(M::new(a.rows(), a.cols(), data))
}

// Accumulate a complex product with two real FMAs per component.
pub(super) fn accumulate(sum: &C, a: &C, b: &C, w: u64) -> Result<C> {
    let re = a.re.checked_fma(&b.re, &sum.re, w, Nearest)?;
    let im = a.re.checked_fma(&b.im, &sum.im, w, Nearest)?;
    Ok(C::new(
        a.im.neg().checked_fma(&b.im, &re, w, Nearest)?,
        a.im.checked_fma(&b.re, &im, w, Nearest)?,
    ))
}

fn norm(x: &[C], w: u64) -> Result<Float> {
    let mut ss = Float::zero(w);
    for z in x {
        ss = z.re.checked_fma(&z.re, &ss, w, Nearest)?;
        ss = z.im.checked_fma(&z.im, &ss, w, Nearest)?;
    }
    ss.checked_sqrt(w, Nearest)
}

pub(super) fn divide(z: &C, d: &Float, w: u64) -> Result<C> {
    Ok(C::new(
        z.re.checked_div(d, w, Nearest)?,
        z.im.checked_div(d, w, Nearest)?,
    ))
}

pub(super) fn normalize(x: &mut [C], w: u64) -> Result<()> {
    let length = norm(x, w)?;
    if length.is_zero() {
        return Err(Error::NoConvergence);
    }
    for v in x {
        *v = divide(v, &length, w)?;
    }
    Ok(())
}

// Apply the unitary Hermitian reflector I - 2vv* from the left.
fn reflect(a: &mut M, v: &[C], start: usize, first: usize, w: u64) -> Result<()> {
    if v.is_empty() {
        return Ok(());
    }
    for col in first..a.cols() {
        let mut dot = zero(w);
        for (i, x) in v.iter().enumerate() {
            dot = accumulate(&dot, &x.conj(), a.get(start + i, col), w)?;
        }
        let scale = C::new(
            dot.re.checked_add(&dot.re, w, Nearest)?.neg(),
            dot.im.checked_add(&dot.im, w, Nearest)?.neg(),
        );
        for (i, x) in v.iter().enumerate() {
            let next = accumulate(a.get(start + i, col), x, &scale, w)?;
            a.set(start + i, col, next);
        }
    }
    Ok(())
}

/// Computes the thin complex QR decomposition using unitary Householder
/// reflections. Supports rectangular and rank-deficient matrices. The
/// diagonal of `R` can have nontrivial complex phases. The factors obey
/// `A ≈ QR` and `Q*Q ≈ I`, where `*` denotes the conjugate transpose.
/// Requires `complex` and `linalg`. See [`super`] for errors and limits.
pub fn complex_qr(a: &M, precision: u64) -> Result<ComplexQr> {
    let (m, n) = (a.rows(), a.cols());
    let w = work(a.as_slice().iter(), m.max(n), precision)?;
    let k = m.min(n);
    let mut r = rounded(a, w)?;
    let mut reflectors = Vec::with_capacity(k);
    for col in 0..k {
        let mut v: Vec<_> = (col..m).map(|i| r.get(i, col).clone()).collect();
        let length = norm(&v, w)?;
        if length.is_zero() {
            reflectors.push(Vec::new());
            continue;
        }
        let magnitude = v[0].re.checked_hypot(&v[0].im, w, Nearest)?;
        let phase = if magnitude.is_zero() {
            real(one(w))
        } else {
            divide(&v[0], &magnitude, w)?
        };
        let alpha = accumulate(&zero(w), &phase, &real(-length), w)?;
        v[0] = v[0].sub(&alpha);
        normalize(&mut v, w)?;
        reflect(&mut r, &v, col, col + 1, w)?;
        r.set(col, col, alpha);
        for i in col + 1..k {
            r.set(i, col, zero(w));
        }
        reflectors.push(v);
    }
    let mut q = M::filled(zero(w), m, k);
    for col in (0..k).rev() {
        q.set(col, col, real(one(w)));
        reflect(&mut q, &reflectors[col], col, col, w)?;
    }
    let upper = r.as_slice()[..k * n]
        .iter()
        .map(|z| round(z, precision))
        .collect::<Result<_>>()?;
    Ok(ComplexQr {
        q: rounded(&q, precision)?,
        r: M::new(k, n, upper),
    })
}

// Interleaving the real and imaginary coordinates preserves products
// and turns the complex adjoint into a real transpose.
pub(super) fn embed(a: &M, precision: u64) -> Result<Matrix<Float>> {
    debug_assert!(a.is_square());
    let n = a.rows();
    let len = a
        .as_slice()
        .len()
        .checked_mul(4)
        .ok_or(Error::ResourceLimit)?;
    if len > isize::MAX as usize / core::mem::size_of::<Float>() {
        return Err(Error::ResourceLimit);
    }
    let mut b = Matrix::zeros_with_precision(2 * n, 2 * n, precision);
    for i in 0..n {
        for j in 0..n {
            let z = a.get(i, j);
            b.set(2 * i, 2 * j, z.re.clone());
            b.set(2 * i + 1, 2 * j, z.im.clone());
            b.set(2 * i, 2 * j + 1, z.im.neg());
            b.set(2 * i + 1, 2 * j + 1, z.re.clone());
        }
    }
    Ok(b)
}

pub(super) fn hermitian(a: &M) -> bool {
    a.is_square() && (0..a.rows()).all(|i| (0..=i).all(|j| *a.get(i, j) == a.get(j, i).conj()))
}

/// Computes the lower triangular Cholesky factor of a Hermitian positive
/// definite matrix. The input must be exactly Hermitian. Reduces to the
/// real [`cholesky`] algorithm by interleaving the real and imaginary
/// coordinates. This preserves definiteness and permits the same exact
/// pivot fallback, using a real matrix of order `2n`.
///
/// Requires `complex` and `linalg`. See [`cholesky`] for errors and limits.
///
/// ```
/// use puremp::{Complex, Float, Matrix, RoundingMode::Nearest, linalg::complex_cholesky};
/// let z = |a,b| Complex::new(Float::from_f64(a,96,Nearest), Float::from_f64(b,96,Nearest));
/// let a = Matrix::new(2,2,vec![z(4.,0.),z(0.,-2.),z(0.,2.),z(5.,0.)]);
/// let factor = complex_cholesky(&a,96)?;
/// assert_eq!(factor.l.get(1,0), &z(0.,1.));
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn complex_cholesky(a: &M, precision: u64) -> Result<ComplexCholesky> {
    if !a.is_square() {
        return Err(Error::Domain);
    }
    let n = a.rows();
    work(a.as_slice().iter(), n, precision)?;
    if !hermitian(a) {
        return Err(Error::Domain);
    }
    let b = embed(a, precision)?;
    let lower = cholesky(&b, precision)?.l;
    let mut l = M::filled(zero(precision), n, n);
    for i in 0..n {
        for j in 0..=i {
            let im = if j == i {
                Float::zero(precision)
            } else {
                lower.get(2 * i + 1, 2 * j).clone()
            };
            l.set(i, j, C::new(lower.get(2 * i, 2 * j).clone(), im));
        }
    }
    Ok(ComplexCholesky { l })
}

impl ComplexCholesky {
    /// Solves `L L* x = b` by forward and backward substitution in quadratic
    /// time. The precision of the stored factors limits accuracy. A length
    /// mismatch, nonfinite input or invalid diagonal gives [`Error::Domain`].
    pub fn solve(&self, b: &[C], precision: u64) -> Result<Vec<C>> {
        if !self.l.is_square() || b.len() != self.l.rows() {
            return Err(Error::Domain);
        }
        let w = work(self.l.as_slice().iter().chain(b), b.len(), precision)?;
        let mut x = b.to_vec();
        for i in 0..x.len() {
            let d = self.l.get(i, i);
            if !d.im.is_zero() || d.re.is_zero() || d.re.is_sign_negative() {
                return Err(Error::Domain);
            }
            let mut rhs = x[i].clone();
            for (k, v) in x[..i].iter().enumerate() {
                rhs = accumulate(&rhs, &self.l.get(i, k).neg(), v, w)?;
            }
            x[i] = divide(&rhs, &d.re, w)?;
        }
        for i in (0..x.len()).rev() {
            let mut rhs = x[i].clone();
            for (k, v) in x.iter().enumerate().skip(i + 1) {
                rhs = accumulate(&rhs, &self.l.get(k, i).conj().neg(), v, w)?;
            }
            x[i] = divide(&rhs, &self.l.get(i, i).re, w)?;
        }
        x.iter().map(|v| round(v, precision)).collect()
    }
}
