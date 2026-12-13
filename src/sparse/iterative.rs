//! Iterative methods for sparse real systems.

use super::SparseMatrix;
use crate::{Error, Float, Result, RoundingMode::Nearest};
use alloc::{vec, vec::Vec};

/// An approximate solution of a sparse linear system.
#[derive(Clone, Debug, PartialEq)]
pub struct IterativeSolution {
    /// Solution rounded to the requested precision.
    pub solution: Vec<Float>,
    /// Maximum absolute entry of `b - A x`, recomputed from the rounded
    /// solution with guard bits. A numerical diagnostic, without certification.
    pub residual: Float,
    /// Completed iterations, zero if the initial zero vector suffices.
    pub iterations: usize,
}

fn norm(v: &[Float], w: u64) -> Float {
    v.iter()
        .map(Float::abs)
        .fold(Float::zero(w), |s, x| if x > s { x } else { s })
}

fn dot(x: &[Float], y: &[Float], w: u64) -> Result<Float> {
    x.iter()
        .zip(y)
        .try_fold(Float::zero(w), |s, (a, b)| a.checked_fma(b, &s, w, Nearest))
}

fn ratio(a: &Float, b: &Float, w: u64) -> Result<Float> {
    if b.is_zero() {
        return Err(Error::NoConvergence);
    }
    a.checked_div(b, w, Nearest)
}

// y + t*x
fn update(y: &[Float], t: &Float, x: &[Float], w: u64) -> Result<Vec<Float>> {
    y.iter()
        .zip(x)
        .map(|(a, b)| t.checked_fma(b, a, w, Nearest))
        .collect()
}

struct System<'a> {
    a: &'a SparseMatrix<Float>,
    b: &'a [Float],
    tol: &'a Float,
    p: u64,
    w: u64,
}
impl<'a> System<'a> {
    fn new(a: &'a SparseMatrix<Float>, b: &'a [Float], p: u64, tol: &'a Float) -> Result<Self> {
        if p == 0
            || a.rows() != a.cols()
            || a.rows() != b.len()
            || tol.is_zero()
            || tol.is_sign_negative()
        {
            return Err(Error::Domain);
        }
        let mut w = p;
        for v in a.entries.values().chain(b).chain([tol]) {
            if !v.is_finite() {
                return Err(Error::Domain);
            }
            if v.exponent().is_some_and(|e| e.unsigned_abs() >= 1 << 58) {
                return Err(Error::Overflow);
            }
            w = w.max(v.precision());
        }
        w = w
            .checked_add(32 + u64::from(usize::BITS - b.len().leading_zeros()))
            .ok_or(Error::Overflow)?;
        if w >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        Ok(Self { a, b, p, w, tol })
    }
    fn apply(&self, x: &[Float]) -> Result<Vec<Float>> {
        let mut y = vec![Float::zero(self.w); x.len()];
        for (i, j, v) in self.a.entries() {
            y[i] = v.checked_fma(&x[j], &y[i], self.w, Nearest)?;
        }
        Ok(y)
    }
    fn done(
        &self,
        x: &[Float],
        r: &[Float],
        iterations: usize,
    ) -> Result<Option<IterativeSolution>> {
        if norm(r, self.w) > *self.tol {
            return Ok(None);
        }
        let solution: Vec<_> = x.iter().map(|z| z.round(self.p, Nearest)).collect();
        let mut actual = self.b.to_vec();
        for (i, j, v) in self.a.entries() {
            actual[i] = v
                .neg()
                .checked_fma(&solution[j], &actual[i], self.w, Nearest)?;
        }
        let residual = norm(&actual, self.w);
        Ok((residual <= *self.tol).then_some(IterativeSolution {
            solution,
            residual,
            iterations,
        }))
    }
}

/// Solves a sparse symmetric positive definite system from a zero initial
/// guess by Jacobi-preconditioned conjugate gradients. Requires `sparse`
/// and `float`. Uses `O(n)` additional storage and `O(nnz + n)` arithmetic
/// operations per iteration. The stopping test is the absolute infinity
/// norm of the residual, including final output rounding.
///
/// Returns [`Error::Domain`] on nonfinite inputs, incompatible shapes, zero
/// precision, nonpositive tolerance, asymmetry, nonpositive diagonal or
/// detected nonpositive curvature. This does not certify definiteness.
/// [`Error::NoConvergence`] indicates breakdown or iteration exhaustion.
/// Stored exponents of magnitude at least `2^58` give [`Error::Overflow`].
/// Working precision at or above `2^30` bits gives [`Error::ResourceLimit`].
///
/// ```
/// use puremp::{Float, SparseMatrix, RoundingMode::Nearest, sparse::conjugate_gradient};
/// let f=|n| Float::from_f64(n,96,Nearest);
/// let a=SparseMatrix::new(2,2,[(0,0,f(2.)),(1,1,f(3.))]);
/// let result=conjugate_gradient(&a,&[f(4.),f(3.)],96,&f(1e-22),2)?;
/// assert_eq!(result.solution, [f(2.),f(1.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn conjugate_gradient(
    a: &SparseMatrix<Float>,
    b: &[Float],
    precision: u64,
    tolerance: &Float,
    max_iterations: usize,
) -> Result<IterativeSolution> {
    let sys = System::new(a, b, precision, tolerance)?;
    let w = sys.w;
    if a.entries().any(|(i, j, v)| a.get(j, i) != Some(v)) {
        return Err(Error::Domain);
    }
    let diagonal = (0..b.len())
        .map(|i| {
            a.get(i, i)
                .filter(|x| !x.is_sign_negative())
                .ok_or(Error::Domain)
        })
        .collect::<Result<Vec<_>>>()?;
    let precondition = |r: &[Float]| {
        r.iter()
            .zip(&diagonal)
            .map(|(x, d)| x.checked_div(d, w, Nearest))
            .collect::<Result<Vec<_>>>()
    };
    let mut x = vec![Float::zero(w); b.len()];
    let mut r = b.to_vec();
    if let Some(y) = sys.done(&x, &r, 0)? {
        return Ok(y);
    }
    let mut p = precondition(&r)?;
    let mut rho = dot(&r, &p, w)?;
    for i in 1..=max_iterations {
        let v = sys.apply(&p)?;
        let curvature = dot(&p, &v, w)?;
        if curvature.is_sign_negative() || curvature.is_zero() {
            return Err(Error::Domain);
        }
        let alpha = ratio(&rho, &curvature, w)?;
        x = update(&x, &alpha, &p, w)?;
        r = update(&r, &(-alpha), &v, w)?;
        if let Some(y) = sys.done(&x, &r, i)? {
            return Ok(y);
        }
        let z = precondition(&r)?;
        let next = dot(&r, &z, w)?;
        if next.is_zero() {
            return Err(Error::NoConvergence);
        }
        p = update(&z, &ratio(&next, &rho, w)?, &p, w)?;
        rho = next;
    }
    Err(Error::NoConvergence)
}

/// Solves a square, possibly nonsymmetric, sparse system by stabilized
/// biconjugate gradients (BiCGSTAB) from the zero vector. Takes at most two
/// Krylov matrix-vector products per iteration plus residual checks.
/// Scale badly conditioned systems before solving. A singular projection
/// or a zero stabilization coefficient gives [`Error::NoConvergence`],
/// which can occur even on nonsingular systems. The stopping test, size
/// restrictions and other errors are as for [`conjugate_gradient`], without
/// positivity or symmetry requirements.
pub fn bicgstab(
    a: &SparseMatrix<Float>,
    b: &[Float],
    precision: u64,
    tolerance: &Float,
    max_iterations: usize,
) -> Result<IterativeSolution> {
    let sys = System::new(a, b, precision, tolerance)?;
    let w = sys.w;
    let mut x = vec![Float::zero(w); b.len()];
    let mut r = b.to_vec();
    if let Some(y) = sys.done(&x, &r, 0)? {
        return Ok(y);
    }
    let mut p = r.clone();
    let mut rho = dot(b, &r, w)?;
    for i in 1..=max_iterations {
        let v = sys.apply(&p)?;
        let alpha = ratio(&rho, &dot(b, &v, w)?, w)?;
        x = update(&x, &alpha, &p, w)?;
        let s = update(&r, &alpha.neg(), &v, w)?;
        if let Some(y) = sys.done(&x, &s, i)? {
            return Ok(y);
        }
        let t = sys.apply(&s)?;
        let omega = ratio(&dot(&t, &s, w)?, &dot(&t, &t, w)?, w)?;
        x = update(&x, &omega, &s, w)?;
        r = update(&s, &omega.neg(), &t, w)?;
        if let Some(y) = sys.done(&x, &r, i)? {
            return Ok(y);
        }
        let next = dot(b, &r, w)?;
        if next.is_zero() {
            return Err(Error::NoConvergence);
        }
        let beta = ratio(&next, &rho, w)?.checked_mul(&ratio(&alpha, &omega, w)?, w, Nearest)?;
        p = update(&r, &beta, &update(&p, &(-omega), &v, w)?, w)?;
        rho = next;
    }
    Err(Error::NoConvergence)
}
