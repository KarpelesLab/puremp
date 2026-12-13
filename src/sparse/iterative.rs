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
    super::positive::validate(a)?;
    let diagonal: Vec<_> = (0..b.len()).map(|i| a.get(i, i).unwrap()).collect();
    cg(sys, max_iterations, |r, w| {
        r.iter()
            .zip(&diagonal)
            .map(|(x, d)| x.checked_div(d, w, Nearest))
            .collect::<Result<Vec<_>>>()
    })
}

/// Conjugate gradients with a fixed symmetric positive definite
/// preconditioner. The callback computes its inverse applied to the
/// residual at the supplied working precision. See [`super::ichol0`] and
/// [`super::Ssor`] for examples of suitable preconditioners.
///
/// As in [`conjugate_gradient`], success requires a residual within
/// `tolerance` after final rounding. Callback errors propagate. Invalid
/// lengths, nonfinite results and detected negative curvature give
/// [`Error::Domain`]. A vanishing inner product during iteration yields
/// [`Error::NoConvergence`].
pub fn conjugate_gradient_preconditioned(
    a: &SparseMatrix<Float>,
    b: &[Float],
    precision: u64,
    tolerance: &Float,
    max_iterations: usize,
    inverse: impl FnMut(&[Float], u64) -> Result<Vec<Float>>,
) -> Result<IterativeSolution> {
    let sys = System::new(a, b, precision, tolerance)?;
    super::positive::validate(a)?;
    cg(sys, max_iterations, inverse)
}

fn cg(
    sys: System<'_>,
    max_iterations: usize,
    mut inverse: impl FnMut(&[Float], u64) -> Result<Vec<Float>>,
) -> Result<IterativeSolution> {
    let (w, b) = (sys.w, sys.b);
    let mut precondition = |r: &[Float]| {
        let z = inverse(r, w)?;
        if z.len() != b.len() || z.iter().any(|v| !v.is_finite()) {
            return Err(Error::Domain);
        }
        let rho = dot(r, &z, w)?;
        if rho.is_zero() {
            return Err(Error::NoConvergence);
        }
        if rho.is_sign_negative() {
            return Err(Error::Domain);
        }
        Ok((z, rho))
    };
    let mut x = vec![Float::zero(w); b.len()];
    let mut r = b.to_vec();
    if let Some(y) = sys.done(&x, &r, 0)? {
        return Ok(y);
    }
    if max_iterations == 0 {
        return Err(Error::NoConvergence);
    }
    let (mut p, mut rho) = precondition(&r)?;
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
        if i == max_iterations {
            break;
        }
        let (z, next) = precondition(&r)?;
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

fn normalize(x: &mut [Float], length: &Float, w: u64) -> Result<()> {
    for v in x {
        *v = ratio(v, length, w)?;
    }
    Ok(())
}

struct Givens {
    c: Float,
    s: Float,
}

impl Givens {
    fn rotate(&self, a: &Float, b: &Float, w: u64) -> Result<(Float, Float)> {
        Ok((
            self.c
                .checked_fma(a, &self.s.checked_mul(b, w, Nearest)?, w, Nearest)?,
            self.c
                .checked_fma(b, &self.s.neg().checked_mul(a, w, Nearest)?, w, Nearest)?,
        ))
    }
}

/// Solves a real square system with restarted GMRES from zero. `restart`
/// bounds the number of basis vectors per cycle and must be positive.
/// No symmetry, positivity or nonzero diagonal is required. The stopping
/// test and errors are as in [`bicgstab`]. For preconditioned solves see
/// [`gmres_preconditioned`].
pub fn gmres(
    a: &SparseMatrix<Float>,
    b: &[Float],
    precision: u64,
    tolerance: &Float,
    max_iterations: usize,
    restart: usize,
) -> Result<IterativeSolution> {
    gmres_preconditioned(
        a,
        b,
        precision,
        tolerance,
        max_iterations,
        restart,
        |v, _| Ok(v.to_vec()),
    )
}

/// Flexible GMRES with a right preconditioner. The callback applies an
/// approximate inverse to a basis vector at the supplied working precision.
/// The inverse can vary by iteration. Callback errors propagate. An output
/// of incorrect length or containing a nonfinite value gives [`Error::Domain`].
///
/// Arnoldi iteration uses two passes of modified Gram–Schmidt. Each restart
/// recomputes the residual of the original system. Success requires the
/// infinity norm of that residual after rounding the solution to be at most
/// `tolerance`. With `m = min(restart, n, max_iterations)`, extra storage
/// is `O(m n + n)` and a cycle takes `O(m nnz + m² n)` arithmetic operations
/// excluding preconditioning. Requires `sparse` and `float`.
///
/// ```
/// use puremp::{Float, SparseMatrix, RoundingMode::Nearest, sparse::{ilu0, gmres_preconditioned}};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let a = SparseMatrix::new(2, 2, [(0,0,f(2.)), (1,0,f(3.)), (1,1,f(-1.))]);
/// let m = ilu0(&a, 96)?;
/// let x = gmres_preconditioned(&a, &[f(2.),f(1.)], 96, &f(1e-20), 1, 1,
///     |v, p| m.solve(v, p))?;
/// assert_eq!(x.solution, [f(1.), f(2.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn gmres_preconditioned(
    a: &SparseMatrix<Float>,
    b: &[Float],
    precision: u64,
    tolerance: &Float,
    max_iterations: usize,
    restart: usize,
    mut inverse: impl FnMut(&[Float], u64) -> Result<Vec<Float>>,
) -> Result<IterativeSolution> {
    if restart == 0 {
        return Err(Error::Domain);
    }
    let sys = System::new(a, b, precision, tolerance)?;
    let w = sys.w;
    let mut x = vec![Float::zero(w); b.len()];
    let mut r = b.to_vec();
    let mut count = 0;
    loop {
        if let Some(result) = sys.done(&x, &r, count)? {
            return Ok(result);
        }
        if count == max_iterations {
            return Err(Error::NoConvergence);
        }
        let beta = dot(&r, &r, w)?.checked_sqrt(w, Nearest)?;
        normalize(&mut r, &beta, w)?;
        let mut basis = vec![r];
        let mut directions = Vec::new();
        let mut rotations = Vec::<Givens>::new();
        let mut triangular = Vec::new();
        let mut rhs = vec![beta];
        for j in 0..restart.min(b.len()).min(max_iterations - count) {
            let z = inverse(&basis[j], w)?;
            if z.len() != b.len() || z.iter().any(|v| !v.is_finite()) {
                return Err(Error::Domain);
            }
            let mut v = sys.apply(&z)?;
            directions.push(z);
            let mut column = vec![Float::zero(w); j + 1];
            for _ in 0..2 {
                for (q, h) in basis.iter().zip(&mut column) {
                    let coeff = dot(q, &v, w)?;
                    *h = &*h + &coeff;
                    v = update(&v, &coeff.neg(), q, w)?;
                }
            }
            let subdiag = dot(&v, &v, w)?.checked_sqrt(w, Nearest)?;
            for (i, rot) in rotations.iter().enumerate() {
                (column[i], column[i + 1]) = rot.rotate(&column[i], &column[i + 1], w)?;
            }
            let radius = column[j].checked_hypot(&subdiag, w, Nearest)?;
            let rotation = Givens {
                c: ratio(&column[j], &radius, w)?,
                s: ratio(&subdiag, &radius, w)?,
            };
            column[j] = radius;
            let next = rotation.s.neg().checked_mul(&rhs[j], w, Nearest)?;
            rhs[j] = rotation.c.checked_mul(&rhs[j], w, Nearest)?;
            let stop = next.abs() <= *tolerance || subdiag.is_zero();
            rhs.push(next);
            triangular.push(column);
            rotations.push(rotation);
            count += 1;
            if stop {
                break;
            }
            normalize(&mut v, &subdiag, w)?;
            basis.push(v);
        }
        // Back-substitute in the triangularized Hessenberg matrix stored
        // by columns, accumulating the flexible correction in the Z basis.
        for j in (0..triangular.len()).rev() {
            let coef = ratio(&rhs[j], &triangular[j][j], w)?;
            x = update(&x, &coef, &directions[j], w)?;
            let minus = coef.neg();
            for (v, h) in rhs.iter_mut().take(j).zip(&triangular[j]) {
                *v = minus.checked_fma(h, v, w, Nearest)?;
            }
        }
        r = b.iter().zip(sys.apply(&x)?).map(|(y, v)| y - v).collect();
    }
}
