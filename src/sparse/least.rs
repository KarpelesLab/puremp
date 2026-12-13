//! Rectangular sparse solves and sparse iterative refinement.
use super::{SparseLu, SparseMatrix, factor::work, sparse_lu};
use crate::{
    Error, Float, Int, Result,
    RoundingMode::{self, AwayFromZero, Nearest},
};
use alloc::{vec, vec::Vec};

type M = SparseMatrix<Float>;

/// Approximate sparse least-squares solution and diagnostics, recomputed
/// from the returned vector at working precision.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseLeastSquares {
    /// Approximate minimizer of `‖b − A x‖₂` at the requested precision.
    pub solution: Vec<Float>,
    /// Estimated Euclidean residual norm `‖b − A x‖₂`.
    pub residual: Float,
    /// Estimated norm `‖Aᵀ (b − A x)‖₂`. This controls convergence.
    pub normal_residual: Float,
    /// Completed steps of Golub–Kahan bidiagonalization.
    pub iterations: usize,
}

fn apply(a: &M, x: &[Float], transpose: bool, w: u64) -> Result<Vec<Float>> {
    let mut y = vec![Float::zero(w); if transpose { a.cols() } else { a.rows() }];
    for (i, j, v) in a.entries() {
        let (i, j) = if transpose { (j, i) } else { (i, j) };
        y[i] = v.checked_fma(&x[j], &y[i], w, Nearest)?;
    }
    Ok(y)
}

// Represent b - A x as one exact dot product per row, including b.
// This avoids losing the residual when the row is nearly satisfied.
fn residual(a: &M, b: &[Float], x: &[Float], w: u64, mode: RoundingMode) -> Result<Vec<Float>> {
    let one = Float::from_int(&Int::ONE, w, Nearest);
    let (mut col, mut row) = (Vec::new(), Vec::new());
    let mut r = Vec::with_capacity(b.len());
    for (i, y) in b.iter().enumerate() {
        col.clear();
        row.clear();
        col.push(one.clone());
        row.push(y.clone());
        for (j, v) in a.row(i) {
            col.push(x[j].clone());
            row.push(-v);
        }
        r.push(Float::checked_dot(&row, &col, w, mode)?);
    }
    Ok(r)
}

fn length(x: &[Float], w: u64) -> Result<Float> {
    Float::checked_dot(x, x, w, Nearest)?.checked_sqrt(w, Nearest)
}

fn normalize(x: &mut [Float], w: u64) -> Result<Float> {
    let s = length(x, w)?;
    if !s.is_zero() {
        for xi in x {
            *xi = xi.checked_div(&s, w, Nearest)?;
        }
    }
    Ok(s)
}

fn axpy(y: &mut [Float], a: &Float, x: &[Float], w: u64) -> Result<()> {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = a.checked_fma(xi, yi, w, Nearest)?;
    }
    Ok(())
}

fn substitute(v: &[Float], prev: &mut [Float], off: &Float, d: &Float, w: u64) -> Result<()> {
    if d.is_zero() {
        return Err(Error::NoConvergence);
    }
    let minus = -off;
    for (v, h) in v.iter().zip(prev) {
        *h = minus
            .checked_fma(h, v, w, Nearest)?
            .checked_div(d, w, Nearest)?;
    }
    Ok(())
}

fn rotation(a: &Float, b: &Float, w: u64) -> Result<(Float, Float, Float)> {
    let r = a.checked_hypot(b, w, Nearest)?;
    if r.is_zero() {
        return Err(Error::NoConvergence);
    }
    Ok((
        a.checked_div(&r, w, Nearest)?,
        b.checked_div(&r, w, Nearest)?,
        r,
    ))
}

/// Solves a sparse rectangular least-squares problem from a zero initial
/// guess using Golub–Kahan bidiagonalization and QR rotations. Uses
/// `O(m + n)` extra vector entries and never forms `Aᵀ A`. The initial
/// space targets the minimum-norm solution in underdetermined problems.
/// Finite precision can cause loss of orthogonality and delay convergence.
///
/// Stops when the recomputed Euclidean norm of `Aᵀ(b − A x)` for the
/// rounded solution is within the absolute tolerance. This is a numerical
/// diagnostic, not an error bound. Invalid dimensions, nonfinite data,
/// zero precision and nonpositive tolerances yield [`Error::Domain`].
/// Breakdown and step exhaustion yield [`Error::NoConvergence`].
/// See [`sparse_lu`] for exponent and working precision limits.
pub fn lsqr(
    a: &M,
    b: &[Float],
    precision: u64,
    tolerance: &Float,
    max_iterations: usize,
) -> Result<SparseLeastSquares> {
    least(a, b, precision, tolerance, max_iterations, false)
}

/// LSMR sparse least squares. Uses a second sequence of Givens rotations
/// to minimize the norm of the normal residual in the current Krylov
/// space. See [`lsqr`] for the stopping test, storage and errors.
///
/// ```
/// use puremp::{Float,SparseMatrix,RoundingMode::Nearest,sparse::lsmr};
/// let f = |v| Float::from_f64(v,96,Nearest);
/// let a=SparseMatrix::new(2,1,[(0,0,f(1.)),(1,0,f(1.))]);
/// let x=lsmr(&a,&[f(1.),f(3.)],96,&f(1e-20),2)?;
/// assert_eq!(x.solution, [f(2.)]);
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn lsmr(
    a: &M,
    b: &[Float],
    precision: u64,
    tolerance: &Float,
    max_iterations: usize,
) -> Result<SparseLeastSquares> {
    least(a, b, precision, tolerance, max_iterations, true)
}

fn least(
    a: &M,
    b: &[Float],
    p: u64,
    tol: &Float,
    limit: usize,
    normal: bool,
) -> Result<SparseLeastSquares> {
    if b.len() != a.rows() || tol.is_zero() || tol.is_sign_negative() {
        return Err(Error::Domain);
    }
    let n = a.cols();
    let w = work(n.max(a.rows()), p, a.entries.values().chain(b).chain([tol]))?;
    let mut x = Vec::new();
    x.try_reserve_exact(n).map_err(|_| Error::ResourceLimit)?;
    x.resize(n, Float::zero(w));
    let mut u = b.to_vec();
    let beta = normalize(&mut u, w)?;
    let mut v = apply(a, &u, true, w)?;
    let mut alpha = normalize(&mut v, w)?;
    let mut h = x.clone();
    let mut h2 = if normal { x.clone() } else { Vec::new() };
    let mut theta = Float::zero(w);
    let mut diagonal = alpha.clone();
    let mut rhs = if normal {
        alpha.checked_mul(&beta, w, Nearest)?
    } else {
        beta
    };
    let mut c2 = Float::from_int(&Int::ONE, w, Nearest);
    let mut s2 = Float::zero(w);
    for iterations in 0..=limit {
        let solution = x.iter().map(|xi| xi.round(p, Nearest)).collect::<Vec<_>>();
        let r = residual(a, b, &solution, w, Nearest)?;
        let g = apply(a, &r, true, w)?;
        let norm = length(&g, w)?;
        if norm <= *tol {
            return Ok(SparseLeastSquares {
                solution,
                residual: length(&r, w)?,
                normal_residual: norm,
                iterations,
            });
        }
        if iterations == limit || alpha.is_zero() {
            break;
        }
        let mut next = apply(a, &v, false, w)?;
        axpy(&mut next, &(-alpha), &u, w)?;
        u = next;
        let beta = normalize(&mut u, w)?;
        let mut v_next = apply(a, &u, true, w)?;
        axpy(&mut v_next, &(-&beta), &v, w)?;
        alpha = normalize(&mut v_next, w)?;
        // B = Q R. Transform the basis to V R⁻¹ one column at a time.
        let (c, s, rho) = rotation(&diagonal, &beta, w)?;
        substitute(&v, &mut h, &theta, &rho, w)?;
        v = v_next;
        theta = s.checked_mul(&alpha, w, Nearest)?;
        diagonal = c.checked_mul(&alpha, w, Nearest)?;
        let (cos, sin, direction) = if normal {
            // Bᵀ B = Rᵀ R. QR of lower bidiagonal Rᵀ gives the second
            // triangular factor and a second short basis recurrence.
            let off = s2.checked_mul(&rho, w, Nearest)?;
            let (c, s, r) = rotation(&c2.checked_mul(&rho, w, Nearest)?, &theta, w)?;
            substitute(&h, &mut h2, &off, &r, w)?;
            c2 = c.clone();
            s2 = s.clone();
            (c, s, &h2)
        } else {
            (c, s, &h)
        };
        axpy(&mut x, &cos.checked_mul(&rhs, w, Nearest)?, direction, w)?;
        rhs = -sin.checked_mul(&rhs, w, Nearest)?;
    }
    Err(Error::NoConvergence)
}

/// Sparse LU solution with a rigorous bound on the residual of the
/// rounded vector for the exact binary inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseRefinedSolution {
    /// Best returned iterate at the requested precision.
    pub solution: Vec<Float>,
    /// Upper bound on `‖b − A x‖∞`. This does not bound forward error.
    pub residual_bound: Float,
    /// Number of attempted corrections after the initial solve.
    pub iterations: usize,
}

/// Applies iterative refinement using one sparse LU factorization and
/// exact dot products rounded once per residual component. Returns the
/// iterate with the smallest verified residual bound. Stops early on an
/// exact rounded solution or a stagnant working iterate. Pass zero steps
/// to check the original solve. See [`sparse_lu`] for errors and limits.
pub fn sparse_solve_refined(
    a: &M,
    b: &[Float],
    precision: u64,
    max_steps: usize,
) -> Result<SparseRefinedSolution> {
    if a.rows() != a.cols() || b.len() != a.rows() {
        return Err(Error::Domain);
    }
    work(b.len(), precision, b.iter())?;
    SparseRefiner::new(a, precision)?.solve(b, precision, max_steps)
}

/// Reusable sparse LU factorization paired with the original system
/// for iterative refinement. Borrowing the matrix keeps the residual
/// checks tied to the coefficients used to compute the factors.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseRefiner<'a> {
    matrix: &'a M,
    lu: SparseLu,
}

impl<'a> SparseRefiner<'a> {
    /// Factorizes once at the requested precision. See [`sparse_lu`].
    pub fn new(matrix: &'a M, precision: u64) -> Result<Self> {
        Ok(Self {
            matrix,
            lu: sparse_lu(matrix, precision)?,
        })
    }

    /// Reuses the stored factors to solve with a fresh right-hand side.
    /// The requested output precision may differ from factor precision.
    /// Low-precision factors may slow convergence. As in [`sparse_solve_refined`],
    /// the residual bound applies to the returned vector regardless of convergence.
    pub fn solve(
        &self,
        b: &[Float],
        precision: u64,
        max_steps: usize,
    ) -> Result<SparseRefinedSolution> {
        let a = self.matrix;
        if b.len() != a.rows() {
            return Err(Error::Domain);
        }
        let w = work(b.len(), precision, a.entries.values().chain(b))?;
        let lu = &self.lu;
        let mut x = lu.solve(b, w)?;
        let mut best = None;
        for step in 0..=max_steps {
            let sol = x
                .iter()
                .map(|z| z.round(precision, Nearest))
                .collect::<Vec<_>>();
            let bound = residual(a, b, &sol, w, AwayFromZero)?
                .into_iter()
                .fold(Float::zero(w), |m, r| if r.abs() > m { r.abs() } else { m });
            if best
                .as_ref()
                .is_none_or(|r: &SparseRefinedSolution| bound < r.residual_bound)
            {
                best = Some(SparseRefinedSolution {
                    solution: sol,
                    residual_bound: bound,
                    iterations: step,
                });
            }
            let current = best.as_mut().unwrap();
            current.iterations = step;
            if step == max_steps || current.residual_bound.is_zero() {
                break;
            }
            let delta = lu.solve(&residual(a, b, &x, w, Nearest)?, w)?;
            let mut changed = false;
            for (xi, d) in x.iter_mut().zip(delta) {
                let y = xi.checked_add(&d, w, Nearest)?;
                changed |= y != *xi;
                *xi = y;
            }
            if !changed {
                current.iterations += 1;
                break;
            }
        }
        Ok(best.unwrap())
    }
}
