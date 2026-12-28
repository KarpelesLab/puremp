//! Sparse symmetric eigenpairs by fully reorthogonalized Lanczos iteration.
use super::{SparseMatrix, factor::work};
use crate::{
    Error, Float, FloatScratch, Int, Matrix, Result, RoundingMode::Nearest,
    linalg::tridiagonal_eigen,
};
use alloc::{vec, vec::Vec};
type M = SparseMatrix<Float>;

/// Approximate eigenpairs extracted from a Krylov subspace.
#[derive(Clone, Debug, PartialEq)]
pub struct LanczosSolution {
    /// Ritz values, largest absolute magnitude first.
    pub values: Vec<Float>,
    /// Associated approximate unit eigenvectors as columns.
    pub vectors: Matrix<Float>,
    /// Euclidean residuals for the rounded eigenpairs, at working precision.
    pub residuals: Vec<Float>,
    /// Number of Lanczos steps. Residual checks cost extra matrix products.
    pub iterations: usize,
}

/// Compute `count` large-magnitude eigenpairs of a real symmetric sparse
/// matrix starting from a nonzero vector. Reorthogonalizes each new vector
/// against all earlier vectors. At step k the storage is O(kn + k²) in
/// addition to the original sparse matrix. The projected tridiagonal
/// problem is solved directly by implicit QL.
///
/// Stops when all returned vectors satisfy the numerical residual test
/// `‖A v − λ v‖₂ ≤ tolerance`. This does not guarantee the globally largest
/// magnitudes. The starting vector must overlap the desired eigenspaces,
/// and a single run can recover at most one independent direction per
/// distinct eigenvalue in exact arithmetic.
///
/// Requires 1 ≤ count ≤ dimension, a square exactly symmetric matrix,
/// a matching initial vector and positive tolerance and precision. Invalid
/// data give [`Error::Domain`]. Exhausted iterations or breakdown before
/// convergence give [`Error::NoConvergence`]. Requires `sparse,linalg`.
pub fn lanczos(
    a: &M,
    initial: &[Float],
    count: usize,
    precision: u64,
    tolerance: &Float,
    max_steps: usize,
) -> Result<LanczosSolution> {
    run(
        a,
        initial,
        count,
        precision,
        tolerance,
        max_steps,
        |v, w| a.checked_mul_vec(v, w, Nearest),
    )
}

/// As [`lanczos`], using parallel sparse products for the iteration
/// and the residual checks. Preserves the order of all reductions.
#[cfg(feature = "parallel")]
pub fn lanczos_parallel(
    a: &M,
    initial: &[Float],
    count: usize,
    precision: u64,
    tolerance: &Float,
    max_steps: usize,
) -> Result<LanczosSolution> {
    run(
        a,
        initial,
        count,
        precision,
        tolerance,
        max_steps,
        |v, w| a.checked_mul_vec_parallel(v, w, Nearest),
    )
}

fn normalize(x: &mut [Float], length: &Float, w: u64) -> Result<()> {
    for xi in x.iter_mut() {
        *xi = xi.checked_div(length, w, Nearest)?;
    }
    Ok(())
}

fn subtract(y: &mut [Float], scale: &Float, x: &[Float], w: u64) -> Result<()> {
    let m = -scale;
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = m.checked_fma(xi, yi, w, Nearest)?;
    }
    Ok(())
}

type Apply<'a> = dyn Fn(&[Float], u64) -> Result<Vec<Float>> + 'a;

struct Krylov {
    basis: Vec<Vec<Float>>,
    diagonal: Vec<Float>,
    off: Vec<Float>,
    bits: u64,
    precision: u64,
}
impl Krylov {
    fn extract(
        &self,
        count: usize,
        tolerance: &Float,
        apply: &Apply<'_>,
    ) -> Result<Option<LanczosSolution>> {
        let k = self.diagonal.len();
        let n = self.basis[0].len();
        let w = self.bits;
        let zero = Float::zero(w);
        let ritz = tridiagonal_eigen(&self.diagonal, &self.off, w, 64)?;
        let mut order = (0..k).collect::<Vec<_>>();
        order.sort_by(|&i, &j| {
            ritz.values[j]
                .abs()
                .partial_cmp(&ritz.values[i].abs())
                .unwrap()
        });
        let mut values = Vec::with_capacity(count);
        let mut vectors = Matrix::filled(zero.clone(), n, count);
        let mut residuals = Vec::with_capacity(count);
        for (j, &col) in order.iter().take(count).enumerate() {
            let value = ritz.values[col].checked_round(self.precision, Nearest)?;
            let mut v = vec![zero.clone(); n];
            for (i, t) in self.basis.iter().enumerate() {
                let scale = ritz.vectors.get(i, col);
                for (x, y) in v.iter_mut().zip(t) {
                    *x = scale.checked_fma(y, x, w, Nearest)?;
                }
            }
            for x in &mut v {
                *x = x.checked_round(self.precision, Nearest)?;
            }
            let mut r = apply(&v, w)?;
            subtract(&mut r, &value, &v, w)?;
            let residual = Float::checked_norm(&r, w, Nearest)?;
            if residual > *tolerance {
                return Ok(None);
            }
            values.push(value);
            residuals.push(residual);
            for (i, x) in v.into_iter().enumerate() {
                vectors.set(i, j, x);
            }
        }
        Ok(Some(LanczosSolution {
            values,
            vectors,
            residuals,
            iterations: k,
        }))
    }
}

fn run(
    a: &M,
    initial: &[Float],
    count: usize,
    precision: u64,
    tolerance: &Float,
    max_steps: usize,
    apply: impl Fn(&[Float], u64) -> Result<Vec<Float>>,
) -> Result<LanczosSolution> {
    let n = a.rows();
    if count == 0
        || count > n
        || a.cols() != n
        || initial.len() != n
        || tolerance.is_sign_negative()
        || tolerance.is_zero()
    {
        return Err(Error::Domain);
    }
    let w = work(
        n,
        precision,
        a.entries.values().chain(initial).chain([tolerance]),
    )?;
    if a.entries().any(|(i, j, v)| a.get(j, i) != Some(v)) {
        return Err(Error::Domain);
    }
    let norm = Float::checked_norm(initial, w, Nearest)?;
    if norm.is_zero() {
        return Err(Error::Domain);
    }
    let mut x = initial.to_vec();
    normalize(&mut x, &norm, w)?;
    let limit = n.min(max_steps);
    if limit < count {
        return Err(Error::NoConvergence);
    }
    limit.checked_mul(limit).ok_or(Error::Overflow)?;
    let eps = Float::from_int_exp(&Int::ONE, 16 - w as i64, w, Nearest);
    let mut scratch = FloatScratch::new();
    let mut projection = Float::zero(w);
    let mut next = Float::zero(w);
    let mut space = Krylov {
        basis: vec![x],
        diagonal: Vec::new(),
        off: Vec::new(),
        bits: w,
        precision,
    };
    for k in 1..=limit {
        let v = &space.basis[k - 1];
        let mut y = apply(v, w)?;
        let scale = Float::checked_norm(&y, w, Nearest)?;
        if k > 1 {
            subtract(&mut y, &space.off[k - 2], &space.basis[k - 2], w)?;
        }
        let alpha = Float::checked_dot(&y, v, w, Nearest)?;
        subtract(&mut y, &alpha, v, w)?;
        space.diagonal.push(alpha);
        // The three-term recurrence is exact only in exact arithmetic.
        // Two projection passes suppress spurious copies of converged roots.
        for _ in 0..2 {
            for u in &space.basis {
                scratch.dot_into(&mut projection, u, &y, Nearest)?;
                if !projection.is_zero() {
                    projection.neg_assign();
                    for (yi, ui) in y.iter_mut().zip(u) {
                        scratch.fma_into(&mut next, &projection, ui, yi, Nearest)?;
                        core::mem::swap(&mut next, yi);
                    }
                }
            }
        }
        let beta = Float::checked_norm(&y, w, Nearest)?;
        let breakdown = beta <= scale * &eps;
        if k >= count
            && (k == limit || k == count || k.is_power_of_two() || breakdown)
            && let Some(answer) = space.extract(count, tolerance, &apply)?
        {
            return Ok(answer);
        }
        if breakdown || k == limit {
            break;
        }
        normalize(&mut y, &beta, w)?;
        space.off.push(beta);
        space.basis.push(y);
    }
    Err(Error::NoConvergence)
}
