//! Definite symmetric matrix pencils.
use super::{
    Error, Float, Matrix, Nearest, Result, SymmetricEigen, cholesky, functions::work, rounded,
    symmetric_eigen,
};

type M = Matrix<Float>;

// Solve L X = A or Lᵀ X = A in place.
fn substitute(l: &M, a: &mut M, transpose: bool, w: u64) -> Result<()> {
    let n = l.rows();
    for step in 0..n {
        let i = if transpose { n - 1 - step } else { step };
        for j in 0..n {
            let mut x = a.get(i, j).clone();
            for k in if transpose { i + 1..n } else { 0..i } {
                let v = if transpose { l.get(k, i) } else { l.get(i, k) };
                x = v.neg().checked_fma(a.get(k, j), &x, w, Nearest)?;
            }
            a.set(i, j, x.checked_div(l.get(i, i), w, Nearest)?);
        }
    }
    Ok(())
}

/// Solves the real symmetric-definite problem `A x = λ B x`. Both inputs
/// must be exactly symmetric, of the same order, with B positive definite.
/// Values are sorted in ascending order. The vector columns satisfy
/// `Vᵀ B V ≈ I`. Individual columns can have nonunit Euclidean norm.
///
/// Uses a Cholesky reduction to `L⁻¹ A L⁻ᵀ`, then Jacobi rotations and a
/// triangular back solve. Accuracy can degrade if B is ill-conditioned.
/// See [`cholesky`] for pivot checks and [`symmetric_eigen`] for the
/// sweep budget. A shape or symmetry violation returns [`Error::Domain`].
pub fn generalized_symmetric_eigen(
    a: &M,
    b: &M,
    precision: u64,
    max_sweeps: usize,
) -> Result<SymmetricEigen> {
    let w = work(a, precision)?.max(work(b, precision)?);
    let n = a.rows();
    if b.rows() != n || (0..n).any(|i| (0..i).any(|j| a.get(i, j) != a.get(j, i))) {
        return Err(Error::Domain);
    }
    let l = cholesky(b, w)?.l;
    let mut reduced = rounded(a, w);
    substitute(&l, &mut reduced, false, w)?;
    let mut reduced = reduced.transpose();
    substitute(&l, &mut reduced, false, w)?;
    // Use one computed triangle so roundoff cannot break symmetry.
    for i in 0..n {
        for j in 0..i {
            reduced.set(j, i, reduced.get(i, j).clone());
        }
    }
    let mut result = symmetric_eigen(&reduced, w, max_sweeps)?;
    substitute(&l, &mut result.vectors, true, w)?;
    result.vectors = rounded(&result.vectors, precision);
    for x in &mut result.values {
        *x = x.checked_round(precision, Nearest)?;
    }
    Ok(result)
}
