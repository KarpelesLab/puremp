//! Hermitian Jacobi rotations and generalized matrix eigenproblems.
use super::{
    Eigen, Error, Float, Matrix, Nearest, Result, Rotation, Vec,
    complex::{C, accumulate, divide, embed, hermitian, real, round, rounded, work, zero},
    complex_cholesky, complex_eigen,
    complex_svd::{adjoint, rotate},
    eigen, functions, one, tolerance,
};

type M = Matrix<C>;

/// A Hermitian spectrum with real eigenvalues and complex eigenvectors.
#[derive(Clone, Debug, PartialEq)]
pub struct HermitianEigen {
    /// Real eigenvalues in ascending order, including multiplicities.
    pub values: Vec<Float>,
    /// Eigenvectors as columns. For a definite pencil the columns are
    /// orthonormal in the B inner product.
    pub vectors: M,
}

/// Decomposes a Hermitian matrix as `A ≈ V diag(values) V*`, with unitary V.
/// Each two-sided Jacobi rotation first removes the phase of the pivot
/// and then diagonalizes the real two-by-two block. A diagonal matrix
/// requires zero sweeps. The stopping criterion matches [`super::symmetric_eigen`].
///
/// A nonsquare or non-Hermitian input gives [`Error::Domain`]. Symmetry is
/// checked on the original entries. Repeated eigenvalues admit multiple
/// orthonormal bases and the phases of individual vectors are arbitrary.
pub fn hermitian_eigen(a: &M, precision: u64, max_sweeps: usize) -> Result<HermitianEigen> {
    let n = a.rows();
    let w = work(a.as_slice().iter(), n, precision)?;
    if !hermitian(a) {
        return Err(Error::Domain);
    }
    let mut d = rounded(a, w)?;
    let mut vectors = M::identity_like(&real(one(w)), n);
    let eps = tolerance(w);
    for sweep in 0..=max_sweeps {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let pivot = d.get(i, j);
                let r = pivot.re.checked_hypot(&pivot.im, w, Nearest)?;
                if r.is_zero() {
                    continue;
                }
                let (a, b) = (&d.get(i, i).re, &d.get(j, j).re);
                if r <= &eps * &(a * b).abs().checked_sqrt(w, Nearest)? {
                    continue;
                }
                if sweep == max_sweeps {
                    return Err(Error::NoConvergence);
                }
                let phase = divide(pivot, &r, w)?;
                let rot = Rotation::new(a, b, &r);
                let shift = &rot.tan * &r;
                let (left, right) = (real(a - &shift), real(b + &shift));
                rotate(&mut vectors, i, j, &rot, &phase, None)?;
                rotate(&mut d, i, j, &rot, &phase, None)?;
                d.set(i, i, left);
                d.set(j, j, right);
                d.set(i, j, zero(w));
                d.set(j, i, zero(w));
                // The two updated columns determine the corresponding
                // rows of the unitary similarity by Hermitian symmetry.
                for k in 0..n {
                    if k != i && k != j {
                        d.set(i, k, d.get(k, i).conj());
                        d.set(j, k, d.get(k, j).conj());
                    }
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| d.get(i, i).re.partial_cmp(&d.get(j, j).re).unwrap());
    let values = order
        .iter()
        .map(|&i| d.get(i, i).re.checked_round(precision, Nearest))
        .collect::<Result<_>>()?;
    let mut sorted = M::filled(zero(precision), n, n);
    for i in 0..n {
        for (k, &j) in order.iter().enumerate() {
            sorted.set(i, k, round(vectors.get(i, j), precision)?);
        }
    }
    Ok(HermitianEigen {
        values,
        vectors: sorted,
    })
}

// Solve L X = A or L* X = A. The Cholesky diagonal is real.
fn substitute(l: &M, a: &mut M, adj: bool, w: u64) -> Result<()> {
    let n = l.rows();
    for step in 0..n {
        let i = if adj { n - 1 - step } else { step };
        for j in 0..n {
            let mut x = a.get(i, j).clone();
            for k in if adj { i + 1..n } else { 0..i } {
                let v = if adj {
                    l.get(k, i).conj().neg()
                } else {
                    l.get(i, k).neg()
                };
                x = accumulate(&x, &v, a.get(k, j), w)?;
            }
            a.set(i, j, divide(&x, &l.get(i, i).re, w)?);
        }
    }
    Ok(())
}

/// Solves `A x = λ B x` for Hermitian A and Hermitian positive definite
/// B of matching order. A Cholesky reduction to `L⁻¹ A L⁻*` gives a
/// Hermitian Jacobi problem. Returned vectors satisfy `V* B V ≈ I`.
/// Ill-conditioning of B can reduce accuracy. See [`complex_cholesky`]
/// and [`hermitian_eigen`] for checks and limits.
pub fn generalized_hermitian_eigen(
    a: &M,
    b: &M,
    precision: u64,
    max_sweeps: usize,
) -> Result<HermitianEigen> {
    let n = a.rows();
    let w = work(a.as_slice().iter().chain(b.as_slice()), n, precision)?;
    if b.rows() != n || !hermitian(a) {
        return Err(Error::Domain);
    }
    let l = complex_cholesky(b, w)?.l;
    let mut reduced = rounded(a, w)?;
    substitute(&l, &mut reduced, false, w)?;
    let mut reduced = adjoint(&reduced);
    substitute(&l, &mut reduced, false, w)?;
    for i in 0..n {
        reduced.set(i, i, real(reduced.get(i, i).re.clone()));
        for j in 0..i {
            reduced.set(j, i, reduced.get(i, j).conj());
        }
    }
    let mut result = hermitian_eigen(&reduced, w, max_sweeps)?;
    substitute(&l, &mut result.vectors, true, w)?;
    result.vectors = rounded(&result.vectors, precision)?;
    for x in &mut result.values {
        *x = x.checked_round(precision, Nearest)?;
    }
    Ok(result)
}

/// Solves the real generalized eigenproblem `A x = λ B x` with nonsingular
/// B and returns complex eigenvalues and unit right eigenvectors.
/// Uses pivoted LU solves for `B C = A`, followed by [`eigen`] on C.
/// Both inputs must be square and of equal order. Singular B gives
/// [`Error::Domain`]. Infinite eigenvalues are unsupported.
///
/// The reduction can magnify perturbations when B is ill-conditioned.
/// For a symmetric-definite pencil use [`super::generalized_symmetric_eigen`].
pub fn generalized_eigen(
    a: &Matrix<Float>,
    b: &Matrix<Float>,
    precision: u64,
    max_steps: usize,
) -> Result<Eigen> {
    let w = functions::work(a, precision)?.max(functions::work(b, precision)?);
    if a.rows() != b.rows() {
        return Err(Error::Domain);
    }
    let c = functions::solve(b, a, w)?;
    eigen(&c, precision, max_steps)
}

/// Like [`generalized_eigen`] for two complex matrices. Solves `B C = A`
/// using the real representation of order 2n and calls [`complex_eigen`].
/// Both inputs must be square of equal order and B must be nonsingular.
/// For a Hermitian-definite problem use [`generalized_hermitian_eigen`].
pub fn complex_generalized_eigen(a: &M, b: &M, precision: u64, max_steps: usize) -> Result<Eigen> {
    if !a.is_square() || !b.is_square() || a.rows() != b.rows() {
        return Err(Error::Domain);
    }
    let n = a.rows();
    let w = work(a.as_slice().iter().chain(b.as_slice()), n, precision)?;
    let l = super::lu(&embed(b, w)?, w)?;
    let mut c = M::filled(zero(w), n, n);
    let mut rhs = Vec::with_capacity(2 * n);
    for j in 0..n {
        rhs.clear();
        for i in 0..n {
            let z = a.get(i, j);
            rhs.push(z.re.clone());
            rhs.push(z.im.clone());
        }
        let x = l.solve(&rhs, w)?;
        for i in 0..n {
            c.set(i, j, C::new(x[2 * i].clone(), x[2 * i + 1].clone()));
        }
    }
    complex_eigen(&c, precision, max_steps)
}
