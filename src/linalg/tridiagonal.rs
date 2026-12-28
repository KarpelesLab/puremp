//! Symmetric tridiagonal spectra without dense input storage.
use super::{RotationWork, SymmetricEigen, extreme_exponent, one};
use crate::{Error, Float, Matrix, Result, RoundingMode::Nearest, tridiagonal::diagonalize};
use alloc::vec::Vec;

fn solve(
    diagonal: &[Float],
    off: &[Float],
    precision: u64,
    max_steps: usize,
    vectors: bool,
) -> Result<SymmetricEigen> {
    let n = diagonal.len();
    if off.len() != n.saturating_sub(1)
        || precision == 0
        || diagonal.iter().chain(off).any(|x| !x.is_finite())
    {
        return Err(Error::Domain);
    }
    let w = precision
        .checked_add(32 + u64::from(usize::BITS - n.leading_zeros()))
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    if diagonal.iter().chain(off).any(extreme_exponent) {
        return Err(Error::Overflow);
    }
    let dim = if vectors { n } else { 0 };
    let len = dim.checked_mul(dim).ok_or(Error::Overflow)?;
    let mut q = Vec::new();
    q.try_reserve_exact(len).map_err(|_| Error::ResourceLimit)?;
    q.resize_with(len, || Float::zero(w));
    for i in 0..dim {
        q[i * dim + i] = one(w);
    }
    let band =
        |x: &[Float]| -> Result<Vec<_>> { x.iter().map(|v| v.checked_round(w, Nearest)).collect() };
    let (mut d, mut e) = (band(diagonal)?, band(off)?);
    let mut work = RotationWork::new(w);
    diagonalize(&mut d, &mut e, max_steps, |i, c, s| {
        for row in q.chunks_exact_mut(n) {
            if !row[i].is_zero() || !row[i + 1].is_zero() {
                work.apply_pair(row, i, i + 1, c, s)?;
            }
        }
        Ok(())
    })?;

    // Put each eigenpair in its final position with a single permutation
    // of the columns. Avoid a second matrix of high-precision values.
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| d[i].partial_cmp(&d[j]).unwrap().then(i.cmp(&j)));
    let mut target = alloc::vec![0; n];
    for (i, j) in order.into_iter().enumerate() {
        target[j] = i;
    }
    for i in 0..n {
        while target[i] != i {
            let j = target[i];
            d.swap(i, j);
            target.swap(i, j);
            for row in q.chunks_exact_mut(n) {
                row.swap(i, j);
            }
        }
    }
    for x in d.iter_mut().chain(&mut q) {
        x.round_assign(precision, Nearest)?;
    }
    Ok(SymmetricEigen {
        values: d,
        vectors: Matrix::new(dim, dim, q),
    })
}

/// Compute the ascending eigenvalues of a real symmetric tridiagonal
/// matrix in linear storage. See [`tridiagonal_eigen`] for arguments,
/// convergence and errors. No eigenvectors are accumulated.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, tridiagonal_eigenvalues};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let values = tridiagonal_eigenvalues(&[f(2.), f(2.)], &[f(-1.)], 96, 8)?;
/// assert_eq!(values, [f(1.), f(3.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn tridiagonal_eigenvalues(
    diagonal: &[Float],
    off_diagonal: &[Float],
    precision: u64,
    max_steps: usize,
) -> Result<Vec<Float>> {
    Ok(solve(diagonal, off_diagonal, precision, max_steps, false)?.values)
}

/// Compute the eigensystem of a real symmetric tridiagonal matrix by
/// implicit QL iteration with Wilkinson shifts. The `n` diagonal entries
/// and `n - 1` adjacent entries determine both triangles. For the empty
/// matrix supply two empty slices. Eigenvalues are sorted in ascending
/// order and eigenvectors are the corresponding columns.
///
/// Each eigenvalue gets at most `max_steps` iterations. A diagonal matrix
/// needs none. The iteration splits at zero couplings and couplings small
/// relative to the geometric mean of adjacent diagonal magnitudes. Very
/// small eigenvalues can lose relative accuracy. Use more precision for
/// clustered eigenvalues. For values alone, [`tridiagonal_eigenvalues`]
/// avoids the quadratic storage and work of updating all vectors per step.
///
/// Mismatched lengths, nonfinite entries or zero precision give
/// [`Error::Domain`]. Exhausting the iteration limit gives
/// [`Error::NoConvergence`]. The precision and exponent limits of
/// [`super::symmetric_eigen`] also apply.
pub fn tridiagonal_eigen(
    diagonal: &[Float],
    off_diagonal: &[Float],
    precision: u64,
    max_steps: usize,
) -> Result<SymmetricEigen> {
    solve(diagonal, off_diagonal, precision, max_steps, true)
}
