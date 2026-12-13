//! Parallel right-hand sides with one shared, read-only factorization.
use crate::{Float, Matrix, Result};
use alloc::vec::Vec;

pub(crate) fn columns(
    rhs: &Matrix<Float>,
    products_per_column: usize,
    solve: impl Fn(&[Float]) -> Result<Vec<Float>> + Sync,
) -> Result<Matrix<Float>> {
    let (n, m) = (rhs.rows(), rhs.cols());
    if rhs.as_slice().is_empty() {
        return Ok(Matrix::new(n, m, Vec::new()));
    }
    // Each task runs both triangular solves for each assigned column.
    // Keep enough multiply-adds in a task to amortize worker startup.
    let grain = 128usize.div_ceil(products_per_column.max(1));
    let mut cols = super::map_indices(m, grain, |j| {
        let column = (0..n).map(|i| rhs.get(i, j).clone()).collect::<Vec<_>>();
        solve(&column).map(Vec::into_iter)
    })
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let mut data = Vec::with_capacity(rhs.as_slice().len());
    for _ in 0..n {
        data.extend(cols.iter_mut().map(|c| c.next().unwrap()));
    }
    Ok(Matrix::new(n, m, data))
}
