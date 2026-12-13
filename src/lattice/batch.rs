//! Ordered batches of independent lattice reductions.
use super::{
    BkzParams, bkz_reduce_with, bkz_reduce_with_parallel, lll_reduce_fp, lll_reduce_fp_parallel,
    lll_reduce_fp_with, lll_reduce_fp_with_parallel,
};
use crate::{Int, parallel};
use alloc::{vec, vec::Vec};

/// Applies [`lll_reduce_fp`] to each basis in input order.
///
/// The [thread budget](crate::parallel) is shared across independent bases.
/// A single basis uses [`lll_reduce_fp_parallel`] to parallelize the reduction
/// itself. Bases may have different dimensions, ranks and numbers of rows.
///
/// # Panics
///
/// If any basis contains rows of unequal lengths.
///
/// ```
/// use puremp::{Int, lattice::{lll_reduce_fp, lll_reduce_fp_batch_parallel}};
/// let bases = [vec![vec![Int::from(2)], vec![Int::from(3)]], vec![]];
/// let reduced = lll_reduce_fp_batch_parallel(&bases);
/// assert_eq!(reduced[0], lll_reduce_fp(&bases[0]));
/// assert!(reduced[1].is_empty());
/// ```
pub fn lll_reduce_fp_batch_parallel(bases: &[Vec<Vec<Int>>]) -> Vec<Vec<Vec<Int>>> {
    if let [basis] = bases {
        return vec![lll_reduce_fp_parallel(basis)];
    }
    parallel::map(bases, |b| lll_reduce_fp(b))
}

/// Like [`lll_reduce_fp_batch_parallel`] with shared [`lll_reduce_fp_with`]
/// parameters. An empty batch returns an empty vector.
///
/// # Panics
///
/// If any basis or its parameters would make [`lll_reduce_fp_with`] panic.
pub fn lll_reduce_fp_with_batch_parallel(
    bases: &[Vec<Vec<Int>>],
    delta: f64,
    eta: f64,
) -> Vec<Vec<Vec<Int>>> {
    if let [basis] = bases {
        return vec![lll_reduce_fp_with_parallel(basis, delta, eta)];
    }
    parallel::map(bases, |b| lll_reduce_fp_with(b, delta, eta))
}

/// Applies [`bkz_reduce`](super::bkz_reduce) to each basis and returns the
/// reductions in input order. See [`bkz_reduce_with_batch_parallel`] for
/// worker scheduling and custom parameters.
///
/// # Panics
///
/// If any basis contains rows of unequal lengths.
pub fn bkz_reduce_batch_parallel(bases: &[Vec<Vec<Int>>], block_size: usize) -> Vec<Vec<Vec<Int>>> {
    bkz_reduce_with_batch_parallel(bases, &BkzParams::new(block_size))
}

/// Applies [`bkz_reduce_with`] with the same parameters to each basis,
/// returning reductions in input order.
///
/// Multiple bases share the [thread budget](crate::parallel) and may have
/// different shapes. A single basis uses [`bkz_reduce_with_parallel`].
/// An empty batch returns an empty vector.
///
/// # Panics
///
/// If any basis or its parameters would make [`bkz_reduce_with`] panic.
pub fn bkz_reduce_with_batch_parallel(
    bases: &[Vec<Vec<Int>>],
    params: &BkzParams,
) -> Vec<Vec<Vec<Int>>> {
    if let [basis] = bases {
        return vec![bkz_reduce_with_parallel(basis, params)];
    }
    parallel::map(bases, |b| bkz_reduce_with(b, params))
}
