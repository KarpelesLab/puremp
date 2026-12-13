//! Balanced factorial and binomial product trees.
use super::{Int, product_range};
use crate::parallel;
use alloc::vec::Vec;

// Amortize thread creation over a substantial subtree of small products.
const MIN_TERMS: usize = 4096;

// Multiply offset+1 through offset+terms for each input. Place the
// numerator and denominator on the same level so that even their two
// final products can run concurrently. Each tree has a power of two
// leaves and all leaf sizes differ by at most one.
fn products(offsets: &[u64], terms: u64, workers: usize) -> Vec<Int> {
    let leaves = 1usize << (workers / offsets.len()).ilog2();
    let width = terms / leaves as u64;
    let extra = terms % leaves as u64;
    let end = |i: u64| width * i + extra.min(i);
    let mut level = parallel::map_indices(leaves * offsets.len(), 1, |index| {
        let offset = offsets[index / leaves];
        let i = (index % leaves) as u64;
        product_range(offset + end(i) + 1, offset + end(i + 1))
    });
    while level.len() > offsets.len() {
        if level.len() == 2 {
            // Only the factorial root remains. For very large operands
            // its NTT can use the thread budget released by the leaves.
            return alloc::vec![level[0].mul_parallel(&level[1])];
        }
        level = parallel::map_indices(level.len() / 2, 1, |i| level[2 * i].mul(&level[2 * i + 1]));
    }
    level
}

impl Int {
    /// Returns `n!` as in [`Int::factorial`]. With the `parallel` feature,
    /// large products use independent balanced subtrees.
    pub fn factorial_parallel(n: u64) -> Int {
        let workers = parallel::workers(usize::try_from(n).unwrap_or(usize::MAX), MIN_TERMS);
        if workers == 1 {
            return Int::factorial(n);
        }
        products(&[1], n - 1, workers).pop().unwrap()
    }

    /// Returns `C(n, k)`, including zero for `k > n`. As in [`Int::binomial`],
    /// symmetry minimizes the number of terms. The `parallel` feature
    /// permits concurrent numerator and denominator product trees before
    /// a single exact division. Small coefficients use the serial path.
    pub fn binomial_parallel(n: u64, k: u64) -> Int {
        if k > n {
            return Int::ZERO;
        }
        let k = k.min(n - k);
        let workers = parallel::workers(usize::try_from(2 * k).unwrap_or(usize::MAX), MIN_TERMS);
        if workers == 1 {
            return Int::binomial(n, k);
        }
        let values = products(&[n - k, 0], k, workers);
        values[0].div_exact(&values[1])
    }
}
