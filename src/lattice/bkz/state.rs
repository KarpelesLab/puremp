//! Incremental reduction shares the same setup and tour loop as one-shot BKZ.

use super::{
    BkzParams, BkzStats, Block, Delta, FP_DELTA, FP_ETA, FP_LLL_RANK, Gso, independent_tracked,
};
use crate::{Int, Rational};
use alloc::vec::Vec;

/// A BKZ reduction that can pause between tours and change block size.
///
/// Initialization eliminates dependencies and runs the initial LLL pass.
/// [`advance`](Self::advance) reuses the basis, exact Gram–Schmidt data and
/// enumeration buffers. A tour always visits the blocks in the same order
/// as [`bkz_reduce_with_stats`](super::bkz_reduce_with_stats). With unchanged
/// parameters, advancing until it returns `None` and calling
/// [`finish`](Self::finish) gives the same result as that function.
///
/// ```
/// use puremp::{Int, lattice::{BkzParams, BkzState}};
/// let basis = [[5, 1, 0], [3, 2, 1], [0, 0, 3]]
///     .map(|row| row.map(Int::from).to_vec());
/// let mut state = BkzState::new(&basis, &BkzParams::new(2).with_max_tours(1));
/// assert_eq!(state.advance().unwrap().tours, 1);
/// assert!(state.advance().is_none());
/// state.set_block_size(3);
/// state.set_max_tours(None);
/// while state.advance().is_some() {}
/// assert!(state.is_converged());
/// let (rows, stats) = state.finish();
/// assert_eq!(rows.len(), 3);
/// assert!(stats.tours >= 2);
/// ```
pub struct BkzState {
    g: Option<Gso>,
    bkz: Delta,
    lll: Delta,
    block: Block,
    beta: usize,
    max_tours: Option<usize>,
    converged: bool,
}

impl BkzState {
    /// Prepare an owned reduction without running any BKZ tours.
    ///
    /// Panics on unequal row lengths or a delta outside `(1/4, 1]`.
    pub fn new(basis: &[Vec<Int>], params: &BkzParams) -> Self {
        Self::start(basis, params, None, false, None)
    }

    /// Like [`new`](Self::new), using the current [thread budget](crate::parallel)
    /// during setup and each subsequent call. The state owns no threads.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(basis: &[Vec<Int>], params: &BkzParams) -> Self {
        Self::start(basis, params, None, true, None)
    }

    pub(super) fn start(
        basis: &[Vec<Int>],
        params: &BkzParams,
        fp: Option<bool>,
        parallel: bool,
        relations: Option<&mut Vec<Vec<Int>>>,
    ) -> Self {
        let quarter = Rational::new(Int::ONE, Int::from_i64(4));
        assert!(
            params.delta > quarter && params.delta <= Rational::ONE,
            "bkz_reduce: delta must lie in (1/4, 1]"
        );
        let mut swaps = 0;
        let mut u = relations.as_ref().map(|_| Vec::new());
        let rows = independent_tracked(
            basis,
            parallel,
            &mut u,
            relations.unwrap_or(&mut Vec::new()),
            &mut swaps,
        );
        // The pre-reduction goes by rank alone: whatever the inner LLL ends up
        // doing, building the exact Gram–Schmidt data of an unreduced basis is
        // expensive (see `fp_prereduce`).
        let pre = fp.unwrap_or(rows.len() >= FP_LLL_RANK);
        let rows = if pre && rows.len() >= 2 {
            crate::lattice::fplll::pre_reduce(&rows, FP_DELTA, FP_ETA, parallel, &mut u, &mut swaps)
        } else {
            rows
        };
        let bkz = Delta::new(&params.delta);
        let lll = bkz.capped();
        let mut g = Gso::new_impl(rows, fp, parallel);
        if let Some(g) = &mut g {
            g.u = u;
            g.stats.swaps = swaps;
            g.lll(0, g.n(), &lll);
        }
        let beta = params.block_size.min(g.as_ref().map_or(0, Gso::n));
        Self {
            g,
            bkz,
            lll,
            beta,
            block: Block::default(),
            max_tours: params.max_tours,
            converged: beta < 2,
        }
    }

    /// Current independent rows, before the final LLL pass.
    pub fn basis(&self) -> &[Vec<Int>] {
        self.g.as_ref().map_or(&[], |g| &g.b)
    }

    /// Cumulative work, including initial reduction and all block sizes.
    pub fn stats(&self) -> BkzStats {
        self.g.as_ref().map_or_else(BkzStats::default, |g| g.stats)
    }

    /// True after a tour made no changes at the current effective block
    /// size, or if that size is below two. Reaching a tour limit alone
    /// does not establish convergence.
    pub fn is_converged(&self) -> bool {
        self.converged
    }

    /// Change the block size for future tours. A different effective
    /// size (clamped to the rank) starts a new convergence check.
    /// The cumulative tour count and its limit are preserved.
    pub fn set_block_size(&mut self, block_size: usize) {
        let beta = block_size.min(self.basis().len());
        if beta != self.beta {
            self.beta = beta;
            self.converged = beta < 2;
        }
    }

    /// Set the limit on total completed tours, or remove it with `None`.
    /// Raising a limit permits further tours until convergence.
    pub fn set_max_tours(&mut self, max_tours: Option<usize>) {
        self.max_tours = max_tours;
    }

    /// Run one full tour and return the cumulative statistics, including
    /// the last unchanged tour. Returns `None` without doing work if the
    /// tour limit was reached or the current block size has converged.
    pub fn advance(&mut self) -> Option<BkzStats> {
        let g = self.g.as_mut()?;
        if self.converged || self.max_tours.is_some_and(|limit| g.stats.tours >= limit) {
            return None;
        }
        self.converged = !g.bkz_tour(self.beta, &self.bkz, &self.lll, &mut self.block);
        Some(g.stats)
    }

    /// Apply final LLL and return the basis and statistics without starting
    /// any more BKZ tours. This is valid even before the first tour.
    pub fn finish(self) -> (Vec<Vec<Int>>, BkzStats) {
        match self.finalize() {
            Some(g) => (g.b, g.stats),
            None => (Vec::new(), BkzStats::default()),
        }
    }

    pub(super) fn finalize(self) -> Option<Gso> {
        let mut g = self.g?;
        g.lll(0, g.n(), &self.lll);
        Some(g)
    }
}
