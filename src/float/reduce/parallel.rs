//! Parallel reductions. Each worker carries a private exact accumulator.
use super::*;
use crate::parallel;

impl Accumulator {
    // No carry propagation or rounding here. Each merged bin is bounded
    // by the same total number of input limbs as in serial accumulation.
    fn merge(&mut self, mut other: Self) {
        self.positive_zero |= other.positive_zero;
        self.negative_zero |= other.negative_zero;
        if self.dense.is_empty() {
            self.dense = other.dense;
            self.base = other.base;
        } else if self.base == other.base && self.dense.len() == other.dense.len() {
            for (x, y) in self.dense.iter_mut().zip(other.dense) {
                *x += y;
            }
        } else if !other.dense.is_empty() {
            other.flush();
        }
        for (key, value) in other.bins {
            *self.bins.entry(key).or_default() += value;
        }
    }
}

impl Float {
    pub(crate) fn parallel_reduce<T: core::borrow::Borrow<Self> + Sync>(
        xs: &[T],
        ys: Option<&[T]>,
        p: u64,
        mode: RoundingMode,
        root: bool,
    ) -> Result<Self> {
        Self::parallel_accumulate(xs, ys, root)?
            .finish(p, mode, root)
            .map(|r| r.0)
    }

    fn parallel_accumulate<T: core::borrow::Borrow<Self> + Sync>(
        xs: &[T],
        ys: Option<&[T]>,
        squares: bool,
    ) -> Result<Accumulator> {
        if ys.is_some_and(|y| y.len() != xs.len()) {
            return Err(Error::Domain);
        }
        // Short products stay on the stack and require a larger batch
        // to amortize thread creation. Use the first precision as a hint.
        let grain = if (ys.is_none() && !squares)
            || xs.first().is_some_and(|x| x.borrow().precision() <= 128)
        {
            8192
        } else {
            2048
        };
        if parallel::workers(xs.len(), grain) == 1 {
            return if squares {
                Self::squares(xs)
            } else {
                Self::accumulate(xs, ys, true).map(|r| r.0)
            };
        }
        let parts = parallel::chunks(xs.len(), grain, |range| {
            if squares {
                Self::squares(&xs[range])
            } else {
                Self::accumulate(&xs[range.clone()], ys.map(|y| &y[range]), true).map(|r| r.0)
            }
        });
        let mut acc = Accumulator::default();
        for part in parts {
            acc.merge(part?);
        }
        Ok(acc)
    }

    /// Parallel [`Self::checked_mean`]. Workers merge unrounded sums.
    pub fn checked_mean_parallel(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Self::parallel_accumulate(xs, None, false)?.average(xs.len(), p, mode, false)
    }

    /// Parallel [`Self::checked_mean_square`] with identical rounding.
    pub fn checked_mean_square_parallel(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Self::parallel_accumulate(xs, None, true)?.average(xs.len(), p, mode, false)
    }

    /// Parallel [`Self::checked_root_mean_square`] with identical rounding.
    pub fn checked_root_mean_square_parallel(
        xs: &[Self],
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Self::parallel_accumulate(xs, None, true)?.average(xs.len(), p, mode, true)
    }

    /// Exact parallel sum with one rounding and the errors of [`Self::checked_sum`].
    pub fn checked_sum_parallel(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Self::parallel_reduce(xs, None, p, mode, false)
    }

    /// Parallel [`Self::sum`], including signed zeros and nonfinite inputs.
    pub fn sum_parallel(xs: &[Self], p: u64, mode: RoundingMode) -> Self {
        Self::checked_sum_parallel(xs, p, mode).unwrap_or_else(|_| Self::sum(xs, p, mode))
    }

    /// Parallel exact dot product. The partial sums are never rounded.
    pub fn checked_dot_parallel(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Self::parallel_reduce(xs, Some(ys), p, mode, false)
    }

    /// Parallel [`Self::dot`] with identical rounding and special values.
    pub fn dot_parallel(xs: &[Self], ys: &[Self], p: u64, mode: RoundingMode) -> Self {
        Self::checked_dot_parallel(xs, ys, p, mode).unwrap_or_else(|_| Self::dot(xs, ys, p, mode))
    }

    /// Parallel single-rounding weighted sum. See [`Self::checked_dot_parallel`].
    pub fn checked_weighted_sum_parallel(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Self::checked_dot_parallel(xs, weights, p, mode)
    }

    /// Parallel [`Self::weighted_sum`].
    pub fn weighted_sum_parallel(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        mode: RoundingMode,
    ) -> Self {
        Self::dot_parallel(xs, weights, p, mode)
    }

    /// Parallel sum of squares followed by one rounded square root.
    pub fn checked_norm_parallel(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Self::parallel_reduce(xs, None, p, mode, true)
    }

    /// Parallel [`Self::norm`] with the same infinity and NaN rules.
    pub fn norm_parallel(xs: &[Self], p: u64, mode: RoundingMode) -> Self {
        Self::checked_norm_parallel(xs, p, mode).unwrap_or_else(|_| Self::norm(xs, p, mode))
    }
}
