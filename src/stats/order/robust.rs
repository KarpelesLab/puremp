//! Robust measures of scale without subtracting rounded quantiles.
use super::{Empirical, Float, Nearest, Result, num, working};
use crate::stats::half;

fn four(terms: [&Float; 4], weights: [&Float; 4], p: u64) -> Result<Float> {
    let (x, _) = Float::reduce(&terms, Some(&weights), p, Nearest, true)?;
    Ok(if x.is_zero() { Float::zero(p) } else { x })
}

impl Empirical {
    /// Minimum, first quartile, median, third quartile and maximum,
    /// using linear interpolation and nearest-even rounding.
    pub fn five_number_summary(&self, p: u64) -> Result<[Float; 5]> {
        working(p, [])?;
        let quartile =
            |i| self.quantile_with(&num(i, 2).ldexp(-2), super::QuantileMethod::Linear, p);
        Ok([
            self.min().checked_round(p, Nearest)?,
            quartile(1)?,
            self.median(p)?,
            quartile(3)?,
            self.max().checked_round(p, Nearest)?,
        ])
    }

    /// Difference of the linearly interpolated third and first
    /// quartiles. Rounds the difference once, even when the individual
    /// quartiles would round to the same value.
    pub fn interquartile_range(&self, p: u64) -> Result<Float> {
        working(p, [])?;
        let xs = self.as_slice();
        let last = xs.len() - 1;
        if last == 0 {
            return Ok(Float::zero(p));
        }
        let i = last / 4;
        let j = last - i;
        let rem = last % 4;
        let a = num(4 - rem, 3).ldexp(-2);
        let b = num(rem, 3).ldexp(-2);
        four(
            [&xs[j], &xs[j - 1], &xs[i], &xs[i + 1]],
            [&a, &b, &a.neg(), &b.neg()],
            p,
        )
    }

    /// Unscaled median absolute deviation from the sample median.
    /// Uses exact distance comparisons in O(log n) steps and rounds
    /// once. Neither the center nor the individual deviations are
    /// rounded to the target precision during selection.
    pub fn median_absolute_deviation(&self, p: u64) -> Result<Float> {
        working(p, [])?;
        let xs = self.as_slice();
        let n = xs.len();
        let k = n.div_ceil(2);
        let (a, b) = (&xs[k - 1], &xs[n / 2]);
        let h = half(1);
        let nh = h.neg();
        let signs = [&h, &h, &nh, &nh];

        // The distances form two increasing sequences, starting at
        // either side of the exact center c = (a+b)/2. Include the
        // middle zero in the left sequence when n is odd.
        let left = |i: usize| k - 1 - i;
        let right = |j: usize| k + j;
        // (c - x) >= (y - c) iff a+b-x-y >= 0. A single significant
        // bit after exact summation is sufficient to recover the sign.
        let left_ge = |i, j| -> Result<bool> {
            Ok(!four([a, b, &xs[left(i)], &xs[right(j)]], signs, 1)?.is_sign_negative())
        };

        // Find a partition with i left and j right terms among the k
        // smallest distances. The last right term must fit before the
        // first excluded left term. The smallest such i also ensures
        // the symmetric inequality.
        let (mut low, mut high) = (k - n / 2, k);
        while low < high {
            let i = low + (high - low) / 2;
            if left_ge(i, k - i - 1)? {
                high = i;
            } else {
                low = i + 1;
            }
        }
        let (i, j) = (low, k - low);
        let u = if j == 0 || (i > 0 && left_ge(i - 1, j - 1)?) {
            left(i - 1)
        } else {
            right(j - 1)
        };
        if n % 2 == 1 {
            let v = if u < k {
                a.checked_sub(&xs[u], p, Nearest)?
            } else {
                xs[u].checked_sub(a, p, Nearest)?
            };
            return Ok(if v.is_zero() { Float::zero(p) } else { v });
        }
        let v = if i == k || (j < n / 2 && left_ge(i, j)?) {
            right(j)
        } else {
            left(i)
        };
        let (x, y) = (&xs[u.min(v)], &xs[u.max(v)]);
        if u.max(v) < k {
            four([a, b, x, y], signs, p)
        } else if u.min(v) >= k {
            four([x, y, a, b], signs, p)
        } else {
            // The center cancels when the two terms straddle it.
            four([y, a, x, a], signs, p)
        }
    }
}
