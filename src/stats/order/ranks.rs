//! Rank statistics. Keep tied ranks and pair counts integral until
//! the final division or square root.
use super::{Entry, Error, Float, Int, Nearest, Result, Vec, working};
use alloc::vec;

/// How [`rank_data`] assigns one-based ranks to equal observations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TieMethod {
    /// Mean of the occupied ranks.
    #[default]
    Average,
    /// First occupied rank, with gaps after ties.
    Minimum,
    /// Last occupied rank.
    Maximum,
    /// Consecutive ranks for distinct values, with no gaps.
    Dense,
    /// Different ranks in the original order of occurrence.
    Ordinal,
}

// For ties, including opposite signs of zero, preserve the original
// order even with an unstable sort.
fn indices(xs: &[Float]) -> Vec<usize> {
    let mut entries: Vec<_> = xs
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let key = if x.is_zero() {
                1 << 63
            } else {
                Entry::new(x).key
            };
            (key, i)
        })
        .collect();
    entries.sort_unstable_by(|&(ka, i), &(kb, j)| {
        ka.cmp(&kb)
            .then_with(|| xs[i].partial_cmp(&xs[j]).unwrap())
            .then(i.cmp(&j))
    });
    entries.into_iter().map(|(_, i)| i).collect()
}

fn ties(xs: &[Float], order: &[usize], mut visit: impl FnMut(usize, usize)) {
    let mut start = 0;
    while start < xs.len() {
        let mut end = start + 1;
        while end < xs.len() && xs[order[start]] == xs[order[end]] {
            end += 1;
        }
        visit(start, end);
        start = end;
    }
}

fn twice(xs: &[Float], method: TieMethod) -> Vec<usize> {
    let order = indices(xs);
    let mut result = vec![0; xs.len()];
    let mut level = 0;
    // A slice of Float is short enough for even twice its length
    // to fit in usize. The doubled average is (start+1) + end.
    ties(xs, &order, |start, end| {
        level += 1;
        for j in start..end {
            result[order[j]] = match method {
                TieMethod::Average => start + 1 + end,
                TieMethod::Minimum => 2 * (start + 1),
                TieMethod::Maximum => 2 * end,
                TieMethod::Dense => 2 * level,
                TieMethod::Ordinal => 2 * (j + 1),
            };
        }
    });
    result
}

/// One-based ranks in the input order. Equal values include both
/// signs of zero. The sample must be nonempty and finite.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, stats::{rank_data, TieMethod}};
/// let f = |x| Float::from_f64(x, 64, Nearest);
/// let xs = [8., 1., 8., 5.].map(f);
/// assert_eq!(rank_data(&xs, TieMethod::Average, 64)?, [3.5, 1., 3.5, 2.].map(f));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn rank_data(xs: &[Float], method: TieMethod, p: u64) -> Result<Vec<Float>> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    working(p, xs)?;
    Ok(twice(xs, method)
        .into_iter()
        .map(|r| Float::from_int_exp(&Int::from(r), -1, p, Nearest))
        .collect())
}

fn paired(xs: &[Float], ys: &[Float], p: u64) -> Result<()> {
    if xs.len() < 2 || xs.len() != ys.len() {
        return Err(Error::Domain);
    }
    working(p, xs.iter().chain(ys))?;
    Ok(())
}

// Correctly rounded cross / sqrt(xx * yy). The counts are exact and
// Cauchy-Schwarz bounds the result, including perfect correlation.
fn normalize(cross: i128, xx: u128, yy: u128, p: u64) -> Result<Float> {
    if xx == 0 || yy == 0 {
        return Err(Error::Domain);
    }
    let numerator = Int::from(cross).square();
    let denominator = Int::from_u128(xx).mul(&Int::from_u128(yy));
    let exact = |x: &Int| Float::from_int(x, u64::from(x.bit_len()).max(1), Nearest);
    let magnitude = exact(&numerator).checked_sqrt_ratio(&exact(&denominator), p, Nearest)?;
    Ok(if cross < 0 { -magnitude } else { magnitude })
}

/// Spearman's rank correlation with average ranks for ties. Uses
/// exact centered ranks and rounds once to nearest even. Requires
/// two nonconstant samples of equal length and at least two pairs.
/// Returns [`Error::Overflow`] if a sum of products exceeds i128.
pub fn spearman_correlation(xs: &[Float], ys: &[Float], p: u64) -> Result<Float> {
    paired(xs, ys, p)?;
    let center = xs.len() as i128 + 1;
    let x = twice(xs, TieMethod::Average);
    let y = twice(ys, TieMethod::Average);
    let (mut xx, mut xy, mut yy) = (0i128, 0i128, 0i128);
    for (a, b) in x.into_iter().zip(y) {
        let a = a as i128 - center;
        let b = b as i128 - center;
        xx = xx.checked_add(a * a).ok_or(Error::Overflow)?;
        yy = yy.checked_add(b * b).ok_or(Error::Overflow)?;
        xy = xy.checked_add(a * b).ok_or(Error::Overflow)?;
    }
    normalize(xy, xx as u128, yy as u128, p)
}

/// Exact counts of unordered pairs of observations for rank association.
/// Each pair belongs to exactly one of the five categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KendallCounts {
    concordant: u128,
    discordant: u128,
    tied_x: u128,
    tied_y: u128,
    tied_both: u128,
}

impl KendallCounts {
    /// Both columns increase or both decrease.
    pub fn concordant(&self) -> u128 {
        self.concordant
    }
    /// The columns move in opposite directions.
    pub fn discordant(&self) -> u128 {
        self.discordant
    }
    /// Pairs tied only on the first variable.
    pub fn tied_x(&self) -> u128 {
        self.tied_x
    }
    /// Pairs tied only on the second variable.
    pub fn tied_y(&self) -> u128 {
        self.tied_y
    }
    /// Pairs equal in both variables.
    pub fn tied_both(&self) -> u128 {
        self.tied_both
    }

    fn difference(&self) -> i128 {
        self.concordant as i128 - self.discordant as i128
    }

    /// Kendall's tau-a, dividing by all pairs including ties.
    pub fn tau_a(&self, p: u64) -> Result<Float> {
        let total = self.concordant + self.discordant + self.tied_x + self.tied_y + self.tied_both;
        self.divide(total, p)
    }

    /// Kendall's tau-b with a separate tie correction for each variable.
    /// Undefined when either variable is constant.
    pub fn tau_b(&self, p: u64) -> Result<Float> {
        working(p, [])?;
        let both = self.concordant + self.discordant;
        normalize(self.difference(), both + self.tied_x, both + self.tied_y, p)
    }

    /// Goodman–Kruskal gamma, excluding all tied pairs. Returns
    /// [`Error::Domain`] if there are no pairs free of ties.
    pub fn gamma(&self, p: u64) -> Result<Float> {
        self.divide(self.concordant + self.discordant, p)
    }

    fn divide(&self, n: u128, p: u64) -> Result<Float> {
        working(p, [])?;
        if n == 0 {
            return Err(Error::Domain);
        }
        let a = Float::from_int(&Int::from(self.difference()), 128, Nearest);
        let b = Float::from_int(&Int::from_u128(n), 128, Nearest);
        a.checked_div(&b, p, Nearest)
    }
}

fn pairs(n: usize) -> u128 {
    (n as u128) * ((n - 1) as u128) / 2
}

// A Fenwick tree over the dense ranks in y. Nodes store counts of
// observations, bounded by the length of the sample.
fn prefix(tree: &[usize], mut i: usize) -> usize {
    let mut count = 0;
    while i > 0 {
        count += tree[i];
        i &= i - 1;
    }
    count
}

/// Classifies every pair in O(n log n) time and O(n) storage, including
/// ties within and across variables. Requires equal sample sizes and at
/// least two observations in each sample.
pub fn kendall_counts(xs: &[Float], ys: &[Float]) -> Result<KendallCounts> {
    paired(xs, ys, 1)?;
    let order = indices(xs);
    let mut ranks = indices(ys);
    let mut group = 0;
    let mut y_ties = 0;
    let mut levels = vec![0; xs.len()];
    ties(ys, &ranks, |start, end| {
        group += 1;
        y_ties += pairs(end - start);
        for &i in &ranks[start..end] {
            levels[i] = group;
        }
    });
    ranks.clear();
    ranks.resize(group + 1, 0);
    let mut counts = KendallCounts {
        concordant: 0,
        discordant: 0,
        tied_x: 0,
        tied_y: 0,
        tied_both: 0,
    };
    ties(xs, &order, |start, end| {
        counts.tied_x += pairs(end - start);
        // Count against strictly smaller x only. Insert all points in
        // this tied block after each query has seen the same prefix.
        for &i in &order[start..end] {
            let y = levels[i];
            let less = prefix(&ranks, y - 1);
            let through = prefix(&ranks, y);
            counts.concordant += less as u128;
            counts.discordant += (start - through) as u128;
            counts.tied_y += (through - less) as u128;
        }
        for &i in &order[start..end] {
            let mut j = levels[i];
            while j <= group {
                ranks[j] += 1;
                j += j & j.wrapping_neg();
            }
        }
    });
    counts.tied_both = y_ties - counts.tied_y;
    counts.tied_x -= counts.tied_both;
    Ok(counts)
}

/// Kendall's tau-b rank correlation. To reuse the same count for
/// tau-a or Goodman–Kruskal gamma, call [`kendall_counts`] once.
pub fn kendall_tau_b(xs: &[Float], ys: &[Float], p: u64) -> Result<Float> {
    working(p, [])?;
    kendall_counts(xs, ys)?.tau_b(p)
}
