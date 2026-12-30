//! Order statistics for finite samples. Compute the rank on the exact
//! dyadic grid of q, independently of the requested output precision.
use super::{Error, Float, Int, Nearest, Result, Vec, num, working};
use crate::RoundingMode;
use core::cmp::Ordering;
mod empirical;
mod ranks;
pub use ranks::{
    KendallCounts, TieMethod, kendall_counts, kendall_tau_b, rank_data, spearman_correlation,
};
mod robust;
pub use empirical::Empirical;

/// Rule for choosing a sample quantile. Except for [`Self::InvertedCdf`],
/// the position is the zero-based index `q (n − 1)` in sorted order.
/// At an integer position all five interpolation rules select that observation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QuantileMethod {
    /// Interpolate linearly between adjacent observations (Hyndman–Fan type 7).
    #[default]
    Linear,
    /// Round the index down.
    Lower,
    /// Round the index up.
    Higher,
    /// Choose the closest index, breaking ties toward the even index.
    Nearest,
    /// Average the adjacent observations at a fractional position.
    Midpoint,
    /// The smallest observation whose empirical CDF is at least `q`
    /// (Hyndman–Fan type 1). At `q = 0` this gives the minimum.
    InvertedCdf,
}

// Give tied signed zeros a deterministic order across selection and sorting.
pub(super) fn compare(a: &Float, b: &Float) -> Ordering {
    a.partial_cmp(b)
        .unwrap()
        .then_with(|| b.is_sign_negative().cmp(&a.is_sign_negative()))
}

// Cache a monotone prefix alongside each reference. The common case
// compares machine words without chasing references through permuted data.
// At either exponent limit all magnitudes beyond it share a key. Collisions
// always go back to the original floats, including differences below bit 48.
#[derive(Clone, Copy)]
struct Entry<'a> {
    value: &'a Float,
    key: u64,
}

impl<'a> Entry<'a> {
    fn new(value: &'a Float) -> Self {
        let magnitude = if let Some(sig) = value.significand() {
            let p = value.precision();
            let biased = value.exponent().unwrap() + p as i64 - 1 + 32768;
            if biased <= 0 {
                1
            } else if biased >= 65535 {
                i64::MAX as u64
            } else {
                let bits = crate::binary::shifted_word(sig.as_limbs(), p.saturating_sub(48));
                let prefix = bits << 48u64.saturating_sub(p);
                ((biased as u64) << 47) | (prefix & ((1 << 47) - 1))
            }
        } else {
            0
        };
        let key = if value.is_sign_negative() {
            i64::MAX as u64 ^ magnitude
        } else {
            magnitude | (1 << 63)
        };
        Self { value, key }
    }
}

#[inline]
fn cmp(a: &Entry, b: &Entry) -> Ordering {
    a.key.cmp(&b.key).then_with(|| compare(a.value, b.value))
}

// Sorted samples include constant columns. Testing the direction first
// makes a random sample reject this path after a few comparisons.
fn ordered<'a>(xs: &'a [Float]) -> Option<impl Fn(usize) -> &'a Float> {
    let reverse = compare(&xs[0], xs.last().unwrap()).is_gt();
    xs.is_sorted_by(|a, b| {
        if reverse {
            compare(a, b).is_ge()
        } else {
            compare(a, b).is_le()
        }
    })
    .then_some(move |i| &xs[if reverse { xs.len() - 1 - i } else { i }])
}

enum Weight {
    Exact,
    Half,
    Fraction(Float),
}

struct Rank {
    lo: usize,
    weight: Weight,
}

impl Rank {
    fn exact(lo: usize) -> Self {
        Self {
            lo,
            weight: Weight::Exact,
        }
    }

    fn median(n: usize) -> Self {
        if n.is_multiple_of(2) {
            Self {
                lo: n / 2 - 1,
                weight: Weight::Half,
            }
        } else {
            Self::exact(n / 2)
        }
    }

    // working() has already checked the exponent and precision of q.
    fn new(n: usize, q: &Float, rule: QuantileMethod) -> Result<Self> {
        if q.is_zero() {
            return Ok(Self::exact(0));
        }
        if q.is_sign_negative() || q > &num(1, 1) {
            return Err(Error::Domain);
        }
        if n == 1 {
            return Ok(Self::exact(0));
        }
        let inverted = rule == QuantileMethod::InvertedCdf;
        let scale = if inverted { n } else { n - 1 };
        let index = q.significand().unwrap().mul_u64(scale as u64);
        let shift = q.exponent().unwrap().unsigned_abs();
        // 0 < q <= 1, so the integer part fits in a sample index.
        let lo = index.shr(shift).to_u64().unwrap() as usize;
        let integral = index.trailing_zeros() >= shift;
        if inverted {
            return Ok(Self::exact(lo - usize::from(integral)));
        }
        if integral || rule == QuantileMethod::Lower {
            return Ok(Self::exact(lo));
        }
        if rule == QuantileMethod::Higher {
            return Ok(Self::exact(lo + 1));
        }
        if rule == QuantileMethod::Midpoint {
            return Ok(Self {
                lo,
                weight: Weight::Half,
            });
        }
        let rest = index.low_bits(shift);
        let width = rest.bit_len();
        let halfway = width == shift && rest.trailing_zeros() == shift - 1;
        if rule == QuantileMethod::Nearest {
            let up = width == shift && (!halfway || lo % 2 == 1);
            return Ok(Self::exact(lo + usize::from(up)));
        }
        let weight = if halfway {
            Weight::Half
        } else {
            Weight::Fraction(Float::from_int_exp(
                &Int::from(rest),
                -(shift as i64),
                width,
                Nearest,
            ))
        };
        Ok(Self { lo, weight })
    }

    fn hi(&self) -> usize {
        self.lo + usize::from(!matches!(self.weight, Weight::Exact))
    }

    fn value<'a>(
        &self,
        at: impl Fn(usize) -> &'a Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        let a = at(self.lo);
        match &self.weight {
            Weight::Exact => a.checked_round(p, mode),
            Weight::Half => a.checked_midpoint(at(self.lo + 1), p, mode),
            Weight::Fraction(t) => a.checked_lerp(at(self.lo + 1), t, p, mode),
        }
    }

    fn select(&self, xs: &[Float], p: u64, mode: RoundingMode) -> Result<Float> {
        if matches!(self.weight, Weight::Exact) && (self.lo == 0 || self.lo == xs.len() - 1) {
            let x = if self.lo == 0 {
                xs.iter().min_by(|a, b| compare(a, b))
            } else {
                xs.iter().max_by(|a, b| compare(a, b))
            };
            return x.unwrap().checked_round(p, mode);
        }
        if let Some(at) = ordered(xs) {
            return self.value(at, p, mode);
        }
        let mut refs: Vec<_> = xs.iter().map(Entry::new).collect();
        if matches!(self.weight, Weight::Exact) {
            return refs
                .select_nth_unstable_by(self.lo, cmp)
                .1
                .value
                .checked_round(p, mode);
        }
        adjacent(&mut refs, self.lo);
        self.value(|i| refs[i].value, p, mode)
    }
}

// After selecting one rank the other is an extremum of a partition.
// Arrange to scan the smaller side.
fn adjacent(xs: &mut [Entry], lo: usize) {
    if lo < xs.len() / 2 {
        let (left, _, _) = xs.select_nth_unstable_by(lo + 1, cmp);
        xs[lo] = left.iter().copied().max_by(cmp).unwrap();
    } else {
        let (_, _, right) = xs.select_nth_unstable_by(lo, cmp);
        xs[lo + 1] = right.iter().copied().min_by(cmp).unwrap();
    }
}

// Each level visits disjoint subarrays. Halving the list of requested
// ranks bounds the recursion depth even for extremely skewed queries.
fn select_many(xs: &mut [Entry], offset: usize, ranks: &[usize]) {
    if ranks.is_empty() {
        return;
    }
    if let [a, b] = ranks
        && *a + 1 == *b
    {
        adjacent(xs, a - offset);
        return;
    }
    let mid = ranks.len() / 2;
    let pivot = ranks[mid];
    let (left, _, right) = xs.select_nth_unstable_by(pivot - offset, cmp);
    select_many(left, offset, &ranks[..mid]);
    select_many(right, pivot + 1, &ranks[mid + 1..]);
}

/// Sample quantile with linear interpolation at zero-based index
/// `q (n − 1)` in sorted order (Hyndman–Fan type 7). Requires `0 ≤ q ≤ 1`.
/// Selects the required ranks in linear time without moving the input.
pub fn quantile(xs: &[Float], q: &Float, precision: u64) -> Result<Float> {
    quantile_with(xs, q, QuantileMethod::Linear, precision)
}

/// Sample quantile with an explicit rank rule and nearest-even rounding.
pub fn quantile_with(
    xs: &[Float],
    q: &Float,
    method: QuantileMethod,
    precision: u64,
) -> Result<Float> {
    checked_quantile(xs, q, method, precision, Nearest)
}

/// Correctly rounded sample quantile. The rule acts on the exact rank
/// before the rounding mode is applied to the result.
pub fn checked_quantile(
    xs: &[Float],
    q: &Float,
    method: QuantileMethod,
    precision: u64,
    mode: RoundingMode,
) -> Result<Float> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    working(precision, xs.iter().chain([q]))?;
    Rank::new(xs.len(), q, method)?.select(xs, precision, mode)
}

/// Linear sample quantiles in the order requested. Repeated probabilities
/// are allowed. An empty query returns an empty vector for valid data.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, stats::quantiles};
/// let f = |v| Float::from_f64(v, 80, Nearest);
/// let xs = [8., 2., 6., 4.].map(f);
/// let qs = [0.75, 0.25, 0.5].map(f);
/// assert_eq!(quantiles(&xs, &qs, 80)?, [6.5, 3.5, 5.].map(f));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn quantiles(xs: &[Float], qs: &[Float], precision: u64) -> Result<Vec<Float>> {
    quantiles_with(xs, qs, QuantileMethod::Linear, precision)
}

/// Batch sample quantiles with a common rank rule and nearest-even rounding.
pub fn quantiles_with(
    xs: &[Float],
    qs: &[Float],
    method: QuantileMethod,
    precision: u64,
) -> Result<Vec<Float>> {
    checked_quantiles(xs, qs, method, precision, Nearest)
}

/// Correctly rounded batch sample quantiles. Shares a scratch array of
/// references, leaving the observations unchanged. After sorting the
/// requested ranks, selection takes O(n log(k + 1)) comparisons for
/// k distinct ranks and n observations.
pub fn checked_quantiles(
    xs: &[Float],
    qs: &[Float],
    method: QuantileMethod,
    precision: u64,
    mode: RoundingMode,
) -> Result<Vec<Float>> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    working(precision, xs.iter().chain(qs))?;
    let requests = qs
        .iter()
        .map(|q| Rank::new(xs.len(), q, method))
        .collect::<Result<Vec<_>>>()?;
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    if let [rank] = requests.as_slice() {
        return Ok(alloc::vec![rank.select(xs, precision, mode)?]);
    }
    if let Some(at) = ordered(xs) {
        return requests
            .iter()
            .map(|r| r.value(&at, precision, mode))
            .collect();
    }
    let mut ranks = Vec::with_capacity(requests.len());
    for r in &requests {
        ranks.push(r.lo);
        if r.hi() != r.lo {
            ranks.push(r.hi());
        }
    }
    ranks.sort_unstable();
    ranks.dedup();
    let mut refs: Vec<_> = xs.iter().map(Entry::new).collect();
    select_many(&mut refs, 0, &ranks);
    requests
        .iter()
        .map(|r| r.value(|i| refs[i].value, precision, mode))
        .collect()
}

/// Median. For even lengths this averages the two central observations.
pub fn median(xs: &[Float], precision: u64) -> Result<Float> {
    if xs.is_empty() {
        return Err(Error::Domain);
    }
    working(precision, xs)?;
    Rank::median(xs.len()).select(xs, precision, Nearest)
}
