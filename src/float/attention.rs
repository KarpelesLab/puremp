//! Correctly rounded scaled dot-product attention.
use super::{
    Float, RoundingMode,
    normalization::{align, dot, exact, ratio, scale},
    reduce::BoundsSum,
    stable::{refine_batch, round_interval, shifted_exp},
};
use crate::{Error, Int, Matrix, Result, special::bounds::Bounds as B};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::vec::Vec;

type M = Matrix<Float>;

mod derivatives;
mod plan;
pub use plan::AttentionPlan;

/// Which keys participate in each row of scaled dot-product attention.
/// At least one key must be visible to each query.
#[derive(Clone, Copy, Debug)]
pub enum AttentionMask<'a> {
    /// All query/key pairs.
    Full,
    /// Query i sees keys j ≤ i + offset. Use zero for ordinary causal
    /// attention, or the prefix length when reusing cached keys.
    Causal {
        /// Number of preceding key positions.
        offset: usize,
    },
    /// One Boolean per query/key pair, with true meaning visible.
    Explicit(&'a Matrix<bool>),
}

impl AttentionMask<'_> {
    fn visible(self, i: usize, j: usize) -> bool {
        match self {
            Self::Full => true,
            Self::Causal { offset } => j <= i.saturating_add(offset),
            Self::Explicit(mask) => *mask.get(i, j),
        }
    }
}

#[derive(Clone)]
struct Aligned {
    data: Vec<Int>,
    cols: usize,
    exponent: i128,
}

impl Aligned {
    fn new(a: &M) -> Result<Self> {
        let exponent = scale(a.as_slice(), None)?;
        Ok(Self {
            data: align(a.as_slice(), exponent)?,
            cols: a.cols(),
            exponent,
        })
    }

    fn row(&self, i: usize) -> &[Int] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
}

// Equal dot products share an exponential. Summing the associated
// values exactly also detects cancellation within a group.
struct Group<'a> {
    start: usize,
    members: &'a [(usize, Int)],
    weight: B,
}

impl Group<'_> {
    fn count(&self) -> u64 {
        self.members.len() as u64
    }

    fn delta(&self, v: &Aligned, col: usize, r: u64, base: &Int) -> Int {
        if r == 1
            && let [(j, _)] = self.members
        {
            return v.row(*j)[col].sub(base);
        }
        self.sum(v, col).mul_u64(r).sub(&base.mul_u64(self.count()))
    }

    fn sum(&self, v: &Aligned, col: usize) -> Int {
        // A slice contains fewer than 2^63 entries. If every value
        // fits a signed word then every partial sum fits i128.
        let mut small = 0i128;
        for (j, (i, _)) in self.members.iter().enumerate() {
            if let Some(x) = v.row(*i)[col].to_i64() {
                small += i128::from(x);
            } else {
                let mut s = Int::from_i128(small);
                for (i, _) in &self.members[j..] {
                    s += &v.row(*i)[col];
                }
                return s;
            }
        }
        Int::from_i128(small)
    }
}

struct Distribution<'a> {
    groups: Vec<Group<'a>>,
    total: B,
    w: u64,
}

impl<'a> Distribution<'a> {
    fn new(scores: &'a [(usize, Int)], d: usize, exponent: i128, w: u64) -> Result<Self> {
        let mut groups = Vec::new();
        let mut sum = BoundsSum::default();
        let dimension = exact(&Int::from(d));
        let max = &scores[0].1;
        let zero = Float::zero(1);
        let mut start = 0;
        for members in scores.chunk_by(|a, b| a.1 == b.1) {
            let gap = members[0].1.sub(max);
            let weight = if gap.is_zero() {
                B::integer(1, w)
            } else {
                // The dot-product difference is exact before division
                // by √d. When d is a square power of two this is a shift.
                let x = if d.is_power_of_two() && d.trailing_zeros().is_multiple_of(2) {
                    let x =
                        exact(&gap).checked_ldexp(exponent - i128::from(d.trailing_zeros() / 2))?;
                    B::at(|r| x.checked_round(w, r))?
                } else {
                    B::at(|r| ratio(&gap, &dimension, exponent, w, r))?
                };
                if x.lo == x.hi {
                    shifted_exp(&x.lo, &zero, w)?
                } else {
                    x.exp()?
                }
            };
            let group = Group {
                start,
                members,
                weight,
            };
            start += members.len();
            if group.count() == 1 {
                sum.push(&group.weight)?;
            } else {
                sum.push_scaled(&group.weight, &Int::from(group.count()))?;
            }
            groups.push(group);
        }
        Ok(Self {
            groups,
            total: sum.finish(w)?,
            w,
        })
    }

    fn weights(
        &self,
        n: usize,
        first: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<Vec<Float>>> {
        let r = B::integer(self.groups[0].count(), self.w);
        if self.groups.len() == 1 && self.groups[0].members.len() == n {
            let prob = Float::from_int(&Int::ONE, 1, m).checked_div(&r.lo, p, m)?;
            return Ok(Some(alloc::vec![prob; n]));
        }
        let mut row = Float::zeros(n, p);
        for group in &self.groups {
            let b = group.weight.div(&self.total)?;
            // With another group present, even a maximum has weight < 1/r.
            let strict = self.groups.len() > 1
                && b.hi.checked_mul(&r.hi, self.w + 64, Up)? == Float::from_f64(1., 1, Up);
            let Some(prob) = round_interval(&b, p, m, false, strict)? else {
                return Ok(None);
            };
            for (i, _) in group.members {
                row[*i - first] = prob.clone();
            }
        }
        Ok(Some(row))
    }

    fn apply(&self, v: &Aligned, p: u64, m: RoundingMode) -> Result<Option<Vec<Float>>> {
        let mut row = Vec::with_capacity(v.cols);
        let top = &self.groups[0];
        let r = B::integer(top.count(), self.w);
        // With one score group the answer is an exact arithmetic
        // mean. Divide the exact sum directly, rounding only once.
        if self.groups.len() == 1 {
            let shift = top
                .count()
                .is_power_of_two()
                .then(|| i128::from(top.count().ilog2()));
            for col in 0..v.cols {
                let b = top.sum(v, col);
                let mut value = if shift.is_some() {
                    Float::from_int(&b, p, m)
                } else {
                    exact(&b).checked_div(&r.lo, p, m)?
                };
                value.checked_ldexp_assign(v.exponent - shift.unwrap_or(0))?;
                row.push(value);
            }
            return Ok(Some(row));
        }
        let zero = Float::zero(1);
        for col in 0..v.cols {
            // Subtract the leading group's exact mean b/r. The answer
            // is (b + Σ w_g (r b_g − n_g b) / Σ n_g w_g) / r.
            // This retains the sign of an arbitrarily small correction.
            let b = top.sum(v, col);
            let mut correction = BoundsSum::default();
            for group in &self.groups[1..] {
                let delta = group.delta(v, col, top.count(), &b);
                correction.push_scaled(&group.weight, &delta)?;
            }
            let c = correction.finish(self.w)?.div(&self.total)?;
            let base = exact(&b);
            let value = c.add(&B::point(&base)).div(&r)?;
            if value.lo.is_zero() && value.hi.is_zero() {
                row.push(Float::zero(p));
                continue;
            }
            let at_base = |x: &Float| -> Result<bool> {
                Ok(x.checked_mul(&r.lo, self.w + 64, Down)? == base)
            };
            let open_lo = c.lo > zero && at_base(&value.lo)?;
            let open_hi = c.hi < zero && at_base(&value.hi)?;
            let Some(y) = round_interval(&value, p, m, open_lo, open_hi)? else {
                return Ok(None);
            };
            row.push(y.checked_ldexp(v.exponent)?);
        }
        Ok(Some(row))
    }
}

fn validate(
    queries: &M,
    keys: &M,
    values: Option<&M>,
    mask: AttentionMask<'_>,
    p: u64,
) -> Result<()> {
    if values.is_some_and(|v| v.rows() != keys.rows() || v.cols() == 0) {
        return Err(Error::Domain);
    }
    validate_queries(queries, keys.rows(), keys.cols(), mask, p)
}

fn validate_queries(
    queries: &M,
    n: usize,
    d: usize,
    mask: AttentionMask<'_>,
    p: u64,
) -> Result<()> {
    let rows = queries.rows();
    if p == 0
        || d == 0
        || n == 0
        || queries.cols() != d
        || matches!(mask,AttentionMask::Explicit(v) if v.rows()!=rows || v.cols()!=n)
    {
        return Err(Error::Domain);
    }
    if p > (1 << 24) - 48 {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

// The offset plus the number of query rows is checked when
// constructing a window. Ordinary causal masks allow saturation.
#[derive(Clone, Copy)]
struct Visibility<'a> {
    mask: AttentionMask<'a>,
    width: Option<usize>,
}

impl<'a> Visibility<'a> {
    fn masked(mask: AttentionMask<'a>) -> Self {
        Self { mask, width: None }
    }

    fn window(rows: usize, offset: usize, width: usize) -> Result<Self> {
        if width == 0 {
            return Err(Error::Domain);
        }
        offset.checked_add(rows).ok_or(Error::Overflow)?;
        Ok(Self {
            mask: AttentionMask::Causal { offset },
            width: Some(width),
        })
    }

    fn first(self, i: usize) -> usize {
        match (self.mask, self.width) {
            (AttentionMask::Causal { offset }, Some(width)) => {
                (offset + i + 1).saturating_sub(width)
            }
            _ => 0,
        }
    }

    // Parallel work is dominated by the visible scores. Small jobs
    // rarely recover scoped thread startup costs. A reusable pool has
    // a lower crossover, and larger precision makes each pair costlier.
    fn grain(self, n: usize, p: u64) -> usize {
        #[cfg(feature = "parallel")]
        let pairs = if crate::parallel::pooled() {
            64usize
        } else {
            256usize
        };
        #[cfg(not(feature = "parallel"))]
        let pairs = 256usize;
        let width = self.width.unwrap_or(n).min(n);
        pairs.div_ceil(width).div_ceil(p.div_ceil(128) as usize)
    }

    fn visible(self, i: usize, j: usize) -> bool {
        j >= self.first(i) && self.mask.visible(i, j)
    }

    fn scores(self, a: &[Int], k: &Aligned, i: usize) -> Result<Vec<(usize, Int)>> {
        scores_from(a, k, self.mask, i, self.first(i))
    }
}

fn scores_from(
    a: &[Int],
    k: &Aligned,
    mask: AttentionMask<'_>,
    i: usize,
    start: usize,
) -> Result<Vec<(usize, Int)>> {
    let n = k.data.len() / k.cols;
    let stop = match mask {
        AttentionMask::Causal { offset } => n.min(i.saturating_add(offset).saturating_add(1)),
        _ => n,
    };
    let mut scores = Vec::new();
    let mut bits = 0u64;
    let zero_query = a.iter().all(Int::is_zero);
    for j in start..stop {
        if mask.visible(i, j) {
            let s = if zero_query {
                Int::ZERO
            } else {
                dot(a, k.row(j))
            };
            bits += u64::from(s.bit_len());
            if bits > 1 << 29 {
                return Err(Error::ResourceLimit);
            }
            scores.push((j, s));
        }
    }
    if scores.is_empty() {
        return Err(Error::Domain);
    }
    scores.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    Ok(scores)
}

fn attention<const PAR: bool>(
    queries: &M,
    keys: &M,
    values: Option<&M>,
    mask: AttentionMask<'_>,
    p: u64,
    m: RoundingMode,
) -> Result<M> {
    validate(queries, keys, values, mask, p)?;
    let k = Aligned::new(keys)?;
    let v = values.map(Aligned::new).transpose()?;
    prepared::<PAR>(queries, &k, v.as_ref(), Visibility::masked(mask), p, m)
}

fn prepared<const PAR: bool>(
    queries: &M,
    k: &Aligned,
    v: Option<&Aligned>,
    visibility: Visibility<'_>,
    p: u64,
    m: RoundingMode,
) -> Result<M> {
    let (rows, d, n) = (queries.rows(), queries.cols(), k.data.len() / k.cols);
    let cols = v.map_or(visibility.width.unwrap_or(n).min(n), |x| x.cols);
    let mut out = Vec::new();
    out.try_reserve_exact(rows.checked_mul(cols).ok_or(Error::Overflow)?)
        .map_err(|_| Error::ResourceLimit)?;
    collect_rows::<PAR>(rows, cols, out, visibility.grain(n, p), |i| {
        let q = &queries.as_slice()[i * d..(i + 1) * d];
        let e = scale(q, None)?;
        let a = align(q, e)?;
        let first = visibility.first(i);
        let scores = visibility.scores(&a, k, i)?;
        refine_batch(p, |w| {
            let dist = Distribution::new(&scores, d, e + k.exponent, w.max(64))?;
            match v {
                None => dist.weights(cols, first, p, m),
                Some(values) => dist.apply(values, p, m),
            }
        })
    })
}

fn collect_rows<const PAR: bool>(
    rows: usize,
    cols: usize,
    mut out: Vec<Float>,
    _grain: usize,
    row: impl Fn(usize) -> Result<Vec<Float>> + Sync,
) -> Result<M> {
    #[cfg(feature = "parallel")]
    if PAR && crate::parallel::workers(rows, _grain) > 1 {
        for part in crate::parallel::chunks(rows, _grain, |indices| -> Result<Vec<Float>> {
            let mut part = Vec::new();
            for i in indices {
                part.extend(row(i)?);
            }
            Ok(part)
        }) {
            out.extend(part?);
        }
        return Ok(Matrix::new(rows, cols, out));
    }
    for i in 0..rows {
        out.extend(row(i)?);
    }
    Ok(Matrix::new(rows, cols, out))
}

impl Matrix<Float> {
    /// Correctly rounded rows of softmax(Q Kᵀ / √d). Each row of self
    /// and keys has the same positive width d. Masked entries are exact
    /// zeros. See [`Self::checked_scaled_dot_product_attention`] for limits.
    pub fn checked_attention_weights(
        &self,
        keys: &Self,
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        attention::<false>(self, keys, None, mask, p, m)
    }

    /// Correctly rounded scaled dot-product attention, softmax(Q Kᵀ / √d) V.
    /// Queries are the rows of self. Keys have the same positive width d.
    /// Values have one row per key and positive width. Each query must
    /// have a visible key. All inputs must be finite and p positive.
    ///
    /// Dot products and their differences are exact. The algorithm
    /// refines one row at a time without storing the full attention
    /// matrix or rounding probabilities to the output precision.
    /// The alignment limits of [`Float::checked_layer_norm`] apply to
    /// each query and to the key and value matrices separately. The
    /// integer scores per query are limited to 2²⁹ bits in aggregate.
    /// Precision and unresolved rounding limits give [`Error::ResourceLimit`].
    ///
    /// ```
    /// use puremp::{AttentionMask, Float, Matrix, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 80, Nearest);
    /// let q = Matrix::filled(f(1.), 2, 1);
    /// let v = Matrix::new(2, 1, vec![f(2.), f(4.)]);
    /// let y = q.checked_scaled_dot_product_attention(
    ///     &q, &v, AttentionMask::Causal { offset: 0 }, 80, Nearest)?;
    /// assert_eq!(y.as_slice(), [f(2.), f(3.)]);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_scaled_dot_product_attention(
        &self,
        keys: &Self,
        values: &Self,
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        attention::<false>(self, keys, Some(values), mask, p, m)
    }

    /// Parallel [`Self::checked_scaled_dot_product_attention`]. Query rows
    /// are independent and give the same results for every worker count.
    #[cfg(feature = "parallel")]
    pub fn checked_scaled_dot_product_attention_parallel(
        &self,
        keys: &Self,
        values: &Self,
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        attention::<true>(self, keys, Some(values), mask, p, m)
    }
}
