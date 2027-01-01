//! Reusable aligned keys and values for attention inference.
use super::*;

/// Aligned keys and values for repeated queries. The plan owns
/// the exact binary data. Output precision and rounding may vary per call.
///
/// ```
/// use puremp::{AttentionPlan, Float, Matrix, RoundingMode::Nearest};
/// let f = |x| Float::from_f64(x, 53, Nearest);
/// let keys = Matrix::filled(f(1.), 3, 1);
/// let values = Matrix::new(3, 1, [2.,4.,8.].map(f).to_vec());
/// let plan = AttentionPlan::new(&keys, &values)?;
/// let q = Matrix::filled(f(0.), 2, 1);
/// let y = plan.apply_window(&q, 1, 2, 53, Nearest)?;
/// assert_eq!(y.as_slice(), [f(3.), f(6.)]);
/// # Ok::<(),puremp::Error>(())
/// ```
#[derive(Clone)]
pub struct AttentionPlan {
    pub(super) keys: Aligned,
    pub(super) values: Aligned,
    key_bits: Footprint,
    value_bits: Footprint,
}

impl AttentionPlan {
    /// Align finite nonempty key and value matrices with equal row
    /// counts. Uses the same alignment limits as
    /// [`Matrix::checked_scaled_dot_product_attention`].
    pub fn new(keys: &M, values: &M) -> Result<Self> {
        if keys.rows() == 0
            || keys.cols() == 0
            || values.rows() != keys.rows()
            || values.cols() == 0
        {
            return Err(Error::Domain);
        }
        Ok(Self::from_aligned(
            Aligned::new(keys)?,
            Aligned::new(values)?,
        ))
    }

    fn from_aligned(keys: Aligned, values: Aligned) -> Self {
        Self {
            key_bits: Footprint::of(&keys.data),
            value_bits: Footprint::of(&values.data),
            keys,
            values,
        }
    }

    pub(super) fn key_scale(&self, dk: &M) -> Result<(i128, u64)> {
        self.key_bits.scale_with(&self.keys, dk)
    }

    /// Append key/value rows for incremental decoding. Widths must match
    /// the plan. On error the previous rows and length remain unchanged.
    /// A matching pair of empty matrices is a no-op.
    ///
    /// Existing rows need shifting only when a new entry has a lower
    /// occupied bit. For a common scale, appending costs amortized time
    /// proportional to the new data. Use the previous [`Self::key_count`]
    /// as the causal offset for queries in the appended chunk.
    pub fn append(&mut self, keys: &M, values: &M) -> Result<()> {
        if keys.cols() != self.key_width()
            || values.cols() != self.value_width()
            || keys.rows() != values.rows()
        {
            return Err(Error::Domain);
        }
        if keys.rows() == 0 {
            return Ok(());
        }
        let k = Extension::prepare(&mut self.keys, self.key_bits, keys)?;
        let v = Extension::prepare(&mut self.values, self.value_bits, values)?;
        self.key_bits = k.commit(&mut self.keys);
        self.value_bits = v.commit(&mut self.values);
        Ok(())
    }

    /// Return an independent copy with additional rows. Prefer [`Self::append`]
    /// when there is no need to keep the original prefix.
    pub fn extended(&self, keys: &M, values: &M) -> Result<Self> {
        let mut plan = self.clone();
        plan.append(keys, values)?;
        Ok(plan)
    }

    /// Copy a nonempty contiguous range of cached rows. The returned
    /// plan uses zero-based positions and the tightest exact scale of the
    /// selected entries. Useful for retaining a recent context window.
    pub fn slice(&self, start: usize, count: usize) -> Result<Self> {
        let end = start.checked_add(count).ok_or(Error::Overflow)?;
        if count == 0 || end > self.key_count() {
            return Err(Error::Domain);
        }
        let range = |a: &Aligned| {
            let xs = &a.data[start * a.cols..end * a.cols];
            let low = xs
                .iter()
                .filter(|x| !x.is_zero())
                .map(Int::trailing_zeros)
                .min();
            let exponent = low.map_or(0, |b| a.exponent + i128::from(b));
            let data = match low {
                Some(b) if b > 0 => xs.iter().map(|x| x.div_2k_trunc(u64::from(b))).collect(),
                _ => xs.to_vec(),
            };
            Aligned {
                cols: a.cols,
                exponent,
                data,
            }
        };
        Ok(Self::from_aligned(range(&self.keys), range(&self.values)))
    }

    /// Number of keys, also the number of value rows.
    pub fn key_count(&self) -> usize {
        self.keys.data.len() / self.keys.cols
    }
    /// Required number of columns in a query.
    pub fn key_width(&self) -> usize {
        self.keys.cols
    }
    /// Number of output columns per query.
    pub fn value_width(&self) -> usize {
        self.values.cols
    }

    /// Apply attention without materializing or pre-rounding probabilities.
    pub fn apply(&self, q: &M, mask: AttentionMask<'_>, p: u64, m: RoundingMode) -> Result<M> {
        validate_queries(q, self.key_count(), self.key_width(), mask, p)?;
        prepared::<false>(
            q,
            &self.keys,
            Some(&self.values),
            Visibility::masked(mask),
            p,
            m,
        )
    }

    /// Return the query-by-key matrix of probabilities.
    pub fn weights(&self, q: &M, mask: AttentionMask<'_>, p: u64, m: RoundingMode) -> Result<M> {
        validate_queries(q, self.key_count(), self.key_width(), mask, p)?;
        prepared::<false>(q, &self.keys, None, Visibility::masked(mask), p, m)
    }

    /// Attend to a causal window without building a Boolean mask.
    /// Query i sees the existing keys with i + offset − width < j ≤ i + offset.
    /// A zero width or any row with no visible keys gives [`Error::Domain`].
    /// The exclusive end offset + query count must fit in `usize`.
    pub fn apply_window(
        &self,
        q: &M,
        offset: usize,
        width: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        self.window::<false>(q, Some(&self.values), offset, width, p, m)
    }

    /// Probabilities for the same causal window as [`Self::apply_window`].
    /// Each row has `min(width, key_count)` entries, starting with the
    /// oldest visible key and padded on the right with zeros. Column j
    /// in row i refers to key `(offset + i + 1).saturating_sub(width) + j`
    /// when that key exists and is visible.
    pub fn weights_window(
        &self,
        q: &M,
        offset: usize,
        width: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        self.window::<false>(q, None, offset, width, p, m)
    }

    /// Evaluate [`Self::apply_window`] on independent query rows in parallel.
    #[cfg(feature = "parallel")]
    pub fn apply_window_parallel(
        &self,
        q: &M,
        offset: usize,
        width: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        self.window::<true>(q, Some(&self.values), offset, width, p, m)
    }

    /// Evaluate [`Self::weights_window`] on independent query rows in parallel.
    #[cfg(feature = "parallel")]
    pub fn weights_window_parallel(
        &self,
        q: &M,
        offset: usize,
        width: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        self.window::<true>(q, None, offset, width, p, m)
    }

    fn window<const PAR: bool>(
        &self,
        q: &M,
        v: Option<&Aligned>,
        offset: usize,
        width: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        let visibility = Visibility::window(q.rows(), offset, width)?;
        validate_queries(q, self.key_count(), self.key_width(), visibility.mask, p)?;
        prepared::<PAR>(q, &self.keys, v, visibility, p, m)
    }

    /// Evaluate independent query rows using the configured workers.
    #[cfg(feature = "parallel")]
    pub fn apply_parallel(
        &self,
        q: &M,
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        validate_queries(q, self.key_count(), self.key_width(), mask, p)?;
        prepared::<true>(
            q,
            &self.keys,
            Some(&self.values),
            Visibility::masked(mask),
            p,
            m,
        )
    }

    /// Evaluate independent probability rows using the configured workers.
    #[cfg(feature = "parallel")]
    pub fn weights_parallel(
        &self,
        q: &M,
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        validate_queries(q, self.key_count(), self.key_width(), mask, p)?;
        prepared::<true>(q, &self.keys, None, Visibility::masked(mask), p, m)
    }
}

// The alignment budgets count significant bits after shifting each
// nonzero integer to the common scale. Keep enough information to
// check a change in scale without scanning a long prefix.
#[derive(Clone, Copy, Default)]
struct Footprint {
    nonzero: u64,
    bits: u64,
    widest: u64,
}

impl Footprint {
    fn of(xs: &[Int]) -> Self {
        let mut size = Self::default();
        for x in xs {
            let bits = u64::from(x.bit_len());
            size.nonzero += u64::from(bits != 0);
            size.bits += bits;
            size.widest = size.widest.max(bits);
        }
        size
    }

    fn scale_with(self, old: &Aligned, new: &M) -> Result<(i128, u64)> {
        let e = (self.nonzero > 0).then_some(old.exponent);
        let scale = scale(new.as_slice(), e)?;
        let shift = e.unwrap_or(scale) - scale;
        if i128::from(self.widest) + shift > super::super::normalization::MAX_BITS
            || i128::from(self.bits) + i128::from(self.nonzero) * shift > 1 << 29
        {
            return Err(Error::ResourceLimit);
        }
        Ok((scale, shift as u64))
    }
}

struct Extension {
    rows: Vec<Int>,
    exponent: i128,
    shift: u64,
    size: Footprint,
}

impl Extension {
    fn prepare(old: &mut Aligned, size: Footprint, new: &M) -> Result<Self> {
        let (exponent, shift) = size.scale_with(old, new)?;
        let rows = align(new.as_slice(), exponent)?;
        let chunk = Footprint::of(&rows);
        let bits = size.bits + size.nonzero * shift + chunk.bits;
        if bits > 1 << 29 {
            return Err(Error::ResourceLimit);
        }
        let size = Footprint {
            nonzero: size.nonzero + chunk.nonzero,
            bits,
            widest: (size.widest + shift).max(chunk.widest),
        };
        old.data
            .try_reserve(rows.len())
            .map_err(|_| Error::ResourceLimit)?;
        Ok(Self {
            rows,
            exponent,
            shift,
            size,
        })
    }

    fn commit(self, old: &mut Aligned) -> Footprint {
        if self.shift > 0 {
            for x in old.data.iter_mut().filter(|x| !x.is_zero()) {
                *x = x.mul_2k(self.shift);
            }
        }
        old.exponent = self.exponent;
        old.data.extend(self.rows);
        self.size
    }
}
