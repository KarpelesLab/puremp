//! Reusable aligned keys and values for attention inference.
use super::*;

/// Immutable aligned keys and values for repeated queries. The plan owns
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
pub struct AttentionPlan {
    pub(super) keys: Aligned,
    pub(super) values: Aligned,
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
        Ok(Self {
            keys: Aligned::new(keys)?,
            values: Aligned::new(values)?,
        })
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
