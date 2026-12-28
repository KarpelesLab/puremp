//! Mergeable moments for streams and partitions. Pairwise updates use
//! centered sums of products, avoiding the subtraction of raw moments.
use super::*;

fn count(n: u64, w: u64) -> Float {
    Float::from_int(&Int::from(n), w, Nearest)
}

// Error-free summation of two values already at precision w.
fn add_pair(x: &Float, y: &Float, w: u64) -> (Float, Float) {
    let hi = x.add(y, w, Nearest);
    let lo = if x.cmp_abs(y).is_some_and(|v| v.is_ge()) {
        (x - &hi) + y
    } else {
        (y - &hi) + x
    };
    (hi, lo)
}

/// Streaming mean, extremes, variance and standard deviation.
/// Keeps a compensated sum and a centered sum of squares. Storage is
/// independent of the stream length. All partitions must have the same
/// requested output precision. Rounding can make merge orders differ.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, stats::StreamingStats};
/// let f = |x| Float::from_f64(x, 80, Nearest);
/// let mut a = StreamingStats::new(80)?;
/// let mut b = StreamingStats::new(80)?;
/// a.push(&f(2.))?;
/// b.push(&f(6.))?;
/// a.merge(&b)?;
/// assert_eq!(a.mean()?, f(4.));
/// assert_eq!(a.variance()?, f(4.));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct StreamingStats {
    p: u64,
    n: u64,
    total: Float,
    correction: Float,
    m2: Float,
    min: Option<Float>,
    max: Option<Float>,
}

impl StreamingStats {
    /// Starts an empty stream at a positive output precision.
    pub fn new(precision: u64) -> Result<Self> {
        let w = working(precision, [])?.max(96);
        Ok(Self {
            p: precision,
            n: 0,
            total: Float::zero(w),
            correction: Float::zero(w),
            m2: Float::zero(w),
            min: None,
            max: None,
        })
    }
    /// Requested output precision in bits.
    pub fn precision(&self) -> u64 {
        self.p
    }
    /// Number of observations.
    pub fn count(&self) -> u64 {
        self.n
    }
    /// Minimum original observation, if any.
    pub fn min(&self) -> Option<&Float> {
        self.min.as_ref()
    }
    /// Maximum original observation, if any.
    pub fn max(&self) -> Option<&Float> {
        self.max.as_ref()
    }

    fn single(p: u64, x: &Float) -> Result<Self> {
        let w = working(p, [x])?.max(96);
        Ok(Self {
            p,
            n: 1,
            total: x.round(w, Nearest),
            correction: Float::zero(w),
            m2: Float::zero(w),
            min: Some(x.clone()),
            max: Some(x.clone()),
        })
    }

    /// Adds a finite value. Leaves the accumulator unchanged on error.
    pub fn push(&mut self, x: &Float) -> Result<()> {
        self.merge(&Self::single(self.p, x)?)
    }

    /// Merges an independent partition of the same precision. Returns
    /// [`Error::Overflow`] if the combined count exceeds u64.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.p != other.p {
            return Err(Error::Domain);
        }
        if other.n == 0 {
            return Ok(());
        }
        if self.n == 0 {
            *self = other.clone();
            return Ok(());
        }
        let w = self.total.precision().max(other.total.precision());
        let n = self.n.checked_add(other.n).ok_or(Error::Overflow)?;
        let delta = other.mu(w)? - self.mu(w)?;
        let weight = count(self.n, w) * count(other.n, w) / count(n, w);
        let term = &delta * &delta * weight;
        let m2 = Float::checked_sum(&[self.m2.clone(), other.m2.clone(), term], w, Nearest)?;
        let (total, e) = add_pair(
            &self.total.round(w, Nearest),
            &other.total.round(w, Nearest),
            w,
        );
        let low = Float::checked_sum(
            &[e, self.correction.clone(), other.correction.clone()],
            w,
            Nearest,
        )?;
        (self.total, self.correction) = add_pair(&total, &low, w);
        self.n = n;
        self.m2 = m2;
        if other.min < self.min {
            self.min = other.min.clone();
        }
        if other.max > self.max {
            self.max = other.max.clone();
        }
        Ok(())
    }

    fn mu(&self, w: u64) -> Result<Float> {
        if self.n == 0 {
            return Err(Error::Domain);
        }
        let s = self.total.add(&self.correction, w, Nearest);
        s.checked_div(&count(self.n, w), w, Nearest)
    }

    /// Mean of a nonempty stream.
    pub fn mean(&self) -> Result<Float> {
        self.mu(self.total.precision())?
            .checked_round(self.p, Nearest)
    }
    fn moment(&self, sample: bool, p: u64) -> Result<Float> {
        if self.n <= u64::from(sample) {
            return Err(Error::Domain);
        }
        self.m2
            .checked_div(&count(self.n - u64::from(sample), 64), p, Nearest)
    }
    /// Population variance.
    pub fn variance(&self) -> Result<Float> {
        self.moment(false, self.p)
    }
    /// Variance with Bessel's correction. Requires at least two values.
    pub fn sample_variance(&self) -> Result<Float> {
        self.moment(true, self.p)
    }
    /// Population standard deviation.
    pub fn std_dev(&self) -> Result<Float> {
        self.moment(false, self.total.precision())?
            .checked_sqrt(self.p, Nearest)
    }
    /// Sample standard deviation. Requires at least two values.
    pub fn sample_std_dev(&self) -> Result<Float> {
        self.moment(true, self.total.precision())?
            .checked_sqrt(self.p, Nearest)
    }
}

/// Streaming moments of paired observations, including the centered
/// sum of cross products. See [`StreamingStats`] for merge semantics.
#[derive(Clone, Debug)]
pub struct StreamingCovariance {
    x: StreamingStats,
    y: StreamingStats,
    xy: Float,
}

impl StreamingCovariance {
    /// Starts an empty stream of pairs at a positive output precision.
    pub fn new(precision: u64) -> Result<Self> {
        let x = StreamingStats::new(precision)?;
        Ok(Self {
            xy: Float::zero(x.total.precision()),
            y: x.clone(),
            x,
        })
    }
    /// Number of pairs.
    pub fn count(&self) -> u64 {
        self.x.n
    }
    /// Marginal moments for the first variable.
    pub fn x(&self) -> &StreamingStats {
        &self.x
    }
    /// Marginal moments for the second variable.
    pub fn y(&self) -> &StreamingStats {
        &self.y
    }
    /// Adds a finite pair. On error neither marginal changes.
    pub fn push(&mut self, x: &Float, y: &Float) -> Result<()> {
        let p = self.x.p;
        self.merge(&Self {
            x: StreamingStats::single(p, x)?,
            y: StreamingStats::single(p, y)?,
            xy: Float::zero(1),
        })
    }

    /// Merges two streams of equal output precision.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.x.p != other.x.p {
            return Err(Error::Domain);
        }
        if other.count() == 0 {
            return Ok(());
        }
        if self.count() == 0 {
            *self = other.clone();
            return Ok(());
        }
        let mut x = self.x.clone();
        let mut y = self.y.clone();
        x.merge(&other.x)?;
        y.merge(&other.y)?;
        let w = x.total.precision().max(y.total.precision());
        let weight = count(self.count(), w) * count(other.count(), w) / count(x.n, w);
        let term = (other.x.mu(w)? - self.x.mu(w)?) * (other.y.mu(w)? - self.y.mu(w)?) * weight;
        self.xy = Float::checked_sum(&[self.xy.clone(), other.xy.clone(), term], w, Nearest)?;
        (self.x, self.y) = (x, y);
        Ok(())
    }
    fn cov(&self, sample: bool) -> Result<Float> {
        if self.count() <= u64::from(sample) {
            return Err(Error::Domain);
        }
        self.xy.checked_div(
            &count(self.count() - u64::from(sample), 64),
            self.x.p,
            Nearest,
        )
    }
    /// Population covariance.
    pub fn covariance(&self) -> Result<Float> {
        self.cov(false)
    }
    /// Covariance with denominator n−1.
    pub fn sample_covariance(&self) -> Result<Float> {
        self.cov(true)
    }
    /// Pearson correlation. Both variables must vary.
    pub fn correlation(&self) -> Result<Float> {
        if self.x.m2.is_zero() || self.y.m2.is_zero() {
            return Err(Error::Domain);
        }
        let w = self.xy.precision();
        let denominator = self
            .x
            .m2
            .mul(&self.y.m2, w, Nearest)
            .checked_sqrt(w, Nearest)?;
        let r = self.xy.checked_div(&denominator, self.x.p, Nearest)?;
        let one = num(1, self.x.p);
        if r.abs() > one {
            Ok(if r.is_sign_negative() { -one } else { one })
        } else {
            Ok(r)
        }
    }
}
