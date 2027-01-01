//! Cross-entropy for soft labels, counts and mixtures.
use super::*;
use crate::float::{
    normalization::{align, exact, scale},
    stable::round_interval,
};

struct Target {
    counts: Vec<Int>,
    total: Int,
}

impl Target {
    fn new(weights: &[Float]) -> Result<Self> {
        let counts = align(weights, scale(weights, None)?)?;
        let mut total = Int::ZERO;
        for y in &counts {
            if y.is_negative() {
                return Err(Error::Domain);
            }
            total += y;
        }
        if total.is_zero() {
            return Err(Error::Domain);
        }
        Ok(Self { counts, total })
    }

    fn gap(&self, xs: &[Float], i: usize, w: u64) -> Result<B> {
        let mut sum = BoundsSum::default();
        for (x, y) in xs.iter().zip(&self.counts) {
            if !y.is_zero() && *x != xs[i] {
                sum.push_scaled(&difference(&xs[i], x, w)?, y)?;
            }
        }
        sum.finish(w)?.div(&B::point(&exact(&self.total)))
    }

    fn gradient(
        &self,
        xs: &[Float],
        mass: &Mass,
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<Vec<Float>>> {
        let r = mass.ties as u64;
        let wr = exact(&self.total.mul_u64(r));
        if mass.ties == xs.len() {
            // All entries are rational. Cancel before the division,
            // including when 1/n itself has no finite binary expansion.
            return self
                .counts
                .iter()
                .map(|y| exact(&self.total.sub(&y.mul_u64(r))).checked_div(&wr, p, m))
                .collect::<Result<_>>()
                .map(Some);
        }
        let w = mass.total.lo.precision();
        let high = &xs[mass.pivot];
        let tail = if mass.ties == 1 {
            mass.tail.clone()
        } else {
            let mut tail = BoundsSum::default();
            for (x, weight) in xs.iter().zip(&mass.weights) {
                if x != high {
                    tail.push(weight)?;
                }
            }
            tail.finish(w)?
        };
        let total = B::point(&exact(&self.total));
        let denom = mass.total.mul(&total)?;
        let mut row = Vec::with_capacity(xs.len());
        for ((x, y), weight) in xs.iter().zip(&self.counts).zip(&mass.weights) {
            let count = B::point(&exact(y));
            let mut g = if x == high {
                // With r maxima and nonmaximal mass t, compute
                // ((W − r y) − t y)/(W (r+t)). If W = r y this
                // keeps the entire negative tail.
                let z = exact(&self.total.sub(&y.mul_u64(r)));
                let mut g = tail.mul(&count)?.neg().add(&B::point(&z)).div(&denom)?;
                // The true value is strictly below 1/r − y/W.
                let cap = z.checked_div(&wr, w, Up)?;
                if g.hi >= cap {
                    g.hi = cap;
                    let Some(v) = round_interval(&g, p, m, false, true)? else {
                        return Ok(None);
                    };
                    row.push(v);
                    continue;
                }
                g
            } else {
                weight
                    .mul(&total)?
                    .sub(&mass.total.mul(&count)?)
                    .div(&denom)?
            };
            // Every finite logit gives a positive probability.
            let floor = count.lo.neg().checked_div(&total.lo, w, Down)?;
            let open = g.lo <= floor;
            if open {
                g.lo = floor;
            }
            let Some(v) = round_interval(&g, p, m, open, false)? else {
                return Ok(None);
            };
            row.push(v);
        }
        Ok(Some(row))
    }
}

impl Float {
    /// Cross-entropy −Σ qᵢ log softmax(x)ᵢ in nats for soft labels,
    /// with qᵢ = weightsᵢ / Σ weights. Normalization is exact, so
    /// integer class counts and arbitrary nonnegative binary weights
    /// are both accepted. At least one weight must be positive.
    /// The alignment limits of [`Self::checked_layer_norm`] apply to
    /// the weights. Logits and weights must be finite and of equal length.
    pub fn checked_softmax_weighted_cross_entropy(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        if xs.len() != weights.len() {
            return Err(Error::Domain);
        }
        let i = maximum(xs)?;
        let y = Target::new(weights)?;
        let p = p.max(1);
        certify(p, |w| {
            loss(
                &y.gap(xs, i, w)?,
                &partition::<false>(xs, i, w)?,
                p,
                m,
                false,
            )
        })
    }

    /// [`Self::checked_softmax_weighted_cross_entropy`] and its
    /// logit gradient softmax(x) − q. Each output is rounded independently.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 80, Nearest);
    /// let logits = [f(0.), f(0.)];
    /// let weights = [f(1.), f(3.)];
    /// let (loss, grad) = Float::checked_softmax_weighted_cross_entropy_with_gradient(
    ///     &logits, &weights, 80, Nearest)?;
    /// assert_eq!(grad, [f(0.25), f(-0.25)]);
    /// assert_eq!(loss, f(2.).checked_ln(80, Nearest)?);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_softmax_weighted_cross_entropy_with_gradient(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>)> {
        if xs.len() != weights.len() {
            return Err(Error::Domain);
        }
        let i = maximum(xs)?;
        let y = Target::new(weights)?;
        let p = p.max(1);
        certify(p, |w| {
            let mass = Mass::new(xs, i, w)?;
            let Some(value) = loss(&y.gap(xs, i, w)?, &mass.log_total(w)?, p, m, false)? else {
                return Ok(None);
            };
            Ok(y.gradient(xs, &mass, p, m)?.map(|g| (value, g)))
        })
    }
}
