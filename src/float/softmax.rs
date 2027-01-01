//! Categorical probabilities and losses from finite logits.
use super::{Float, RoundingMode, reduce::BoundsSum, stable::refine_batch as certify};
use crate::{Error, Int, Result, special::bounds::Bounds as B};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::vec::Vec;

mod backward;
mod divergence;
mod near;
mod tails;
mod targets;

fn maximum(xs: &[Float]) -> Result<usize> {
    if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
        return Err(Error::Domain);
    }
    Ok((1..xs.len()).fold(0, |j, i| if xs[i] > xs[j] { i } else { j }))
}

fn round(b: &B, p: u64, m: RoundingMode) -> Result<Option<Float>> {
    let a = b.lo.checked_round(p, m)?;
    let z = b.hi.checked_round(p, m)?;
    Ok((a == z).then(|| if a.is_zero() { Float::zero(p) } else { a }))
}

fn difference(a: &Float, b: &Float, w: u64) -> Result<B> {
    B::at(|m| a.checked_sub(b, w, m))
}

fn sum(bs: &[B], w: u64) -> Result<B> {
    let mut sum = BoundsSum::default();
    for b in bs {
        sum.push(b)?;
    }
    sum.finish(w)
}

fn log_tail(tail: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: tail.lo.checked_log1p(w, Down)?,
        hi: tail.hi.checked_log1p(w, Up)?,
    })
}

// A compact index is useful when values repeat across separate runs.
// Keep the direct run traversal for already clustered inputs.
fn levels(xs: &[Float], target: Option<usize>) -> Option<Vec<(&Float, usize)>> {
    if xs.len() < 64
        || [0, (xs.len() - 8) / 2, xs.len() - 8]
            .into_iter()
            .all(|i| xs[i..i + 8].windows(2).filter(|p| p[0] == p[1]).count() >= 5)
    {
        return None;
    }
    super::stable::repeated_terms(xs, target)
}

fn slot(groups: &[(&Float, usize)], x: &Float) -> usize {
    groups
        .binary_search_by(|(v, _)| (*v).partial_cmp(x).unwrap())
        .unwrap()
}

// Scalar losses need no stored weights. Combine adjacent equal logits
// (e.g. padding) and evaluate the entropy moment in the same pass.
fn partition<const ENTROPY: bool>(xs: &[Float], pivot: usize, w: u64) -> Result<B> {
    partition_terms::<ENTROPY>(xs, pivot, w, levels(xs, None).as_deref())
}

fn partition_terms<const ENTROPY: bool>(
    xs: &[Float],
    pivot: usize,
    w: u64,
    levels: Option<&[(&Float, usize)]>,
) -> Result<B> {
    let mut tail = BoundsSum::default();
    let mut moment = BoundsSum::default();
    let mut maxima = 0u64;
    let high = &xs[pivot];
    let mut push = |x: &Float, count: usize| -> Result<()> {
        if x == high {
            maxima += count as u64;
            return Ok(());
        }
        let weight = super::stable::shifted_exp(x, high, w)?;
        let add = |sum: &mut BoundsSum, term: &B| {
            if count == 1 {
                sum.push(term)
            } else {
                sum.push_scaled(term, &Int::from(count))
            }
        };
        add(&mut tail, &weight)?;
        if ENTROPY {
            add(&mut moment, &weight.mul(&difference(high, x, w)?)?)?;
        }
        Ok(())
    };
    if let Some(groups) = levels {
        for &(x, count) in groups {
            push(x, count)?;
        }
    } else {
        for group in xs.chunk_by(|a, b| a == b) {
            push(&group[0], group.len())?;
        }
    }
    if maxima > 1 {
        tail.push(&B::integer(maxima - 1, w.max(64)))?;
    }
    let tail = tail.finish(w)?;
    let log = log_tail(&tail, w)?;
    if ENTROPY {
        let mean = moment.finish(w)?.div(&B::integer(1, w).add(&tail))?;
        return Ok(log.add(&mean));
    }
    Ok(log)
}

// Probe the two ends and middle of a row. Missing a run here only
// changes the amount of work. Every compressed group is checked in full.
fn has_runs(xs: &[Float]) -> bool {
    xs.len() >= 8
        && [0, (xs.len() - 8) / 2, xs.len() - 8]
            .into_iter()
            .any(|i| xs[i..i + 8].windows(2).any(|pair| pair[0] == pair[1]))
}

// Keep the pivot term 1 out of the tail. In particular, a tiny
// cross-entropy and its gradient survive rounding of 1 + tail to 1.
struct Mass {
    pivot: usize,
    ties: usize,
    weights: Vec<B>,
    tail: B,
    total: B,
}

// In indexed rows a possible target is always the final singleton.
// Its gradient differs from every other occurrence of the same logit.
enum Layout {
    Dense,
    Runs(Vec<usize>),
    Indexed(Vec<usize>),
}

impl Mass {
    fn new(xs: &[Float], pivot: usize, w: u64) -> Result<Self> {
        Self::from_terms(xs, pivot, w, xs.iter().map(|x| (x, 1)))
    }

    fn from_terms<'a>(
        xs: &[Float],
        pivot: usize,
        w: u64,
        terms: impl Iterator<Item = (&'a Float, usize)>,
    ) -> Result<Self> {
        let mut weights = Vec::with_capacity(terms.size_hint().0);
        let one = B::integer(1, w);
        let mut ties = 0;
        let mut tail = BoundsSum::default();
        for (x, n) in terms {
            if x == &xs[pivot] {
                ties += n;
                weights.push(one.clone());
            } else {
                let weight = super::stable::shifted_exp(x, &xs[pivot], w)?;
                if n == 1 {
                    tail.push(&weight)?;
                } else {
                    tail.push_scaled(&weight, &Int::from(n))?;
                }
                weights.push(weight);
            }
        }
        if ties > 1 {
            tail.push(&B::integer((ties - 1) as u64, w.max(64)))?;
        }
        let tail = tail.finish(w)?;
        let total = one.add(&tail);
        Ok(Self {
            pivot,
            ties,
            weights,
            tail,
            total,
        })
    }

    // For probabilities and the categorical loss, repeated logits can
    // also share the final rounding. Split out the target as a singleton
    // because only its gradient includes the subtraction of one.
    fn categorical(
        xs: &[Float],
        pivot: usize,
        target: Option<usize>,
        w: u64,
    ) -> Result<(Self, Layout)> {
        if let Some(groups) = levels(xs, target) {
            let mut indices = Vec::with_capacity(xs.len());
            for (i, x) in xs.iter().enumerate() {
                indices.push(if target == Some(i) {
                    groups.len()
                } else {
                    slot(&groups, x)
                });
            }
            let terms = groups.into_iter().chain(target.map(|i| (&xs[i], 1)));
            return Ok((
                Self::from_terms(xs, pivot, w, terms)?,
                Layout::Indexed(indices),
            ));
        }
        if !has_runs(xs) {
            return Ok((Self::new(xs, pivot, w)?, Layout::Dense));
        }
        let mut counts = Vec::new();
        let terms = xs.chunk_by(|a, b| a == b).map(|group| {
            counts.push(group.len());
            (&group[0], group.len())
        });
        let mut mass = Self::from_terms(xs, pivot, w, terms)?;
        // Split only the output copies. The normalizer has already
        // counted the entire run with a single exponential.
        if let Some(i) = target {
            let mut start = 0;
            for j in 0..counts.len() {
                let end = start + counts[j];
                if i < end {
                    counts[j] = 1;
                    for (at, n) in [(j + 1, end - i - 1), (j, i - start)] {
                        if n > 0 {
                            counts.insert(at, n);
                            mass.weights.insert(at, mass.weights[j].clone());
                        }
                    }
                    break;
                }
                start = end;
            }
        }
        Ok((mass, Layout::Runs(counts)))
    }

    // Average the differences from a reference component. This keeps
    // the derivative of a nearly certain class from cancelling to zero.
    fn mean(&self, differences: &[B], w: u64) -> Result<B> {
        let mut terms = BoundsSum::default();
        for (x, weight) in differences.iter().zip(&self.weights) {
            terms.push(&weight.mul(x)?)?;
        }
        terms.finish(w)?.div(&self.total)
    }

    // Exclude all maxima, including tied ones. Subtracting the integer
    // part from the rounded total could lose the entire remainder.
    fn below_max(&self, xs: &[Float], w: u64) -> Result<B> {
        if self.ties == 1 {
            return Ok(self.tail.clone());
        }
        let mut tail = BoundsSum::default();
        for (x, weight) in xs.iter().zip(&self.weights) {
            if x != &xs[self.pivot] {
                tail.push(weight)?;
            }
        }
        tail.finish(w)
    }

    fn log_total(&self, w: u64) -> Result<B> {
        log_tail(&self.tail, w)
    }

    fn probabilities(
        &self,
        target: Option<usize>,
        layout: &Layout,
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<Vec<Float>>> {
        let len = match layout {
            Layout::Dense => self.weights.len(),
            Layout::Runs(counts) => counts.iter().sum(),
            Layout::Indexed(indices) => indices.len(),
        };
        let mut row = Vec::with_capacity(if matches!(layout, Layout::Indexed(_)) {
            self.weights.len()
        } else {
            len
        });
        let w = self.total.lo.precision();
        let one = B::integer(1, w);
        let minus_one = one.lo.neg();
        let reciprocal = one.div(&self.total)?;
        let cap = if self.ties.is_power_of_two() && self.ties < len {
            Some(one.hi.checked_ldexp(-i64::from(self.ties.ilog2()))?)
        } else {
            None
        };
        for (index, weight) in self.weights.iter().enumerate() {
            let i = row.len();
            let is_target = match layout {
                Layout::Indexed(_) => target.is_some() && index + 1 == self.weights.len(),
                _ => target == Some(i),
            };
            let b = if is_target {
                if Some(self.pivot) == target && self.ties == 1 {
                    self.tail.div(&self.total)?.neg()
                } else {
                    weight.mul(&reciprocal)?.sub(&one)
                }
            } else {
                weight.mul(&reciprocal)?
            };
            // With k maxima and a nonempty tail, every probability
            // is strictly below 1/k. Target gradients are strictly
            // above −1. Round from the known side at exact dyadic
            // breakpoints even if a tail is thousands of bits down.
            let lo = if is_target && b.lo == minus_one {
                minus_one.round_perturbed(false, p, m)?.0
            } else {
                b.lo.checked_round(p, m)?
            };
            let strict = cap.as_ref().is_some_and(|limit| {
                if is_target {
                    self.ties > 1
                        && u64::from(self.ties.ilog2()) <= w
                        && b.hi == limit.sub(&one.lo, w, Down)
                } else {
                    &b.hi == limit
                }
            });
            let hi = if strict {
                b.hi.round_perturbed(true, p, m)?.0
            } else {
                b.hi.checked_round(p, m)?
            };
            if lo != hi {
                return Ok(None);
            }
            let value = if lo.is_zero() { Float::zero(p) } else { lo };
            if let Layout::Runs(counts) = layout {
                row.resize(i + counts[index], value);
            } else {
                row.push(value);
            }
        }
        if let Layout::Indexed(indices) = layout {
            row = indices.iter().map(|&j| row[j].clone()).collect();
        }
        Ok(Some(row))
    }
}

fn loss(gap: &B, log_total: &B, p: u64, m: RoundingMode, negative: bool) -> Result<Option<Float>> {
    let w = log_total.lo.precision();
    let a = gap.lo.checked_add(&log_total.lo, w, Down)?;
    let b = gap.hi.checked_add(&log_total.hi, w, Up)?;
    let (near, far) = if negative { (a.neg(), b.neg()) } else { (a, b) };
    // The positive log correction is strict even if lost in the addition.
    let lo = if log_total.lo > Float::zero(1) && near.abs() == gap.lo && !near.is_zero() {
        near.round_perturbed(negative, p, m)?.0
    } else {
        near.checked_round(p, m)?
    };
    let hi = far.checked_round(p, m)?;
    Ok((lo == hi).then(|| if lo.is_zero() { Float::zero(p) } else { lo }))
}

impl Float {
    /// Correctly rounded softmax probabilities exp(xᵢ)/Σ exp(xⱼ).
    /// The logits must be finite and nonempty. Each probability is
    /// rounded independently, so the returned entries can sum to
    /// slightly more or less than one. A working precision limit gives
    /// [`Error::ResourceLimit`].
    pub fn checked_softmax(xs: &[Self], p: u64, m: RoundingMode) -> Result<Vec<Self>> {
        let i = maximum(xs)?;
        let p = p.max(1);
        certify(p, |w| {
            let (mass, layout) = Mass::categorical(xs, i, None, w)?;
            mass.probabilities(None, &layout, p, m)
        })
    }

    /// Correctly rounded natural logarithms of softmax probabilities.
    /// Keeps the negative log probability of the leading class even
    /// when its probability rounds to one.
    pub fn checked_log_softmax(xs: &[Self], p: u64, m: RoundingMode) -> Result<Vec<Self>> {
        let i = maximum(xs)?;
        let p = p.max(1);
        let groups = levels(xs, None);
        certify(p, |w| {
            let log_total = partition_terms::<false>(xs, i, w, groups.as_deref())?;
            let evaluate = |x| loss(&difference(&xs[i], x, w)?, &log_total, p, m, true);
            if let Some(groups) = &groups {
                let mut values = Vec::with_capacity(groups.len());
                for &(x, _) in groups {
                    let Some(v) = evaluate(x)? else {
                        return Ok(None);
                    };
                    values.push(v);
                }
                return Ok(Some(
                    xs.iter().map(|x| values[slot(groups, x)].clone()).collect(),
                ));
            }
            let mut row = Vec::with_capacity(xs.len());
            if has_runs(xs) {
                for group in xs.chunk_by(|a, b| a == b) {
                    let Some(value) = evaluate(&group[0])? else {
                        return Ok(None);
                    };
                    row.resize(row.len() + group.len(), value);
                }
            } else {
                for x in xs {
                    let Some(value) = evaluate(x)? else {
                        return Ok(None);
                    };
                    row.push(value);
                }
            }
            Ok(Some(row))
        })
    }

    /// Cross-entropy in nats for the zero-based target class.
    /// Returns [`Error::Domain`] on a missing class or nonfinite input.
    pub fn checked_softmax_cross_entropy(
        xs: &[Self],
        target: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        let i = maximum(xs)?;
        let x = xs.get(target).ok_or(Error::Domain)?;
        let p = p.max(1);
        certify(p, |w| {
            let log_total = partition::<false>(xs, i, w)?;
            loss(&difference(&xs[i], x, w)?, &log_total, p, m, false)
        })
    }

    /// Correctly rounded categorical cross-entropy and gradient with
    /// respect to the logits. Shares one set of exponentials. The target
    /// component is evaluated before rounding the probabilities.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let xs = [Float::from_f64(1000., 53, Nearest), Float::zero(53)];
    /// let (loss, gradient) = Float::checked_softmax_cross_entropy_with_gradient(
    ///     &xs, 0, 53, Nearest)?;
    /// assert!(loss > Float::zero(53));
    /// assert_eq!(gradient[0], gradient[1].neg());
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_softmax_cross_entropy_with_gradient(
        xs: &[Self],
        target: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>)> {
        let i = maximum(xs)?;
        let x = xs.get(target).ok_or(Error::Domain)?;
        let p = p.max(1);
        certify(p, |w| {
            let (mass, layout) = Mass::categorical(xs, i, Some(target), w)?;
            let gap = difference(&xs[i], x, w)?;
            let Some(loss) = loss(&gap, &mass.log_total(w)?, p, m, false)? else {
                return Ok(None);
            };
            Ok(mass
                .probabilities(Some(target), &layout, p, m)?
                .map(|gradient| (loss, gradient)))
        })
    }

    /// Correctly rounded Shannon entropy of the softmax distribution in nats.
    pub fn checked_softmax_entropy(xs: &[Self], p: u64, m: RoundingMode) -> Result<Self> {
        let i = maximum(xs)?;
        let p = p.max(1);
        certify(p, |w| round(&partition::<true>(xs, i, w)?, p, m))
    }

    /// Correctly rounded Jacobian-vector product for softmax. Evaluates
    /// pᵢ (vᵢ − Σ pⱼ vⱼ) in linear space. The first pass is linear
    /// time. A refinement may sort the logits to detect cancellation.
    /// The Jacobian is symmetric, so this is also the reverse-mode
    /// pullback and the cross-entropy Hessian-vector product.
    pub fn checked_softmax_jvp(
        xs: &[Self],
        direction: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        jvp(xs, direction, p.max(1), m, false)
    }

    /// Correctly rounded directional derivative of log-softmax.
    /// Returns vᵢ − Σ pⱼ vⱼ for each class.
    pub fn checked_log_softmax_jvp(
        xs: &[Self],
        direction: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        jvp(xs, direction, p.max(1), m, true)
    }

    /// Kullback–Leibler divergence D(softmax(xs) ∥ softmax(ys)) in
    /// nats. Both slices must be finite, nonempty and of equal length.
    /// Inputs differing only by a constant shift give exact zero.
    pub fn checked_softmax_kl_divergence(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        backward::kl::<false>(xs, ys, p.max(1), m).map(|(loss, _, _)| loss)
    }
}

// Equal logits give equal weights. The weighted mean is a convex
// combination of the group means. Intersect with their range if the
// first pass failed, e.g. when some groups cancel exactly.
fn tighten_mean(xs: &[Float], ds: &[B], mean: &mut B, w: u64) -> Result<()> {
    let mut order: Vec<_> = (0..xs.len()).collect();
    order.sort_unstable_by(|&i, &j| xs[i].partial_cmp(&xs[j]).unwrap());
    let mut low = Float::infinity(w);
    let mut high = low.neg();
    for group in order.chunk_by(|&i, &j| xs[i] == xs[j]) {
        let range = if let [i] = group {
            ds[*i].clone()
        } else {
            let terms: Vec<_> = group.iter().map(|&i| ds[i].clone()).collect();
            sum(&terms, w)?.div(&B::integer(group.len() as u64, w))?
        };
        if range.lo < low {
            low = range.lo;
        }
        if range.hi > high {
            high = range.hi;
        }
    }
    if low > mean.lo {
        mean.lo = low;
    }
    if high < mean.hi {
        mean.hi = high;
    }
    Ok(())
}

fn jvp(xs: &[Float], v: &[Float], p: u64, m: RoundingMode, log: bool) -> Result<Vec<Float>> {
    let i = maximum(xs)?;
    if xs.len() != v.len() || v.iter().any(|x| !x.is_finite()) {
        return Err(Error::Domain);
    }
    certify(p, |w| {
        let mass = Mass::new(xs, i, w)?;
        let ds = v
            .iter()
            .map(|x| difference(x, &v[i], w))
            .collect::<Result<Vec<_>>>()?;
        let mut mean = mass.mean(&ds, w)?;
        if w > p + 48 {
            tighten_mean(xs, &ds, &mut mean, w)?;
        }
        if !log {
            return jacobian(&mass, xs, &ds, &mean, p, m);
        }
        let mut result = Vec::with_capacity(xs.len());
        let mut split = None;
        let change = mean.neg();
        for d in &ds {
            let Some(value) = tails::corrected(d, &change, p, m)? else {
                if w <= p + 48 {
                    return Ok(None);
                }
                if split.is_none() {
                    split = Some(tails::Split::new(&mass, xs, &ds, w)?);
                }
                let s = split.as_ref().unwrap();
                let Some(value) = tails::corrected(&d.sub(&s.center), &s.residual.neg(), p, m)?
                else {
                    return Ok(None);
                };
                result.push(value);
                continue;
            };
            result.push(value);
        }
        Ok(Some(result))
    })
}

// A tied leading group can give an exactly dyadic gradient up to an
// exponentially small correction. Resolve that correction before
// increasing precision again, as for the first KL gradient.
fn jacobian(
    a: &Mass,
    xs: &[Float],
    gaps: &[B],
    mean: &B,
    p: u64,
    m: RoundingMode,
) -> Result<Option<Vec<Float>>> {
    let value = backward::centered_gradient(a, gaps, mean, p, m)?;
    let w = a.total.lo.precision();
    if value.is_some() || w <= p + 48 {
        return Ok(value);
    }
    tails::Split::new(a, xs, gaps, w)?.gradient(a, xs, gaps, p, m)
}
