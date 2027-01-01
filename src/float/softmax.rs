//! Categorical probabilities and losses from finite logits.
use super::{Float, RoundingMode};
use crate::{Error, Result, special::bounds::Bounds as B};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::vec::Vec;

fn maximum(xs: &[Float]) -> Result<usize> {
    if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
        return Err(Error::Domain);
    }
    Ok((1..xs.len()).fold(0, |j, i| if xs[i] > xs[j] { i } else { j }))
}

// Retry the entire batch only if an output straddles a rounding
// breakpoint. Exact zero losses and derivatives are returned as +0.
fn certify<T>(p: u64, mut f: impl FnMut(u64) -> Result<Option<T>>) -> Result<T> {
    for extra in [48, 96, 256, 1024, 4096] {
        let w = p.saturating_add(extra);
        if w > 1 << 24 {
            break;
        }
        if let Some(result) = f(w)? {
            return Ok(result);
        }
    }
    Err(Error::ResourceLimit)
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
    let mut terms = Vec::with_capacity(bs.len());
    B::at(|mode| {
        terms.clear();
        terms.extend(bs.iter().map(|x| {
            if mode == Down {
                x.lo.clone()
            } else {
                x.hi.clone()
            }
        }));
        Float::checked_sum(&terms, w, mode)
    })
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

impl Mass {
    fn new(xs: &[Float], pivot: usize, w: u64) -> Result<Self> {
        let mut weights = Vec::with_capacity(xs.len());
        let one = B::integer(1, w);
        let mut ties = 1;
        for (i, x) in xs.iter().enumerate() {
            if i == pivot {
                continue;
            }
            if x == &xs[pivot] {
                ties += 1;
                weights.push(one.clone());
            } else {
                let shift = difference(x, &xs[pivot], w)?;
                weights.push(if shift.lo == shift.hi {
                    // One directed exponential and its successor enclose
                    // the value at an exactly representable difference.
                    let lo = shift.lo.checked_exp(w, Down)?;
                    let hi = lo.next_up();
                    B { lo, hi }
                } else {
                    shift.exp()?
                });
            }
        }
        let tail = sum(&weights, w)?;
        let total = one.add(&tail);
        weights.insert(pivot, one);
        Ok(Self {
            pivot,
            ties,
            weights,
            tail,
            total,
        })
    }

    // Average the differences from a reference component. This keeps
    // the derivative of a nearly certain class from cancelling to zero.
    fn mean(&self, differences: &[B], w: u64) -> Result<B> {
        let mut terms = Vec::with_capacity(differences.len());
        for (x, weight) in differences.iter().zip(&self.weights) {
            terms.push(weight.mul(x)?);
        }
        sum(&terms, w)?.div(&self.total)
    }

    fn log_total(&self, w: u64) -> Result<B> {
        Ok(B {
            lo: self.tail.lo.checked_log1p(w, Down)?,
            hi: self.tail.hi.checked_log1p(w, Up)?,
        })
    }

    fn probabilities(
        &self,
        target: Option<usize>,
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<Vec<Float>>> {
        let mut row = Vec::with_capacity(self.weights.len());
        let w = self.total.lo.precision();
        let one = B::integer(1, w);
        let minus_one = one.lo.neg();
        let cap = if self.ties.is_power_of_two() && self.ties < self.weights.len() {
            Some(one.hi.checked_ldexp(-i64::from(self.ties.ilog2()))?)
        } else {
            None
        };
        for (i, weight) in self.weights.iter().enumerate() {
            let is_target = target == Some(i);
            let b = if is_target {
                if self.pivot == i && self.ties == 1 {
                    self.tail.div(&self.total)?.neg()
                } else {
                    weight.div(&self.total)?.sub(&one)
                }
            } else {
                weight.div(&self.total)?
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
            row.push(if lo.is_zero() { Float::zero(p) } else { lo });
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
        certify(p, |w| Mass::new(xs, i, w)?.probabilities(None, p, m))
    }

    /// Correctly rounded natural logarithms of softmax probabilities.
    /// Keeps the negative log probability of the leading class even
    /// when its probability rounds to one.
    pub fn checked_log_softmax(xs: &[Self], p: u64, m: RoundingMode) -> Result<Vec<Self>> {
        let i = maximum(xs)?;
        let p = p.max(1);
        certify(p, |w| {
            let log_total = Mass::new(xs, i, w)?.log_total(w)?;
            let mut row = Vec::with_capacity(xs.len());
            for x in xs {
                let gap = difference(&xs[i], x, w)?;
                let Some(value) = loss(&gap, &log_total, p, m, true)? else {
                    return Ok(None);
                };
                row.push(value);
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
            let log_total = Mass::new(xs, i, w)?.log_total(w)?;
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
            let mass = Mass::new(xs, i, w)?;
            let gap = difference(&xs[i], x, w)?;
            let Some(loss) = loss(&gap, &mass.log_total(w)?, p, m, false)? else {
                return Ok(None);
            };
            Ok(mass
                .probabilities(Some(target), p, m)?
                .map(|gradient| (loss, gradient)))
        })
    }

    /// Correctly rounded Shannon entropy of the softmax distribution in nats.
    pub fn checked_softmax_entropy(xs: &[Self], p: u64, m: RoundingMode) -> Result<Self> {
        let i = maximum(xs)?;
        let p = p.max(1);
        certify(p, |w| {
            let mass = Mass::new(xs, i, w)?;
            let gaps = xs
                .iter()
                .map(|x| difference(&xs[i], x, w))
                .collect::<Result<Vec<_>>>()?;
            let mean = mass.mean(&gaps, w)?;
            round(&mass.log_total(w)?.add(&mean), p, m)
        })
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
        let i = maximum(xs)?;
        let j = maximum(ys)?;
        if xs.len() != ys.len() {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        certify(p, |w| {
            // Form the difference of the two shifted logits with
            // one final rounding, including for large common offsets.
            let mut gaps = Vec::with_capacity(xs.len());
            for (x, y) in xs.iter().zip(ys) {
                let terms = [x.clone(), xs[i].neg(), ys[j].clone(), y.neg()];
                gaps.push(B::at(|r| Self::checked_sum(&terms, w, r))?);
            }
            if gaps.iter().all(|d| d.lo.is_zero() && d.hi.is_zero()) {
                return Ok(Some(Self::zero(p)));
            }
            let a = Mass::new(xs, i, w)?;
            let log_b = Mass::new(ys, j, w)?.log_total(w)?;
            let mean = a.mean(&gaps, w)?;
            round(&mean.add(&log_b.sub(&a.log_total(w)?)), p, m)
        })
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
        let mut result = Vec::with_capacity(xs.len());
        for (d, weight) in ds.iter().zip(&mass.weights) {
            let b = B {
                lo: d.lo.checked_sub(&mean.hi, w, Down)?,
                hi: d.hi.checked_sub(&mean.lo, w, Up)?,
            };
            if log {
                // The correction can be far smaller than one ulp,
                // yet changes directed rounding at a breakpoint.
                let lo = if mean.hi < Float::zero(1) && b.lo == d.lo && !d.lo.is_zero() {
                    d.lo.round_perturbed(false, p, m)?.0
                } else {
                    b.lo.checked_round(p, m)?
                };
                let hi = if mean.lo > Float::zero(1) && b.hi == d.hi && !d.hi.is_zero() {
                    d.hi.round_perturbed(true, p, m)?.0
                } else {
                    b.hi.checked_round(p, m)?
                };
                if lo != hi {
                    return Ok(None);
                }
                result.push(if lo.is_zero() { Float::zero(p) } else { lo });
            } else {
                let Some(value) = round(&b.mul(weight)?.div(&mass.total)?, p, m)? else {
                    return Ok(None);
                };
                result.push(value);
            }
        }
        Ok(Some(result))
    })
}
