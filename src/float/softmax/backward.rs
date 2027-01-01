//! Pullbacks of log probabilities, entropy and relative entropy.
use super::*;
use crate::float::{
    normalization::{align, exact, scale},
    stable::round_interval,
};

impl Float {
    /// Reverse-mode product for log-softmax. Returns vᵢ − pᵢ Σ vⱼ,
    /// where v is the upstream derivative and p = softmax(xs). The
    /// upstream values are summed exactly. Their binary alignment
    /// limits are the same as for [`Self::checked_layer_norm`].
    ///
    /// A negative unit vector selects the gradient of the corresponding
    /// categorical cross-entropy.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 53, Nearest);
    /// let logits = [f(1000.), f(0.)];
    /// let g = Float::checked_log_softmax_vjp(&logits, &[f(-1.), f(0.)], 53, Nearest)?;
    /// assert!(g[0] < f(0.));
    /// assert_eq!(g[0], g[1].neg());
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_log_softmax_vjp(
        xs: &[Self],
        upstream: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        let pivot = maximum(xs)?;
        if xs.len() != upstream.len() {
            return Err(Error::Domain);
        }
        let e = scale(upstream, None)?;
        let values = align(upstream, e)?;
        let mut total = Int::ZERO;
        for v in &values {
            total += v;
        }
        let p = p.max(1);
        certify(p, |w| {
            if total.is_zero() {
                return values
                    .iter()
                    .map(|v| exact(v).checked_round(p, m)?.checked_ldexp(e))
                    .collect::<Result<_>>()
                    .map(Some);
            }
            if xs.iter().all(|x| x == &xs[pivot]) {
                let n = xs.len() as u64;
                let d = exact(&Int::from(n));
                return values
                    .iter()
                    .map(|v| {
                        exact(&v.mul_u64(n).sub(&total))
                            .checked_div(&d, p, m)?
                            .checked_ldexp(e)
                    })
                    .collect::<Result<_>>()
                    .map(Some);
            }
            let mass = Mass::new(xs, pivot, w)?;
            let tail = mass.below_max(xs, w)?;
            let r = mass.ties as u64;
            let denominator = exact(&Int::from(r));
            let factor = B::point(&exact(&total));
            let neg = total.is_negative();
            let mut row = Vec::with_capacity(xs.len());
            for ((x, v), weight) in xs.iter().zip(&values).zip(&mass.weights) {
                let vi = exact(v);
                let (mut open_low, mut open_high) = (false, false);
                let mut g = if x == &xs[pivot] {
                    // Compute ((r vᵢ − V) + t vᵢ)/(r+t), cancelling
                    // exactly at V = r vᵢ. Here t is the nonmaximal mass.
                    let z = exact(&v.mul_u64(r).sub(&total));
                    let mut g = tail
                        .mul(&B::point(&vi))?
                        .add(&B::point(&z))
                        .div(&mass.total)?;
                    // A nonempty tail gives pᵢ < 1/r strictly.
                    if neg {
                        let cap = z.checked_div(&denominator, w, Up)?;
                        if g.hi >= cap {
                            g.hi = cap;
                            open_high = true;
                        }
                    } else {
                        let floor = z.checked_div(&denominator, w, Down)?;
                        if g.lo <= floor {
                            g.lo = floor;
                            open_low = true;
                        }
                    }
                    g
                } else {
                    weight
                        .mul(&factor)?
                        .div(&mass.total)?
                        .neg()
                        .add(&B::point(&vi))
                };
                // Every finite logit has strictly positive probability.
                if neg && g.lo <= vi {
                    g.lo = vi;
                    open_low = true;
                } else if !neg && g.hi >= vi {
                    g.hi = vi;
                    open_high = true;
                }
                let Some(y) = round_interval(&g, p, m, open_low, open_high)? else {
                    return Ok(None);
                };
                row.push(y.checked_ldexp(e)?);
            }
            Ok(Some(row))
        })
    }

    /// Shannon entropy in nats and its gradient with respect to the logits.
    /// The gradient pᵢ (Σ pⱼ xⱼ − xᵢ) uses the same exponential weights
    /// as the entropy. No rounded log probabilities are needed.
    pub fn checked_softmax_entropy_with_gradient(
        xs: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>)> {
        let i = maximum(xs)?;
        let p = p.max(1);
        certify(p, |w| {
            let mass = Mass::new(xs, i, w)?;
            let gaps = xs
                .iter()
                .map(|x| difference(&xs[i], x, w))
                .collect::<Result<Vec<_>>>()?;
            let mean = mass.mean(&gaps, w)?;
            let Some(h) = round(&mass.log_total(w)?.add(&mean), p, m)? else {
                return Ok(None);
            };
            Ok(centered_gradient(&mass, &gaps, &mean, p, m)?.map(|g| (h, g)))
        })
    }
}

pub(super) fn centered_gradient(
    mass: &Mass,
    gaps: &[B],
    mean: &B,
    p: u64,
    m: RoundingMode,
) -> Result<Option<Vec<Float>>> {
    let mut result = Vec::with_capacity(gaps.len());
    for (gap, weight) in gaps.iter().zip(&mass.weights) {
        let w = gap.lo.precision();
        let centered = B {
            lo: gap.lo.checked_sub(&mean.hi, w, Down)?,
            hi: gap.hi.checked_sub(&mean.lo, w, Up)?,
        };
        let term = centered.mul(weight)?.div(&mass.total)?;
        let Some(y) = round(&term, p, m)? else {
            return Ok(None);
        };
        result.push(y);
    }
    Ok(Some(result))
}

impl Float {
    /// Relative entropy in nats and gradients with respect to both
    /// logit vectors. For p = softmax(xs), q = softmax(ys), returns
    /// (D(p ∥ q), pᵢ (log(pᵢ/qᵢ) − D(p ∥ q)), qᵢ − pᵢ).
    /// Both vectors must be finite, nonempty and equally long.
    pub fn checked_softmax_kl_divergence_with_gradients(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>, Vec<Self>)> {
        kl::<true>(xs, ys, p.max(1), m)
    }
}

// Shift each vector by a reference logit before comparing. This single
// dyadic reduction preserves differences despite large common offsets.
pub(super) fn shifted_gap(x: &Float, a: &Float, y: &Float, b: &Float, w: u64) -> Result<B> {
    let terms = [x.clone(), a.neg(), b.clone(), y.neg()];
    B::at(|r| Float::checked_sum(&terms, w, r))
}

pub(super) fn is_zero(b: &B) -> bool {
    b.lo.is_zero() && b.hi.is_zero()
}

// Cancel identical weights before subtracting normalizers. When a
// centered moment is supplied, combine its coefficient with the
// normalizer change before evaluating the weighted sum.
pub(super) fn partition_change(
    xs: &[Float],
    ys: &[Float],
    a: &Mass,
    b: &Mass,
    w: u64,
    moment: Option<(&[B], &B)>,
) -> Result<B> {
    let order = |v: &[Float]| {
        let mut idx: Vec<_> = (0..v.len()).collect();
        idx.sort_unstable_by(|&i, &j| v[i].partial_cmp(&v[j]).unwrap());
        idx
    };
    let (left, right) = (order(xs), order(ys));
    let mut sum = BoundsSum::default();
    let mut j = 0;
    for group in left.chunk_by(|&i, &j| xs[i] == xs[j]) {
        let k = group[0];
        let mut matches = 0usize;
        while j < right.len() {
            let l = right[j];
            let d = shifted_gap(&xs[k], &xs[a.pivot], &ys[l], &ys[b.pivot], w)?;
            if is_zero(&d) {
                matches += 1;
            } else if d.hi.is_sign_negative() {
                break;
            } else {
                sum.push(&b.weights[l])?;
            }
            j += 1;
        }
        let count = Int::from(matches).sub(&Int::from(group.len()));
        if let Some((gaps, center)) = moment {
            let mut coefficient = BoundsSum::default();
            for &i in group {
                coefficient.push(&gaps[i])?;
            }
            coefficient.push_scaled(center, &Int::from(group.len()).neg())?;
            coefficient.push_scaled(&B::integer(1, w), &count)?;
            sum.push(&coefficient.finish(w)?.mul(&a.weights[k])?)?;
        } else {
            sum.push_scaled(&a.weights[k], &count)?;
        }
    }
    for &l in &right[j..] {
        sum.push(&b.weights[l])?;
    }
    sum.finish(w)
}

pub(super) fn kl<const GRAD: bool>(
    xs: &[Float],
    ys: &[Float],
    p: u64,
    m: RoundingMode,
) -> Result<(Float, Vec<Float>, Vec<Float>)> {
    let i = maximum(xs)?;
    let j = maximum(ys)?;
    if xs.len() != ys.len() {
        return Err(Error::Domain);
    }
    certify(p, |w| {
        // Anchor both vectors at i, so the most probable term cancels
        // exactly in the centered moment used for the first gradient.
        let gaps = xs
            .iter()
            .zip(ys)
            .map(|(x, y)| shifted_gap(x, &xs[i], y, &ys[i], w))
            .collect::<Result<Vec<_>>>()?;
        if gaps.iter().all(is_zero) {
            let zeros = || Float::zeros(if GRAD { xs.len() } else { 0 }, p);
            return Ok(Some((Float::zero(p), zeros(), zeros())));
        }
        let a = Mass::new(xs, i, w)?;
        let retry = w > p + 48;
        let mut mean = a.mean(&gaps, w)?;
        if retry {
            tighten_mean(xs, &gaps, &mut mean, w)?;
        }
        let cutoff = B::integer(1, w)
            .lo
            .checked_ldexp(if retry { -2 } else { -14 })?;
        let floor = cutoff.neg();
        if gaps.iter().all(|d| d.lo >= floor && d.hi <= cutoff)
            && let Some(value) = near::kl::<GRAD>(&a, &gaps, &mean, p, m)?
        {
            return Ok(Some(value));
        }
        let b = (GRAD || retry).then(|| Mass::new(ys, j, w)).transpose()?;
        let delta = if let Some(b) = &b
            && retry
        {
            Some(partition_change(xs, ys, &a, b, w, None)?.div(&a.total)?)
        } else {
            None
        };
        let log_ratio = if let Some(d) = &delta
            && d.lo > B::integer(1, w).lo.neg()
        {
            log_tail(d, w)?
        } else {
            let log_b = match &b {
                Some(b) => b.log_total(w)?,
                None => partition::<false>(ys, j, w)?,
            };
            log_b.sub(&a.log_total(w)?)
        };
        let anchor = difference(&ys[j], &ys[i], w)?;
        let value = sum(&[mean.clone(), anchor.clone(), log_ratio.clone()], w)?;
        let mut split = None;
        let loss = if let Some(loss) = round(&value, p, m)? {
            loss
        } else if a.ties == 1 && !retry {
            let Some(loss) = tails::corrected(&anchor, &mean.add(&log_ratio), p, m)? else {
                return Ok(None);
            };
            loss
        } else if retry {
            let s = tails::Split::new(&a, xs, &gaps, w)?;
            let base = anchor.add(&s.center);
            let mut trial = tails::corrected(&base, &s.residual.add(&log_ratio), p, m)?;
            if trial.is_none()
                && let (Some(b), Some(d)) = (&b, &delta)
                && d.magnitude() <= cutoff
            {
                // D − base = (E[dᵢ] − C + δ) + log1pmx(δ),
                // with δ = (B−A)/A. The leading exponentials in
                // the first parenthesis may cancel identically.
                let linear =
                    partition_change(xs, ys, &a, b, w, Some((&gaps, &s.center)))?.div(&a.total)?;
                let change = linear.sub(&near::remainder::<false>(d, w)?);
                trial = tails::corrected(&base, &change, p, m)?;
            }
            let Some(loss) = trial else {
                return Ok(None);
            };
            split = Some(s);
            loss
        } else {
            return Ok(None);
        };
        if !GRAD {
            return Ok(Some((loss, Vec::new(), Vec::new())));
        }
        let dx = if let Some(dx) = centered_gradient(&a, &gaps, &mean, p, m)? {
            dx
        } else if retry {
            let s = match split {
                Some(s) => s,
                None => tails::Split::new(&a, xs, &gaps, w)?,
            };
            let Some(dx) = s.gradient(&a, xs, &gaps, p, m)? else {
                return Ok(None);
            };
            dx
        } else {
            return Ok(None);
        };
        let b = b.unwrap();
        let one = B::integer(1, w);
        let lo = one
            .lo
            .neg()
            .checked_div(&exact(&Int::from(a.ties)), w, Down)?;
        let hi = one.hi.checked_div(&exact(&Int::from(b.ties)), w, Up)?;
        let mut common = None;
        let mut dy = Vec::with_capacity(xs.len());
        for (k, (u, v)) in a.weights.iter().zip(&b.weights).enumerate() {
            let mut term = if let Some(d) = &delta {
                // (v − u − u (B−A)/A) / B. Cancel the first two
                // terms exactly whenever the shifted inputs agree.
                let diff = if is_zero(&shifted_gap(&xs[k], &xs[i], &ys[k], &ys[j], w)?) {
                    B::integer(0, w)
                } else {
                    v.sub(u)
                };
                diff.sub(&u.mul(d)?).div(&b.total)?
            } else {
                v.div(&b.total)?.sub(&u.div(&a.total)?)
            };
            if is_zero(&term) {
                dy.push(Float::zero(p));
                continue;
            }
            // Both probabilities are strictly positive.
            let open_low = term.lo <= lo;
            let open_high = term.hi >= hi;
            if open_low {
                term.lo = lo.clone();
            }
            if open_high {
                term.hi = hi.clone();
            }
            if let Some(y) = round_interval(&term, p, m, open_low, open_high)? {
                dy.push(y);
            } else if retry && xs[k] == xs[i] && ys[k] == ys[j] {
                if common.is_none() {
                    common = tails::shared_max(&a, &b, xs, ys, p, m)?;
                }
                let Some(y) = &common else {
                    return Ok(None);
                };
                dy.push(y.clone());
            } else {
                return Ok(None);
            }
        }
        Ok(Some((loss, dx, dy)))
    })
}
