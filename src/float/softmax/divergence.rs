//! Symmetric losses between two softmax distributions.
use super::{
    backward::{is_zero, shifted_gap},
    *,
};
use crate::float::stable::round_interval;

type LossGradients = (Float, Vec<Float>, Vec<Float>);

#[derive(Clone, Copy)]
enum Metric {
    JensenShannon,
    HellingerSquared,
    Bhattacharyya,
    Affinity,
    Triangular,
    Variation,
}

struct Class {
    a: B,
    b: B,
    delta: B,
}

fn half(b: &B) -> Result<B> {
    Ok(B {
        lo: b.lo.checked_ldexp(-1)?,
        hi: b.hi.checked_ldexp(-1)?,
    })
}

fn root(b: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: b.lo.checked_sqrt(w, Down)?,
        hi: b.hi.checked_sqrt(w, Up)?,
    })
}

fn expm1(b: &B, w: u64) -> Result<B> {
    Ok(B {
        lo: b.lo.checked_expm1(w, Down)?,
        hi: b.hi.checked_expm1(w, Up)?,
    })
}

// Subtract the unnormalized weights before division. If the logits
// nearly agree after shifting, expm1 retains changes much smaller than
// one ulp of either weight, including on the most probable class.
fn classes(a: &Mass, b: &Mass, gaps: &[B], w: u64) -> Result<Vec<Class>> {
    let one = B::integer(1, w);
    let mut differences = Vec::with_capacity(gaps.len());
    for ((u, v), gap) in a.weights.iter().zip(&b.weights).zip(gaps) {
        let d = if is_zero(gap) {
            B::integer(0, w)
        } else if gap.magnitude() <= one.lo {
            v.mul(&expm1(gap, w)?)?
        } else {
            u.sub(v)
        };
        differences.push(d);
    }
    let change = sum(&differences, w)?;
    let mut result = Vec::with_capacity(gaps.len());
    for ((u, v), d) in a.weights.iter().zip(&b.weights).zip(differences) {
        let x = u.div(&a.total)?;
        let y = v.div(&b.total)?;
        // x − y = ((u − v) − y (A − B)) / A.
        let delta = d.sub(&y.mul(&change)?).div(&a.total)?;
        result.push(Class { a: x, b: y, delta });
    }
    Ok(result)
}

fn jensen_shannon(classes: &[Class], w: u64) -> Result<B> {
    let ln2 = B::at(|m| B::integer(2, w).lo.checked_ln(w, m))?;
    let cutoff = half(&B::integer(1, w))?.lo;
    let mut total = BoundsSum::default();
    for Class { a, b, delta } in classes {
        // The relative densities against the midpoint are 1±t.
        // Remove their linear terms symbolically for nearby classes.
        let t = delta.div(&a.add(b))?;
        if t.magnitude() <= cutoff {
            total.push(&delta.mul(&t)?)?;
            total.push(&a.mul(&near::remainder::<false>(&t, w)?)?.neg())?;
            total.push(&b.mul(&near::remainder::<false>(&t.neg(), w)?)?.neg())?;
        } else {
            for (x, y) in [(a, b), (b, a)] {
                let log = ln2.sub(&log_tail(&y.div(x)?, w)?);
                total.push(&x.mul(&log)?)?;
            }
        }
    }
    half(&total.finish(w)?)
}

// Evaluate both complementary quantities without subtracting from one.
// The first sum is accurate near equality, the second near disjointness.
fn overlap(classes: &[Class], w: u64) -> Result<(B, B)> {
    let mut distance = BoundsSum::default();
    let mut affinity = BoundsSum::default();
    for Class { a, b, delta } in classes {
        let (u, v) = (root(a, w)?, root(b, w)?);
        let gap = delta.div(&u.add(&v))?;
        distance.push(&gap.mul(&gap)?)?;
        affinity.push(&u.mul(&v)?)?;
    }
    Ok((half(&distance.finish(w)?)?, affinity.finish(w)?))
}

#[derive(Clone, Copy)]
struct Side<'a> {
    xs: &'a [Float],
    mass: &'a Mass,
}

// Finite logits give strictly positive probabilities. An analytic
// strict bound can therefore settle the rounding of a saturated value.
fn below(mut v: B, max: u64, p: u64, m: RoundingMode) -> Result<Option<Float>> {
    let upper = B::integer(max, v.hi.precision()).hi;
    let open = v.hi >= upper;
    if open {
        v.hi = upper;
    }
    round_interval(&v, p, m, false, open)
}

// Total variation is piecewise linear in the probabilities. At an
// exact tie take the midpoint of the subdifferential. Equal shifted
// logits permit an exact tie test by cancelling identical weights.
fn variation<const GRAD: bool>(
    x: Side<'_>,
    y: Side<'_>,
    classes: &[Class],
    gaps: &[B],
    p: u64,
    m: RoundingMode,
) -> Result<Option<LossGradients>> {
    let w = x.mass.total.lo.precision();
    let zero = Float::zero(w);
    let mut change = None;
    let mut total = BoundsSum::default();
    let mut signs = Vec::with_capacity(if GRAD { classes.len() } else { 0 });
    let unit = half(&B::integer(1, w))?.lo;
    for (i, (class, gap)) in classes.iter().zip(gaps).enumerate() {
        let mut delta = class.delta.clone();
        if delta.lo <= zero && delta.hi >= zero && is_zero(gap) && !is_zero(&delta) {
            if change.is_none() {
                change = Some(backward::partition_change(
                    x.xs, y.xs, x.mass, y.mass, w, None,
                )?);
            }
            delta = x.mass.weights[i]
                .mul(change.as_ref().unwrap())?
                .div(&x.mass.total)?
                .div(&y.mass.total)?;
        }
        let sign = if delta.lo > zero {
            total.push(&delta)?;
            unit.clone()
        } else if delta.hi < zero {
            total.push(&delta.neg())?;
            unit.neg()
        } else if is_zero(&delta) {
            zero.clone()
        } else {
            return Ok(None);
        };
        if GRAD {
            signs.push(sign);
        }
    }
    let Some(value) = below(half(&total.finish(w)?)?, 1, p, m)? else {
        return Ok(None);
    };
    if !GRAD {
        return Ok(Some((value, Vec::new(), Vec::new())));
    }
    let derivative = |side: Side<'_>, signs: &[Float]| -> Result<_> {
        let a = side.mass;
        let gaps = signs
            .iter()
            .map(|s| difference(s, &signs[a.pivot], w))
            .collect::<Result<Vec<_>>>()?;
        let mean = a.mean(&gaps, w)?;
        jacobian(a, side.xs, &gaps, &mean, p, m)
    };
    let Some(dx) = derivative(x, &signs)? else {
        return Ok(None);
    };
    for v in &mut signs {
        v.neg_assign();
    }
    let Some(dy) = derivative(y, &signs)? else {
        return Ok(None);
    };
    Ok(Some((value, dx, dy)))
}

fn triangular(classes: &[Class], w: u64) -> Result<B> {
    let mut total = BoundsSum::default();
    for Class { a, b, delta } in classes {
        total.push(&delta.mul(delta)?.div(&a.add(b))?)?;
    }
    total.finish(w)
}

// The derivative with respect to P is 1 - 4r² for r = Q/(P+Q).
// Center at a maximum of P. Compute r_i-r_j from the change in log
// odds to retain small differences, even when both round to one.
fn triangular_gradient(
    x: Side<'_>,
    y: Side<'_>,
    p: u64,
    m: RoundingMode,
) -> Result<Option<Vec<Float>>> {
    let a = x.mass;
    let b = y.mass;
    let w = a.total.lo.precision();
    let i = a.pivot;
    let parts = |k: usize| -> Result<_> {
        let u = a.weights[k].mul(&b.total)?;
        let v = b.weights[k].mul(&a.total)?;
        let sum = u.add(&v);
        Ok((u.div(&sum)?, v.div(&sum)?))
    };
    let (s, r) = parts(i)?;
    let one = B::integer(1, w).lo;
    let mut terms = Vec::with_capacity(x.xs.len());
    for j in 0..x.xs.len() {
        let d = shifted_gap(&y.xs[j], &y.xs[i], &x.xs[j], &x.xs[i], w)?;
        if is_zero(&d) {
            terms.push(B::integer(0, w));
            continue;
        }
        let (t, q) = parts(j)?;
        let diff = if d.magnitude() <= one {
            r.mul(&t)?.mul(&expm1(&d, w)?)?.neg()
        } else {
            r.mul(&t)?.sub(&s.mul(&q)?)
        };
        terms.push(diff.mul(&r.add(&q))?);
    }
    let mean = a.mean(&terms, w)?;
    let four = B::integer(4, w);
    let mut out = Vec::with_capacity(terms.len());
    for (t, u) in terms.iter().zip(&a.weights) {
        let v = t.sub(&mean).mul(u)?.mul(&four)?.div(&a.total)?;
        let Some(z) = round(&v, p, m)? else {
            return Ok(None);
        };
        out.push(z);
    }
    Ok(Some(out))
}

// The normalized geometric mean R is softmax((x+y)/2). In particular
// the Bhattacharyya gradient is exactly (P-R)/2. Revisit an ambiguous
// result through this identity, which can detect exact zero components
// and recover the side of a saturated rational breakpoint.
fn geometric_gradient(
    x: Side<'_>,
    y: Side<'_>,
    affinity: Option<&B>,
    p: u64,
    m: RoundingMode,
) -> Result<Option<Vec<Float>>> {
    let a = x.mass;
    let w = a.total.lo.precision();
    let mut mid = Vec::with_capacity(x.xs.len());
    for (u, v) in x.xs.iter().zip(y.xs) {
        let Ok(z) = shifted_gap(u, &x.xs[0], &y.xs[0], v, w) else {
            return Ok(None);
        };
        if z.lo != z.hi {
            return Ok(None);
        }
        mid.push(z.lo.checked_ldexp(-1)?);
    }
    let r = Mass::new(&mid, maximum(&mid)?, w)?;
    let split = |mass: &Mass, xs: &[Float]| -> Result<_> {
        let n = B::integer(mass.ties as u64, w.max(64));
        let base = B::integer(1, w).div(&n)?;
        let tail = mass.below_max(xs, w)?.div(&mass.total)?.div(&n)?.neg();
        Ok((base, tail))
    };
    let (pa, pt) = split(a, x.xs)?;
    let (ra, rt) = split(&r, &mid)?;
    let mut change = None;
    let mut result = Vec::with_capacity(mid.len());
    for k in 0..mid.len() {
        let mut exact = B::integer(0, w);
        let mut residual = if x.xs[k] == x.xs[a.pivot] {
            exact = pa.clone();
            pt.clone()
        } else {
            a.weights[k].div(&a.total)?
        };
        if mid[k] == mid[r.pivot] {
            exact = exact.sub(&ra);
            residual = residual.sub(&rt);
        } else {
            residual = residual.sub(&r.weights[k].div(&r.total)?);
        }
        if !is_zero(&exact)
            && affinity.is_none()
            && let Some(v) = tails::corrected(&half(&exact)?, &half(&residual)?, p, m)?
        {
            result.push(v);
            continue;
        }
        let mut z = exact.add(&residual);
        if z.lo <= Float::zero(w)
            && z.hi >= Float::zero(w)
            && is_zero(&shifted_gap(
                &x.xs[k],
                &x.xs[a.pivot],
                &mid[k],
                &mid[r.pivot],
                w,
            )?)
        {
            if change.is_none() {
                change = Some(backward::partition_change(x.xs, &mid, a, &r, w, None)?);
            }
            // Matched numerator. Cancel identical weights in the two
            // sums before applying the reciprocal normalizers.
            z = a.weights[k]
                .mul(change.as_ref().unwrap())?
                .div(&a.total)?
                .div(&r.total)?;
        }
        if let Some(c) = affinity {
            z = z.mul(c)?
        }
        let Some(value) = round(&half(&z)?, p, m)? else {
            return Ok(None);
        };
        result.push(value);
    }
    Ok(Some(result))
}

impl Metric {
    // The loss gradients are half the softmax Jacobian applied to
    // −log(1+Q/P) or −sqrt(Q/P), with a further division by affinity
    // for the negative log overlap. Subtract the value at a maximum
    // first so a saturated leading component retains its derivative.
    fn gradient(
        self,
        x: Side<'_>,
        y: Side<'_>,
        affinity: Option<&B>,
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<Vec<Float>>> {
        let a = x.mass;
        let b = y.mass;
        let i = a.pivot;
        let w = a.total.lo.precision();
        let one = B::integer(1, w);
        let ratio = |j: usize| {
            b.weights[j]
                .mul(&a.total)?
                .div(&a.weights[j].mul(&b.total)?)
        };
        let r = ratio(i)?;
        let (base, scale) = match self {
            Self::JensenShannon => (log_tail(&r, w)?, r.div(&one.add(&r))?),
            _ => {
                let s = root(&r, w)?;
                (s.clone(), s)
            }
        };
        let mut terms = Vec::with_capacity(x.xs.len());
        for j in 0..x.xs.len() {
            let d = shifted_gap(&y.xs[j], &y.xs[i], &x.xs[j], &x.xs[i], w)?;
            let v = if is_zero(&d) {
                B::integer(0, w)
            } else if d.magnitude() <= one.lo {
                // Q_j/P_j = r exp(d). Keep the small difference from r.
                match self {
                    Self::JensenShannon => log_tail(&scale.mul(&expm1(&d, w)?)?, w)?.neg(),
                    _ => scale.mul(&expm1(&half(&d)?, w)?)?.neg(),
                }
            } else {
                let r = ratio(j)?;
                let value = match self {
                    Self::JensenShannon => log_tail(&r, w)?,
                    _ => root(&r, w)?,
                };
                base.sub(&value)
            };
            terms.push(v);
        }
        let mean = a.mean(&terms, w)?;
        let mut result = Vec::with_capacity(terms.len());
        for (term, weight) in terms.iter().zip(&a.weights) {
            let z = half(&term.sub(&mean).mul(weight)?.div(&a.total)?)?;
            let z = match affinity {
                Some(v) => z.div(v)?,
                None => z,
            };
            let Some(value) = round(&z, p, m)? else {
                return Ok(None);
            };
            result.push(value);
        }
        Ok(Some(result))
    }

    fn evaluate<const GRAD: bool>(
        self,
        xs: &[Float],
        ys: &[Float],
        p: u64,
        m: RoundingMode,
    ) -> Result<LossGradients> {
        if xs.len() != ys.len() {
            return Err(Error::Domain);
        }
        let (i, j) = (maximum(xs)?, maximum(ys)?);
        let p = p.max(1);
        let evaluate = |w: u64| -> Result<Option<LossGradients>> {
            let gaps = xs
                .iter()
                .zip(ys)
                .map(|(x, y)| shifted_gap(x, &xs[i], y, &ys[j], w))
                .collect::<Result<Vec<_>>>()?;
            if gaps.iter().all(is_zero) {
                let zeros = || Float::zeros(if GRAD { xs.len() } else { 0 }, p);
                let value = if matches!(self, Self::Affinity) {
                    B::integer(1, p).lo
                } else {
                    Float::zero(p)
                };
                return Ok(Some((value, zeros(), zeros())));
            }
            let (a, b) = (Mass::new(xs, i, w)?, Mass::new(ys, j, w)?);
            let classes = classes(&a, &b, &gaps, w)?;
            let x = Side { xs, mass: &a };
            let y = Side { xs: ys, mass: &b };
            let mut affinity = None;
            let loss = match self {
                Self::JensenShannon => round(&jensen_shannon(&classes, w)?, p, m)?,
                Self::Variation => return variation::<GRAD>(x, y, &classes, &gaps, p, m),
                Self::Triangular => below(triangular(&classes, w)?, 2, p, m)?,
                Self::HellingerSquared | Self::Affinity => {
                    let (h, c) = overlap(&classes, w)?;
                    // Since exact equality was excluded, 0 < C < 1.
                    let value = if matches!(self, Self::Affinity) {
                        c.clone()
                    } else {
                        h
                    };
                    affinity = Some(c);
                    below(value, 1, p, m)?
                }
                Self::Bhattacharyya => {
                    let (h, c) = overlap(&classes, w)?;
                    let loss = if h.hi < half(&B::integer(1, w))?.lo {
                        h.add(&near::remainder::<false>(&h.neg(), w)?)
                    } else {
                        B {
                            lo: c.hi.checked_ln(w, Up)?.neg(),
                            hi: c.lo.checked_ln(w, Down)?.neg(),
                        }
                    };
                    affinity = Some(c);
                    round(&loss, p, m)?
                }
            };
            let Some(loss) = loss else { return Ok(None) };
            if !GRAD {
                return Ok(Some((loss, Vec::new(), Vec::new())));
            }
            let gradient = |x, y| -> Result<Option<Vec<Float>>> {
                if matches!(self, Self::Triangular) {
                    return triangular_gradient(x, y, p, m);
                }
                // The affinity gradient is minus the Hellinger-squared
                // gradient. Reverse directed rounding before negation.
                let negate = matches!(self, Self::Affinity);
                let m = match (negate, m) {
                    (true, Down) => Up,
                    (true, Up) => Down,
                    _ => m,
                };
                let normalize = matches!(self, Self::Bhattacharyya);
                let mut v =
                    self.gradient(x, y, if normalize { affinity.as_ref() } else { None }, p, m)?;
                if v.is_none() && !matches!(self, Self::JensenShannon) {
                    v = geometric_gradient(
                        x,
                        y,
                        if normalize { None } else { affinity.as_ref() },
                        p,
                        m,
                    )?;
                }
                if negate && let Some(row) = &mut v {
                    for z in row {
                        if !z.is_zero() {
                            z.neg_assign();
                        }
                    }
                }
                Ok(v)
            };
            let Some(dx) = gradient(x, y)? else {
                return Ok(None);
            };
            let Some(dy) = gradient(y, x)? else {
                return Ok(None);
            };
            Ok(Some((loss, dx, dy)))
        };
        // Tiny changes in a nearly uniform distribution can give a
        // dyadic leading term whose next coefficient is thousands of
        // bits smaller. Limit the final wide pass by total row size.
        for extra in [48, 96, 256, 1024, 4096, 16384] {
            let w = p.saturating_add(extra);
            if w > 1 << 24 || (extra > 4096 && xs.len() as u64 > (1 << 22) / w) {
                break;
            }
            if let Some(answer) = evaluate(w)? {
                return Ok(answer);
            }
        }
        Err(Error::ResourceLimit)
    }
}

impl Float {
    /// Jensen–Shannon divergence of two softmax distributions in nats.
    /// For M = (P + Q)/2, returns (KL(P ∥ M) + KL(Q ∥ M))/2.
    /// The logit vectors must be finite, nonempty and equally long.
    pub fn checked_softmax_jensen_shannon_divergence(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        Ok(Metric::JensenShannon.evaluate::<false>(xs, ys, p, m)?.0)
    }

    /// [Jensen–Shannon divergence](Self::checked_softmax_jensen_shannon_divergence)
    /// and its gradients with respect to both input logit vectors, in input order.
    pub fn checked_softmax_jensen_shannon_divergence_with_gradients(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>, Vec<Self>)> {
        Metric::JensenShannon.evaluate::<true>(xs, ys, p, m)
    }

    /// Squared Hellinger distance of the two softmax distributions,
    /// ½ Σ (√Pᵢ − √Qᵢ)². Inputs must be finite, nonempty and equally long.
    pub fn checked_softmax_squared_hellinger_distance(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        Ok(Metric::HellingerSquared.evaluate::<false>(xs, ys, p, m)?.0)
    }

    /// [Squared Hellinger distance](Self::checked_softmax_squared_hellinger_distance)
    /// and its gradients with respect to both logit vectors, in input order.
    pub fn checked_softmax_squared_hellinger_distance_with_gradients(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>, Vec<Self>)> {
        Metric::HellingerSquared.evaluate::<true>(xs, ys, p, m)
    }

    /// Bhattacharyya distance in nats, −ln Σ √(PᵢQᵢ), between two softmax
    /// distributions. Inputs must be finite, nonempty and equally long.
    pub fn checked_softmax_bhattacharyya_distance(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        Ok(Metric::Bhattacharyya.evaluate::<false>(xs, ys, p, m)?.0)
    }

    /// [Bhattacharyya distance](Self::checked_softmax_bhattacharyya_distance)
    /// and its gradients with respect to both logit vectors, in input order.
    pub fn checked_softmax_bhattacharyya_distance_with_gradients(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>, Vec<Self>)> {
        Metric::Bhattacharyya.evaluate::<true>(xs, ys, p, m)
    }

    /// Bhattacharyya coefficient Σ √(PᵢQᵢ) for two softmax distributions.
    /// Inputs must be finite, nonempty and equally long.
    pub fn checked_softmax_bhattacharyya_coefficient(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        Ok(Metric::Affinity.evaluate::<false>(xs, ys, p, m)?.0)
    }

    /// [Bhattacharyya coefficient](Self::checked_softmax_bhattacharyya_coefficient)
    /// and gradients for both logit vectors.
    pub fn checked_softmax_bhattacharyya_coefficient_with_gradients(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>, Vec<Self>)> {
        Metric::Affinity.evaluate::<true>(xs, ys, p, m)
    }

    /// Triangular discrimination Σ (Pᵢ − Qᵢ)² / (Pᵢ + Qᵢ) for two softmax distributions.
    /// Inputs must be finite, nonempty and equally long.
    pub fn checked_softmax_triangular_discrimination(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        Ok(Metric::Triangular.evaluate::<false>(xs, ys, p, m)?.0)
    }

    /// [Triangular discrimination](Self::checked_softmax_triangular_discrimination)
    /// and gradients for both logit vectors.
    pub fn checked_softmax_triangular_discrimination_with_gradients(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>, Vec<Self>)> {
        Metric::Triangular.evaluate::<true>(xs, ys, p, m)
    }

    /// Total variation distance ½ Σ |Pᵢ − Qᵢ| for two softmax distributions.
    /// Inputs must be finite, nonempty and equally long.
    pub fn checked_softmax_total_variation_distance(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        Ok(Metric::Variation.evaluate::<false>(xs, ys, p, m)?.0)
    }

    /// [Total variation distance ½](Self::checked_softmax_total_variation_distance)
    /// and gradients for both logit vectors. At ties Pᵢ = Qᵢ the absolute-value subgradient is zero.
    pub fn checked_softmax_total_variation_distance_with_gradients(
        xs: &[Self],
        ys: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>, Vec<Self>)> {
        Metric::Variation.evaluate::<true>(xs, ys, p, m)
    }
}
