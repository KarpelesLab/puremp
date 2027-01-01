//! Rounding relative entropy and its gradients at a saturated prediction.
use super::*;
mod products;
use crate::float::stable::round_interval;

// If the correction has a certified sign, a coincident endpoint is
// strict even when the correction is millions of bits below the anchor.
pub(super) fn corrected(base: &B, change: &B, p: u64, m: RoundingMode) -> Result<Option<Float>> {
    let w = base.lo.precision();
    let value = B {
        lo: base.lo.checked_add(&change.lo, w, Down)?,
        hi: base.hi.checked_add(&change.hi, w, Up)?,
    };
    let zero = Float::zero(1);
    if value.lo.is_zero() && value.hi.is_zero() {
        return Ok(Some(Float::zero(p)));
    }
    round_interval(
        &value,
        p,
        m,
        change.lo > zero && value.lo == base.lo,
        change.hi < zero && value.hi == base.hi,
    )
}

// With r maxima and S the sum of their gaps, write r E_p d = S + ε.
// Group equal exponents before summing their signed coefficients.
pub(super) struct Split {
    pub(super) center: B,
    pub(super) residual: B,
    count: B,
    sum: B,
    tail: B,
    scaled_residual: B,
    groups: Vec<(usize, usize, B)>,
}

impl Split {
    pub(super) fn new(a: &Mass, xs: &[Float], gaps: &[B], w: u64) -> Result<Self> {
        let count = B::integer(a.ties as u64, w.max(64));
        let tail = a.below_max(xs, w)?;
        let mut max_sum = BoundsSum::default();
        for (x, d) in xs.iter().zip(gaps) {
            if x == &xs[a.pivot] {
                max_sum.push(d)?;
            }
        }
        let sum = max_sum.finish(w)?;
        let center = sum.div(&count)?;
        let mut order: Vec<_> = (0..xs.len()).filter(|&k| xs[k] != xs[a.pivot]).collect();
        order.sort_unstable_by(|&i, &j| xs[i].partial_cmp(&xs[j]).unwrap());
        let mut rem = BoundsSum::default();
        let mut groups = Vec::new();
        for group in order.chunk_by(|&i, &j| xs[i] == xs[j]) {
            let mut coeff = BoundsSum::default();
            for &k in group {
                coeff.push_scaled(&gaps[k], &Int::from(a.ties))?;
            }
            coeff.push_scaled(&sum, &Int::from(group.len()).neg())?;
            let term = coeff.finish(w)?;
            rem.push(&term.mul(&a.weights[group[0]])?)?;
            groups.push((group[0], group.len(), term));
        }
        let scaled_residual = rem.finish(w)?.div(&a.total)?;
        let residual = scaled_residual.div(&count)?;
        Ok(Self {
            center,
            residual,
            count,
            sum,
            tail,
            scaled_residual,
            groups,
        })
    }

    pub(super) fn gradient(
        &self,
        a: &Mass,
        xs: &[Float],
        gaps: &[B],
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<Vec<Float>>> {
        let mut out = Vec::with_capacity(xs.len());
        let square = self.count.mul(&self.count)?;
        for ((x, d), u) in xs.iter().zip(gaps).zip(&a.weights) {
            let diff = d.mul(&self.count)?.sub(&self.sum);
            let value = if x == &xs[a.pivot] {
                // With K=r d−S and A=r+t the leading part is K/r².
                // The correction is −(r ε + K t)/(r² A).
                let leading = diff.div(&square)?;
                let correction = self
                    .scaled_residual
                    .mul(&self.count)?
                    .add(&self.tail.mul(&diff)?)
                    .div(&square.mul(&a.total)?)?
                    .neg();
                if let Some(y) = corrected(&leading, &correction, p, m)? {
                    Some(y)
                } else {
                    // Combine the linear terms of ε and K t before
                    // multiplication. Their leading exponent may cancel.
                    let w = a.total.lo.precision();
                    let mut linear = BoundsSum::default();
                    for (k, n, c) in &self.groups {
                        let mut s = BoundsSum::default();
                        s.push(c)?;
                        s.push_scaled(&diff, &Int::from(*n))?;
                        linear.push(&s.finish(w)?.mul(&a.weights[*k])?)?;
                    }
                    let num = linear
                        .finish(w)?
                        .mul(&self.count)?
                        .add(&self.tail.mul(&self.tail)?.mul(&diff)?);
                    let den = square.mul(&a.total)?.mul(&a.total)?;
                    let trial = corrected(&leading, &num.div(&den)?.neg(), p, m)?;
                    // Only expand products for an unresolved boundary.
                    if trial.is_some() {
                        trial
                    } else {
                        let r = Int::from(a.ties);
                        let mut terms = Vec::with_capacity(self.groups.len());
                        for (k, n, c) in self.groups.iter().rev() {
                            let mut linear = BoundsSum::default();
                            linear.push_scaled(c, &r)?;
                            linear.push_scaled(&diff, &r.mul_u64(*n as u64))?;
                            terms.push(products::Term {
                                key: xs[*k].clone(),
                                weight: &a.weights[*k],
                                left: *n,
                                right: *n,
                                linear: linear.finish(w)?,
                            });
                        }
                        products::resolve(&terms, &xs[a.pivot], &diff, true, |num| {
                            corrected(&leading, &num.div(&den)?.neg(), p, m)
                        })?
                    }
                }
            } else {
                round(
                    &diff
                        .sub(&self.scaled_residual)
                        .mul(u)?
                        .div(&a.total.mul(&self.count)?)?,
                    p,
                    m,
                )?
            };
            let Some(value) = value else {
                return Ok(None);
            };
            out.push(value);
        }
        Ok(Some(out))
    }
}

// At a maximum shared by both vectors, write A=r+t and B=s+u.
// Then 1/B − 1/A = (r−s)/(rs) + (s²t−r²u−(r−s)tu)/(rs A B).
pub(super) fn shared_max(
    a: &Mass,
    b: &Mass,
    xs: &[Float],
    ys: &[Float],
    p: u64,
    m: RoundingMode,
) -> Result<Option<Float>> {
    let w = a.total.lo.precision();
    let r = B::integer(a.ties as u64, w.max(64));
    let s = B::integer(b.ties as u64, w.max(64));
    let t = a.below_max(xs, w)?;
    let u = b.below_max(ys, w)?;
    let rs = r.mul(&s)?;
    let diff = r.sub(&s);
    let base = diff.div(&rs)?;
    let rem = t
        .mul(&s)?
        .mul(&s)?
        .sub(&u.mul(&r)?.mul(&r)?)
        .sub(&t.mul(&u)?.mul(&diff)?);
    let den = a.total.mul(&b.total)?.mul(&rs)?;
    let test = |num: &B| corrected(&base, &num.div(&den)?, p, m);
    if let Some(y) = test(&rem)? {
        return Ok(Some(y));
    }
    let Some(terms) = products::shared(xs, a, ys, b, w)? else {
        return Ok(None);
    };
    products::resolve(&terms, &Float::zero(w), &diff.neg(), false, test)
}
