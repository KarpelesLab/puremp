//! Weighted log-sum-exp with exact cancellation at equal logits.
use super::{Float, RoundingMode, iflt, reduce::BoundsSum, stable::round_interval};
use crate::{Error, Result, special::bounds::Bounds as B};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::vec::Vec;
use core::{borrow::Borrow, cmp::Ordering};

struct Group<'a> {
    logit: &'a Float,
    weights: &'a [&'a Float],
}

impl Group<'_> {
    fn add(&self, pivot: &Float, w: u64, sum: &mut BoundsSum) -> Result<()> {
        // Near the pivot, add the constant parts directly to the
        // exact bins. Opposite weights can cancel to thousands of bits.
        let shift = self.logit.checked_sub(pivot, w, Down)?;
        let near = shift >= iflt(-1, 1);
        if near {
            for y in self.weights {
                sum.push(&B::point(y))?;
            }
            if shift.is_zero() {
                return Ok(());
            }
        }
        let upper = self.logit.checked_sub(pivot, w, Up)?;
        let exact = shift == upper;
        let lo = if !near {
            shift.checked_exp(w, Down)?
        } else if exact && shift >= iflt(-1, 1).checked_ldexp(-32)? {
            // An exact linear term can also cancel, as in a second
            // finite difference. Preserve the quadratic remainder.
            let linear = B::point(&shift);
            for y in self.weights {
                sum.push_product(&linear, y)?;
            }
            shift.checked_expm1mx(w, Down)?
        } else {
            shift.checked_expm1(w, Down)?
        };
        let hi = if exact {
            lo.next_up()
        } else if near {
            upper.checked_expm1(w, Up)?
        } else {
            upper.checked_exp(w, Up)?
        };
        let factor = B { lo, hi };
        if let [weight] = self.weights {
            sum.push_product(&factor, weight)
        } else {
            // Compress repeated logits before the interval product.
            // In particular a very small residual from a large positive
            // and negative weight keeps the precision of that residual.
            let weight = B::at(|m| Ok(Float::reduce(self.weights, None, w, m, true)?.0))?;
            sum.push(&factor.mul(&weight)?)
        }
    }
}

// Enclose Σ w_i exp(x_i - h) − center. Subtract the integer before
// rounding so even a very small displacement from ±1 survives.
fn scaled<const PAR: bool>(groups: &[Group<'_>], w: u64, center: i8) -> Result<B> {
    let pivot = groups[0].logit;
    let accumulate = |r: core::ops::Range<usize>| -> Result<BoundsSum> {
        let mut sum = BoundsSum::default();
        for group in &groups[r] {
            group.add(pivot, w, &mut sum)?;
        }
        Ok(sum)
    };
    let n = groups.len();
    #[cfg(feature = "parallel")]
    let mut sum = if PAR && crate::parallel::workers(n, 16) > 1 {
        let mut sum = BoundsSum::default();
        for part in crate::parallel::chunks(n, 16, accumulate) {
            sum.merge(part?);
        }
        sum
    } else {
        accumulate(0..n)?
    };
    #[cfg(not(feature = "parallel"))]
    let mut sum = accumulate(0..n)?;
    if center != 0 {
        sum.push(&B::point(&iflt(-i64::from(center), w)))?;
    }
    sum.finish(w)
}

pub(crate) fn signed_log_sum<const PAR: bool>(
    xs: &[impl Borrow<Float>],
    weights: &[impl Borrow<Float>],
    p: u64,
    m: RoundingMode,
) -> Result<Option<(Float, i8)>> {
    if xs.len() != weights.len() {
        return Err(Error::Domain);
    }
    let p = p.max(1);
    if p > (1 << 24) - 64 {
        return Err(Error::ResourceLimit);
    }
    let mut row = Vec::with_capacity(xs.len());
    for (x, b) in xs.iter().zip(weights) {
        let (x, b) = (x.borrow(), b.borrow());
        if !x.is_finite() || !b.is_finite() {
            return Err(Error::Domain);
        }
        if !b.is_zero() {
            row.push((x, b));
        }
    }
    row.sort_unstable_by(|a, b| b.0.partial_cmp(a.0).unwrap());
    let coeffs: Vec<_> = row.iter().map(|x| x.1).collect();
    let mut start = 0;
    let mut groups = Vec::new();
    for group in row.chunk_by(|a, b| a.0 == b.0) {
        let weights = &coeffs[start..start + group.len()];
        start += group.len();
        if group.len() > 1 && Float::reduce(weights, None, 2, Down, true)?.0.is_zero() {
            continue;
        }
        groups.push(Group {
            logit: group[0].0,
            weights,
        });
    }
    let Some(first) = groups.first() else {
        return Ok(None);
    };
    let pivot = first.logit;
    if groups.len() == 1 {
        let (weight, dir) = Float::reduce(first.weights, None, 2, Down, true)?;
        if dir == Ordering::Equal && weight.abs() == iflt(1, 2) {
            return Ok(Some((
                pivot.checked_round(p, m)?,
                if weight.is_sign_negative() { -1 } else { 1 },
            )));
        }
    }
    for extra in [64, 128, 256, 1024, 4096, 16384] {
        let w = p + extra;
        if w > 1 << 24 || (extra > 4096 && groups.len() as u64 > (1 << 22) / w) {
            break;
        }
        let raw = scaled::<PAR>(&groups, w, 0)?;
        let zero = Float::zero(w);
        let (mass, sign) = if raw.lo > zero {
            (raw, 1)
        } else if raw.hi < zero {
            (raw.neg(), -1)
        } else {
            continue;
        };
        let one = iflt(1, w);
        let tiny = one.checked_ldexp(-32)?;
        let log = if mass.lo <= one.add(&tiny, w, Up) && mass.hi >= one.sub(&tiny, w, Down) {
            let residual = scaled::<PAR>(&groups, w, sign)?;
            let delta = if sign < 0 { residual.neg() } else { residual };
            if delta.lo <= one.neg() {
                continue;
            }
            B {
                lo: delta.lo.checked_log1p(w, Down)?,
                hi: delta.hi.checked_log1p(w, Up)?,
            }
        } else {
            B {
                lo: mass.lo.checked_ln(w, Down)?,
                hi: mass.hi.checked_ln(w, Up)?,
            }
        };
        let result = B {
            lo: pivot.checked_add(&log.lo, w, Down)?,
            hi: pivot.checked_add(&log.hi, w, Up)?,
        };
        // With dyadic logits and weights, a dyadic answer z would
        // give a linear relation between exponentials of distinct
        // algebraic numbers after adjoining ±exp(z). By Lindemann–
        // Weierstrass only the unit singleton handled above permits
        // that. Both finite dyadic endpoints are therefore strict.
        if let Some(value) = round_interval(&result, p, m, true, true)? {
            return Ok(Some((value, sign)));
        }
    }
    Err(Error::ResourceLimit)
}

impl Float {
    /// Correctly rounded logarithm of the absolute value of Σ wᵢ exp(xᵢ)
    /// and the sign of the sum, +1 or −1. Returns `None` for an exact
    /// zero, including empty input. Both slices must have the same
    /// length and all arguments must be finite. An unresolved rounding
    /// or cancellation at the working precision limit gives
    /// [`Error::ResourceLimit`].
    ///
    /// ```
    /// use puremp::{Float as F, RoundingMode::Nearest};
    /// let f = |x| F::from_f64(x, 80, Nearest);
    /// let x = [f(10000.), f(3.), f(10000.)];
    /// let w = [f(1.), f(-1.), f(-1.)];
    /// assert_eq!(F::checked_signed_logsumexp(&x, &w, 80, Nearest)?, Some((f(3.), -1)));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_signed_logsumexp(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<(Self, i8)>> {
        signed_log_sum::<false>(xs, weights, p, m)
    }

    /// As [`Self::checked_signed_logsumexp`], sharing independent
    /// exponential evaluations across the configured workers.
    #[cfg(feature = "parallel")]
    pub fn checked_signed_logsumexp_parallel(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<(Self, i8)>> {
        signed_log_sum::<true>(xs, weights, p, m)
    }

    /// Natural log of Σ wᵢ exp(xᵢ) with one final rounding. Negative
    /// weights are permitted. A nonpositive sum gives [`Error::Domain`].
    /// For either sign use [`Self::checked_signed_logsumexp`].
    pub fn checked_weighted_logsumexp(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        match Self::checked_signed_logsumexp(xs, weights, p, m)? {
            Some((x, 1)) => Ok(x),
            _ => Err(Error::Domain),
        }
    }
}
