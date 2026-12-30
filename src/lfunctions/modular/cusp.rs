//! Certified Mellin integrals of holomorphic level-one cusp forms.

use super::{ModularFormBasis, QExpansion};
use crate::{Error, Float, Rational, Result, RoundingMode, special::bounds::Bounds as B};
use alloc::{vec, vec::Vec};

mod central;
mod operators;
mod periods;
use central::Central;

pub(super) use operators::trace_at;
pub use operators::{HeckeEigenforms, HeckeEmbeddings};
pub use periods::{CriticalPeriods, HeckePeriodRelations, ManinRelations};

const MAX_PRECISION: u64 = 4096;
const MAX_WORK: u64 = 8192;
const MAX_COORDINATE_BITS: u64 = 1 << 16;
const MAX_BIT_STEPS: u64 = 1 << 30;

/// A rational linear combination of level-one cusp forms of even weight k.
///
/// The critical integers are 1 through k−1 in the classical
/// normalization L(f,s) = ∑ a(n)/nˢ.
#[doc = include_str!("../../../docs/cusp_l.md")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelOneCuspForm {
    weight: u32,
    coordinates: Vec<Rational>,
}

impl ModularFormBasis {
    /// Recover the unique basis combination matching the supplied prefix.
    /// Checks every supplied coefficient as in [`Self::decompose`]. The
    /// weight must be even and positive, and the constant term must vanish.
    /// Subsequent evaluations are for the recovered combination. A finite
    /// prefix alone cannot establish the modularity of an unknown series.
    pub fn cusp_form(&self, f: &QExpansion) -> Result<LevelOneCuspForm> {
        let weight = self.weight();
        if weight == 0 || !weight.is_multiple_of(2) {
            return Err(Error::Domain);
        }
        let coordinates = self.decompose(f)?;
        if coordinates.first().is_some_and(|x| !x.is_zero()) {
            return Err(Error::Domain);
        }
        Ok(LevelOneCuspForm {
            weight,
            coordinates,
        })
    }
}

impl LevelOneCuspForm {
    /// Ramanujan's weight-12 discriminant Δ, with first coefficient one.
    pub fn discriminant() -> Self {
        Self {
            weight: 12,
            coordinates: vec![Rational::ZERO, Rational::ONE],
        }
    }

    /// Even weight k.
    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// Sign (−1)^(k/2) of the functional equation.
    pub fn root_number(&self) -> i32 {
        if self.weight.is_multiple_of(4) { 1 } else { -1 }
    }

    /// Exact coefficients through qᴺ, with N at most 8192.
    pub fn q_expansion(&self, through: usize) -> Result<QExpansion> {
        if through > 8192 {
            return Err(Error::ResourceLimit);
        }
        let mut terms = self
            .coordinates
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero());
        let Some((j, c)) = terms.next() else {
            return QExpansion::new(0, vec![Rational::ZERO; through + 1]);
        };
        if terms.next().is_none() {
            let f = super::basis::element(self.weight, j, through)?;
            return if c == &Rational::ONE {
                Ok(f)
            } else {
                f.scale(c)
            };
        }
        if let Some(expansion) = self.trace_expansion(through)? {
            return Ok(expansion);
        }
        let order = through.max(self.coordinates.len().saturating_sub(1));
        let basis = ModularFormBasis::new(self.weight, order)?;
        let expansion = basis.compose(&self.coordinates)?;
        if order == through {
            Ok(expansion)
        } else {
            expansion.truncate(through as i32)
        }
    }

    /// Correctly rounded L(f,s) at a critical integer 1 ≤ s < k.
    pub fn checked_l(&self, s: u32, p: u64, mode: RoundingMode) -> Result<Float> {
        Ok(self.critical(Some(s), false, p, mode)?.remove(0))
    }

    /// Correctly rounded Λ(f,s) = (2π)^(−s) Γ(s) L(f,s) for 1 ≤ s < k.
    pub fn checked_completed_l(&self, s: u32, p: u64, mode: RoundingMode) -> Result<Float> {
        Ok(self.critical(Some(s), true, p, mode)?.remove(0))
    }

    /// All L(f,s) in increasing order, starting at s=1. Shares the
    /// q-expansion, exponential factors and incomplete gamma recurrences.
    pub fn checked_critical_values(&self, p: u64, mode: RoundingMode) -> Result<Vec<Float>> {
        self.critical(None, false, p, mode)
    }

    /// All Λ(f,s) in increasing order, starting at s=1.
    pub fn checked_completed_critical_values(
        &self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Vec<Float>> {
        self.critical(None, true, p, mode)
    }

    fn critical(
        &self,
        s: Option<u32>,
        completed: bool,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Vec<Float>> {
        if p == 0 || s.is_some_and(|s| s == 0 || s >= self.weight) {
            return Err(Error::Domain);
        }
        if p > MAX_PRECISION {
            return Err(Error::ResourceLimit);
        }
        let k = self.weight as usize;
        let (lo, hi) = s.map_or((1, k - 1), |j| (j as usize, j as usize));
        if self.coordinates.iter().all(Rational::is_zero)
            || (self.root_number() < 0 && lo == hi && 2 * lo == k)
        {
            return Ok(Float::zeros(hi - lo + 1, p));
        }
        let tail = self.tail_bound()?;
        // A central transform is optional. In particular, its cancellations
        // must never prevent the direct method from certifying a value.
        if let Some(plan) = Central::for_evaluation(self.weight, s, p)
            && let Ok(rows) = self.enclose(lo, hi, completed, p + 48, &tail, Some(&plan))
            && let Some(result) = rounded(rows, p, mode)
        {
            return Ok(result);
        }
        for extra in [0, 64, 256, 1024, 4096] {
            let w = (p + 48 + extra).min(MAX_WORK);
            let rows = self.enclose(lo, hi, completed, w, &tail, None)?;
            if let Some(result) = rounded(rows, p, mode) {
                return Ok(result);
            }
        }
        Err(Error::ResourceLimit)
    }

    // Bound the absolute coefficient sum at ρ = 1/4. The norm is
    // submultiplicative, and E4, E6, Δ have norms below 2^13, 2^20,
    // 2^11 respectively. See the integral and tail proof in cusp_l.md.
    fn tail_bound(&self) -> Result<Tail> {
        let mut bits = 0;
        let mut scale = i64::MIN;
        let mut majorant = i64::MIN;
        let mut count = 0usize;
        for (j, x) in self.coordinates.iter().enumerate() {
            if x.is_zero() {
                continue;
            }
            let num = x.numerator().bit_len();
            let den = x.denominator().bit_len();
            bits += u64::from(num) + u64::from(den);
            if bits > MAX_COORDINATE_BITS {
                return Err(Error::ResourceLimit);
            }
            let exp = i64::from(num) - i64::from(den) + 1;
            let j = j as i64;
            let b = i64::from(self.weight % 4 == 2);
            let a = (i64::from(self.weight) - 12 * j - 6 * b) / 4;
            scale = scale.max(exp);
            majorant = majorant.max(exp + 13 * a + 20 * b + 11 * j);
            count += 1;
        }
        majorant += i64::from(count.next_power_of_two().ilog2());
        Ok(Tail { scale, majorant })
    }

    fn enclose(
        &self,
        lo: usize,
        hi: usize,
        completed: bool,
        w: u64,
        tail: &Tail,
        plan: Option<&Central>,
    ) -> Result<Vec<B>> {
        let k = self.weight as usize;
        let max_order = plan.map_or(hi.max(k - lo), |c| k - c.first);
        // The first omitted n satisfies 6n ≥ k, and the omitted
        // completed sum is ≤ 2^(scale − w − k).
        let first_omitted = ((tail.majorant - tail.scale) as u64 + 1 + w + k as u64).div_ceil(6);
        if first_omitted * max_order as u64 * w > MAX_BIT_STEPS {
            return Err(Error::ResourceLimit);
        }
        let f = self.q_expansion(first_omitted as usize - 1)?;
        let two_pi = B::at(|r| Float::checked_pi(w, r)?.checked_ldexp(1))?;
        let moments = integrate(&f, max_order, w, &two_pi)?;
        let radius = B::integer(1, w)
            .lo
            .checked_ldexp(tail.majorant + 1 - 6 * first_omitted as i64)?;
        let pair = |j: usize| {
            if self.root_number() > 0 {
                moments[j].add(&moments[k - j])
            } else {
                moments[j].sub(&moments[k - j])
            }
            .widen(&radius)
        };
        let central = plan.map(|c| {
            (
                c,
                (c.first..c.first + c.count).map(pair).collect::<Vec<_>>(),
            )
        });
        let mut values = Vec::with_capacity(hi - lo + 1);
        let mut scale = two_pi.clone();
        for j in 1..=hi {
            if j >= lo {
                if self.root_number() < 0 && 2 * j == k {
                    values.push(B::integer(0, w));
                } else {
                    let value = if let Some((c, v)) = &central {
                        c.restore(v, j, w)?
                    } else {
                        pair(j)
                    };
                    values.push(if completed { value } else { value.mul(&scale)? });
                }
            }
            if !completed && j < hi {
                scale = scale.mul(&two_pi)?.div(&B::integer(j as u64, w))?;
            }
        }
        Ok(values)
    }
}

fn rounded(rows: Vec<B>, p: u64, mode: RoundingMode) -> Option<Vec<Float>> {
    rows.into_iter()
        .map(|v| {
            let a = v.lo.round(p, mode);
            let b = v.hi.round(p, mode);
            (a == b && a.is_sign_negative() == b.is_sign_negative()).then_some(a)
        })
        .collect()
}

// The largest coordinate has magnitude below 2^scale. The absolute
// coefficient sum at 1/4 is bounded by 2^majorant.
struct Tail {
    scale: i64,
    majorant: i64,
}

// M_j = ∫₁^∞ f(iy) y^(j−1) dy, omitting the Fourier tail.
// For x = 2πn, integration by parts gives I_1 = exp(−x)/x,
// I_{j+1} = (exp(−x) + j I_j)/x. Carry a(n) inside the recurrence.
fn integrate(f: &QExpansion, order: usize, w: u64, two_pi: &B) -> Result<Vec<B>> {
    let q = two_pi.neg().exp()?;
    let mut qn = B::integer(1, w);
    let mut moments = vec![B::integer(0, w); order + 1];
    let reciprocal = B::integer(1, w).div(two_pi)?;
    for (n, a) in f.coefficients().iter().enumerate().skip(1) {
        qn = qn.mul(&q)?;
        if a.is_zero() {
            continue;
        }
        let base = B::at(|r| Ok(Float::from_rational(a, w, r)))?.mul(&qn)?;
        let step = reciprocal.div(&B::integer(n as u64, w))?;
        let mut term = base.mul(&step)?;
        for (j, moment) in moments.iter_mut().enumerate().skip(1) {
            *moment = moment.add(&term);
            if j < order {
                term = term.mul(&B::integer(j as u64, w))?.add(&base).mul(&step)?;
            }
        }
    }
    Ok(moments)
}
