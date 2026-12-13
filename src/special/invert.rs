//! Certified inversion on a positive, unbounded binary grid.
use super::*;
use core::cmp::Ordering::{self, Equal, Greater, Less};

/// Compare test points to the exact positive root. First locate its binade,
/// then its two adjacent p-bit floats and, for ties-to-even, their midpoint.
/// Neither the final rounding step nor an exact root needs extra guard bits.
pub(super) fn positive(
    p: u64,
    mode: RoundingMode,
    negative: bool,
    mut compare: impl FnMut(&Float) -> Result<Ordering>,
) -> Result<Float> {
    let w = p + 1;
    let pow = |e| Float::from_int_exp(&Int::ONE, e, w, Nearest);
    let sign = |x: Float| if negative { -x } else { x };
    let mut a = 0;
    let mut b = 0;
    let step = match compare(&pow(0))? {
        Less => 1,
        Greater => -1,
        Equal => return Ok(sign(num(1, p))),
    };
    for i in 0..=16 {
        let e = step << i;
        match compare(&pow(e))? {
            Less => a = e,
            Greater => b = e,
            Equal => return Ok(sign(pow(e).round(p, mode))),
        }
        if a < b {
            break;
        }
    }
    if a >= b {
        return Err(Error::ResourceLimit);
    }
    while b - a > 1 {
        let e = a + (b - a) / 2;
        match compare(&pow(e))? {
            Less => a = e,
            Greater => b = e,
            Equal => return Ok(sign(pow(e).round(p, mode))),
        }
    }
    let (mut lo, mut hi) = (pow(a), pow(b));
    let half = pow(-1);
    for _ in 1..p {
        let mid = (&lo + &hi) * &half;
        match compare(&mid)? {
            Less => lo = mid,
            Greater => hi = mid,
            Equal => return Ok(sign(mid).round(p, mode)),
        }
    }
    let value = match mode {
        Nearest => {
            let mid = (&lo + &hi) * &half;
            match compare(&mid)? {
                Less => hi,
                Greater => lo,
                Equal => mid,
            }
        }
        RoundingMode::TowardZero => lo,
        RoundingMode::AwayFromZero => hi,
        TowardNegative if negative => hi,
        TowardPositive if !negative => hi,
        _ => lo,
    };
    Ok(sign(value).round(p, mode))
}

fn invert(
    a: &Float,
    b: Option<&Float>,
    q: &Float,
    p: u64,
    mode: RoundingMode,
    upper: bool,
) -> Result<Float> {
    if let Some(b) = b {
        work(p, &[a, b], q)?;
    } else {
        work(p, &[a], q)?;
    }
    let one = num(1, 1);
    if (q.is_sign_negative() && !q.is_zero()) || q > &one {
        return Err(Error::Domain);
    }
    if q.is_zero() || q == &one {
        return Ok(if q.is_zero() != upper {
            Float::zero(p)
        } else if b.is_some() {
            num(1, p)
        } else {
            Float::infinity(p)
        });
    }
    if b.is_none() && a == &one {
        // P(1,x) = -expm1(-x). Reverse the directed rounding on negation.
        let opposite = match mode {
            TowardNegative => TowardPositive,
            TowardPositive => TowardNegative,
            _ => mode,
        };
        let log = if upper {
            q.checked_ln(p, opposite)?
        } else {
            q.neg().checked_log1p(p, opposite)?
        };
        return Ok(-log);
    }
    // Only the comparison with q matters. Rounding down to q's own
    // precision resolves both strict inequalities unless the result is q.
    // Rounding up in that case distinguishes equality from a larger value.
    positive(p, mode, false, |x| {
        let at = |m| {
            let w = q.precision();
            match (b, upper) {
                (None, false) => a.checked_gamma_p(x, w, m),
                (None, true) => a.checked_gamma_q(x, w, m),
                (Some(b), false) => a.checked_regularized_beta(b, x, w, m),
                (Some(b), true) => a.checked_regularized_beta_complement(b, x, w, m),
            }
        };
        let mut cmp = at(TowardNegative)?.partial_cmp(q).unwrap();
        if cmp == Equal {
            cmp = at(TowardPositive)?.partial_cmp(q).unwrap();
        }
        Ok(if upper { cmp.reverse() } else { cmp })
    })
}

impl Float {
    /// Correctly rounded nonnegative x solving P(self,x) = q.
    /// The shape must be positive and 0 ≤ q ≤ 1. The endpoint q = 1
    /// gives +∞. Interior roots outside the search interval from 2⁻⁶⁵⁵³⁶
    /// to 2⁶⁵⁵³⁶ or unresolved forward evaluations can return
    /// [`Error::ResourceLimit`]. See [`crate::special`] for other limits.
    pub fn checked_gamma_p_inv(&self, q: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        invert(self, None, q, p, mode, false)
    }

    /// Correctly rounded nonnegative x solving Q(self,x) = q, with
    /// q = 0 giving +∞. Evaluates the upper tail directly. See
    /// [`Float::checked_gamma_p_inv`] for input and resource limits.
    pub fn checked_gamma_q_inv(&self, q: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        invert(self, None, q, p, mode, true)
    }

    /// Correctly rounded x ∈ `[0,1]` solving Iₓ(self,b) = q for positive
    /// shapes and 0 ≤ q ≤ 1. See [`Float::checked_gamma_p_inv`] for limits.
    pub fn checked_regularized_beta_inv(
        &self,
        b: &Float,
        q: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        invert(self, Some(b), q, p, mode, false)
    }

    /// Correctly rounded x ∈ `[0,1]` solving 1 − Iₓ(self,b) = q. Avoids
    /// rounding 1 − q. See [`Float::checked_regularized_beta_inv`].
    pub fn checked_regularized_beta_complement_inv(
        &self,
        b: &Float,
        q: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        invert(self, Some(b), q, p, mode, true)
    }
}
