//! Enclose f′/f from a shared value and derivative, keeping known
//! simple poles separate until the final rounding decision.
use super::super::{refine_optional, special::finish};
use super::{
    B, C, Error, Float, Nearest, Pair, Progressions, Result, RoundingMode, Up, add, div, inverse,
    mul, polygamma, start, sub,
};

// The enclosure can contain the origin even at a nonzero value of f.
// Retry at higher precision until the denominator is strictly positive.
fn quotient((v, d): (Pair, Pair)) -> Result<Option<Pair>> {
    let norm = v.0.mul(&v.0)?.add(&v.1.mul(&v.1)?);
    if norm.lo.is_zero() || norm.lo.is_sign_negative() {
        return Ok(None);
    }
    Ok(Some(div(mul(&d, &(v.0, v.1.neg()))?, &norm)?))
}

fn point(s: &C, w: u64) -> Pair {
    (
        B::point(&s.re.round(w, Nearest)),
        B::point(&s.im.round(w, Nearest)),
    )
}

// A logarithmic derivative has residue equal to the order of the
// zero (negative for a pole). The only overlapping poles here are
// at zero, from a primitive zero and missing Euler factors.
pub(crate) struct LogDerivative {
    regular: Pair,
    pole: Option<(Pair, i32)>,
}

impl LogDerivative {
    pub(crate) fn ordinary(pair: (Pair, Pair)) -> Result<Option<Self>> {
        Ok(quotient(pair)?.map(|regular| Self {
            regular,
            pole: None,
        }))
    }

    pub(crate) fn riemann(s: &C, w: u64) -> Result<Option<Self>> {
        if s.re <= Float::from_f64(-0.5, 1, Nearest) {
            return Self::reflected(s, 1, 0, true, w, |t| {
                Progressions::derivative(t, 1, w)?.pair(1, false)
            });
        }
        if s.im.is_zero() && s.re == Float::from_f64(1., 1, Nearest) {
            return Err(Error::Domain);
        }
        let mut plan = Progressions::derivative(s, 1, w)?;
        if !plan.near_pole() {
            return Self::ordinary(plan.pair(1, false)?);
        }
        let one = B::integer(1, w);
        let (x, y) = point(s, w);
        let delta = (x.sub(&one), y);
        // A(s) = ζ(s) − 1/(s−1). The analytic factor (s−1)ζ(s)
        // has value 1 + δ A and derivative A + δ A′.
        let (a, da) = plan.pair(1, true)?;
        let mut v = mul(&delta, &a)?;
        v.0 = v.0.add(&one);
        let d = add(&a, &mul(&delta, &da)?);
        Ok(quotient((v, d))?.map(|regular| Self {
            regular,
            pole: Some((delta, -1)),
        }))
    }

    // For a primitive character of conductor q and parity a, the
    // functional equation cancels the constant root number and gives
    // L′/L = ln(π/q) − (ψ((s+a)/2)+ψ((1−s+a)/2))/2 − L̅′/L̅(1−s).
    // Bring the first digamma past its nearest pole by recurrence,
    // isolating 1/(s+a+2k). This also covers the trivial zeros of ζ.
    pub(crate) fn reflected(
        s: &C,
        q: usize,
        parity: usize,
        real: bool,
        w: u64,
        dual: impl FnOnce(&C) -> Result<(Pair, Pair)>,
    ) -> Result<Option<Self>> {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        let one = B::integer(1, w);
        let two = B::integer(2, w);
        let a = B::integer(parity as u64, w);
        let (x, y) = point(s, w);
        // For a nonprincipal even character very close to zero the
        // shift 1−Re(s) can require many more than w significant bits.
        // In that case bound the error from setting Re(s) to zero in
        // the analytic part. The displacement in the pole stays exact.
        let tiny = s.re.exponent().is_some_and(|e| e < 16 - w as i64);
        let r = if tiny {
            let limit = Float::from_f64(1. / 64., 1, Nearest);
            if q == 1 || parity != 0 || s.re.abs() > limit || s.im.abs() > limit {
                return Ok(None);
            }
            B::integer(0, w)
        } else {
            x.clone()
        };
        let t = one.sub(&r);
        let k = t
            .sub(&a)
            .lo
            .checked_ldexp(-1)?
            .floor()
            .unwrap()
            .to_u64()
            .unwrap();
        let shift = B::integer(2 * k + parity as u64, w);
        let delta = (x.add(&shift), y.clone());
        if delta.0.lo.is_zero() && delta.1.lo.is_zero() {
            return Err(Error::Domain);
        }
        let t = C::new(t.lo, y.lo.neg());
        let (mut v, mut d) = dual(&t)?;
        let psi = |re: &B, im: &Float| {
            let z = C::new(re.lo.checked_ldexp(-1)?, im.checked_ldexp(-1)?);
            polygamma::series(&z, 0, w)
        };
        let left = psi(&r.add(&shift).add(&two), &s.im)?;
        let right = psi(&B::point(&t.re).add(&a), &t.im)?;
        let mut gamma = div(add(&left, &right), &two)?;
        if tiny {
            // On a disk of radius 1/2 about the segment to 1−s,
            // partial summation bounds |L(z)| by q|z|/Re(z) < 5q.
            // Cauchy then bounds the first three derivatives by
            // 10q, 40q and 240q. For real characters the imaginary
            // error gains |Im(s)| via a second vertical integral.
            // The same bounds suffice for the two digammas since
            // Re(z) ≥ 31/64 gives |ψ′| < 7 and |ψ″| < 24 by summation.
            let err =
                s.re.abs()
                    .checked_mul(&B::integer(256 * q as u64, w).lo, w, Up)?;
            let imag = err.checked_mul(&s.im.abs(), w, Up)?;
            for z in [&mut v, &mut d, &mut gamma] {
                z.0 = z.0.widen(&err);
                z.1 = z.1.widen(if real { &imag } else { &err });
            }
        }
        let Some(ratio) = quotient((v, d))? else {
            return Ok(None);
        };
        let log_pi = B::at(|m| Float::checked_pi(w, m)?.checked_ln(w, m))?;
        let log_q = B::at(|m| B::integer(q as u64, w).lo.checked_ln(w, m))?;
        let mut regular = sub(
            &(log_pi.sub(&log_q), B::integer(0, w)),
            &add(&gamma, &ratio),
        );
        for j in 1..=k {
            let z = (delta.0.sub(&B::integer(2 * j, w)), y.clone());
            regular = add(&regular, &inverse(&z)?);
        }
        Ok(Some(Self {
            regular,
            pole: Some((delta, 1)),
        }))
    }

    // The analytic parts add under multiplication. When the extracted
    // factor is s, its logarithmic derivative contributes another 1/s.
    #[cfg(feature = "lfunctions")]
    pub(crate) fn include(&mut self, pair: (Pair, Pair), s: &C, zero: bool) -> Result<bool> {
        let Some(term) = quotient(pair)? else {
            return Ok(false);
        };
        self.regular = add(&self.regular, &term);
        if zero {
            let w = self.regular.0.lo.precision();
            self.pole.get_or_insert_with(|| (point(s, w), 0)).1 += 1;
        }
        Ok(true)
    }

    pub(crate) fn result(self, s: &C, real: bool) -> Result<Pair> {
        let mut value = self.regular;
        let w = value.0.lo.precision();
        if let Some(((x, y), n)) = self.pole {
            let count = B::integer(n.unsigned_abs() as u64, w);
            let count = if n < 0 { count.neg() } else { count };
            let norm = x.mul(&x)?.add(&y.mul(&y)?);
            let (major, minor) = if x.magnitude() >= y.magnitude() {
                (&x, &y)
            } else {
                (&y, &x)
            };
            let split = minor.magnitude() <= major.magnitude().checked_ldexp(-(w as i64) / 2)?;
            let part = |a: &B, sign: &B, v: &B| {
                let numerator = sign.mul(a)?;
                if split {
                    // With coordinates u and t, |u| ≪ |t|, keep
                    // a/(t²+u²) = (a/t²)(1 − u²/(t²+u²)) split.
                    // Even the smaller component may be a dyadic
                    // plus a tiny correction, for example when u=t².
                    let lead = numerator.div(&major.mul(major)?)?;
                    let small = lead.mul(&minor.mul(minor)?)?.div(&norm)?;
                    finish(&lead, &v.sub(&small))
                } else {
                    finish(&numerator.div(&norm)?, v)
                }
            };
            value = (
                part(&x, &count, &value.0)?,
                part(&y, &count.neg(), &value.1)?,
            );
        }
        if real && s.im.is_zero() {
            value.1 = B::point(&s.im.round(w, Nearest));
        }
        Ok(value)
    }
}

impl C {
    /// Componentwise correctly rounded ζ′(s)/ζ(s). A pole or a known
    /// zero gives [`Error::Domain`]. A divisor that cannot be separated
    /// from zero or an unresolved rounding gives [`Error::ResourceLimit`].
    /// See [`Self::checked_riemann_zeta`] for the complex work limits.
    pub fn checked_zeta_log_derivative(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        let base = start(self, p)?.max(48);
        if base > 8192
            || self.re.abs() > Float::from_f64(256., 1, Nearest)
            || self.im.abs() > crate::complex::certified::zeta_height_limit()
            || [&self.re, &self.im]
                .iter()
                .any(|x| x.exponent().is_some_and(|e| e < -65536))
        {
            return Err(Error::ResourceLimit);
        }
        refine_optional(base, p, mode, |w| {
            LogDerivative::riemann(self, w)?
                .map(|d| d.result(self, true))
                .transpose()
        })
    }
}

impl Float {
    /// Correctly rounded ζ′(s)/ζ(s) for real s. See
    /// [`Complex::checked_zeta_log_derivative`](crate::Complex::checked_zeta_log_derivative)
    /// for the domain and limits.
    pub fn checked_zeta_log_derivative(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        Ok(C::new(self.clone(), Float::zero(1))
            .checked_zeta_log_derivative(p, mode)?
            .re)
    }
}

#[cfg(test)]
#[test]
fn denominator_that_might_vanish_needs_refinement() {
    let one = B::integer(1, 96);
    let zero = B::integer(0, 96);
    let around_zero = zero.widen(&one.hi);
    let value = (around_zero, zero.clone());
    assert!(quotient((value, (one, zero))).unwrap().is_none());
}
