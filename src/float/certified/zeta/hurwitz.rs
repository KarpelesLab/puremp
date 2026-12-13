//! Euler–Maclaurin summation for Hurwitz zeta, digamma and polygamma.
//! The finite part of ζ(s,a) at s=1 is −ψ(a), and higher derivatives
//! of ψ follow by evaluating at positive integral s.
use super::*;
use crate::Rational;
use crate::float::is_nonpos_int;
use crate::special::bounds::{Bounds as B, certify};
use gamma::tangent_numbers;

// B_{2k}/(2k) in terms of the derivative of order 2k−1 of tan at 0.
pub(super) fn coefficient(k: u64, t: Nat) -> Rational {
    let d = Int::ONE.mul_2k(2 * k).sub_u64(1).mul_2k(2 * k);
    let num = Int::from(t);
    Rational::new(if k % 2 == 1 { num } else { num.neg() }, d)
}

// ζ(1−m,a) = −B_m(a)/m. Exact evaluation handles zeroes and ties.
fn polynomial(m: u64, a: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
    let x = a.to_rational().ok_or(Error::Domain)?;
    let half = Rational::new(Int::ONE, Int::from(2));
    let mut sum = x
        .pow(m as i32 - 1)
        .mul(&half.sub(&x.div(&Rational::from(Int::from(m)))));
    if m >= 2 {
        for (i, t) in tangent_numbers(m / 2).into_iter().enumerate() {
            let k = i as u64 + 1;
            let c = coefficient(k, t).mul(&Rational::from(Int::binomial(m - 1, 2 * k - 1)));
            sum = sum.sub(&c.mul(&x.pow((m - 2 * k) as i32)));
        }
    }
    Ok(Float::from_rational(&sum, p, mode))
}

fn evaluate(s: &Float, a: &Float, order: Option<u64>, p: u64, mode: RoundingMode) -> Result<Float> {
    let one = iflt(1, 1);
    if !s.is_finite()
        || !a.is_finite()
        || a.is_zero()
        || (order.is_none() && (s == &one || a.is_sign_negative()))
        || (order.is_some() && is_nonpos_int(a))
    {
        return Err(Error::Domain);
    }
    let p = p.max(1);
    if order.is_none() && a == &one {
        return s.checked_riemann_zeta(p, mode);
    }
    let mut base = p.max(a.precision()).max(s.precision());
    if base > 16384 || top(a).abs() > 65536 || (!s.is_zero() && (top(s) < -65536 || top(s) > 30)) {
        return Err(Error::ResourceLimit);
    }
    if s.is_zero() {
        return Ok(one.scale_pow2(-1).sub(a, p, mode));
    }
    if s < &iflt(-512, 16) || a < &iflt(-65536, 32) {
        return Err(Error::ResourceLimit);
    }
    // Budget extra bits to retain every shifted argument a+j exactly.
    base += top(a).unsigned_abs() as u64 + 48;
    if s.is_sign_negative() && is_integral(s) {
        let m = 1 + s.trunc().unwrap().abs().to_u64().unwrap();
        if m * base > 262144 {
            return Err(Error::ResourceLimit);
        }
        return polynomial(m, a, p, mode);
    }
    let offset = |x: &Float| {
        if x.is_sign_negative() {
            x.floor().unwrap().abs().to_u64().unwrap()
        } else {
            0
        }
    };
    let shift = offset(a);
    let extra = offset(s);
    let fact = order.map(Int::factorial);
    certify(base, p, mode, |w| {
        if w > 20480 {
            return Err(Error::ResourceLimit);
        }
        let one = B::integer(1, w);
        let two = B::integer(2, w);
        let n = w.div_ceil(5) + 2 + extra.div_ceil(2);
        let m = w.div_ceil(3) + 12 + shift + extra;
        let exponent = s.neg();
        let mut sum = B::integer(0, w);
        let inverse_power = |d: &Float| B::at(|dir| d.checked_pow(&exponent, w, dir));
        let shifted = |j: u64| -> Result<Float> {
            let (v, exact) = a.add_ternary(&iflt(j as i64, w), w, Nearest);
            if !exact.is_eq() {
                return Err(Error::ResourceLimit);
            }
            Ok(v)
        };
        for j in 0..m {
            sum = sum.add(&inverse_power(&shifted(j)?)?);
        }
        let z = B::point(&shifted(m)?);
        let z2 = z.mul(&z)?;
        let v = inverse_power(&z.lo)?;
        sum = sum.add(&v.div(&two)?);
        let sf = B::point(&s.round(w, Nearest));
        let integral = if order == Some(0) {
            B::at(|dir| z.lo.checked_ln(w, dir))?.neg()
        } else if s < &one.lo {
            v.mul(&z)?.div(&one.sub(&sf))?.neg()
        } else {
            v.mul(&z)?.div(&sf.sub(&one))?
        };
        sum = sum.add(&integral);

        // c_k r_k, r_k = (s)_{2k−1} z^(1−s−2k)/(2k−1)!.
        // Euler–Maclaurin leaves an integral of periodic B_{2n} times
        // (s)_{2n} t^(−s−2n)/(2n)! over [z,∞). As s+2n>1 and
        // |B_{2n}(u)| ≤ |B_{2n}| on [0,1] by its cosine expansion,
        // the integral is bounded by |c_n r_n|, also for s=1.
        let mut r = sf.mul(&v)?.div(&z)?;
        for (i, t) in tangent_numbers(n).into_iter().enumerate() {
            let k = i as u64 + 1;
            let c = coefficient(k, t);
            let coef = B::at(|dir| Ok(Float::from_rational(&c, w, dir)))?;
            let term = coef.mul(&r)?;
            sum = sum.add(&term);
            if k == n {
                sum = sum.widen(&term.magnitude());
                break;
            }
            let j = 2 * k;
            let num = sf
                .add(&B::integer(j - 1, w))
                .mul(&sf.add(&B::integer(j, w)))?;
            let den = z2.mul(&B::integer(j * (j + 1), w))?;
            r = r.mul(&num)?.div(&den)?;
        }
        if let (Some(n), Some(fact)) = (order, &fact) {
            sum = sum.mul(&B::at(|dir| Ok(Float::from_int(fact, w, dir)))?)?;
            if n % 2 == 0 {
                sum = sum.neg();
            }
        }
        Ok(Some(sum))
    })
}

impl Float {
    /// Correctly rounded Hurwitz zeta ζ(self,a), for finite real self ≠ 1
    /// and finite a > 0. Uses exact Bernoulli polynomials at nonpositive
    /// integers and Euler–Maclaurin summation otherwise.
    ///
    /// Invalid inputs return [`Error::Domain`]. Except for a=1 the bounded
    /// series supports self ≥ −512, self < 2³¹ and precisions to 16,384 bits.
    /// Extreme exponents, large exact polynomials or unresolved rounds can
    /// return [`Error::ResourceLimit`].
    pub fn checked_hurwitz_zeta(&self, a: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(self, a, None, p, mode)
    }

    /// Correctly rounded digamma ψ(self) for finite inputs except nonpositive
    /// integers. See [`Float::checked_polygamma`] for limits and errors.
    pub fn checked_digamma(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        self.checked_polygamma(0, p, mode)
    }

    /// Correctly rounded derivative of order n of ψ(self) for finite real
    /// inputs except nonpositive integers. An order above 65,536, argument
    /// below −65,536, precision above 16,384, extreme exponent or unresolved
    /// rounding can return [`Error::ResourceLimit`]. Poles and nonfinite
    /// arguments give [`Error::Domain`].
    pub fn checked_polygamma(&self, n: u64, p: u64, mode: RoundingMode) -> Result<Float> {
        if !self.is_finite() || is_nonpos_int(self) {
            return Err(Error::Domain);
        }
        if n > 65536 {
            return Err(Error::ResourceLimit);
        }
        evaluate(&iflt((n + 1) as i64, 32), self, Some(n), p, mode)
    }
}
