//! Generalized hypergeometric functions. Terminating series use exact
//! rational arithmetic. A geometric majorant bounds nonterminating tails.
use super::{
    bounds::{Bounds as B, certify},
    *,
};
use crate::Rational;
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::vec::Vec;

mod continuation;

pub(crate) const MAX_PARAMETERS: usize = 64;

fn degree(v: &Float) -> Option<u64> {
    if v.is_zero() {
        return Some(0);
    }
    if !v.is_sign_negative() {
        return None;
    }
    let k = v.trunc()?;
    if Float::from_int(&k, v.precision(), Nearest) != *v {
        return None;
    }
    Some(k.abs().to_u64().unwrap_or(u64::MAX))
}

fn finite(x: &Float, upper: &[&Float], lower: &[&Float], n: u64) -> Result<Rational> {
    if n > 4096 {
        return Err(Error::ResourceLimit);
    }
    let mut bits = 16;
    let convert = |x: &Float| x.to_rational().ok_or(Error::Domain);
    for &v in upper.iter().chain(lower).chain([&x]) {
        bits += v.precision() + v.exponent().unwrap_or(0).unsigned_abs();
    }
    if bits * n > 1 << 22 {
        return Err(Error::ResourceLimit);
    }
    let x = convert(x)?;
    let params = |xs: &[&Float]| xs.iter().copied().map(convert).collect::<Result<Vec<_>>>();
    let (upper, lower) = (params(upper)?, params(lower)?);
    let mut sum = Rational::ONE;
    for j in (0..n as i64).rev() {
        let k = Rational::from(j);
        let mut t = sum.mul(&x);
        for a in &upper {
            t = t.mul(&a.add(&k));
        }
        let mut den = Rational::from(j + 1);
        for b in &lower {
            den = den.mul(&b.add(&k));
        }
        sum = Rational::ONE.add(&t.div(&den));
    }
    Ok(sum)
}

// Bound the absolute ratio of consecutive terms for every index j ≥ n.
// Each factor |j+a|/(j+b) is bounded by its value at n or its limit 1
// once n+b>0. Missing numerators instead give a decreasing reciprocal.
fn ratio(a: Option<&B>, den: &B, n: &B, w: u64) -> Result<Float> {
    let r = match a {
        Some(a) => a.add(n).magnitude().checked_div(&den.lo, w, Up)?,
        None => return num(1, w).checked_div(&den.lo, w, Up),
    };
    Ok(if r < num(1, w) { num(1, w) } else { r })
}

fn series(x: &B, upper: &[B], lower: &[B], w: u64) -> Result<B> {
    debug_assert!(upper.len() <= lower.len() + 1);
    let one = B::integer(1, w);
    let mut term = one.clone();
    let mut sum = one.clone();
    let abs = x.magnitude();
    for j in 0..(128 * w + 1024).min(1 << 20) {
        let n = B::integer(j, w);
        let next = B::integer(j + 1, w);
        term = term.mul(x)?;
        for v in upper {
            term = term.mul(&v.add(&n))?;
        }
        for v in lower {
            let d = v.add(&n);
            term = if d.hi.is_sign_negative() {
                term.neg().div(&d.neg())?
            } else {
                term.div(&d)?
            };
        }
        term = term.div(&next)?;
        if !sum.hi.is_zero()
            && term.magnitude() <= sum.hi.ulp()
            && lower.iter().all(|v| v.lo > n.lo.neg())
        {
            let mut rho = abs.checked_mul(&ratio(upper.first(), &next, &n, w)?, w, Up)?;
            for (i, v) in lower.iter().enumerate() {
                let factor = ratio(upper.get(i + 1), &v.add(&n), &n, w)?;
                rho = rho.checked_mul(&factor, w, Up)?;
            }
            if rho < one.lo {
                let r = term
                    .magnitude()
                    .checked_div(&one.lo.sub(&rho, w, Down), w, Up)?;
                return Ok(sum.widen(&r));
            }
        }
        sum = sum.add(&term);
    }
    Err(Error::NoConvergence)
}

// Resolve even directed rounding when the correction is many thousands
// of bits below 1. For integer k >= 1, |k+a| <= k (1+|a|). When b<0,
// k/|k+b| <= 1 + |b|/dist(b,Z). For b>0 this ratio is at most one.
// Including k! leaves no positive powers of k in the majorant.
fn tiny(
    x: &Float,
    a: &[&Float],
    b: &[&Float],
    p: u64,
    w: u64,
    mode: RoundingMode,
) -> Result<Option<Float>> {
    let one = num(1, w);
    let half = one.checked_ldexp(-1)?;
    let limit = one.checked_ldexp(-i128::from(p) - 2)?;
    let mut ratio = x.abs();
    if ratio >= limit {
        return Ok(None);
    }
    let mut first = ratio.clone();
    let mut negative = x.is_sign_negative();
    for v in a {
        let size = v.abs();
        negative ^= v.is_sign_negative();
        first = first.checked_mul(&size, w, Up)?;
        ratio = ratio.checked_mul(&one.add(&size, w, Up), w, Up)?;
    }
    for v in b {
        let size = v.abs();
        negative ^= v.is_sign_negative();
        first = first.checked_div(&size, w, Up)?;
        if v.is_sign_negative() {
            let floor = Float::from_int(&size.trunc().ok_or(Error::Domain)?, w, Nearest);
            let frac = size.sub(&floor, w, Down);
            let dist = if frac <= half {
                frac
            } else {
                one.sub(&frac, w, Down)
            };
            let bound = one.add(&size.checked_div(&dist, w, Up)?, w, Up);
            ratio = ratio.checked_mul(&bound, w, Up)?;
        }
    }
    // Every term after the first correction together has magnitude
    // smaller than that correction. Its sign puts the exact sum strictly
    // on one side of 1, within half the smaller p-bit gap.
    if ratio < half && first < limit && !first.is_zero() {
        let witness = if negative {
            one.next_down()
        } else {
            one.next_up()
        };
        return Ok(Some(witness.round(p, mode)));
    }
    Ok(None)
}

pub(crate) fn hyper(
    x: &Float,
    upper: &[&Float],
    lower: &[&Float],
    p: u64,
    mode: RoundingMode,
) -> Result<Float> {
    let mut base = work(p, &[], x)?;
    for &v in upper.iter().chain(lower) {
        base = base.max(work(p, &[], v)?);
    }
    if lower.iter().any(|v| degree(v).is_some()) {
        return Err(Error::Domain);
    }
    if x.is_zero() {
        return Ok(num(1, p));
    }
    if let Some(n) = upper.iter().filter_map(|v| degree(v)).min() {
        return Ok(Float::from_rational(&finite(x, upper, lower, n)?, p, mode));
    }
    // Cancel common parameters only after checking denominator poles.
    let mut a = upper.to_vec();
    let mut b = Vec::with_capacity(lower.len());
    for &v in lower {
        if let Some(i) = a.iter().position(|u| *u == v) {
            a.swap_remove(i);
        } else {
            b.push(v);
        }
    }
    if a.len() <= b.len() + 1
        && let Some(value) = tiny(x, &a, &b, p, base, mode)?
    {
        return Ok(value);
    }
    if b.is_empty() {
        if a.is_empty() {
            return x.checked_exp(p, mode);
        }
        if a.len() == 1 && x == &num(1, 1) && a[0].is_sign_negative() {
            return Ok(Float::zero(p));
        }
        if a.len() == 1 && x < &num(1, 1) {
            return certify(base, p, mode, |w| {
                let arg = B::integer(1, w).sub(&B::point(&x.round(w, Nearest)));
                let (lo, hi) = if a[0].is_sign_negative() {
                    (&arg.lo, &arg.hi)
                } else {
                    (&arg.hi, &arg.lo)
                };
                Ok(Some(B {
                    lo: lo.checked_pow(&a[0].neg(), w, Down)?,
                    hi: hi.checked_pow(&a[0].neg(), w, Up)?,
                }))
            });
        }
    }
    if a.len() == 2 && b.len() == 1 {
        return continuation::gauss(x, [a[0], a[1], b[0]], base, p, mode);
    }
    if a.len() > b.len() + 1 || (a.len() == b.len() + 1 && x.abs() >= num(1, 1)) {
        return Err(Error::Domain);
    }
    certify(base, p, mode, |w| {
        let z = |v: &Float| B::point(&v.round(w, Nearest));
        let params = |xs: &[&Float]| xs.iter().copied().map(z).collect::<Vec<_>>();
        Ok(Some(series(&z(x), &params(&a), &params(&b), w)?))
    })
}

impl Float {
    /// Correctly rounded generalized hypergeometric function with argument
    /// `self`. Pass the upper and lower parameter lists in that order.
    /// Each list has at most 64 entries. Nonpositive integral lower
    /// parameters give [`Error::Domain`]. Nonpositive integral upper
    /// parameters terminate the series, subject to the degree and size
    /// limits of [`Self::checked_hypergeometric_2f1`].
    ///
    /// After equal upper and lower parameters cancel, nonterminating
    /// series with at most as many upper as lower parameters accept any
    /// real argument. With one more upper parameter the series requires
    /// |x| < 1, except for ₁F₀ and ₂F₁, which also accept x ≤ −1
    /// and convergent values at x = 1. Other series
    /// return [`Error::Domain`]. A convergent series can still exhaust
    /// the term budget in [`Self::checked_hypergeometric_0f1`].
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let f = |v| Float::from_f64(v, 64, Nearest);
    /// // ₂F₂(2, 3; 3, 2; x) = exp(x).
    /// let x = f(1.25);
    /// let y = x.checked_hypergeometric_pfq(&[f(2.), f(3.)], &[f(3.), f(2.)], 64, Nearest)?;
    /// assert_eq!(y, x.checked_exp(64, Nearest)?);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_hypergeometric_pfq(
        &self,
        upper: &[Float],
        lower: &[Float],
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        if upper.len().max(lower.len()) > MAX_PARAMETERS {
            return Err(Error::ResourceLimit);
        }
        hyper(
            self,
            &upper.iter().collect::<Vec<_>>(),
            &lower.iter().collect::<Vec<_>>(),
            p,
            mode,
        )
    }

    /// Correctly rounded confluent hypergeometric limit function ₀F₁(; b; x)
    /// at x = self. A nonpositive integer lower parameter gives [`Error::Domain`].
    /// The series has a budget of min(128w + 1024, 2²⁰) terms at w working bits.
    pub fn checked_hypergeometric_0f1(
        &self,
        b: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        hyper(self, &[], &[b], p, mode)
    }
    /// Correctly rounded Kummer function ₁F₁(a; b; x) at x = self.
    /// See [`Self::checked_hypergeometric_0f1`] for the series budget and
    /// lower parameter restriction. Terminating series use the exact
    /// polynomial with the limits of [`Self::checked_hypergeometric_2f1`].
    pub fn checked_hypergeometric_1f1(
        &self,
        a: &Float,
        b: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        hyper(self, &[a], &[b], p, mode)
    }
    /// Correctly rounded Gauss function ₂F₁(a,b; c; x) at x = self.
    /// Accepts finite x < 1 and also x = 1 when c−a−b > 0.
    /// An upper parameter that is a nonpositive integer permits any x.
    /// Terminating polynomials permit degree ≤ 4096 and a bound of 2²²
    /// bits on degree times the estimated input size. A nonpositive
    /// integer c always gives [`Error::Domain`]. Continuation uses up
    /// to 2048 Taylor steps with a total budget of 2²⁰ terms.
    pub fn checked_hypergeometric_2f1(
        &self,
        a: &Float,
        b: &Float,
        c: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        hyper(self, &[a, b], &[c], p, mode)
    }
}
