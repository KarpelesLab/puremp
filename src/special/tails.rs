//! Directed enclosures for incomplete gamma and beta tails. The direct
//! series have positive terms, so the first omitted term and an upper
//! bound on all following ratios enclose their entire remainders.
use super::bounds::{Bounds as B, certify};
use super::*;
use crate::Rational;
use RoundingMode::TowardPositive as Up;

fn log_gamma(x: &Float, w: u64) -> Result<B> {
    B::at(|m| x.checked_ln_gamma(w, m))
}

// γ(a,x) = x^a e^(-x) Σ x^k / (a)_(k+1).
// B_x(a,b) = x^a (1−x)^b Σ (a+b)_k x^k / (a)_(k+1).
// In the beta case x ≤ 1/2 by symmetry. Its ratio tends monotonically
// to x, including for b < 1, when the ratios increase.
fn series(a: &B, x: &B, ab: Option<&B>) -> Result<B> {
    let w = a.lo.precision();
    let cutoff = Float::from_f64(0.75, w, Nearest);
    let mut t = B::integer(1, w).div(a)?;
    let mut sum = t.clone();
    for k in 0..64 * w + 256 {
        let mut ratio = x.div(&a.add(&B::integer(k + 1, w)))?;
        if let Some(ab) = ab {
            ratio = ratio.mul(&ab.add(&B::integer(k, w)))?;
        }
        t = t.mul(&ratio)?;
        if ratio.hi <= cutoff && t.hi <= sum.hi.ulp() {
            // Geometric bound 1/(1−3/4) = 4.
            sum.hi = sum.hi.add(&t.hi.checked_mul(&num(4, w), w, Up)?, w, Up);
            return Ok(sum);
        }
        sum = sum.add(&t);
    }
    Err(Error::NoConvergence)
}

// For x ≥ 2a integrate the upper tail by parts. After k terms
// the residual, relative to x^(a−1) exp(−x), is
// t_k ∫₀^∞ e^(−u)(1+u/x)^(a−1−k) du. The integral is at most 2
// since (1+u/x)^(a−1−k) ≤ exp(u/2).
pub(crate) fn upper_series(a: &B, x: &B) -> Result<B> {
    let w = a.lo.precision();
    let mut t = B::integer(1, w);
    let mut sum = t.clone();
    for k in 1..=2 * w + 8 {
        t = t.mul(&a.sub(&B::integer(k, w)))?.div(x)?;
        let r = t.magnitude().checked_mul(&num(2, w), w, Up)?;
        if r <= sum.hi.ulp() {
            return Ok(sum.widen(&r));
        }
        sum = sum.add(&t);
    }
    Err(Error::NoConvergence)
}

// A proper probability is strictly below 1. If an outward bound is
// 1, its predecessor at *working* precision is enough to certify any
// rounding at a coarser precision on that open interval.
fn probability(mut range: B, w: u64) -> B {
    let one = num(1, w);
    if range.hi >= one {
        range.hi = one.next_down();
        if range.lo > range.hi {
            range.lo = range.hi.clone();
        }
    }
    range
}

fn gamma_tail(
    a: &Float,
    x: &Float,
    p: u64,
    mode: RoundingMode,
    upper: bool,
    regular: bool,
) -> Result<Float> {
    let base = work(p, &[a], x)?;
    if x.is_sign_negative() && !x.is_zero() {
        return Err(Error::Domain);
    }
    if x.is_zero() {
        return if !upper {
            Ok(Float::zero(p))
        } else if regular {
            Ok(num(1, p))
        } else {
            a.checked_gamma(p, mode)
        };
    }
    certify(base, p, mode, |w| {
        let a = B::point(&a.round(w, Nearest));
        let x = B::point(&x.round(w, Nearest));
        // For k ≤ 2w+8, x ≥ 2max(a,2w+8) ensures |t_k| ≤ 2^(−k).
        let direct_upper = x.lo >= num(4 * w + 16, w) && x.lo >= a.lo.add(&a.lo, w, Up);
        let mut log = a.mul(&B::at(|m| x.lo.checked_ln(w, m))?)?.sub(&x);
        if regular {
            log = log.sub(&log_gamma(&a.lo, w)?);
        }
        let factor = if direct_upper {
            upper_series(&a, &x)?.div(&x)?
        } else {
            series(&a, &x, None)?
        };
        let direct = log.exp()?.mul(&factor)?;
        let value = if upper == direct_upper {
            direct
        } else if regular {
            B::integer(1, w).sub(&direct)
        } else {
            B::at(|m| a.lo.checked_gamma(w, m))?.sub(&direct)
        };
        Ok(Some(if regular {
            probability(value, w)
        } else {
            value
        }))
    })
}

// For positive integer n, I_x(a,n) = x^a Σ_{j<n} (a)_j (1−x)^j/j!.
// If a is dyadic and x has the required root, this is rational. Inverse
// searches often hit an exactly representable value at a trial point.
// An enclosure that straddles that value cannot resolve directed rounding.
fn mixed_beta(
    a: &Float,
    n: u64,
    x: &Float,
    swap: bool,
    upper: bool,
    regular: bool,
) -> Option<Rational> {
    if n > 256 {
        return None;
    }
    let a = a.to_rational()?;
    let x = x.to_rational()?;
    let (x, y) = if swap {
        (Rational::ONE.sub(&x), x)
    } else {
        (x.clone(), Rational::ONE.sub(&x))
    };
    let d = u32::try_from(a.denominator().to_u64()?).ok()?;
    let k = a.numerator().to_u64()?;
    if d > 256 || k > 65536 || n.saturating_add(k) * u64::from(x.denominator().bit_len()) > 65536 {
        return None;
    }
    let root = Rational::new(
        x.numerator().nth_root_exact(d)?,
        x.denominator().nth_root_exact(d)?,
    );
    let mut term = root.pow(k as i32);
    let mut sum = term.clone();
    let mut factor = a.clone();
    for j in 1..n {
        term = term.mul(&y).mul(&factor).div(&Rational::from(j as i64));
        sum = sum.add(&term);
        factor = factor.add(&Rational::ONE);
    }
    if swap != upper {
        sum = Rational::ONE.sub(&sum);
    }
    if !regular {
        // B(a,n) = (n−1)! / (a)_n.
        sum = sum.div(&a);
        for j in 1..n {
            let j = Rational::from(j as i64);
            sum = sum.mul(&j).div(&a.add(&j));
        }
    }
    Some(sum)
}

// Integral shapes give a polynomial binomial tail. Evaluate it exactly
// for modest sizes, including dyadic ties invisible to shrinking bounds.
fn exact_beta(
    a: &Float,
    b: &Float,
    x: &Float,
    p: u64,
    mode: RoundingMode,
    upper: bool,
    regular: bool,
) -> Option<Float> {
    let shape = |v: &Float| {
        if v > &num(4096, 16) {
            return None;
        }
        let k = v.trunc()?.to_u64()?;
        (v == &num(k, 16)).then_some(k)
    };
    let (a, b) = match (shape(a), shape(b)) {
        (Some(a), Some(b)) => (a, b),
        (None, Some(n)) => {
            return Some(Float::from_rational(
                &mixed_beta(a, n, x, false, upper, regular)?,
                p,
                mode,
            ));
        }
        (Some(n), None) => {
            return Some(Float::from_rational(
                &mixed_beta(b, n, x, true, upper, regular)?,
                p,
                mode,
            ));
        }
        _ => return None,
    };
    let n = a + b - 1;
    let r = x.to_rational()?;
    let (u, d) = (r.numerator(), r.denominator());
    if n * u64::from(d.bit_len()) > 65536 {
        return None;
    }
    let v = d.sub(u);
    let den = d.pow(n);
    let mut sum = if u.is_zero() {
        Int::ZERO
    } else if v.is_zero() {
        den.clone()
    } else {
        let mut term = u.pow(n);
        let mut sum = term.clone();
        for k in (a + 1..=n).rev() {
            term = term.mul_u64(k).mul(&v).div_exact(&u.mul_u64(n - k + 1));
            sum = sum.add(&term);
        }
        sum
    };
    if upper {
        sum = den.sub(&sum);
    }
    let den = if regular {
        den
    } else {
        den.mul(&Int::binomial(n, a).mul_u64(a))
    };
    Some(Float::from_rational(&Rational::new(sum, den), p, mode))
}

fn beta_tail(
    a: &Float,
    b: &Float,
    x: &Float,
    p: u64,
    mode: RoundingMode,
    upper: bool,
    regular: bool,
) -> Result<Float> {
    let base = work(p, &[a, b], x)?;
    let one = num(1, base);
    if (x.is_sign_negative() && !x.is_zero()) || x > &one {
        return Err(Error::Domain);
    }
    if x.is_zero() || x == &one {
        if upper != x.is_zero() {
            return Ok(Float::zero(p));
        }
        if regular {
            return Ok(num(1, p));
        }
    }
    if regular && a == b && x == &Float::from_f64(0.5, 1, Nearest) {
        return Ok(x.round(p, mode));
    }
    if let Some(value) = exact_beta(a, b, x, p, mode, upper, regular) {
        return Ok(value);
    }
    let swap = x > &Float::from_f64(0.5, 1, Nearest);
    let (a, b) = if swap { (b, a) } else { (a, b) };
    certify(base, p, mode, |w| {
        let (ab, exact) = a.add_ternary(b, w, Nearest);
        if !exact.is_eq() {
            return Ok(None);
        }
        let log_beta = log_gamma(a, w)?
            .add(&log_gamma(b, w)?)
            .sub(&log_gamma(&ab, w)?);
        if x == &one {
            return Ok(Some(log_beta.exp()?));
        }
        let a = B::point(&a.round(w, Nearest));
        let b = B::point(&b.round(w, Nearest));
        // When swapping, the subtraction is exact by Sterbenz's lemma.
        let x = B::point(&if swap {
            one.sub(x, w, Nearest)
        } else {
            x.round(w, Nearest)
        });
        let mut log = a
            .mul(&B::at(|m| x.lo.checked_ln(w, m))?)?
            .add(&b.mul(&B::at(|m| x.lo.neg().checked_log1p(w, m))?)?);
        if regular {
            log = log.sub(&log_beta);
        }
        let direct = log.exp()?.mul(&series(&a, &x, Some(&B::point(&ab)))?)?;
        let value = if upper == swap {
            direct
        } else if regular {
            B::integer(1, w).sub(&direct)
        } else {
            log_beta.exp()?.sub(&direct)
        };
        Ok(Some(if regular {
            probability(value, w)
        } else {
            value
        }))
    })
}

impl Float {
    /// Correctly rounded lower regularized incomplete gamma P(self,x).
    /// Requires self > 0, x ≥ 0. See [`crate::special`] for error conditions.
    pub fn checked_gamma_p(&self, x: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        gamma_tail(self, x, p, mode, false, true)
    }
    /// Correctly rounded upper regularized incomplete gamma Q(self,x).
    /// Requires self > 0, x ≥ 0. See [`crate::special`] for error conditions.
    pub fn checked_gamma_q(&self, x: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        gamma_tail(self, x, p, mode, true, true)
    }
    /// Correctly rounded lower incomplete gamma γ(self,x) for self > 0, x ≥ 0.
    pub fn checked_lower_incomplete_gamma(
        &self,
        x: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        gamma_tail(self, x, p, mode, false, false)
    }
    /// Correctly rounded upper incomplete gamma Γ(self,x) for self > 0, x ≥ 0.
    pub fn checked_upper_incomplete_gamma(
        &self,
        x: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        gamma_tail(self, x, p, mode, true, false)
    }
    /// Correctly rounded incomplete beta Bₓ(self,b) for positive shapes and 0 ≤ x ≤ 1.
    pub fn checked_incomplete_beta(
        &self,
        b: &Float,
        x: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        beta_tail(self, b, x, p, mode, false, false)
    }
    /// Correctly rounded regularized incomplete beta Iₓ(self,b) for positive shapes and 0 ≤ x ≤ 1.
    pub fn checked_regularized_beta(
        &self,
        b: &Float,
        x: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        beta_tail(self, b, x, p, mode, false, true)
    }
    /// Correctly rounded 1 − Iₓ(self,b) for positive shapes and 0 ≤ x ≤ 1.
    pub fn checked_regularized_beta_complement(
        &self,
        b: &Float,
        x: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        beta_tail(self, b, x, p, mode, true, true)
    }
}
