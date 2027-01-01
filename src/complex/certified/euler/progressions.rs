//! Shared Euler–Maclaurin data for all residue classes at one s.
//! Summing (a+kq)^(-s) directly avoids rounding the Hurwitz shift a/q.

use super::super::power::polar;
use super::{
    B, C, Error, Float, Nearest, Pair, Result, RoundingMode, add, bernoulli_coefficients, div,
    inverse, mul, scale, sub,
};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
use alloc::{vec, vec::Vec};
mod derivative;
mod short;
use short::Short;
#[cfg(feature = "lfunctions")]
mod principal;
use derivative::Derivative;

// For a composite j=uv, j^(-s) is the product of u^(-s) and v^(-s).
// Cache only proper divisor powers, keeping space bounded even when
// both the precision and the period are large. Skip nonunits implicitly
// by computing only the values requested during the residue sums.
struct Powers {
    divisor: Vec<u32>,
    values: Vec<Option<Pair>>,
    logs: Vec<Option<B>>,
}

impl Powers {
    fn new(n: usize, w: u64, derivative: bool, short: bool) -> Self {
        let mut divisor = vec![0; n + 1];
        for p in 2..=n.isqrt() {
            if divisor[p] == 0 {
                for j in (p * p..=n).step_by(p) {
                    divisor[j] = p as u32;
                }
            }
        }
        // Target 16 MiB for cached values including four significands.
        let bytes = core::mem::size_of::<Option<Pair>>() + 32 * w.div_ceil(64) as usize;
        let count = if short {
            0
        } else {
            (n / 2 + 1).min((16 << 20) / bytes)
        };
        Self {
            divisor,
            values: vec![None; count],
            logs: if derivative {
                vec![None; count]
            } else {
                Vec::new()
            },
        }
    }

    // A very sparse period can skip the sieve. An absent entry
    // requests direct evaluation, just like a prime index.
    fn divisor(&self, j: usize) -> usize {
        self.divisor.get(j).copied().unwrap_or(0) as usize
    }

    fn log(&mut self, j: usize, w: u64) -> Result<B> {
        if let Some(Some(l)) = self.logs.get(j) {
            return Ok(l.clone());
        }
        let d = self.divisor(j);
        let l = if d == 0 {
            let t = B::integer(j as u64, w);
            ln_positive(&t)?
        } else {
            self.log(d, w)?.add(&self.log(j / d, w)?)
        };
        if let Some(slot) = self.logs.get_mut(j) {
            *slot = Some(l.clone());
        }
        Ok(l)
    }

    // For primes above the cache limit, use one logarithm for
    // both the power and its derivative.
    fn at_with_log(&mut self, j: usize, s: &Pair) -> Result<(Pair, B)> {
        let log = self.log(j, s.0.lo.precision())?;
        let value = if j >= self.logs.len() && self.divisor(j) == 0 && !s.1.lo.is_zero() {
            power(s, &B::integer(j as u64, log.lo.precision()), &log)?
        } else {
            self.at(j, s)?
        };
        Ok((value, log))
    }

    fn at(&mut self, j: usize, s: &Pair) -> Result<Pair> {
        if let Some(Some(v)) = self.values.get(j) {
            return Ok(v.clone());
        }
        let w = s.0.lo.precision();
        let d = self.divisor(j);
        let real = s.1.lo.is_zero();
        let v = if j == 1 {
            (B::integer(1, w), B::integer(0, w))
        } else if d != 0 {
            let x = self.at(d, s)?;
            let y = self.at(j / d, s)?;
            if real {
                (x.0.mul(&y.0)?, x.1)
            } else {
                mul(&x, &y)?
            }
        } else if real {
            let t = B::integer(j as u64, w);
            let power = if s.0.lo == Float::from_f64(0.5, 1, Nearest) {
                B::at(|r| t.lo.checked_recip_sqrt(w, r))?
            } else if s.0.lo == Float::from_f64(1., 1, Nearest) {
                B::integer(1, w).div(&t)?
            } else {
                B::at(|r| t.lo.checked_pow(&s.0.lo.neg(), w, r))?
            };
            (power, B::integer(0, w))
        } else {
            let log = self.log(j, w)?;
            power(s, &B::integer(j as u64, log.lo.precision()), &log)?
        };
        if let Some(slot) = self.values.get_mut(j) {
            *slot = Some(v.clone());
        }
        Ok(v)
    }
}

// Upper bound for a nonnegative real raised to a small integer power.
pub(super) fn pow_up(x: &Float, mut k: u64) -> Result<Float> {
    let w = x.precision();
    let mut v = Float::from_f64(1., w, Nearest);
    let mut b = x.clone();
    while k != 0 {
        if k % 2 == 1 {
            v = v.checked_mul(&b, w, Up)?;
        }
        k >>= 1;
        if k != 0 {
            b = b.checked_mul(&b, w, Up)?;
        }
    }
    Ok(v)
}

fn magnitude(x: &Pair) -> Float {
    x.0.magnitude()
        .add(&x.1.magnitude(), x.0.lo.precision(), Up)
}

// Compute the value alongside the derivative. The two share the
// expensive powers, integral and Bernoulli correction polynomial.
struct Sum {
    value: Pair,
    slope: Option<Pair>,
}

impl Sum {
    fn requested(self) -> Pair {
        self.slope.unwrap_or(self.value)
    }
}

struct Correction {
    coefficients: Vec<Pair>,
    bound: Float,
    imag: Option<(Float, Float)>,
    derivative: Option<Derivative>,
}

pub(super) fn coefficients(
    s: &Pair,
    n: u64,
    mut slopes: Option<&mut Vec<Pair>>,
) -> Result<Vec<Pair>> {
    let w = s.0.lo.precision();
    let mut coefficients = Vec::with_capacity(n as usize);
    let shift = |j| (s.0.add(&B::integer(j, w)), s.1.clone());
    // r_k=(s)_{2k−1}/(2k−1)!. Each coefficient
    // c_k=B_{2k} r_k/(2k) is independent of the residue.
    let mut r = s.clone();
    let mut dr = (B::integer(1, w), B::integer(0, w));
    for (i, c) in bernoulli_coefficients(n).enumerate() {
        let j = 2 * (i as u64 + 1);
        let coef = B::at(|m| Ok(Float::from_rational(&c, w, m)))?;
        coefficients.push(scale(&r, &coef)?);
        if let Some(out) = slopes.as_mut() {
            out.push(scale(&dr, &coef)?);
        }
        if j < 2 * n {
            let a = shift(j - 1);
            let b = shift(j);
            let mult = mul(&a, &b)?;
            let den = B::integer(j * (j + 1), w);
            if slopes.is_some() {
                // Differentiate r (s+j−1)(s+j) before updating r.
                dr = div(add(&mul(&dr, &mult)?, &mul(&r, &add(&a, &b))?), &den)?;
            }
            r = div(mul(&r, &mult)?, &den)?;
        }
    }
    Ok(coefficients)
}

impl Correction {
    fn new(s: &Pair, n: u64, derivative: bool) -> Result<Self> {
        let w = s.0.lo.precision();
        let mut slopes = derivative.then(|| Vec::with_capacity(n as usize));
        let coefficients = coefficients(s, n, slopes.as_mut())?;
        // For v=t^(-s), z=t/q, integrate the periodic Bernoulli
        // remainder over [z,∞). With |B_{2n}(x)| ≤ |B_{2n}|, its
        // magnitude is bounded by |c_n v| z^(1−2n) times
        // |s+2n−1|/(Re(s)+2n−1). Use the 1-norm throughout.
        let last = s.0.add(&B::integer(2 * n - 1, w));
        let c = coefficients.last().unwrap();
        let b = s.1.magnitude();
        let fraction = b.checked_div(&last.lo, w, Up)?;
        let ratio = B::integer(1, w).hi.add(&fraction, w, Up);
        let bound = magnitude(c).checked_mul(&ratio, w, Up)?;
        // Near the real axis the imaginary part may be much smaller
        // than this bound. Write D = c_n (s+2n−1), J = Re(s)+2n−1.
        // Bound |Im D|/J separately. In the integral the phase factor
        // has imaginary part bounded by |Im s| ln(qx), x >= z > 1.
        // Its weighted mean logarithm equals ln t + 1/J.
        let imag = if !b.is_zero() && b < Float::from_f64(0.03125, 1, Nearest) {
            let a =
                c.1.magnitude()
                    .add(&c.0.magnitude().checked_mul(&fraction, w, Up)?, w, Up);
            Some((a, bound.checked_mul(&b, w, Up)?))
        } else {
            None
        };
        let derivative = slopes
            .map(|v| Derivative::new(v, c, &last, &s.1))
            .transpose()?;
        Ok(Self {
            coefficients,
            bound,
            imag,
            derivative,
        })
    }

    fn polynomial(coefficients: &[Pair], square: &B, real: bool) -> Result<Pair> {
        let mut coeffs = coefficients.iter().rev();
        let mut h = coeffs.next().unwrap().clone();
        for c in coeffs {
            h.0 = h.0.mul(square)?.add(&c.0);
            if !real {
                h.1 = h.1.mul(square)?.add(&c.1);
            }
        }
        Ok(h)
    }

    fn evaluate(&self, v: &Pair, x: &B, t: &B, log: &B, real: bool) -> Result<Sum> {
        let w = x.lo.precision();
        let n = self.coefficients.len() as u64;
        let square = x.mul(x)?;
        // v x (c_1 + c_2 x² + ... + c_n x^(2n−2)), where x=q/t.
        let h = Self::polynomial(&self.coefficients, &square, real)?;
        let evaluate = |h: &Pair| {
            if real {
                Ok((v.0.mul(&h.0.mul(x)?)?, B::integer(0, w)))
            } else {
                mul(v, &scale(h, x)?)
            }
        };
        let term = evaluate(&h)?;
        let radius = pow_up(&x.hi, 2 * n - 1)?.checked_mul(&magnitude(v), w, Up)?;
        let slope = if let Some(d) = &self.derivative {
            let dh = Self::polynomial(&d.coefficients, &square, real)?;
            let slope = evaluate(&sub(&dh, &scale(&h, log)?))?;
            let (a, b) = d.bounds(self, log, w)?;
            Some((
                slope.0.widen(&a.checked_mul(&radius, w, Up)?),
                if real {
                    B::integer(0, w)
                } else {
                    slope.1.widen(&b.checked_mul(&radius, w, Up)?)
                },
            ))
        } else {
            None
        };
        let err = self.bound.checked_mul(&radius, w, Up)?;
        let imag = if real {
            B::integer(0, w)
        } else if let Some((a, b)) = &self.imag {
            // J≥1 and ln(t) ≤ ceil(log₂ t) for t≥1.
            let upper = t.hi.exponent().unwrap() + w as i64 + 1;
            let log = B::integer(upper as u64, w);
            let factor = a.add(&b.checked_mul(&log.hi, w, Up)?, w, Up);
            term.1.widen(&factor.checked_mul(&radius, w, Up)?)
        } else {
            term.1.widen(&err)
        };
        Ok(Sum {
            value: (term.0.widen(&err), imag),
            slope,
        })
    }
}

fn ln_positive(x: &B) -> Result<B> {
    let w = x.lo.precision();
    let lo = x.lo.checked_ln(w, Down)?;
    // One downward rounding and its successor enclose ln(lo).
    // For rational shifts ln(hi) − ln(lo) ≤ (hi − lo)/lo.
    let mut hi = if lo.is_zero() {
        lo.clone()
    } else {
        lo.next_up()
    };
    if x.lo != x.hi {
        let delta = x.hi.sub(&x.lo, w, Up).checked_div(&x.lo, w, Up)?;
        hi = hi.add(&delta, w, Up);
    }
    Ok(B { lo, hi })
}

// t^(-s) for a positive base with an enclosed logarithm. The argument
// s is exact. On the critical line use a reciprocal square root for
// the amplitude, so that only the phase needs the logarithm.
fn power(s: &Pair, t: &B, log: &B) -> Result<Pair> {
    let a = &s.0.lo;
    let w = a.precision();
    let amplitude = if a.is_zero() {
        B::integer(1, w)
    } else if *a == Float::from_f64(0.5, 1, Nearest) {
        B {
            lo: t.hi.checked_recip_sqrt(w, Down)?,
            hi: t.lo.checked_recip_sqrt(w, Up)?,
        }
    } else if *a == Float::from_f64(1., 1, Nearest) {
        B::integer(1, w).div(t)?
    } else {
        let r = s.0.mul(log)?.neg();
        let delta = r.hi.sub(&r.lo, w, Up);
        let one = B::integer(1, w);
        if delta < one.lo {
            // exp(delta) ≤ 1/(1−delta) by the geometric series.
            let lo = r.lo.checked_exp(w, Down)?;
            let hi = lo
                .next_up()
                .checked_div(&one.lo.sub(&delta, w, Down), w, Up)?;
            B { lo, hi }
        } else {
            r.exp()?
        }
    };
    if s.1.lo.is_zero() {
        Ok((amplitude, B::integer(0, w)))
    } else {
        polar(&amplitude, &s.1.mul(log)?.neg())
    }
}

// (exp(u)−1)/u near zero. For |u| ≤ 1/2 all successive terms
// decrease by a factor at least two, so twice the 1-norm of the
// first omitted term bounds both remainder components.
fn exprel(u: &Pair, derivative: bool) -> Result<Pair> {
    let w = u.0.lo.precision();
    let zero = B::integer(0, w);
    if !derivative && u.1.lo.is_zero() && u.1.hi.is_zero() {
        // ∫₀¹ exp(tx) dt is increasing on the whole real line.
        let x = B {
            lo: u.0.lo.checked_exprel(w, Down)?,
            hi: u.0.hi.checked_exprel(w, Up)?,
        };
        return Ok((x, zero));
    }
    let threshold = B::integer(1, w).lo.checked_ldexp(-(w as i64))?;
    let imag_threshold = threshold.checked_mul(&u.1.magnitude(), w, Up)?;
    let lead = if derivative {
        B::point(&Float::from_f64(0.5, w, Nearest))
    } else {
        B::integer(1, w)
    };
    let mut term = (lead, zero);
    let mut sum = term.clone();
    for k in 1..=w + 16 {
        term = if derivative {
            // Coefficient (k+1)/(k+2)! of the derivative series.
            let factor = B::integer(k + 1, w).div(&B::integer(k * (k + 2), w))?;
            scale(&mul(&term, u)?, &factor)?
        } else {
            div(mul(&term, u)?, &B::integer(k + 1, w))?
        };
        let size = magnitude(&term);
        if size <= threshold && term.1.magnitude() <= imag_threshold {
            let radius = size.checked_ldexp(1)?;
            // The next imaginary component is bounded by half the
            // current one plus |Im u| times the current 1-norm.
            // Sum this inequality to retain tiny imaginary parts.
            let mixing = size
                .checked_mul(&u.1.magnitude(), w, Up)?
                .checked_ldexp(2)?;
            let imag = term.1.magnitude().checked_ldexp(1)?.add(&mixing, w, Up);
            return Ok((sum.0.widen(&radius), sum.1.widen(&imag)));
        }
        sum = add(&sum, &term);
    }
    Err(Error::ResourceLimit)
}

pub(crate) struct Progressions {
    m: u64,
    q: u64,
    s: Pair,
    powers: Powers,
    short: Option<Short>,
    correction: Correction,
    reciprocal: Option<Pair>,
}

impl Progressions {
    pub(crate) fn new(s: &C, q: u64, w: u64) -> Result<Self> {
        Self::build(s, q, w, false)
    }

    pub(crate) fn derivative(s: &C, q: u64, w: u64) -> Result<Self> {
        Self::build(s, q, w, true)
    }

    fn build(s: &C, q: u64, w: u64, derivative: bool) -> Result<Self> {
        Self::classes(s, q, q, w, derivative)
    }

    #[cfg(feature = "lfunctions")]
    pub(crate) fn periodic(
        s: &C,
        q: usize,
        active: usize,
        w: u64,
        derivative: bool,
    ) -> Result<Self> {
        debug_assert!(active <= q && (1..=65536).contains(&q));
        Self::classes(s, q as u64, active as u64, w, derivative)
    }

    fn classes(s: &C, q: u64, active: u64, w: u64, derivative: bool) -> Result<Self> {
        if !(48..=8192).contains(&w)
            || w < s.re.precision().max(s.im.precision())
            // The completed L-function can reflect −256 to 257.
            || s.re.abs() > Float::from_f64(257., 9, Nearest)
            || s.im.abs() > crate::complex::certified::zeta_height_limit()
        {
            return Err(Error::ResourceLimit);
        }
        let a = B::point(&s.re.round(w, Nearest));
        let b = B::point(&s.im.round(w, Nearest));
        let extra = if a.lo.is_sign_negative() {
            a.lo.abs().ceil().unwrap().to_u64().unwrap()
        } else {
            0
        };
        let height = b.lo.abs().ceil().unwrap().to_u64().unwrap();
        // At low heights the last correction with m≈n decays roughly
        // as (π e)^(-2n). At height h≫n it decays as (h/(2πm))^(2n).
        // Use a shorter sum at large h and share more corrections
        // across the residue classes. The rational estimate for n/w
        // interpolates from about 1/4 at h=w/2 to 4/5 as h/w grows.
        // The integral remainder still decides when to refine.
        let (n, m) = if height >= w.div_ceil(2) {
            let n = (w * (4 * height + 2 * w)).div_ceil(5 * height + 14 * w);
            (n, (height + w).div_ceil(4))
        } else {
            (w.div_ceil(6), w.div_ceil(6) + height)
        };
        let n = n + 4 + extra.div_ceil(2);
        let m = m + 8 + extra;
        if active > (1 << 19) / m {
            return Err(Error::ResourceLimit);
        }
        let one = B::integer(1, w);
        let reciprocal = if b.lo.is_zero() && a.lo == one.lo {
            None
        } else {
            Some(inverse(&(a.sub(&one), b.clone()))?)
        };
        let s = (a, b);
        let correction = Correction::new(&s, n, derivative)?;
        // Sparse periods charge only the residue classes actually
        // visited. Their indices still fit in 32 bits (q ≤ 65536).
        let cache = if q * m <= 1 << 19 && 128 * active >= q {
            (q * m) as usize
        } else {
            0
        };
        let short = Short::new(&s, cache);
        let powers = Powers::new(cache, w, derivative, short.is_some());
        Ok(Self {
            m,
            q,
            s,
            powers,
            short,
            correction,
            reciprocal,
        })
    }

    pub(crate) fn near_pole(&self) -> bool {
        let w = self.s.0.lo.precision();
        self.s
            .0
            .sub(&B::integer(1, w))
            .magnitude()
            .add(&self.s.1.magnitude(), w, Up)
            <= Float::from_f64(0.03125, 1, Nearest)
    }

    // An arbitrary period may have nonzero mean. Its caller decides
    // whether to subtract the common pole 1/(q(s−1)) in each class.
    #[cfg(feature = "lfunctions")]
    pub(crate) fn periodic_sum(
        &mut self,
        residue: usize,
        regular: bool,
    ) -> Result<(Pair, Option<Pair>)> {
        let Sum { value, slope } = self.integer_sum(residue as u64, regular)?;
        Ok((value, slope))
    }

    // In character sums q>1 indicates a primitive nonprincipal
    // character. Remove the common pole near 1, before summation.
    // Its contribution vanishes since Σ χ(a) = 0 over a full period.
    #[cfg(feature = "lfunctions")]
    pub(crate) fn sum(&mut self, residue: u64) -> Result<Pair> {
        Ok(self
            .integer_sum(residue, self.q > 1 && self.near_pole())?
            .requested())
    }

    #[cfg(feature = "lfunctions")]
    pub(crate) fn sum_with_derivative(&mut self, residue: u64) -> Result<(Pair, Pair)> {
        self.pair(residue, self.q > 1 && self.near_pole())
    }

    pub(super) fn pair(&mut self, residue: u64, regular: bool) -> Result<(Pair, Pair)> {
        let Sum { value, slope } = self.integer_sum(residue, regular)?;
        Ok((value, slope.expect("a derivative plan")))
    }

    // Restore the pole only at final rounding. If it is an exact
    // dyadic and the regular part fits inside one ulp, even a very
    // small residual can decide directed rounding.
    pub(super) fn final_hurwitz(&mut self, offset: &B, regular: bool) -> Result<Pair> {
        let restore = !regular && self.near_pole();
        let result = self.hurwitz(offset, regular || restore)?;
        if !restore {
            return Ok(result);
        }
        self.restore_pole(result, None, self.correction.derivative.is_some())
    }

    fn restore_pole(&self, result: Pair, residue: Option<&B>, derivative: bool) -> Result<Pair> {
        use super::super::special::finish;
        let pole = self.reciprocal.as_ref().ok_or(Error::Domain)?;
        let mut lead = if derivative {
            let square = mul(pole, pole)?;
            (square.0.neg(), square.1.neg())
        } else {
            pole.clone()
        };
        if let Some(residue) = residue {
            lead = scale(&lead, residue)?;
        }
        Ok((
            finish(&lead.0, &result.0)?,
            if self.s.1.lo.is_zero() {
                B::integer(0, self.s.0.lo.precision())
            } else {
                finish(&lead.1, &result.1)?
            },
        ))
    }

    fn initial(&self) -> Sum {
        let w = self.s.0.lo.precision();
        let zero = || (B::integer(0, w), B::integer(0, w));
        Sum {
            value: zero(),
            slope: self.correction.derivative.as_ref().map(|_| zero()),
        }
    }

    // For a small denominator and a high ordinate, pull q^s out of
    // the Hurwitz sum to reuse cached powers of the integer bases.
    // d/ds (q^s F) = q^s (F' + ln(q) F). Here |s−1| ≥ 64, so the
    // regularized version can subtract its pole at the end.
    pub(super) fn fraction(
        s: &C,
        r: u64,
        q: u64,
        w: u64,
        derivative: bool,
        regular: bool,
    ) -> Result<Pair> {
        let mut plan = Self::classes(s, q, 1, w, derivative)?;
        let sum = plan.integer_sum(r, false)?;
        let mut result = if q == 1 {
            sum.requested()
        } else {
            let v = if let Some(d) = sum.slope {
                add(&d, &scale(&sum.value, &plan.powers.log(q as usize, w)?)?)
            } else {
                sum.value
            };
            let factor = inverse(&plan.powers.at(q as usize, &plan.s)?)?;
            mul(&factor, &v)?
        };
        if regular {
            let pole = plan.reciprocal.as_ref().ok_or(Error::Domain)?;
            result = if derivative {
                add(&result, &mul(pole, pole)?)
            } else {
                sub(&result, pole)
            };
        }
        Ok(result)
    }

    fn integer_sum(&mut self, residue: u64, regular: bool) -> Result<Sum> {
        let (m, q) = (self.m, self.q);
        let w = self.s.0.lo.precision();
        // An improper Hurwitz shift can start beyond the first period.
        debug_assert!(residue > 0);
        if residue <= q
            && let Some(short) = &mut self.short
        {
            let derivative = self.correction.derivative.is_some();
            let (sum, v) = short.sum(&self.powers, residue, q, m, w, derivative)?;
            return self.finish(sum, v, B::integer(residue + (m - 1) * q, w), regular);
        }
        let mut sum = self.initial();
        for k in 0..m - 1 {
            let t = (residue + k * q) as usize;
            let term = if let Some(d) = &mut sum.slope {
                let (v, log) = self.powers.at_with_log(t, &self.s)?;
                *d = sub(d, &scale(&v, &log)?);
                v
            } else {
                self.powers.at(t, &self.s)?
            };
            sum.value = add(&sum.value, &term);
        }
        let t = residue + (m - 1) * q;
        let v = self.powers.at(t as usize, &self.s)?;
        self.finish(sum, v, B::integer(t, w), regular)
    }

    pub(crate) fn hurwitz(&mut self, offset: &B, regular: bool) -> Result<Pair> {
        let w = self.s.0.lo.precision();
        debug_assert_eq!(self.q, 1);
        let one = B::integer(1, w);
        if offset.lo == one.lo && offset.hi == one.hi {
            return Ok(self.integer_sum(1, regular)?.requested());
        }
        let mut sum = self.initial();
        for k in 0..self.m - 1 {
            let t = offset.add(&B::integer(k, w));
            let log = ln_positive(&t)?;
            let v = power(&self.s, &t, &log)?;
            if let Some(d) = &mut sum.slope {
                *d = sub(d, &scale(&v, &log)?);
            }
            sum.value = add(&sum.value, &v);
        }
        let t = offset.add(&B::integer(self.m - 1, w));
        Ok(self
            .finish(sum, power(&self.s, &t, &ln_positive(&t)?)?, t, regular)?
            .requested())
    }

    // t^(1−s)/(q(s−1)), optionally subtracting 1/(q(s−1)).
    fn integral(&self, v: &Pair, t: &B, q: &B, log: &B, regular: bool) -> Result<Sum> {
        let w = t.lo.precision();
        let one = B::integer(1, w);
        let zero = B::integer(0, w);
        if regular {
            let u = scale(&(one.sub(&self.s.0), self.s.1.neg()), log)?;
            if magnitude(&u) <= Float::from_f64(0.5, 1, Nearest) {
                // −ln(t) exprel((1−s) ln t)/q is analytic at s=1.
                let slope = if self.correction.derivative.is_some() {
                    Some(scale(&exprel(&u, true)?, &log.mul(log)?.div(q)?)?)
                } else {
                    None
                };
                return Ok(Sum {
                    value: scale(&exprel(&u, false)?, &log.neg().div(q)?)?,
                    slope,
                });
            }
        }
        let reciprocal = self.reciprocal.as_ref().ok_or(Error::Domain)?;
        let z = t.div(q)?;
        let mut r = v.0.mul(&z)?;
        if regular {
            r = r.sub(&one.div(q)?);
        }
        let value = if self.s.1.lo.is_zero() {
            (r.mul(&reciprocal.0)?, zero)
        } else {
            mul(&(r, v.1.mul(&z)?), reciprocal)?
        };
        let slope = if self.correction.derivative.is_some() {
            // For either integral I, (s−1)I = v z − constant.
            let a = add(&value, &scale(v, &z.mul(log)?)?);
            Some(mul(&(a.0.neg(), a.1.neg()), reciprocal)?)
        } else {
            None
        };
        Ok(Sum { value, slope })
    }

    fn finish(&self, sum: Sum, v: Pair, t: B, regular: bool) -> Result<Sum> {
        let w = t.lo.precision();
        let real = self.s.1.lo.is_zero();
        let size = B::integer(self.q, w);
        let log = if regular || sum.slope.is_some() {
            ln_positive(&t)?
        } else {
            B::integer(0, w)
        };
        let integral = self.integral(&v, &t, &size, &log, regular)?;
        let corr = self
            .correction
            .evaluate(&v, &size.div(&t)?, &t, &log, real)?;
        let combine = |sum: Pair, endpoint: Pair, integral: Pair, corr: Pair| -> Result<Pair> {
            let total = add(&add(&sum, &div(endpoint, &B::integer(2, w))?), &integral);
            let (x, y) = add(&total, &corr);
            Ok((x, if real { B::integer(0, w) } else { y }))
        };
        let slope = if let Some(d) = sum.slope {
            Some(combine(
                d,
                scale(&v, &log.neg())?,
                integral.slope.unwrap(),
                corr.slope.unwrap(),
            )?)
        } else {
            None
        };
        Ok(Sum {
            value: combine(sum.value, v, integral.value, corr.value)?,
            slope,
        })
    }
}
