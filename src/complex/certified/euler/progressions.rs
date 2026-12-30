//! Shared Euler–Maclaurin data for all residue classes at one s.
//! Summing (a+kq)^(-s) directly avoids rounding the Hurwitz shift a/q.

use super::{
    B, C, Error, Float, Nearest, Pair, Result, RoundingMode, add, bernoulli_coefficients, div,
    exp_bounds, inverse, mul, scale,
};
use RoundingMode::TowardPositive as Up;
use alloc::{vec, vec::Vec};

// For a composite j=uv, j^(-s) is the product of u^(-s) and v^(-s).
// Cache only proper divisor powers, keeping space bounded even when
// both the precision and the period are large. Skip nonunits implicitly
// by computing only the values requested during the residue sums.
struct Powers {
    divisor: Vec<u32>,
    values: Vec<Option<Pair>>,
}

impl Powers {
    fn new(n: usize, w: u64) -> Self {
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
        let count = (n / 2 + 1).min((16 << 20) / bytes);
        Self {
            divisor,
            values: vec![None; count],
        }
    }

    fn at(&mut self, j: usize, s: &Pair) -> Result<Pair> {
        if let Some(Some(v)) = self.values.get(j) {
            return Ok(v.clone());
        }
        let w = s.0.lo.precision();
        let d = self.divisor[j] as usize;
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
        } else {
            let t = B::integer(j as u64, w);
            if real {
                let power = if s.0.lo == Float::from_f64(0.5, 1, Nearest) {
                    B::at(|r| t.lo.checked_recip_sqrt(w, r))?
                } else if s.0.lo == Float::from_f64(1., 1, Nearest) {
                    B::integer(1, w).div(&t)?
                } else {
                    B::at(|r| t.lo.checked_pow(&s.0.lo.neg(), w, r))?
                };
                (power, B::integer(0, w))
            } else {
                let log = B::at(|r| t.lo.checked_ln(w, r))?;
                exp_bounds(&s.0.mul(&log)?.neg(), &s.1.mul(&log)?.neg())?
            }
        };
        if let Some(slot) = self.values.get_mut(j) {
            *slot = Some(v.clone());
        }
        Ok(v)
    }
}

// Positive upper bound for a power. The exponent is at most 2n−1.
fn pow_up(x: &Float, mut k: u64) -> Result<Float> {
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

struct Correction {
    coefficients: Vec<Pair>,
    bound: Float,
}

impl Correction {
    fn new(s: &Pair, n: u64) -> Result<Self> {
        let w = s.0.lo.precision();
        let mut coefficients = Vec::with_capacity(n as usize);
        let shift = |j| (s.0.add(&B::integer(j, w)), s.1.clone());
        // r_k=(s)_{2k−1}/(2k−1)!. Each coefficient
        // c_k=B_{2k} r_k/(2k) is independent of the residue.
        let mut r = s.clone();
        for (i, c) in bernoulli_coefficients(n).enumerate() {
            let j = 2 * (i as u64 + 1);
            let coef = B::at(|m| Ok(Float::from_rational(&c, w, m)))?;
            coefficients.push(scale(&r, &coef)?);
            if j < 2 * n {
                let mult = mul(&shift(j - 1), &shift(j))?;
                r = div(mul(&r, &mult)?, &B::integer(j * (j + 1), w))?;
            }
        }
        // For v=t^(-s), z=t/q, integrate the periodic Bernoulli
        // remainder over [z,∞). With |B_{2n}(x)| ≤ |B_{2n}|, its
        // magnitude is bounded by |c_n v| z^(1−2n) times
        // |s+2n−1|/(Re(s)+2n−1). Use the 1-norm throughout.
        let last = shift(2 * n - 1);
        let ratio =
            B::integer(1, w)
                .hi
                .add(&s.1.magnitude().checked_div(&last.0.lo, w, Up)?, w, Up);
        let bound = magnitude(coefficients.last().unwrap()).checked_mul(&ratio, w, Up)?;
        Ok(Self {
            coefficients,
            bound,
        })
    }

    fn evaluate(&self, v: &Pair, x: &B, real: bool) -> Result<Pair> {
        let w = x.lo.precision();
        let n = self.coefficients.len() as u64;
        let square = x.mul(x)?;
        let mut coeffs = self.coefficients.iter().rev();
        let mut h = coeffs.next().unwrap().clone();
        // v x (c_1 + c_2 x² + ... + c_n x^(2n−2)), where x=q/t.
        for c in coeffs {
            h.0 = h.0.mul(&square)?.add(&c.0);
            if !real {
                h.1 = h.1.mul(&square)?.add(&c.1);
            }
        }
        let term = if real {
            (v.0.mul(&h.0.mul(x)?)?, B::integer(0, w))
        } else {
            mul(v, &scale(&h, x)?)?
        };
        let err = self
            .bound
            .checked_mul(&pow_up(&x.hi, 2 * n - 1)?, w, Up)?
            .checked_mul(&magnitude(v), w, Up)?;
        Ok((
            term.0.widen(&err),
            if real {
                B::integer(0, w)
            } else {
                term.1.widen(&err)
            },
        ))
    }
}

pub(crate) struct Progressions {
    m: u64,
    q: u64,
    s: Pair,
    powers: Powers,
    correction: Correction,
    reciprocal: Option<Pair>,
}

impl Progressions {
    pub(crate) fn new(s: &C, q: u64, w: u64) -> Result<Self> {
        if !(48..=8192).contains(&w)
            || w < s.re.precision().max(s.im.precision())
            // The completed L-function can reflect −256 to 257.
            || s.re.abs() > Float::from_f64(257., 9, Nearest)
            || s.im.abs() > Float::from_f64(1024., 1, Nearest)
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
        // For moderate s and m≈n the last term decays roughly as
        // (π e)^(-2n). The rigorous remainder and endpoint agreement
        // decide whether this choice suffices for each rounding request.
        let n = w.div_ceil(6) + 4 + extra.div_ceil(2);
        let m = w.div_ceil(6) + 8 + extra + height;
        if q > (1 << 19) / m {
            return Err(Error::ResourceLimit);
        }
        let one = B::integer(1, w);
        let reciprocal = if b.lo.is_zero() && a.lo == one.lo {
            None
        } else {
            Some(inverse(&(a.sub(&one), b.clone()))?)
        };
        let s = (a, b);
        let correction = Correction::new(&s, n)?;
        let powers = Powers::new((q * m) as usize, w);
        Ok(Self {
            m,
            q,
            s,
            powers,
            correction,
            reciprocal,
        })
    }

    // At s=1 return the finite part. The common residue 1/q cancels in
    // a nonprincipal character sum. Callers reject uncancelled poles.
    pub(crate) fn sum(&mut self, residue: u64) -> Result<Pair> {
        let (m, q) = (self.m, self.q);
        let (a, b) = &self.s;
        let w = a.lo.precision();
        debug_assert!((1..=q).contains(&residue));
        let two = B::integer(2, w);
        let zero = B::integer(0, w);
        let real = b.lo.is_zero();
        let mut sum = (zero.clone(), zero.clone());
        for k in 0..m - 1 {
            let t = (residue + k * q) as usize;
            sum = add(&sum, &self.powers.at(t, &self.s)?);
        }
        let t = residue + (m - 1) * q;
        let v = self.powers.at(t as usize, &self.s)?;
        let size = B::integer(q, w);
        let end = B::integer(t, w);
        // t^{-s}/2 + t^{1-s}/(q(s-1)).
        let integral = if let Some(reciprocal) = &self.reciprocal {
            let z = end.div(&size)?;
            if real {
                (v.0.mul(&z)?.mul(&reciprocal.0)?, zero.clone())
            } else {
                mul(&scale(&v, &z)?, reciprocal)?
            }
        } else {
            let log = B::at(|r| end.lo.checked_ln(w, r))?;
            (log.neg().div(&size)?, zero.clone())
        };
        sum = add(&add(&sum, &div(v.clone(), &two)?), &integral);
        let corr = self.correction.evaluate(&v, &size.div(&end)?, real)?;
        let (x, y) = add(&sum, &corr);
        Ok((x, if real { zero } else { y }))
    }
}
