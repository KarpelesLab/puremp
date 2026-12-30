//! Gamma and zeta via Euler–Maclaurin summation. The absolute value
//! of a periodic Bernoulli polynomial B_{2m} is bounded by |B_{2m}|
//! term by term in its cosine series. The same bound works for the
//! two integral remainders below, independently of the imaginary part.
use super::{
    B, C, Pair, ln,
    power::exp_bounds,
    refine,
    special::{div, mul},
    start,
};
use crate::{Error, Float, Result, RoundingMode, float::bernoulli_coefficients};
use RoundingMode::{Nearest, TowardPositive as Up};

fn add(x: &Pair, y: &Pair) -> Pair {
    (x.0.add(&y.0), x.1.add(&y.1))
}
fn sub(x: &Pair, y: &Pair) -> Pair {
    (x.0.sub(&y.0), x.1.sub(&y.1))
}
fn scale(x: &Pair, c: &B) -> Result<Pair> {
    Ok((x.0.mul(c)?, x.1.mul(c)?))
}
fn inverse((a, b): &Pair) -> Result<Pair> {
    let den = a.mul(a)?.add(&b.mul(b)?);
    div((a.clone(), b.neg()), &den)
}
fn guard(z: &C, w: u64) -> Result<u64> {
    // Keep the dyadic real part exact under addition of every small
    // integer in the shift. Limit recurrence length and table size.
    let low = z.re.exponent().unwrap_or(0).min(0).unsigned_abs();
    if z.im.exponent().unwrap_or(0) < -65536 {
        return Err(Error::ResourceLimit);
    }
    Ok(w.max(low + 48) + 32)
}

pub(crate) fn log_gamma(z: &C, w: u64) -> Result<Pair> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    let n = w.div_ceil(5) + 1;
    let one = B::integer(1, w);
    let two = B::integer(2, w);
    let half = one.div(&two)?;
    let zero = B::integer(0, w);
    let mut total = (zero.clone(), zero.clone());
    let mut arg = C::new(z.re.round(w, Nearest), z.im.round(w, Nearest));
    // Shift to Re(Z) >= n, subtracting principal logarithms. This
    // continues log-gamma without reducing its imaginary part mod 2π.
    let goal = B::integer(n, w);
    while arg.re < goal.lo {
        if arg.re.is_zero() && arg.im.is_zero() {
            return Err(Error::Domain);
        }
        total = sub(&total, &ln(&arg, w)?);
        let (v, exact) = arg.re.add_ternary(&one.lo, w, Nearest);
        if !exact.is_eq() {
            return Err(Error::ResourceLimit);
        }
        arg.re = v;
    }
    let a = B::point(&arg.re);
    let b = B::point(&arg.im);
    let lead = mul(&(a.sub(&half), b.clone()), &ln(&arg, w)?)?;
    total = add(&total, &sub(&lead, &(a.clone(), b.clone())));
    let log_twopi = B::at(|m| Float::checked_pi(w, m)?.checked_ldexp(1)?.checked_ln(w, m))?;
    total.0 = total.0.add(&log_twopi.div(&two)?);
    let reciprocal = inverse(&(a.clone(), b))?;
    let inv_square = mul(&reciprocal, &reciprocal)?;
    let mut power = reciprocal;
    let mut bound = one.div(&a)?;
    let aa = a.mul(&a)?;
    for (i, c) in bernoulli_coefficients(n).enumerate() {
        let k = i as u64 + 1;
        let coef = B::at(|m| Ok(Float::from_rational(&c, w, m)))?.div(&B::integer(2 * k - 1, w))?;
        total = add(&total, &scale(&power, &coef)?);
        if k == n {
            // Integrate |B_{2n}| |Z+t|^{-2n} / (2n) for t>=0,
            // replacing |Z+t| by Re(Z)+t in the denominator.
            let error = bound.mul(&coef)?.magnitude();
            return Ok((total.0.widen(&error), total.1.widen(&error)));
        }
        power = mul(&power, &inv_square)?;
        bound = bound.div(&aa)?;
    }
    unreachable!()
}

fn gamma(z: &C, p: u64, mode: RoundingMode, log: bool) -> Result<C> {
    let start = start(z, p)?;
    if z.im.is_zero() && (!log || !z.re.is_sign_negative()) {
        let re = if log {
            z.re.checked_ln_gamma(p, mode)?
        } else {
            z.re.checked_gamma(p, mode)?
        };
        return Ok(C::new(re, z.im.round(p, mode)));
    }
    if z.im.is_zero()
        && (z.re.is_zero()
            || i128::from(z.re.exponent().unwrap())
                + i128::from(z.re.significand().unwrap().trailing_zeros())
                >= 0)
    {
        return Err(Error::Domain);
    }
    if z.re < Float::from_f64(-1024., 1, Nearest)
        || z.re.abs() > Float::from_f64(1073741824., 1, Nearest)
        || z.im.abs() > Float::from_f64(1073741824., 1, Nearest)
    {
        return Err(Error::ResourceLimit);
    }
    refine(guard(z, start)?, p, mode, |w| {
        let (a, b) = log_gamma(z, w)?;
        if log { Ok((a, b)) } else { exp_bounds(&a, &b) }
    })
}

// Shared Euler–Maclaurin data for all residue classes at one s.
// Summing (a+kq)^(-s) directly avoids rounding the Hurwitz shift a/q.
pub(crate) struct Progressions {
    w: u64,
    m: u64,
    q: u64,
    a: B,
    b: B,
    coefficients: alloc::vec::Vec<B>,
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
        let n = w.div_ceil(5) + 2 + extra.div_ceil(2);
        let m = w.div_ceil(3) + 12 + extra + height;
        if q > (1 << 19) / m {
            return Err(Error::ResourceLimit);
        }
        let coefficients = bernoulli_coefficients(n)
            .map(|c| B::at(|r| Ok(Float::from_rational(&c, w, r))))
            .collect::<Result<_>>()?;
        Ok(Self {
            w,
            m,
            q,
            a,
            b,
            coefficients,
        })
    }

    // At s=1 return the finite part. The common residue 1/q cancels in
    // a nonprincipal character sum. Callers reject uncancelled poles.
    pub(crate) fn sum(&self, residue: u64) -> Result<Pair> {
        let Self {
            w,
            m,
            q,
            a,
            b,
            coefficients,
        } = self;
        let (w, m, q) = (*w, *m, *q);
        debug_assert!((1..=q).contains(&residue));
        let one = B::integer(1, w);
        let two = B::integer(2, w);
        let zero = B::integer(0, w);
        let real = b.lo.is_zero();
        let at = |j| -> Result<Pair> {
            if j == 1 {
                return Ok((one.clone(), zero.clone()));
            }
            let t = B::integer(j, w);
            if real {
                return Ok((
                    B::at(|r| t.lo.checked_pow(&a.lo.neg(), w, r))?,
                    zero.clone(),
                ));
            }
            let log = B::at(|r| t.lo.checked_ln(w, r))?;
            exp_bounds(&a.mul(&log)?.neg(), &b.mul(&log)?.neg())
        };
        let mut sum = (zero.clone(), zero.clone());
        for k in 0..m - 1 {
            sum = add(&sum, &at(residue + k * q)?);
        }
        let t = residue + (m - 1) * q;
        let v = at(t)?;
        let size = B::integer(q, w);
        let z = B::integer(t, w).div(&size)?;
        // t^{-s}/2 + t^{1-s}/(q(s-1)), z=t/q.
        let integral = if real && a.lo == one.lo {
            let log = B::at(|r| B::integer(t, w).lo.checked_ln(w, r))?;
            (log.neg().div(&size)?, zero.clone())
        } else {
            mul(&scale(&v, &z)?, &inverse(&(a.sub(&one), b.clone()))?)?
        };
        sum = add(&add(&sum, &div(v.clone(), &two)?), &integral);
        let shift = |j| (a.add(&B::integer(j, w)), b.clone());
        // r_k=(s)_{2k−1} t^{-s} z^{1−2k}/(2k−1)!
        let mut r = div(mul(&shift(0), &v)?, &z)?;
        let square = z.mul(&z)?;
        for (i, coef) in coefficients.iter().enumerate() {
            let j = 2 * (i as u64 + 1);
            let term = scale(&r, coef)?;
            sum = add(&sum, &term);
            if i + 1 == coefficients.len() {
                // Integrate |B_{2n}| |(s)_{2n}| x^{-Re(s)−2n}/(2n)!
                // from z to infinity and multiply by q^{-Re(s)}.
                // The result is bounded by the norm of the last term
                // times |s+2n−1|/(Re(s)+2n−1). Use the 1-norm.
                if real {
                    return Ok((sum.0.widen(&term.0.magnitude()), zero));
                }
                let last = shift(j - 1);
                let ratio = one
                    .hi
                    .add(&b.magnitude().checked_div(&last.0.lo, w, Up)?, w, Up);
                let err = term
                    .0
                    .magnitude()
                    .add(&term.1.magnitude(), w, Up)
                    .checked_mul(&ratio, w, Up)?;
                return Ok((sum.0.widen(&err), sum.1.widen(&err)));
            }
            let mult = mul(&shift(j - 1), &shift(j))?;
            let den = square.mul(&B::integer(j * (j + 1), w))?;
            r = div(mul(&r, &mult)?, &den)?;
        }
        unreachable!()
    }
}

impl C {
    /// Componentwise correctly rounded Γ(z). Returns [`Error::Domain`] at
    /// nonpositive integer poles. On the real axis the imaginary zero is
    /// preserved. See [`Self::checked_ln_gamma`] for off-axis limits.
    pub fn checked_gamma(&self, p: u64, m: RoundingMode) -> Result<Self> {
        gamma(self, p, m, false)
    }

    /// Componentwise correctly rounded log Γ(z), analytic off the
    /// nonpositive real axis and real for z>0. The upper lip at a
    /// nonintegral x<0 has phase −π ceil(−x). An imaginary −0 selects
    /// the conjugate value. Nonpositive integer poles give [`Error::Domain`].
    ///
    /// The shift and Stirling expansion require Re(z) ≥ −1024, component
    /// magnitudes ≤ 2³⁰ and at most 8192 working bits, including guards
    /// for exact integer shifts. Excessive shifts, extreme exponents or
    /// ambiguous rounding give [`Error::ResourceLimit`]. Positive real
    /// arguments use the scalar implementation directly.
    pub fn checked_ln_gamma(&self, p: u64, m: RoundingMode) -> Result<Self> {
        gamma(self, p, m, true)
    }

    /// Componentwise correctly rounded Riemann zeta. At 1 returns
    /// [`Error::Domain`]. The real axis uses [`Float::checked_riemann_zeta`].
    /// Off-axis Euler–Maclaurin summation supports |Re(s)| ≤ 256,
    /// |Im(s)| ≤ 1024 and 8192 working bits. Extreme exponents or an
    /// unresolved decision can give [`Error::ResourceLimit`].
    pub fn checked_riemann_zeta(&self, p: u64, m: RoundingMode) -> Result<Self> {
        let base = start(self, p)?;
        if self.im.is_zero() {
            return Ok(C::new(
                self.re.checked_riemann_zeta(p, m)?,
                self.im.round(p, m),
            ));
        }
        if self.re.abs() > Float::from_f64(256., 1, Nearest)
            || self.im.abs() > Float::from_f64(1024., 1, Nearest)
        {
            return Err(Error::ResourceLimit);
        }
        refine(guard(self, base)?, p, m, |w| {
            Progressions::new(self, 1, w)?.sum(1)
        })
    }
    /// Alias for [`Self::checked_riemann_zeta`].
    pub fn checked_zeta(&self, p: u64, m: RoundingMode) -> Result<Self> {
        self.checked_riemann_zeta(p, m)
    }
}
