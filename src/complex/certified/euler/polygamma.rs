//! Euler–Maclaurin for ζ(d+1,z) and the finite part at d=0.
//! Positive integral exponents allow complex offsets without branch
//! choices in the recurrence, including to the left of the imaginary axis.
use super::{
    B, C, Error, Float, Nearest, Pair, Result, RoundingMode, add, div, gamma_work, inverse, ln,
    mul,
    progressions::{coefficients, pow_up},
    refine, scale, start,
};
use crate::Int;
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

fn power(x: &Pair, n: u64) -> Result<Pair> {
    if n == 0 {
        let w = x.0.lo.precision();
        return Ok((B::integer(1, w), B::integer(0, w)));
    }
    let mut y = x.clone();
    for i in (0..n.ilog2()).rev() {
        y = mul(&y, &y)?;
        if n >> i & 1 != 0 {
            y = mul(&y, x)?;
        }
    }
    Ok(y)
}

// Write Z=A+iB, r=d+2n. Integrate |Z+t|^(−r−1) for t≥0.
// Using |Z+t| ≥ A+t gives A^(−r)/r. For the imaginary part,
// integration along the vertical segment first gives the smaller
// bound |B| A^(−r−1) close to the real axis.
fn remainder(z: &C, r: u64, last: &B, w: u64) -> Result<(Float, Float)> {
    let one = B::integer(1, w);
    let inverse = one.hi.checked_div(&z.re, w, Up)?;
    let mut base = pow_up(&inverse, r)?;
    let mut imag = base
        .checked_mul(&inverse, w, Up)?
        .checked_mul(&B::integer(r, w).hi, w, Up)?
        .checked_mul(&z.im.abs(), w, Up)?;
    if z.im.abs() > z.re {
        // |Z+t| ≥ (|Z|+t)/√2 also gives a bound that stays
        // useful at large heights. Round the power of two upward.
        let radius = z.re.checked_hypot(&z.im, w, Down)?;
        let vertical = pow_up(&one.hi.checked_div(&radius, w, Up)?, r)?
            .checked_ldexp((r + 1).div_ceil(2) as i64)?;
        if vertical < base {
            base = vertical;
        }
    }
    if base < imag {
        imag = base.clone();
    }
    let c = last.magnitude();
    Ok((base.checked_mul(&c, w, Up)?, imag.checked_mul(&c, w, Up)?))
}

// At z=1/2+it the reflection formula gives an exponentially small
// component for d≥1. Differentiating Im ψ(1/2+it)=π tanh(πt)/2 in t
// selects Re ψ^(d) for odd d and Im ψ^(d) for even d. For t>0 this
// component is (−1)^floor((d−1)/2) π (2π)^d Σ (−1)^(k−1) k^d u^k,
// u = exp(−2π t), k≥1. Keeping u outside the sum avoids cancellation
// with the much larger algebraic terms in the ordinary expansion.
fn reflected(t: &Float, d: u64, w: u64) -> Result<B> {
    let pi = B::at(|m| Float::checked_pi(w, m))?;
    let twice_pi = pi.add(&pi);
    let u = twice_pi.mul(&B::point(&t.abs()))?.neg().exp()?;
    let one = B::integer(1, w);
    let threshold = one.lo.checked_ldexp(-(w as i64))?;
    let mut sum = one;
    let mut factor = u.clone();
    // The caller ensures 8 |t| ≥ d+8, so the ratio of consecutive
    // magnitudes is at most 2^d u < 2^−8. The alternating error is
    // bounded by the first omitted term.
    for k in 2..=w.div_ceil(8) + 1 {
        let c = Int::from_u64(k).pow(d);
        let term = factor.mul(&B::at(|m| Ok(Float::from_int(&c, w, m)))?)?;
        if term.hi <= threshold {
            let scale = B::at(|m| {
                let base = if m == Down {
                    &twice_pi.lo
                } else {
                    &twice_pi.hi
                };
                base.checked_pow(&B::integer(d, w).lo, w, m)
            })?;
            let value = pi.mul(&scale)?.mul(&u)?.mul(&sum.widen(&term.hi))?;
            let negative = ((d - 1) / 2 % 2 == 1) != (d % 2 == 0 && t.is_sign_negative());
            return Ok(if negative { value.neg() } else { value });
        }
        sum = if k % 2 == 0 {
            sum.sub(&term)
        } else {
            sum.add(&term)
        };
        factor = factor.mul(&u)?;
    }
    Err(Error::ResourceLimit)
}

// Re ψ(1/4+iy) for the theta derivative. Only real parts of
// the shift terms and even reciprocal powers are needed.
pub(super) fn real_digamma_quarter(y: &Float, w: u64) -> Result<B> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    let mut n = w.div_ceil(6) + 4;
    let shifts = if y.abs() >= B::integer(2 * n, w).lo {
        // Use the vertical estimate in remainder() without a shift.
        // |B_{2k}|/(2k) ≤ 4 (2k−1)!/6^(2k) and (2k−1)! ≤ k^(2k−1)
        // give error ≤ 8 (k²/(18 y²))^k. The actual bound below
        // certifies the result independently of this estimate.
        let h = y.abs().floor().unwrap().to_u64().unwrap();
        n = (2..=n)
            .find(|&k| k * (4 + 2 * u64::from((h / k).ilog2())) >= w + 3)
            .unwrap_or(n);
        0
    } else {
        n + 8
    };
    let b = B::point(y);
    let yy = b.mul(&b)?;
    let term = |k| -> Result<_> {
        let x = B::point(&B::integer(4 * k + 1, w).lo.checked_ldexp(-2)?);
        let norm = x.mul(&x)?.add(&yy);
        Ok((x, norm))
    };
    let mut shift = B::integer(0, w);
    for k in 0..shifts {
        let (x, norm) = term(k)?;
        shift = shift.add(&x.div(&norm)?);
    }
    let (x, norm) = term(shifts)?;
    let log_norm = B {
        lo: norm.lo.checked_ln(w, Down)?,
        hi: norm.hi.checked_ln(w, Up)?,
    };
    let inv = div((x.clone(), b.neg()), &norm)?;
    let mut value = log_norm.sub(&inv.0).div(&B::integer(2, w))?.sub(&shift);
    let square = mul(&inv, &inv)?;
    let mut power = square.clone();
    for (i, c) in super::bernoulli_coefficients(n).enumerate() {
        let coef = B::at(|m| Ok(Float::from_rational(&c, w, m)))?;
        value = value.sub(&coef.mul(&power.0)?);
        if i as u64 + 1 == n {
            let end = C::new(x.lo, b.lo);
            let error = remainder(&end, 2 * n, &coef, w)?.0;
            return Ok(value.widen(&error));
        }
        power = mul(&power, &square)?;
    }
    unreachable!()
}

pub(super) fn series(z: &C, d: u64, w: u64) -> Result<Pair> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    let n = w.div_ceil(6) + 4;
    let goal = B::integer(n + 8 + d.div_ceil(2), w);
    let zero = B::integer(0, w);
    let one = B::integer(1, w);
    let mut total = (zero.clone(), zero.clone());
    let mut end = C::new(z.re.round(w, Nearest), z.im.round(w, Nearest));
    let b = B::point(&end.im);
    let reciprocal = |x: &Float| inverse(&(B::point(x), b.clone()));
    while end.re < goal.lo {
        let v = power(&reciprocal(&end.re)?, d + 1)?;
        total = add(&total, &v);
        let (next, exact) = end.re.add_ternary(&one.lo, w, Nearest);
        if !exact.is_eq() {
            return Err(Error::ResourceLimit);
        }
        end.re = next;
    }
    let inv = reciprocal(&end.re)?;
    let lead = power(&inv, d)?;
    // The integral term Z^(−d)/d has finite part −ln Z at d=0.
    let integral = if d == 0 {
        let (x, y) = ln(&end, w)?;
        (x.neg(), y.neg())
    } else {
        div(lead.clone(), &B::integer(d, w))?
    };
    total = add(&total, &integral);
    total = add(&total, &div(mul(&lead, &inv)?, &B::integer(2, w))?);
    let c = coefficients(&(B::integer(d + 1, w), zero.clone()), n, None)?;
    let square = mul(&inv, &inv)?;
    let mut h = (zero.clone(), zero);
    for t in c.iter().rev() {
        h = add(&mul(&h, &square)?, t);
    }
    total = add(&total, &mul(&mul(&lead, &square)?, &h)?);
    let (x, y) = remainder(&end, d + 2 * n, &c.last().unwrap().0, w)?;
    // ψ^(d)(z)=(−1)^(d+1) d! ζ(d+1,z), taking the finite part at d=0.
    let fact = Int::factorial(d);
    let k = B::at(|r| Ok(Float::from_int(&fact, w, r)))?;
    let signed = if d % 2 == 0 { k.neg() } else { k };
    let mut value = scale(&(total.0.widen(&x), total.1.widen(&y)), &signed)?;
    if d > 0
        && z.re == Float::from_f64(0.5, 1, Nearest)
        && z.im.abs().checked_ldexp(3)? >= B::integer((d + 8).max(64), w).lo
    {
        let small = reflected(&end.im, d, w)?;
        if d % 2 == 0 {
            value.1 = small;
        } else {
            value.0 = small;
        }
    }
    Ok(value)
}

impl C {
    /// Componentwise correctly rounded digamma ψ(z) = Γ′(z)/Γ(z).
    /// Nonpositive integers are poles. See [`Self::checked_polygamma`]
    /// for conventions and work limits.
    pub fn checked_digamma(&self, p: u64, m: RoundingMode) -> Result<Self> {
        self.checked_polygamma(0, p, m)
    }

    /// Componentwise correctly rounded derivative of order n of ψ(z).
    /// The real axis uses [`Float::checked_polygamma`] and preserves
    /// the imaginary zero. Nonpositive integers give [`Error::Domain`].
    ///
    /// Off-axis evaluation supports n ≤ 1024, Re(z) ≥ −1024, component
    /// magnitudes ≤ 2³⁰ and up to 8192 working bits. Extreme arguments,
    /// excessive shifts or unresolved rounding give [`Error::ResourceLimit`].
    pub fn checked_polygamma(&self, n: u64, p: u64, m: RoundingMode) -> Result<Self> {
        let base = start(self, p)?;
        if self.im.is_zero() {
            return Ok(C::new(
                self.re.checked_polygamma(n, p, m)?,
                self.im.round(p, m),
            ));
        }
        if n > 1024 {
            return Err(Error::ResourceLimit);
        }
        refine(gamma_work(self, base)?, p, m, |w| series(self, n, w))
    }
}
