//! Dyadic powers require an exact path. An interval containing a
//! representable result or a midpoint can otherwise straddle it forever.
use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt, is_integral, strip_pow2};

mod ratio;

impl Float {
    /// Returns `self^y`, correctly rounded, including negative bases for
    /// integral exponents. A zero exponent returns one, including 0⁰.
    /// Negative bases with nonintegral finite exponents give NaN.
    ///
    /// Panics on exponent overflow or insufficient working precision.
    /// See [`Float::checked_pow_with_limit`] for fallible evaluation.
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int(&Int::from(81), 7, Nearest);
    /// let quarter = Float::from_int_exp(&Int::ONE, -2, 1, Nearest);
    /// assert_eq!(x.pow(&quarter, 2, Nearest).to_f64(), 3.0);
    /// ```
    pub fn pow(&self, y: &Float, p: u64, mode: RoundingMode) -> Float {
        if y.is_zero() || self == &iflt(1, 1) {
            return iflt(1, p);
        }
        if self.is_nan() || y.is_nan() {
            return Self::nan(p);
        }
        if y.is_infinite() {
            let x = self.abs();
            if x == iflt(1, 1) {
                return iflt(1, p);
            }
            return if (x < iflt(1, 1)) == y.is_sign_negative() {
                Self::infinity(p)
            } else {
                Self::zero(p)
            };
        }
        if self.is_zero() || self.is_infinite() {
            let negative = self.is_sign_negative() && odd(y);
            return if self.is_zero() == y.is_sign_negative() {
                if negative {
                    Self::neg_infinity(p)
                } else {
                    Self::infinity(p)
                }
            } else {
                Self::zero_signed(negative, p)
            };
        }
        if self.is_sign_negative() && !is_integral(y) {
            return Self::nan(p);
        }
        self.checked_pow_with_limit(y, p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("pow evaluation failed")
    }

    /// Correctly rounded power for finite arguments. Returns [`Error::Domain`]
    /// for nonfinite arguments, a negative base with nonintegral exponent,
    /// or a negative power of zero. Zero to the power zero returns one.
    /// Exponent overflow gives [`Error::Overflow`]. The default budget
    /// allows 4096 extra bits before [`Error::ResourceLimit`].
    pub fn checked_pow(&self, y: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        self.checked_pow_with_limit(y, p, mode, p.max(1).saturating_add(EXTRA_BITS))
    }

    /// Like [`Float::checked_pow`], with an explicit working precision
    /// budget in bits (at most 2³⁰ − 1). Exact products can be wider.
    pub fn checked_pow_with_limit(
        &self,
        y: &Float,
        p: u64,
        mode: RoundingMode,
        max_work_bits: u64,
    ) -> Result<Float> {
        let p = p.max(1);
        let limit = max_work_bits.min(MAX_BITS);
        if !self.is_finite()
            || !y.is_finite()
            || (self.is_zero() && !y.is_zero() && y.is_sign_negative())
            || (!self.is_zero() && self.is_sign_negative() && !is_integral(y))
        {
            return Err(Error::Domain);
        }
        if limit < p {
            return Err(Error::ResourceLimit);
        }
        if y.is_zero() {
            return Ok(iflt(1, p));
        }
        let neg = self.is_sign_negative() && odd(y);
        if self.is_zero() {
            return Ok(Self::zero_signed(neg, p));
        }
        if top(self) == 0 && self.significand().unwrap().trailing_zeros() == self.precision() - 1 {
            return Ok(iflt(if neg { -1 } else { 1 }, p));
        }
        // Recognize ±1, ±1/2 and small roots at any input precision.
        // Each operation rounds just once, even for the reciprocal root.
        if (-4..=0).contains(&top(y))
            && y.significand().unwrap().trailing_zeros() == y.precision() - 1
        {
            match (top(y), y.is_sign_negative()) {
                (0, false) => return self.checked_round(p, mode),
                (0, true) => return iflt(1, 1).checked_div(self, p, mode),
                (-1, false) => return self.checked_sqrt(p, mode),
                (-1, true) if p <= 1 << 24 => return self.checked_recip_sqrt(p, mode),
                (e @ -4..=-2, false) if limit >= p + 2 && (p + 2) << -e <= 1 << 24 => {
                    return self.checked_rootn(1 << -e, p, mode);
                }
                _ => {}
            }
        }
        if let Some(result) = algebraic(self, y, neg, p, mode, limit)? {
            return Ok(result);
        }
        self.power_by_log(y, 1, neg, p, mode, limit)
    }

    // Compute the magnitude from log(|x|) times the exact ratio y/d.
    // The caller must handle |x| = 1 and all zeros before entering.
    pub(in crate::float) fn power_by_log(
        &self,
        y: &Float,
        d: u32,
        neg: bool,
        p: u64,
        mode: RoundingMode,
        limit: u64,
    ) -> Result<Float> {
        let x = self.abs();
        refine(p, limit, |w| {
            // power_log allows one unit of truncation at w+1 bits
            // in its multiplier. For a rational exponent use that
            // allowance to divide the numerator toward zero.
            let quotient;
            let multiplier = if d == 1 {
                y
            } else {
                quotient =
                    y.checked_div(&iflt(i64::from(d), 32), w + 1, RoundingMode::TowardZero)?;
                &quotient
            };
            let (l, r, scale) = power_log(&x, multiplier, w)?;
            let h = i128::from(l.abs().add(&r).bit_len()) + scale;
            // |exp(t)-1| < 2|t|. Preserve the sign of the correction
            // for directed modes even if the exponent is extremely tiny.
            if h < -i128::from(p) - 2 {
                let outward = (x > iflt(1, 1)) != y.is_sign_negative();
                return perturb(&iflt(if neg { -1 } else { 1 }, 1), outward, p, mode).map(Some);
            }
            let low = l.abs().sub(&r);
            if low.is_positive() && i128::from(low.bit_len()) + scale > 63 {
                return Err(Error::Overflow);
            }
            if h > 65 {
                return Ok(None);
            }
            let shift = scale + i128::from(w);
            let m = shifted_magnitude(&l.magnitude_ref(), shift)?;
            let m = Int::from_sign_magnitude(sign_of(l.is_negative()), m);
            let radius = Int::from(shifted_magnitude(&r.magnitude_ref(), shift)?).add_u64(2);
            let Some((a, b, e)) = exp_interval(&m, &radius, w)? else {
                return Ok(None);
            };
            if neg {
                agree_bounds(b.neg(), a.neg(), e, p, mode)
            } else {
                agree_bounds(a, b, e, p, mode)
            }
        })
    }
}

fn odd(y: &Float) -> bool {
    let Repr::Normal { sig, exp, .. } = &y.repr else {
        return false;
    };
    i128::from(*exp) + i128::from(sig.trailing_zeros()) == 0
}

// y = m/2^s in lowest terms. A dyadic result requires the odd
// significand of x and its binary exponent to admit s exact square roots.
// Once the root is odd > 1, raising to m gives at least m+1 bits.
// Thus a result at any p-bit rounding boundary is covered by the
// bounded integer path below. Powers of two use wide exponents.
fn algebraic(
    x: &Float,
    y: &Float,
    neg: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Option<Float>> {
    let (mut a, mut e) = strip_pow2(x.significand().unwrap(), x.exponent().unwrap());
    let (b, k) = strip_pow2(y.significand().unwrap(), y.exponent().unwrap());
    if k < -64 || (k < 0 && e.trailing_zeros() < (-k) as u32) {
        return Ok(None);
    }
    if k < 0 {
        e >>= -k;
        if a.bit_len() > 1 {
            if y.is_sign_negative() || (1u128 << -k) >= u128::from(a.bit_len()) {
                return Ok(None);
            }
            for _ in k..0 {
                let root = a.isqrt();
                if root.square() != *a {
                    return Ok(None);
                }
                a = Cow::Owned(root);
            }
        }
    }
    let shift = k.max(0);
    if shift + i128::from(b.bit_len()) > 64 {
        return if a.bit_len() == 1 {
            Err(Error::Overflow)
        } else {
            Ok(None)
        };
    }
    let m = b.to_u64().unwrap() << shift;
    let mut power = if a.bit_len() == 1 {
        Nat::one()
    } else {
        // Preserve the original exact path around rounding boundaries.
        // Above three output widths, try a bounded product first. The
        // eight-width fallback also covers tight user-specified budgets.
        let width = a.bit_len().saturating_mul(m);
        if (a.bit_len() - 1).saturating_mul(m) > p + 256 && width > (3 * p).min(1 << 24) {
            let w = (p + 16 + u64::from(m.ilog2())).min(limit);
            if m <= 65_535 && w >= p + 4 + u64::from(m.ilog2()) && a.bit_len() <= 8 * w {
                let (lower, scale) = truncated(&a, e, m, y.is_sign_negative(), w);
                let upper = lower.add_u64(8 * m);
                let (lo, hi) = if neg {
                    (-Int::from(upper), -Int::from(lower))
                } else {
                    (Int::from(lower), Int::from(upper))
                };
                if let Some(result) = agree_bounds(lo, hi, scale, p, mode)? {
                    return Ok(Some(result));
                }
            }
            if width > (8 * p).min(1 << 24) {
                return Ok(None);
            }
        }
        match m {
            1 => a.into_owned(),
            2 => a.square(),
            3 => a.square().mul(&a),
            _ => a.pow(m),
        }
    };
    let mut exp = e.checked_mul(i128::from(m)).ok_or(Error::Overflow)?;
    if exp.unsigned_abs() > 1u128 << 65 {
        return Err(Error::Overflow);
    }
    if y.is_sign_negative() {
        exp = -exp;
        if power.bit_len() != 1 {
            // The inverse of an odd integer >1 has a nonzero tail.
            let bits = power.bit_len() + p + 1;
            power = Nat::one().shl(bits).div_rem(&power).unwrap().0;
            if !power.bit(0) {
                power.add_assign_u64(1);
            }
            exp -= i128::from(bits);
        }
    }
    Float::round_sig(neg, Cow::Owned(power), exp, p, mode).map(|r| Some(r.0))
}

// Binary powering with a one-sided relative error. Truncating a
// normalized significand to w bits loses a factor of at most 1+u,
// u = 2^(1-w). Unfolding all squares into a product tree counts m
// leaves (rounded inputs) and m-1 internal products. Hence the exact
// magnitude is at most (1+u)^(2m-1) times the computed lower bound.
// With 2mu ≤ 1/2, the binomial expansion is bounded by the geometric
// series 1/(1-2mu) ≤ 1+4mu, an error below 8m final integer units.
fn truncated(a: &Nat, e: i128, m: u64, inverse: bool, w: u64) -> (Nat, i128) {
    let (base, scale) = if inverse {
        // a is odd and greater than one, so the quotient has w bits.
        let shift = w + a.bit_len() - 1;
        (
            Nat::one().shl(shift).div_rem(a).unwrap().0,
            -e - i128::from(shift),
        )
    } else {
        let shift = a.bit_len().saturating_sub(w);
        (a.shr(shift), e + i128::from(shift))
    };
    let mut value = base.clone();
    let mut exp = scale;
    for i in (0..m.ilog2()).rev() {
        value = value.square();
        exp *= 2;
        let shift = value.bit_len().saturating_sub(w);
        value.shr_assign_bits(shift);
        exp += i128::from(shift);
        if m & (1 << i) != 0 {
            value = value.mul(&base);
            let shift = value.bit_len().saturating_sub(w);
            value.shr_assign_bits(shift);
            exp += scale + i128::from(shift);
        }
    }
    (value, exp)
}

// Return y·ln(x) as (mid ± radius)·2^scale. Normalize ln near one
// before multiplication so that the scale can cancel a huge exponent.
fn power_log(x: &Float, y: &Float, w: u64) -> Result<(Int, Int, i128)> {
    let (l, r, e) = if (-1..=0).contains(&top(x)) && x.precision() > 32 {
        let d = x.sub(&iflt(1, 1), w, RoundingMode::Nearest);
        if top(&d) < -32 {
            // The difference is rounded to w significant bits.
            // log1p has derivative < 2 on this neighborhood.
            let (m, r, e) = elementary::log_one_plus(&d, w)?;
            (m, r.add_u64(4), e)
        } else {
            let (m, r) = logarithm(x, w)?;
            (m, r, 0)
        }
    } else {
        let (m, r) = logarithm(x, w)?;
        (m, r, 0)
    };
    let b = shifted_magnitude(
        y.significand().unwrap(),
        i128::from(w + 1) - i128::from(y.precision()),
    )?;
    let b = Int::from_sign_magnitude(sign_of(y.is_sign_negative()), b);
    let radius = r.mul(&b.abs().add_u64(1)).add(&l.abs());
    Ok((l.mul(&b), radius, top(y) + e - 2 * i128::from(w)))
}

// Enclose exp((m ± r)·2^-w) with an unrestricted output scale.
// A perturbation |d|≤1/2 incurs a relative change |e^d−1|≤2|d|
// measured from exp(m·2^-w).
pub(super) fn exp_interval(m: &Int, r: &Int, w: u64) -> Result<Option<(Int, Int, i128)>> {
    if u64::from(r.bit_len()) > w - 1 {
        return Ok(None);
    }
    if u64::from(m.bit_len()) > w + 64 {
        return Err(Error::Overflow);
    }
    let (lo, hi, e) = if m.is_zero() {
        (Int::ONE.mul_2k(w), Int::ONE.mul_2k(w), -i128::from(w))
    } else {
        let x = Float::from_int_exp(
            m,
            -(w as i64),
            u64::from(m.bit_len()),
            RoundingMode::Nearest,
        );
        let Some(bounds) = elementary::exp_bounds(&x, false, w, 0, 0)? else {
            return Ok(None);
        };
        bounds
    };
    let a = hi
        .abs()
        .max(lo.abs())
        .mul(r)
        .mul_u64(2)
        .div_2k_trunc(w)
        .add_u64(1);
    Ok(Some((lo.sub(&a), hi.add(&a), e)))
}
