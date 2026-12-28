//! Base-two and base-ten variants of expm1 and log1p. Keep the small
//! argument's binary scale until the final rounding decision.
use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt, is_integral};
use crate::float_mp_consts::{LN_5, PLOG_BITS};

impl Float {
    checked_function!(
        checked_exp2m1,
        checked_exp2m1_with_limit,
        Exp2m1,
        "Correctly rounded 2^x − 1 for finite x."
    );
    checked_function!(
        checked_exp10m1,
        checked_exp10m1_with_limit,
        Exp10m1,
        "Correctly rounded 10^x − 1 for finite x."
    );
    checked_function!(
        checked_log2p1,
        checked_log2p1_with_limit,
        Log2p1,
        "Correctly rounded log₂(1 + x) for finite x > −1."
    );
    checked_function!(
        checked_log10p1,
        checked_log10p1_with_limit,
        Log10p1,
        "Correctly rounded log₁₀(1 + x) for finite x > −1."
    );

    /// Returns 2^x − 1 with a single rounding, preserving signed zero.
    /// Negative infinity gives −1. See [`Self::checked_exp2m1`] for
    /// fallible evaluation.
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int_exp(&Int::ONE, -500, 1, Nearest);
    /// let y = x.exp2m1(128, Nearest);
    /// assert!(!y.is_zero());
    /// assert_eq!(y.log2p1(64, Nearest), x);
    /// ```
    pub fn exp2m1(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.expm1(p, mode);
        }
        self.checked_exp2m1_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("exp2m1 evaluation failed")
    }

    /// Returns 10^x − 1 with a single rounding, preserving signed zero.
    /// Negative infinity gives −1. See [`Self::checked_exp10m1`] for
    /// fallible evaluation.
    pub fn exp10m1(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.expm1(p, mode);
        }
        self.checked_exp10m1_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("exp10m1 evaluation failed")
    }

    /// Returns log₂(1 + x) with a single rounding, preserving signed zero.
    /// Returns −∞ at −1 and NaN below −1. See [`Self::checked_log2p1`].
    pub fn log2p1(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() || self <= &iflt(-1, 1) {
            return self.log1p(p, mode);
        }
        self.checked_log2p1_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("log2p1 evaluation failed")
    }

    /// Returns log₁₀(1 + x) with a single rounding, preserving signed zero.
    /// Returns −∞ at −1 and NaN below −1. See [`Self::checked_log10p1`].
    pub fn log10p1(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() || self <= &iflt(-1, 1) {
            return self.log1p(p, mode);
        }
        self.checked_log10p1_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("log10p1 evaluation failed")
    }
}

// Return ln(base) in units of 2^-w. Each truncated table entry costs
// at most two units. Above the table use the independent AGM enclosure.
fn base_log(decimal: bool, w: u64) -> Result<(Int, Int)> {
    if !decimal {
        return Ok((constant(false, w), Int::from(2)));
    }
    if w > PLOG_BITS {
        return logarithm(&iflt(10, 4), w);
    }
    let shift = PLOG_BITS - w;
    let mut five = Nat::from_limbs(&LN_5[(shift / 64) as usize..]);
    five.shr_assign_bits(shift % 64);
    Ok((constant(false, w).add(&Int::from(five)), Int::from(4)))
}

// For an odd integer m, recognize m·2^k = base^k. The valuation of a
// positive decimal power must be nonnegative, and 5^k has at least
// 2k+1 bits. Check this before constructing the candidate power.
fn is_power(m: &Nat, k: i128, decimal: bool) -> bool {
    if !decimal {
        return m.bit_len() == 1;
    }
    k >= 0 && 2 * k < i128::from(m.bit_len()) && *m == Nat::from_u64(5).pow(k as u64)
}

// A dyadic 1+x with a rational logarithm must be an integral power of
// the base. Positive x then has to be an odd integer. Negative x can
// only arise for base two, as -(2^k−1)/2^k with k positive.
fn exact_log(x: &Float, decimal: bool, p: u64, mode: RoundingMode) -> Option<Result<Float>> {
    let sig = x.significand().unwrap();
    let tz = sig.trailing_zeros();
    let valuation = i128::from(x.exponent().unwrap()) + i128::from(tz);
    let negative = x.is_sign_negative();
    if (negative && !decimal && top(x) == -1) || (!negative && valuation == 0) {
        let plus_one = sig.shr(tz).add_u64(1);
        let k = plus_one.trailing_zeros();
        if is_power(&plus_one.shr(k), i128::from(k), decimal) {
            let n = Int::from_sign_magnitude(sign_of(negative), Nat::from_u64(k));
            return Some(Ok(Float::from_int(&n, p, mode)));
        }
    }
    // For a large exact power x, log_b(1+x) = k + log_b(1+1/x).
    // The positive correction is < 2/x, below even the spacing of
    // the midpoints around the positive integer k.
    if !negative && top(x) > i128::from(p) + 2 && is_power(&sig.shr(tz), valuation, decimal) {
        let k = Float::from_int(&Int::from_i128(valuation), 128, RoundingMode::Nearest);
        return Some(perturb(&k, true, p, mode));
    }
    None
}

pub(super) fn logs(
    x: &Float,
    decimal: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    if x <= &iflt(-1, 1) {
        return Err(Error::Domain);
    }
    if top(x) >= -1
        && let Some(y) = exact_log(x, decimal, p, mode)
    {
        return y;
    }
    refine(p, limit, |w| {
        if w < 4 {
            return Ok(None);
        }
        let (m, r, e) = elementary::log_one_plus(x, w)?;
        let (d, dr) = base_log(decimal, w)?;
        // The exact divisor is at least 1/2. With S = 2^w and
        // q = trunc(m·S/d), |m·S/d| ≤ |q|+1. Input errors contribute
        // at most 2r + 2(|q|+1)·dr/S units. Charge both truncations.
        let q = m.mul_2k(w).div_trunc(&d);
        let err = q.abs().add_u64(1).mul(&dr).mul_2k(1).div_2k_trunc(w);
        let radius = r.mul_2k(1).add(&err).add_u64(2);
        agree(q, radius, e - i128::from(w), p, mode)
    })
}

// For integral x, 2^x−1 has |x| consecutive one bits. Keeping p+2
// preserves the guard and sticky bits even when |x| exceeds i64::MAX.
fn integer_exp2m1(n: i128, p: u64, mode: RoundingMode) -> Result<Float> {
    let kept = (n.unsigned_abs() as u64).min(p + 2);
    let sig = Int::ONE.mul_2k(kept).sub_u64(1).into_magnitude();
    let e = n.max(0) - i128::from(kept);
    Float::round_sig(n < 0, Cow::Owned(sig), e, p, mode).map(|v| v.0)
}

// Form the normalized argument x·ln(base) in units of 2^(e+2−w).
// Since |x|/2^e < 2 and ln(base) < 3, the mantissa stays below 2.
// Truncating x and the product and using a logarithm with error r cost
// at most 3/4 + 1 + r/2 units. The derivative of exp is below 2 here.
fn small_exp(x: &Float, decimal: bool, w: u64) -> Result<(Int, Int, i128)> {
    let (c, r) = base_log(decimal, w)?;
    let m = shifted_magnitude(
        x.significand().unwrap(),
        i128::from(w + 1) - i128::from(x.precision()),
    )?;
    let t = m.mul(&c.magnitude_ref()).shr(w + 2);
    let (mid, error, scale) = elementary::small_parts(t, top(x) + 2, x.is_sign_negative(), true, w);
    Ok((mid, error.add(&r).add_u64(4), scale))
}

pub(super) fn exps(
    x: &Float,
    decimal: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    let e = top(x);
    if e >= 0 && x.is_sign_negative() && x <= &iflt(-(p as i64) - 2, 64) {
        // The result is strictly between −1 and the first midpoint.
        return perturb(&iflt(-1, 1), false, p, mode);
    }
    if e >= if decimal { 63 } else { 64 } {
        return Err(Error::Overflow);
    }
    if e >= 0 && is_integral(x) {
        let n = x.trunc().unwrap().to_i128().unwrap();
        if !decimal {
            return integer_exp2m1(n, p, mode);
        }
        // An integral power of ten has 5^n as its odd part. Include
        // every case where the power itself could be a p-bit boundary,
        // even if subtracting one changes a very distant bit.
        if n > 0 && 2 * n <= i128::from(p) {
            return Ok(Float::from_int(&Int::pow10(n as u64).sub_u64(1), p, mode));
        }
    }
    if e < -32 {
        return refine(p, limit, |w| {
            let (mid, r, scale) = small_exp(x, decimal, w)?;
            agree(mid, r, scale - i128::from(w), p, mode)
        });
    }
    let extra = if decimal { e.max(0) as u64 } else { 0 };
    let j = if decimal {
        0
    } else {
        halvings(p, 0, limit, true)
    };
    refine(p + extra + 2 * j, limit, |w| {
        let bounds = if decimal {
            let (c, r) = base_log(true, w)?;
            let sig = shifted_magnitude(
                x.significand().unwrap(),
                i128::from(x.exponent().unwrap()) + i128::from(w),
            )?;
            let a = Int::from_sign_magnitude(sign_of(x.is_sign_negative()), sig);
            let m = a.mul(&c).div_2k_trunc(w);
            // Truncating x and the product costs < 4 units. Scale the
            // logarithm error by the magnitude of the truncated input.
            let radius = a.abs().mul(&r).div_2k_trunc(w).add_u64(5);
            power::exp_interval(&m, &radius, w)?
        } else {
            elementary::exp_bounds(x, true, w, 0, j)?
        };
        let Some((lo, hi, exp)) = bounds else {
            return Ok(None);
        };
        elementary::agree_minus_one(lo, hi, exp, p, mode)
    })
}
