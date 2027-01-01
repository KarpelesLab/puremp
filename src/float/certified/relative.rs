//! Remainders of the exponential and logarithm at zero. Keep their
//! leading powers separate from the Taylor series and round just once.

use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt};

impl Float {
    checked_function!(
        checked_exprel,
        checked_exprel_with_limit,
        Exprel,
        "Correctly rounded (exp(x) − 1)/x for finite x, extended by 1 at zero."
    );
    checked_function!(
        checked_expm1mx,
        checked_expm1mx_with_limit,
        Expm1mx,
        "Correctly rounded exp(x) − 1 − x for finite x."
    );
    checked_function!(
        checked_log1pmx,
        checked_log1pmx_with_limit,
        Log1pmx,
        "Correctly rounded ln(1 + x) − x for finite x greater than −1."
    );

    /// Returns (exp(x) − 1)/x, with value one at either signed zero.
    /// Negative infinity gives +0 and positive infinity gives +∞.
    /// See [`Self::checked_exprel`] for fallible evaluation.
    pub fn exprel(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.exp(p, mode);
        }
        self.checked_exprel_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("exprel evaluation failed")
    }

    /// Returns exp(x) − 1 − x. Preserves the leading quadratic term
    /// for tiny x. Either signed zero gives +0 and either infinity gives
    /// +∞. See [`Self::checked_expm1mx`] for fallible evaluation.
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int_exp(&Int::ONE, -500, 1, Nearest);
    /// assert_eq!(x.expm1mx(64, Nearest),
    ///            Float::from_int_exp(&Int::ONE, -1001, 64, Nearest));
    /// ```
    pub fn expm1mx(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_infinite() {
            return Self::infinity(p);
        }
        if self.is_nan() {
            return Self::nan(p);
        }
        self.checked_expm1mx_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("expm1mx evaluation failed")
    }

    /// Returns ln(1 + x) − x without losing the leading quadratic term
    /// near zero. Either signed zero gives +0. Inputs −1 and +∞ give
    /// −∞, while inputs below −1 give NaN. See [`Self::checked_log1pmx`].
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int_exp(&Int::ONE, -500, 1, Nearest);
    /// assert_eq!(x.log1pmx(64, Nearest),
    ///            Float::from_int_exp(&Int::MINUS_ONE, -1001, 64, Nearest));
    /// ```
    pub fn log1pmx(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() || self < &iflt(-1, 1) {
            return Self::nan(p);
        }
        if self.is_infinite() || self == &iflt(-1, 1) {
            return Self::neg_infinity(p);
        }
        self.checked_log1pmx_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("log1pmx evaluation failed")
    }
}

// Use the sign of the first correction to ±x²/2 when its magnitude
// is below |x|^order and that bound is smaller than the common grid.
// With m significant bits in x, x²/2 is a multiple of 2^(2e−2m+1).
// Midpoints around x²/2 ≥ 2^(2e−1) are multiples of 2^(2e−p−2).
pub(super) fn half_square(
    x: &Float,
    op: Function,
    p: u64,
    mode: RoundingMode,
) -> Option<Result<Float>> {
    let (order, outward) = match op {
        Function::Log1pmx => (3, x.is_sign_negative()),
        Function::Expm1mx => (3, !x.is_sign_negative()),
        Function::Cosm1 => (4, false),
        Function::Coshm1 => (4, true),
        _ => unreachable!(),
    };
    let e = top(x);
    let sig = x.significand().unwrap();
    let tz = sig.trailing_zeros();
    let m = i128::from(x.precision() - tz);
    let grid = 2 * e - (2 * m - 1).max(i128::from(p) + 2);
    (order * (e + 1) <= grid).then(|| {
        let square = sig.shr(tz).square();
        perturb_sig(
            matches!(op, Function::Log1pmx | Function::Cosm1),
            &square,
            2 * e - 2 * m + 1,
            outward,
            p,
            mode,
        )
    })
}

// Round (1−δ)/a for positive a and 0 < δ < 2^(−a). For an odd
// m-bit significand M>1, 1/M is never dyadic. Clearing M gives
// relative distance >2^(−p−m−1) from every breakpoint. A power of
// two gives an exact reciprocal perturbed downward.
pub(super) fn near_reciprocal(a: &Float, p: u64, mode: RoundingMode) -> Option<Result<Float>> {
    let m = a.precision() - a.significand().unwrap().trailing_zeros();
    let cutoff = i128::from(p) + i128::from(m) + 2;
    (a >= &Float::from_int(&Int::from_i128(cutoff), 128, mode)).then(|| {
        if m == 1 {
            perturb_sig(false, &Nat::one(), -top(a), false, p, mode)
        } else {
            iflt(1, 1).checked_div(a, p, mode)
        }
    })
}

pub(super) fn exprel(x: &Float, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    let e = top(x);
    let neg = x.is_sign_negative();
    if e < -i128::from(p) - 1 {
        // For |x| < 1/2, |exprel(x)−1| < |x| by the integral
        // representation ∫₀¹ exp(tx) dt. Its sign is that of x.
        return perturb(&iflt(1, 1), !neg, p, mode);
    }
    if e < -32 || (e < -2 && p < 192) {
        return refine(p, limit, |w| {
            let shift = i128::from(x.exponent().unwrap()) + i128::from(w);
            let r = shifted_magnitude(x.significand().unwrap(), shift)?;
            let (sum, k) = elementary::small_series(&r, neg, true, 1, w);
            agree(
                Int::from(sum),
                Int::from_u64(3 * k + 5),
                -i128::from(w),
                p,
                mode,
            )
        });
    }
    if neg
        && e >= 0
        && let Some(value) = near_reciprocal(&x.abs(), p, mode)
    {
        return value;
    }
    if e >= 63 {
        return Err(Error::Overflow);
    }
    let extra = e.max(0) as u64;
    let j = halvings(p, extra, limit, true);
    // A small argument loses about −e bits on subtracting one.
    let guard = (-e).max(0) as u64;
    refine((p + extra + 2 * j + guard).min(limit), limit, |w| {
        if w <= extra {
            return Ok(None);
        }
        let local = w - extra;
        let (mid, radius, exp) = if neg && x < &iflt(-(w as i64), 64) {
            // No shift proportional to |x|. The omitted exp(x) is
            // strictly below one unit at the working precision.
            (Int::MINUS_ONE.mul_2k(local), Int::ONE, -i128::from(local))
        } else {
            let Some((lo, hi, exp)) = elementary::exp_bounds(x, false, w, extra, j)? else {
                return Ok(None);
            };
            let (lo, hi) = elementary::minus_one_bounds(lo, hi, exp);
            let radius = hi.sub(&lo);
            (lo, radius, exp)
        };
        let (mid, radius, scale) = divide_argument(x, None, mid, radius, local)?;
        agree(mid, radius, exp + scale, p, mode)
    })
}

pub(super) fn log1pmx(x: &Float, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    if x <= &iflt(-1, 1) {
        return Err(Error::Domain);
    }
    let e = top(x);
    let neg = x.is_sign_negative();
    let sig = x.significand().unwrap();
    if e < -32 || (e < -2 && p < 192) {
        // ln(1+x)−x = −x² ∫₀¹ t/(1+tx) dt. The integral is <1
        // and differs from 1/2 by <|x| with the opposite sign.
        if let Some(answer) = half_square(x, Function::Log1pmx, p, mode) {
            return answer;
        }
        return small_remainder(x, false, p, mode, limit);
    }
    if e > 0 {
        let bits = x.precision() - sig.trailing_zeros();
        let grid = e - i128::from(bits.max(p + 2)) + 1;
        // ln(1+x) < e+2. When it fits below the common grid,
        // −x is shifted strictly toward zero.
        if grid >= i128::from((e + 1).ilog2() + 1) {
            return perturb_sig(true, sig, i128::from(x.exponent().unwrap()), false, p, mode);
        }
    }
    let scale = e.max(0);
    let guard = 2 * (-e).max(0) as u64;
    refine((p + guard).min(limit), limit, |w| {
        let (mid, radius, _) = elementary::log_one_plus(x, w)?;
        // Work in units of 2^(scale−w), bounding the shift by the
        // working precision even for a very large positive argument.
        let shift = i128::from(x.exponent().unwrap()) + i128::from(w) - scale;
        let t = Int::from_sign_magnitude(sign_of(neg), shifted_magnitude(sig, shift)?);
        let mid = mid.div_2k_trunc(scale as u64).sub(&t);
        let radius = radius.div_2k_trunc(scale as u64).add_u64(3);
        agree(mid, radius, scale - i128::from(w), p, mode)
    })
}

// Factor out x² from either quadratic remainder. On |x| < 1/4,
// ∫₀¹ (1−t) exp(tx) dt and ∫₀¹ t/(1+tx) dt are both below one
// and differ from 1/2 by less than |x|.
fn small_remainder(x: &Float, exp: bool, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    let e = top(x);
    let sig = x.significand().unwrap();
    refine(p, limit, |w| {
        let m = shifted_magnitude(sig, i128::from(w + 1) - i128::from(x.precision()))?;
        let r = m.shr((-e) as u64);
        let (sum, k) = elementary::small_series(&r, x.is_sign_negative(), exp, 2, w);
        // Truncating |x|/2^e before squaring costs <4 units.
        // Two final floors cost <2, and m² multiplies the
        // integral's error by at most four.
        let mid = m.square().shr(w).mul(&sum).shr(w);
        let radius = Int::from_u64(4 * (3 * k + 5) + 6);
        agree(
            Int::from_sign_magnitude(sign_of(!exp), mid),
            radius,
            2 * e - i128::from(w),
            p,
            mode,
        )
    })
}

pub(super) fn expm1mx(x: &Float, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    let e = top(x);
    let neg = x.is_sign_negative();
    if e < -32 || (e < -2 && p < 192) {
        if let Some(answer) = half_square(x, Function::Expm1mx, p, mode) {
            return answer;
        }
        return small_remainder(x, true, p, mode, limit);
    }
    if !neg && e >= 63 {
        return Err(Error::Overflow);
    }
    let sig = x.significand().unwrap();
    if neg && e >= i128::from((x.precision() - sig.trailing_zeros()).max(p + 2)) {
        // 0 < 1−exp(x) < 1, below the grid shared by |x| and
        // rounding breakpoints even just below a power of two.
        return perturb(&x.abs(), false, p, mode);
    }
    let extra = e.clamp(0, 63) as u64;
    let j = halvings(p, extra, limit, true);
    let guard = 2 * (-e).max(0) as u64;
    refine((p + extra + 2 * j + guard).min(limit), limit, |w| {
        if neg && x < &iflt(-(w as i64), 64) {
            // Keep the strictly positive correction exp(x) < 2^-w
            // even if |x|−1 is itself a rounding breakpoint.
            use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
            let a = x.abs();
            let one = iflt(1, 1);
            let lo = a.checked_sub(&one, w, Down)?;
            let hi = a.checked_sub(&one, w, Up)?.checked_add(
                &one.checked_ldexp(-i128::from(w))?,
                w,
                Up,
            )?;
            return crate::float::stable::round_interval(
                &crate::special::bounds::Bounds { lo, hi },
                p,
                mode,
                true,
                true,
            );
        }
        if w <= extra + 2 * j {
            return Ok(None);
        }
        let Some((lo, hi, exp)) = elementary::exp_bounds(x, false, w, extra, j)? else {
            return Ok(None);
        };
        let (lo, hi) = elementary::minus_one_bounds(lo, hi, exp);
        // Enclose x on the exponential's grid. For very large
        // positive x the entire linear term can lie below one unit.
        let shift = i128::from(x.exponent().unwrap()) - exp;
        let term = Int::from_sign_magnitude(sign_of(neg), shifted_magnitude(sig, shift)?);
        let mut lo = lo.sub(&term);
        let mut hi = hi.sub(&term);
        if shift < -i128::from(sig.trailing_zeros()) {
            if neg {
                hi = hi.add_u64(1);
            } else {
                lo = lo.sub_u64(1);
            }
        }
        agree_bounds(lo, hi, exp, p, mode)
    })
}
