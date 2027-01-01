//! Exponentials and logarithms. Work with a scaled result near zero to
//! avoid needing a number of fractional bits proportional to |log₂ x|.

use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt, is_integral};

impl Float {
    checked_function!(
        checked_exp2,
        checked_exp2_with_limit,
        Exp2,
        "Correctly rounded base-two exponential of a finite input."
    );
    checked_function!(
        checked_expm1,
        checked_expm1_with_limit,
        Expm1,
        "Correctly rounded exponential minus one of a finite input."
    );
    checked_function!(
        checked_log2,
        checked_log2_with_limit,
        Log2,
        "Correctly rounded base-two logarithm of a positive finite input."
    );
    checked_function!(
        checked_log1p,
        checked_log1p_with_limit,
        Log1p,
        "Correctly rounded natural logarithm of one plus a finite input greater than −1."
    );

    /// Returns 2 raised to the power `self`, rounded once. A negative
    /// infinity gives +0. See [`Float::checked_exp2_with_limit`] to handle
    /// exponent overflow or insufficient working precision without panicking.
    pub fn exp2(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.exp(p, mode);
        }
        self.checked_exp2_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("exp2 evaluation failed")
    }

    /// Returns `exp(self) − 1`, correctly rounded even near zero.
    /// A negative infinity gives −1. See [`Float::checked_expm1_with_limit`]
    /// to handle exponent overflow or insufficient precision without panicking.
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int_exp(&Int::ONE, -200, 1, Nearest);
    /// assert_eq!(x.expm1(53, Nearest), x);
    /// assert_eq!(x.log1p(53, Nearest), x);
    /// ```
    pub fn expm1(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return if self.is_infinite() && self.is_sign_negative() {
                iflt(-1, p)
            } else {
                self.round(p, mode)
            };
        }
        self.checked_expm1_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("expm1 evaluation failed")
    }

    /// Returns the correctly rounded base-two logarithm. Zero gives −∞
    /// and negative inputs give NaN. See [`Float::checked_log2_with_limit`]
    /// to handle insufficient precision without panicking.
    pub fn log2(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() || self.is_zero() || self.is_sign_negative() {
            return self.ln(p, mode);
        }
        self.checked_log2_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("log2 evaluation failed")
    }

    /// Returns `ln(1 + self)`, correctly rounded even near zero. Returns
    /// −∞ at −1 and NaN below −1. See [`Float::checked_log1p_with_limit`]
    /// to handle insufficient precision without panicking.
    pub fn log1p(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() || self < &iflt(-1, 1) {
            return Self::nan(p);
        }
        if self == &iflt(-1, 1) {
            return Self::neg_infinity(p);
        }
        if self.is_infinite() {
            return Self::infinity(p);
        }
        self.checked_log1p_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("log1p evaluation failed")
    }
}

// The true result lies strictly on the indicated side of x with error
// less than x². Only a rounding breakpoint can then need correction.
fn quadratic(
    x: &Float,
    exp: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Option<Result<Float>> {
    let e = top(x);
    if e >= -1 {
        return None;
    }
    let sig = x.significand().unwrap();
    let tz = sig.trailing_zeros();
    let bits = x.precision() - tz;
    let grid = e - i128::from(bits.max(p + 2)) + 1;
    let add = exp != x.is_sign_negative();
    if 2 * (e + 1) <= grid {
        return Some(perturb(x, add, p, mode));
    }

    // For t=|x|<1/2 the magnitude after two terms is t ± t²/2.
    // In both series the omitted tail increases the magnitude by
    // strictly less than t³ (bound by t³/(3(1−t))). With t=M·2^−b
    // the dyadic grid has step 2^(−2b−1). Also allow for rounding
    // breakpoints one binade below t when the second term is negative.
    let b = i128::from(bits) - 1 - e;
    let scale = -2 * b - 1;
    if e - scale > i128::from(limit) || 3 * (e + 1) > scale.min(e - i128::from(p) - 2) {
        return None;
    }
    let m = sig.shr(tz);
    let mut mag = m.shl((b + 1) as u64);
    let square = m.square();
    if add {
        mag.add_assign_limbs(square.as_limbs());
    } else {
        mag.sub_assign_limbs(square.as_limbs());
    }
    Some(perturb_sig(
        x.is_sign_negative(),
        &mag,
        scale,
        true,
        p,
        mode,
    ))
}

// For |x| < 1/4 evaluate expm1(x)/x or log1p(x)/x. Their integral
// representations ∫₀¹ exp(tx)dt and ∫₀¹ 1/(1+tx)dt bound each function
// and its derivative by 2. Truncating the argument thus costs < 2 units.
// Powers (or factorial-scaled terms) have error < 2 units by induction,
// since each multiplication contracts by ≥ 4. Division costs < 1 extra.
// After the first zero, the exact remaining tail is < 3 units. Finally
// multiply by x / 2^e of magnitude < 2. Its approximation may have up
// to two units of uncertainty when x is a rounded difference near one.
fn small(x: &Float, exp: bool, w: u64) -> Result<(Int, Int, i128)> {
    let e = top(x);
    let m = shifted_magnitude(
        x.significand().unwrap(),
        i128::from(w + 1) - i128::from(x.precision()),
    )?;
    Ok(small_parts(m, e, x.is_sign_negative(), exp, w))
}

// The argument is ±m · 2^(e−w), with m < 2^(w+1). Keeping its scale
// separate also allows an intermediate below the Float exponent range.
pub(super) fn small_parts(m: Nat, e: i128, negative: bool, exp: bool, w: u64) -> (Int, Int, i128) {
    let r = m.shr((-e) as u64);
    if r.is_zero() {
        // The first term would vanish. Use the same bound as k = 1.
        return (
            Int::from_sign_magnitude(sign_of(negative), m),
            Int::from(30),
            e,
        );
    }
    let (sum, k) = small_series(&r, negative, exp, 1, w);
    let mid = Int::from_sign_magnitude(sign_of(negative), sum.mul(&m).shr(w));
    (mid, Int::from_u64(6 * k + 24), e)
}

// ∑ x^k/(k+offset)! for exp or ∑ (−x)^k/(k+offset) with offset 1
// or 2 for the log remainders. |x|<1/4. For S=2^w, r=floor(S·|x|)
// gives <2 units of input error by the integral derivative bounds.
// At each step, multiplication contracts the previous error by ≥4,
// then flooring loses <1. Each power has error <2. The final log
// division adds <1. At the first zero power, the remaining exact
// tail is <3. Including the input, 3k+5 units suffice in all cases.
pub(super) fn small_series(r: &Nat, negative: bool, exp: bool, offset: u64, w: u64) -> (Nat, u64) {
    let alternating = exp == negative;
    let mut k = 0;
    if w <= 126 {
        let r = r.to_u128().unwrap();
        let mut term = 1u128 << w;
        let mut sum = term >> (offset - 1);
        if exp {
            term = sum;
        }
        loop {
            k += 1;
            term = product_shift(term, r, w);
            if exp {
                term /= u128::from(k + offset);
            }
            if term == 0 {
                return (Nat::from_u128(sum), k);
            }
            let add = if exp {
                term
            } else {
                term / u128::from(k + offset)
            };
            if alternating && k % 2 == 1 {
                sum -= add;
            } else {
                sum += add;
            }
        }
    }

    let mut term = Nat::one().shl(w);
    let mut sum = term.shr(offset - 1);
    if exp && offset == 2 {
        term.clone_from(&sum);
    }
    let mut scratch = crate::ArithmeticScratch::new();
    let mut product = Nat::zero();
    let mut divided = Nat::zero();
    loop {
        k += 1;
        scratch.mul_shr_into(&mut product, &term, r, w);
        if exp {
            term.assign_div_word(&product, k + offset);
        } else {
            core::mem::swap(&mut term, &mut product);
        }
        if term.is_zero() {
            return (sum, k);
        }
        let add = if exp {
            &term
        } else {
            divided.assign_div_word(&term, k + offset);
            &divided
        };
        if alternating && k % 2 == 1 {
            sum.sub_assign_limbs(add.as_limbs());
        } else {
            sum.add_assign_limbs(add.as_limbs());
        }
    }
}

// Enclose log(1+x) at scale 2^(scale−w), for nonzero x > −1.
pub(super) fn log_one_plus(x: &Float, w: u64) -> Result<(Int, Int, i128)> {
    let e = top(x);
    if e < -32 {
        return small(x, false, w);
    }
    if e <= i128::from(w) {
        let y = iflt(1, 1).add(x, w, RoundingMode::TowardNegative);
        let (m, r) = logarithm(&y, w)?;
        // Truncating a positive sum costs < 2^(1−w) relative
        // to the truncated value, and log(1+u) ≤ u.
        Ok((m, r.add_u64(2), 0))
    } else {
        let (m, r) = logarithm(x, w)?;
        // When x exceeds 2^w, ln(1+x)−ln(x) < 1/x < 2^-w.
        Ok((m, r.add_u64(1), 0))
    }
}

pub(super) fn logs(
    x: &Float,
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    let e = top(x);
    let one = iflt(1, 1);
    let mut near = false;
    if op == Function::Log1p {
        if x <= &iflt(-1, 1) {
            return Err(Error::Domain);
        }
        if let Some(answer) = quadratic(x, false, p, mode, limit) {
            return answer;
        }
    } else {
        if x.significand().unwrap().trailing_zeros() == x.precision() - 1 {
            if op == Function::Log2 {
                return Ok(Float::from_int(&Int::from_i128(e), p, mode));
            }
            if e == 0 {
                return Ok(Float::zero(p));
            }
        }
        if (-1..=0).contains(&e) && x.precision() > 32 {
            let (d, exact) = x.sub_ternary(&one, (p + 1).min(limit), RoundingMode::Nearest);
            if top(&d) < -32 {
                if op == Function::Ln
                    && exact == core::cmp::Ordering::Equal
                    && let Some(answer) = quadratic(&d, false, p, mode, limit)
                {
                    return answer;
                }
                near = true;
            }
        }
    }
    // The AGM enclosure loses about log2(w) bits when subtracting
    // (w + 2) ln 2. When the first attempt needs an AGM, give it an
    // extra 24 bits if the budget allows. Keep π and ln 2 in their
    // tables whenever the ordinary initial guard would have fit.
    let mut base = p;
    if !near
        && (op != Function::Log1p || e >= -32)
        && p + 24 > crate::float_mp_consts::PLOG_BITS
        && p + 48 <= limit
    {
        base += 24;
        if base <= CONST_BITS {
            base = base.min(CONST_BITS - 24);
        }
    }
    refine(base, limit, |w| {
        let (mid, radius, scale) = if near {
            // Subtract before rounding. The difference is rounded to
            // w significant bits, hence has < 2 normalized units of error.
            small(&x.sub(&one, w, RoundingMode::Nearest), false, w)?
        } else if op == Function::Log1p {
            log_one_plus(x, w)?
        } else {
            let (m, r) = logarithm(x, w)?;
            (m, r, 0)
        };
        if op == Function::Log2 {
            // Divide by ln 2 ≥ 1/2. Its error ≤ 2 scaled units causes
            // ≤ 4(|q|+1)/2^w additional absolute error in the quotient.
            let q = mid.mul_2k(w).div_trunc(&constant(false, w));
            let r = radius
                .mul_u64(2)
                .add(&q.abs().add_u64(1).mul_u64(4).div_2k_trunc(w))
                .add_u64(2);
            agree(q, r, scale - i128::from(w), p, mode)
        } else {
            agree(mid, radius, scale - i128::from(w), p, mode)
        }
    })
}

pub(super) fn exps(
    x: &Float,
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    let e = top(x);
    let binary = op == Function::Exp2;
    let minus_one = op == Function::Expm1;
    if minus_one {
        if let Some(answer) = quadratic(x, true, p, mode, limit) {
            return answer;
        }
        // exp(x) < 2^x for x < 0. Avoid shifting by an enormous
        // negative exponent when the result is immediately above −1.
        if x < &iflt(-(p as i64) - 3, 64) {
            return perturb(&iflt(-1, 1), false, p, mode);
        }
    } else if e + 2 < -i128::from(p) {
        return perturb(&iflt(1, 1), !x.is_sign_negative(), p, mode);
    }
    if e >= 63 + i128::from(binary) {
        return Err(Error::Overflow);
    }
    if binary && is_integral(x) {
        let k = x.trunc().unwrap().to_i128().ok_or(Error::Overflow)?;
        return Float::round_sig(false, Cow::Owned(Nat::one()), k, p, mode).map(|v| v.0);
    }
    if minus_one && e < -32 {
        return refine(p, limit, |w| {
            let (mid, radius, scale) = small(x, true, w)?;
            agree(mid, radius, scale - i128::from(w), p, mode)
        });
    }
    let extra = if binary { 0 } else { e.max(0) as u64 };
    let j = halvings(p, extra, limit, true);
    refine(p + extra + 2 * j, limit, |w| {
        let Some((lo, hi, exp)) = exp_bounds(x, binary, w, extra, j)? else {
            return Ok(None);
        };
        if minus_one {
            return agree_minus_one(lo, hi, exp, p, mode);
        }
        agree_bounds(lo, hi, exp, p, mode)
    })
}

// Subtract one from an exponential enclosure before testing agreement.
// Callers first handle very negative inputs to keep the shift bounded.
pub(super) fn agree_minus_one(
    lo: Int,
    hi: Int,
    exp: i128,
    p: u64,
    mode: RoundingMode,
) -> Result<Option<Float>> {
    let (lo, hi) = minus_one_bounds(lo, hi, exp);
    agree_bounds(lo, hi, exp, p, mode)
}

pub(super) fn minus_one_bounds(mut lo: Int, mut hi: Int, exp: i128) -> (Int, Int) {
    if exp <= 0 {
        let one = Int::ONE.mul_2k((-exp) as u64);
        lo = lo.sub(&one);
        hi = hi.sub(&one);
    } else {
        // The correction is positive and smaller than one unit.
        lo = lo.sub_u64(1);
    }
    (lo, hi)
}

// Enclose exp(x) or 2^x as [lo,hi] · 2^exp, with wide exponents.
// The caller checks x's magnitude before any argument-dependent shift.
pub(super) fn exp_bounds(
    x: &Float,
    binary: bool,
    w: u64,
    extra: u64,
    j: u64,
) -> Result<Option<(Int, Int, i128)>> {
    let (q, r, reduction_error) = if binary {
        // 2^x = 2^q exp((x−q) ln 2), with q chosen on a dyadic grid.
        let m = shifted_magnitude(
            x.significand().unwrap(),
            i128::from(x.exponent().unwrap()) + i128::from(w),
        )?;
        let a = Int::from_sign_magnitude(sign_of(x.is_sign_negative()), m);
        let q = a.abs().add(&Int::ONE.mul_2k(w - 1)).div_2k_trunc(w);
        let q = if a.is_negative() { q.neg() } else { q };
        let r = a.sub(&q.mul_2k(w)).mul(&constant(false, w)).div_2k_trunc(w);
        // Input truncation, ln(2) error divided by two, product truncation.
        (q, r, Int::from(3))
    } else {
        let Some(tuple) = reduce(x, w, false)? else {
            return Ok(None);
        };
        tuple
    };
    let k = q.to_i128().ok_or(Error::Overflow)?;
    let local = w - extra;
    let r = r.div_2k_trunc(extra + j);
    let error = reduction_error.div_2k_trunc(extra + j).add_u64(2);
    if j == 0
        && (384..=crate::float_mp_consts::PLOG_BITS).contains(&local)
        && let Some(mp) = crate::float_mp::reduce(&r, &constant(false, local), local)
    {
        let error = error.add_u64(mp.error);
        if !within_unit(&mp.residual, &error, local) {
            return Ok(None);
        }
        let (sum, _, truncation) = series(&mp.residual, local, true);
        let radius = error.mul_u64(3).add_u64(truncation);
        // Preserve at least local bits of the exact smooth factor.
        let shift = i128::from(mp.denominator.bit_len()) - i128::from(mp.numerator.bit_len());
        let num = mp.numerator.mul_2k(shift.max(0) as u64);
        let den = mp.denominator.mul_2k((-shift).max(0) as u64);
        // Derive the upper endpoint from the lower division's remainder.
        // The full numerators differ by just 2·radius·num.
        let (lo, rem) = sum.sub(&radius).mul(&num).div_rem_floor(&den);
        let span = rem.add(&radius.mul(&num).mul_2k(1)).div_trunc(&den);
        let hi = lo.add(&span).add_u64(1);
        return Ok(Some((
            lo,
            hi,
            k + i128::from(mp.power) - i128::from(local) - shift,
        )));
    }
    let (mut sum, _, truncation) = series(&r, local, true);
    // exp' < 3 on [-1,1]. Before each squaring the true value lies
    // in [0,2]. Clamp so |a²−b²| ≤ 4|a−b|. Each truncation costs < 1.
    let radius = error.mul_u64(3).add_u64(truncation + 1).mul_2k(2 * j);
    if j != 0 {
        let mut value = sum.into_magnitude();
        let mut next = Nat::zero();
        let mut scratch = crate::ArithmeticScratch::new();
        for _ in 0..j {
            if value.bit_len() > local + 1 {
                value = Nat::one().shl(local + 1);
            }
            scratch.mul_shr_into(&mut next, &value, &value, local);
            core::mem::swap(&mut value, &mut next);
        }
        sum = Int::from(value);
    }
    Ok(Some((
        sum.sub(&radius),
        sum.add(&radius),
        k - i128::from(local),
    )))
}
