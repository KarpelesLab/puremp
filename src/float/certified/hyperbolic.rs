//! Hyperbolic functions from certified exponential and log1p enclosures.

use super::elementary::{exp_bounds, log_one_plus};
use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

impl Float {
    checked_function!(
        checked_sinh,
        checked_sinh_with_limit,
        Sinh,
        "Correctly rounded hyperbolic sine of a finite input."
    );
    checked_function!(
        checked_cosh,
        checked_cosh_with_limit,
        Cosh,
        "Correctly rounded hyperbolic cosine of a finite input."
    );
    checked_function!(
        checked_tanh,
        checked_tanh_with_limit,
        Tanh,
        "Correctly rounded hyperbolic tangent of a finite input."
    );
    checked_function!(
        checked_asinh,
        checked_asinh_with_limit,
        Asinh,
        "Correctly rounded inverse hyperbolic sine of a finite input."
    );
    checked_function!(
        checked_acosh,
        checked_acosh_with_limit,
        Acosh,
        "Correctly rounded inverse hyperbolic cosine of a finite input ≥ 1."
    );
    checked_function!(
        checked_atanh,
        checked_atanh_with_limit,
        Atanh,
        "Correctly rounded inverse hyperbolic tangent for |x| < 1."
    );

    /// Returns the correctly rounded hyperbolic sine, preserving signed
    /// zeros and infinities. For fallible evaluation use [`Float::checked_sinh`].
    pub fn sinh(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.round(p, mode);
        }
        self.checked_sinh_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("sinh evaluation failed")
    }

    /// Returns the correctly rounded hyperbolic cosine. Both infinities
    /// give +∞. For fallible evaluation use [`Float::checked_cosh`].
    pub fn cosh(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return Self::infinity(p);
        }
        self.checked_cosh_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("cosh evaluation failed")
    }

    /// Returns the correctly rounded hyperbolic tangent. Infinities give
    /// ±1. For fallible evaluation use [`Float::checked_tanh`].
    pub fn tanh(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return iflt(self.signum_i(), p);
        }
        self.checked_tanh_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("tanh evaluation failed")
    }

    /// Returns the correctly rounded inverse hyperbolic sine, preserving signed
    /// zeros and infinities. For fallible evaluation use [`Float::checked_asinh`].
    pub fn asinh(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.round(p, mode);
        }
        self.checked_asinh_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("asinh evaluation failed")
    }

    /// Returns the correctly rounded inverse hyperbolic cosine at or above
    /// 1, NaN below 1. For fallible evaluation use [`Float::checked_acosh`].
    pub fn acosh(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() || self < &iflt(1, 1) {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return Self::infinity(p);
        }
        self.checked_acosh_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("acosh evaluation failed")
    }

    /// Returns the correctly rounded inverse hyperbolic tangent for `|x| < 1`.
    /// Endpoints return signed infinity. Outside [−1,1] this returns NaN.
    /// For fallible evaluation use [`Float::checked_atanh`].
    pub fn atanh(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() || self.abs() > iflt(1, 1) {
            return Self::nan(p);
        }
        if self.abs() == iflt(1, 1) {
            return Self::inf_signed(self.is_sign_negative(), p);
        }
        self.checked_atanh_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("atanh evaluation failed")
    }
}

pub(super) fn evaluate_hyperbolic(
    x: &Float,
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    use Function::*;
    let one = iflt(1, 1);
    if op == Acosh {
        if x < &one {
            return Err(Error::Domain);
        }
        if x == &one {
            return Ok(Float::zero(p));
        }
        if let Some(value) = endpoint(x, true, p, mode, limit) {
            return value;
        }
    }
    if x.is_zero() {
        return Ok(if op == Cosh {
            iflt(1, p)
        } else {
            x.round(p, mode)
        });
    }
    let a = x.abs();
    if op == Atanh && a >= one {
        return Err(Error::Domain);
    }
    let e = top(x);
    if op == Cosh {
        // 0 < cosh(x)−1 < x² for |x| < 1/2.
        if 2 * (e + 1) < -i128::from(p) {
            return perturb(&one, true, p, mode);
        }
    } else if op != Acosh
        && let Some(value) = cubic(x, matches!(op, Sinh | Atanh), p, mode)
    {
        return value;
    }
    let negative = x.is_sign_negative() && op != Cosh;
    if matches!(op, Asinh | Acosh | Atanh) {
        return refine(p, limit, |w| {
            if w < 5 {
                return Ok(None);
            }
            let (mid, radius, exp) = inverse(&a, op, w)?;
            agree(if negative { mid.neg() } else { mid }, radius, exp, p, mode)
        });
    }
    // 0 < 1−tanh(a) < 2 exp(−2a). No overflow in the quotient.
    if op == Tanh && a >= iflt(p as i64 + 3, 64) {
        return perturb(&iflt(x.signum_i(), 1), false, p, mode);
    }
    if e >= 63 {
        return Err(Error::Overflow);
    }
    if e < -32 {
        return refine(p, limit, |w| {
            let (s, c, radius) = small(&a, w)?;
            let exponent = e - i128::from(w);
            match op {
                Sinh => agree(
                    if negative { s.neg() } else { s },
                    radius,
                    exponent,
                    p,
                    mode,
                ),
                Cosh => agree(c, radius, -i128::from(w), p, mode),
                _ => quotient(
                    (s.sub(&radius), s.add(&radius)),
                    (c.sub(&radius), c.add(&radius)),
                    negative,
                    (w, e),
                    p,
                    mode,
                ),
            }
        });
    }
    let extra = e.max(0) as u64;
    let j = halvings(p, extra, limit, true);
    refine(p + extra + 2 * j, limit, |w| {
        let Some((lo, hi, exp)) = exp_bounds(&a, false, w, extra, j)? else {
            return Ok(None);
        };
        if !lo.is_positive() {
            return Ok(None);
        }
        // If Y=exp(a) ∈ [lo,hi]·2^exp then
        // 1/Y ∈ [2^(-2exp)/hi, 2^(-2exp)/lo]·2^exp.
        // With a nonnegative scale exponent 0 < 1/Y < 1 unit.
        let (l, h) = if exp >= 0 {
            (Int::ZERO, Int::ONE)
        } else {
            let unit = Int::ONE.mul_2k((-2 * exp) as u64);
            (unit.div_trunc(&hi), unit.div_trunc(&lo).add_u64(1))
        };
        if op == Cosh {
            return agree_bounds(lo.add(&l), hi.add(&h), exp - 1, p, mode);
        }
        let (s, t) = (lo.sub(&h), hi.sub(&l));
        if op == Tanh {
            return quotient(
                (s, t),
                (lo.add(&l), hi.add(&h)),
                negative,
                (w - extra, 0),
                p,
                mode,
            );
        }
        if negative {
            agree_bounds(t.neg(), s.neg(), exp - 1, p, mode)
        } else {
            agree_bounds(s, t, exp - 1, p, mode)
        }
    })
}

// Positive numerator and denominator intervals. Divide the outward
// endpoints and retain a wide binary scale for very small tangents.
fn quotient(
    (a, b): (Int, Int),
    (c, d): (Int, Int),
    neg: bool,
    (w, e): (u64, i128),
    p: u64,
    mode: RoundingMode,
) -> Result<Option<Float>> {
    if !a.is_positive() || !c.is_positive() {
        return Ok(None);
    }
    let lo = a.mul_2k(w).div_trunc(&d);
    let hi = b.mul_2k(w).div_trunc(&c).add_u64(1);
    let exp = e - i128::from(w);
    if neg {
        agree_bounds(hi.neg(), lo.neg(), exp, p, mode)
    } else {
        agree_bounds(lo, hi, exp, p, mode)
    }
}

// Compute sinh(a)/2^e and cosh(a) for 0<a<2^-32. Both
// sinh(a)/a and cosh(a) and their derivatives have magnitude <2.
// One unit is lost truncating a, one truncating its normalized value.
// Each series term has <3 units error (≤1/4 of the preceding
// error, <1 for a², <1 for division). Once both terms truncate to
// zero the tails cost <4. The normalized factor is smaller than 2.
fn small(a: &Float, w: u64) -> Result<(Int, Int, Int)> {
    let n = shifted_magnitude(
        a.significand().unwrap(),
        i128::from(w + 1) - i128::from(a.precision()),
    )?;
    let z = n.shr((-top(a)) as u64).square().shr(w);
    let mut even = Nat::one().shl(w);
    let mut odd = even.clone();
    let mut c = even.clone();
    let mut s = even.clone();
    let mut k = 0;
    loop {
        k += 1;
        even = even.mul(&z).shr(w).divmod_small((2 * k - 1) * (2 * k)).0;
        odd = odd.mul(&z).shr(w).divmod_small((2 * k) * (2 * k + 1)).0;
        if even.is_zero() && odd.is_zero() {
            break;
        }
        c.add_assign_limbs(even.as_limbs());
        s.add_assign_limbs(odd.as_limbs());
    }
    Ok((
        Int::from(s.mul(&n).shr(w)),
        Int::from(c),
        Int::from_u64(6 * k + 16),
    ))
}

fn inverse(a: &Float, op: Function, w: u64) -> Result<(Int, Int, i128)> {
    if top(a) > i128::from(w) {
        // Both asinh(a) and acosh(a) are within 1/a² of ln(2a)
        // for a ≥ 2. Avoid forming a² when the exponent is extreme.
        let (mid, radius) = logarithm(a, w)?;
        return Ok((
            mid.add(&constant(false, w)),
            radius.add_u64(3),
            -i128::from(w),
        ));
    }
    let one = iflt(1, 1);
    // Each argument t is rounded down. With u=2^(1−w), the
    // computed t lies between (1−u)^5 times the true t and that
    // value: each downward rounding loses a factor ≥ 1−u, and each
    // upward rounding in a denominator costs at most 1/(1−u).
    let t = match op {
        Function::Asinh => {
            // asinh(a) = log1p(a + a²/(1+hypot(1,a))).
            let den = one.add(&a.checked_hypot(&one, w, Up)?, w, Up);
            a.add(
                &a.checked_mul(a, w, Down)?.checked_div(&den, w, Down)?,
                w,
                Down,
            )
        }
        Function::Acosh => {
            // acosh(a) = log1p((a−1) + sqrt((a−1)(a+1))).
            let d = a.sub(&one, w, Down);
            let t = d
                .checked_mul(&a.add(&one, w, Down), w, Down)?
                .checked_sqrt(w, Down)?;
            d.add(&t, w, Down)
        }
        _ => {
            // atanh(a) = log1p(2a/(1−a))/2.
            a.scale_pow2(1).checked_div(&one.sub(a, w, Up), w, Down)?
        }
    };
    let (mid, radius, scale) = log_one_plus(&t, w)?;
    // Concavity preserves the same relative bound under log1p.
    // (1−u)^−5 − 1 ≤ 5u/(1−5u) < 8u for w ≥ 5.
    let extra = mid
        .abs()
        .add(&radius)
        .mul_u64(16)
        .div_2k_trunc(w)
        .add_u64(1);
    Ok((
        mid,
        radius.add(&extra),
        scale - i128::from(w) - i128::from(op == Function::Atanh),
    ))
}
