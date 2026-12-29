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

    checked_function!(
        checked_coshm1,
        checked_coshm1_with_limit,
        Coshm1,
        "Correctly rounded cosh(x) − 1 for finite x."
    );
    checked_function!(
        checked_sinhc,
        checked_sinhc_with_limit,
        Sinhc,
        "Correctly rounded sinh(x)/x for finite x, extended by 1 at zero."
    );
    checked_function!(
        checked_tanhc,
        checked_tanhc_with_limit,
        Tanhc,
        "Correctly rounded tanh(x)/x for finite x, extended by 1 at zero."
    );
    checked_function!(
        checked_asinhc,
        checked_asinhc_with_limit,
        Asinhc,
        "Correctly rounded asinh(x)/x for finite x, extended by 1 at zero."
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

    /// Correctly rounded hyperbolic sine and cosine, in that order.
    /// The two results share one argument reduction and series evaluation.
    /// Infinities give (±∞, +∞). NaN gives two NaNs.
    pub fn sinh_cosh(&self, p: u64, mode: RoundingMode) -> (Float, Float) {
        if !self.is_finite() {
            return (self.sinh(p, mode), self.cosh(p, mode));
        }
        self.checked_sinh_cosh_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("sinh_cosh evaluation failed")
    }

    /// Correctly rounded hyperbolic sine and cosine of a finite input.
    /// See [`Self::checked_sinh_cosh_with_limit`] for error conditions.
    pub fn checked_sinh_cosh(&self, p: u64, mode: RoundingMode) -> Result<(Float, Float)> {
        self.checked_sinh_cosh_with_limit(p, mode, p.max(1).saturating_add(EXTRA_BITS))
    }

    /// Certify both results within `max_work_bits` (capped at 2³⁰−1).
    /// Nonfinite inputs give [`Error::Domain`], exponent overflow gives
    /// [`Error::Overflow`] and insufficient precision gives [`Error::ResourceLimit`].
    pub fn checked_sinh_cosh_with_limit(
        &self,
        p: u64,
        mode: RoundingMode,
        limit: u64,
    ) -> Result<(Float, Float)> {
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        let (p, limit) = (p.max(1), limit.min(MAX_BITS));
        if p > limit {
            return Err(Error::ResourceLimit);
        }
        if self.is_zero() || 2 * (top(self) + 1) < -i128::from(p) {
            return Ok((
                self.checked_sinh_with_limit(p, mode, limit)?,
                self.checked_cosh_with_limit(p, mode, limit)?,
            ));
        }
        with_pair(&self.abs(), p, limit, |s, c, _| {
            let Some(s) = s.round(self.is_sign_negative(), p, mode)? else {
                return Ok(None);
            };
            Ok(c.round(false, p, mode)?.map(|c| (s, c)))
        })
    }

    /// Returns cosh(x) − 1 without cancellation near zero. Either signed
    /// zero gives +0 and both infinities give +∞. See [`Self::checked_coshm1`].
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode::Nearest};
    /// let x = Float::from_int_exp(&Int::ONE, -500, 1, Nearest);
    /// assert_eq!(x.coshm1(64, Nearest),
    ///            Float::from_int_exp(&Int::ONE, -1001, 64, Nearest));
    /// ```
    pub fn coshm1(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.cosh(p, mode);
        }
        self.checked_coshm1_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("coshm1 evaluation failed")
    }

    /// Returns sinh(x)/x with one rounding. Either signed zero gives
    /// one and both infinities give +∞. See [`Self::checked_sinhc`].
    pub fn sinhc(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.cosh(p, mode);
        }
        self.checked_sinhc_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("sinhc evaluation failed")
    }

    /// Returns tanh(x)/x with one rounding. Either signed zero gives
    /// one and both infinities give +0. See [`Self::checked_tanhc`].
    pub fn tanhc(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Self::nan(p);
        }
        if self.is_infinite() {
            return Self::zero(p);
        }
        self.checked_tanhc_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("tanhc evaluation failed")
    }

    /// Returns asinh(x)/x with one rounding. Either signed zero gives
    /// one and both infinities give +0. See [`Self::checked_asinhc`].
    pub fn asinhc(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.tanhc(p, mode);
        }
        self.checked_asinhc_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("asinhc evaluation failed")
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
        return Ok(match op {
            Cosh | Sinhc | Tanhc | Asinhc => iflt(1, p),
            Coshm1 => Float::zero(p),
            _ => x.round(p, mode),
        });
    }
    let a = x.abs();
    if op == Atanh && a >= one {
        return Err(Error::Domain);
    }
    let e = top(x);
    if matches!(op, Cosh | Sinhc | Tanhc | Asinhc) {
        // Each ratio is the average of the corresponding derivative
        // between 0 and a. For a < 1/2, cosh(a)−1, tanh²(a) and
        // 1−1/√(1+a²) are all strictly between 0 and a².
        if 2 * (e + 1) < -i128::from(p) {
            return perturb(&one, matches!(op, Cosh | Sinhc), p, mode);
        }
    } else if op == Coshm1 {
        if e < -2 {
            // 0 < cosh(a) − 1 − a²/2 < a⁴.
            if let Some(value) = relative::half_square(x, op, p, mode) {
                return value;
            }
            if e < -16 || p < 192 {
                // cosh(a) − 1 = 2 sinh²(a/2). Keep the factor
                // 2^(e−1) outside the series until after squaring.
                return refine(p, limit, |w| {
                    let (s, _, radius) = small(&a, e - 1, w, false)?;
                    if s <= radius {
                        return Ok(None);
                    }
                    agree_bounds(
                        s.sub(&radius).square(),
                        s.add(&radius).square(),
                        2 * (e - 1 - i128::from(w)) + 1,
                        p,
                        mode,
                    )
                });
            }
        }
    } else if op != Acosh
        && let Some(value) = cubic(x, matches!(op, Sinh | Atanh), p, mode)
    {
        return value;
    }
    if matches!(op, Sinhc | Tanhc) && use_series(e, p) {
        // The odd series already gives sinh(a)/a. Avoid multiplying
        // and dividing by a, and use tanhc(a) = sinhc(a)/cosh(a).
        return refine(p, limit, |w| {
            let shift = i128::from(a.exponent().unwrap()) + i128::from(w);
            let r = shifted_magnitude(a.significand().unwrap(), shift)?;
            let (s, c, err) = small_series(r, w, op == Tanhc);
            let radius = Int::from_u64(err);
            if op == Sinhc {
                agree(Int::from(s), radius, -i128::from(w), p, mode)
            } else {
                tangent(Int::from(s), Int::from(c), radius, p, mode)
            }
        });
    }
    let negative = x.is_sign_negative();
    if matches!(op, Asinh | Asinhc | Acosh | Atanh) {
        if op != Acosh
            && let Some(value) = super::inverse::cubic_term(
                a.significand().unwrap(),
                i128::from(a.exponent().unwrap()),
                negative,
                op,
                p,
                mode,
                limit,
            )
        {
            return value;
        }
        return refine(p, limit, |w| {
            if w < 5 {
                return Ok(None);
            }
            if e < -1 && (e < -16 || w <= 126 || i128::from(w) <= -32 * (e + 1)) {
                // Use the ratio series directly when it converges quickly.
                // On [0,1/2], the derivatives of asinh(t)/t and atanh(t)/t
                // are < 2 in magnitude by integrating their derivatives
                // on [0,1]. Truncating t thus costs < 2 units.
                let n = shifted_magnitude(
                    a.significand().unwrap(),
                    i128::from(w + 1) - i128::from(a.precision()),
                )?;
                let t = n.shr((-e) as u64);
                let (sum, error) = super::inverse::odd_sum(&t, w, op);
                let scale = -i128::from(w);
                if op == Asinhc {
                    return agree(Int::from(sum), Int::from_u64(error + 2), scale, p, mode);
                }
                // Undo normalization. Both n/S and the true ratio are
                // below 2, and truncating the final product costs < 1.
                let mid = Int::from_sign_magnitude(sign_of(negative), n.mul(&sum).shr(w));
                return agree(mid, Int::from_u64(2 * error + 7), e + scale, p, mode);
            }
            let (mid, radius, exp) = inverse(&a, op, w)?;
            if op == Asinhc {
                let (mid, radius, scale) = divide_argument(&a, None, mid, radius, w)?;
                return agree(mid, radius, exp + scale, p, mode);
            }
            agree(if negative { mid.neg() } else { mid }, radius, exp, p, mode)
        });
    }
    // 0 < 1−tanh(a) < 2 exp(−2a) < 2^(−a) for a ≥ 1.
    if op == Tanh && a >= iflt(p as i64 + 3, 64) {
        return perturb(&iflt(x.signum_i(), 1), false, p, mode);
    }
    if op == Tanhc
        && e >= 0
        && let Some(value) = relative::near_reciprocal(&a, p, mode)
    {
        return value;
    }
    with_pair(&a, p, limit, |s, c, w| match op {
        Cosh => c.round(false, p, mode),
        Coshm1 => elementary::agree_minus_one(c.lo, c.hi, c.exp, p, mode),
        Sinh => s.round(negative, p, mode),
        Sinhc => s.relative(&a, w, p, mode),
        Tanh | Tanhc => {
            if !s.lo.is_positive() || !c.lo.is_positive() {
                return Ok(None);
            }
            let t = Bounds {
                lo: s.lo.mul_2k(w).div_trunc(&c.hi),
                hi: s.hi.mul_2k(w).div_trunc(&c.lo).add_u64(1),
                exp: s.exp - c.exp - i128::from(w),
            };
            if op == Tanhc {
                t.relative(&a, w, p, mode)
            } else {
                t.round(negative, p, mode)
            }
        }
        _ => unreachable!(),
    })
}

// [lo,hi]·2^exp. The scale can exceed the Float exponent range
// until after division by the argument and rounding.
struct Bounds {
    lo: Int,
    hi: Int,
    exp: i128,
}

impl Bounds {
    fn round(self, negative: bool, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
        if negative {
            agree_bounds(-self.hi, -self.lo, self.exp, p, mode)
        } else {
            agree_bounds(self.lo, self.hi, self.exp, p, mode)
        }
    }

    fn relative(self, a: &Float, w: u64, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
        let width = self.hi.sub(&self.lo);
        let (mid, radius, scale) = divide_argument(a, None, self.lo, width, w)?;
        agree(mid, radius, self.exp + scale, p, mode)
    }
}

fn use_series(e: i128, p: u64) -> bool {
    e < -16 || (e < -1 && p < 192)
}

fn with_pair<T>(
    a: &Float,
    p: u64,
    limit: u64,
    mut project: impl FnMut(Bounds, Bounds, u64) -> Result<Option<T>>,
) -> Result<T> {
    let e = top(a);
    if e >= 63 {
        return Err(Error::Overflow);
    }
    if use_series(e, p) {
        return refine(p, limit, |w| {
            let (s, c, radius) = small(a, e, w, true)?;
            let bounds = |mid: Int, scale: i128| Bounds {
                lo: mid.sub(&radius),
                hi: mid.add(&radius),
                exp: scale - i128::from(w),
            };
            project(bounds(s, e), bounds(c, 0), w)
        });
    }
    let extra = e.max(0) as u64;
    let j = halvings(p, extra, limit, true);
    // Subtracting exp(−a) costs about −e bits for a < 1.
    let guard = (-e).max(0) as u64;
    refine((p + extra + 2 * j + guard).min(limit), limit, |w| {
        if w <= extra {
            return Ok(None);
        }
        let Some((lo, hi, exp)) = exp_bounds(a, false, w, extra, j)? else {
            return Ok(None);
        };
        if !lo.is_positive() {
            return Ok(None);
        }
        // Y=exp(a) ≥ 1 lies in [lo,hi]·2^exp. On [1,∞), 1/Y
        // decreases with slope of magnitude ≤ 1. One division at
        // the left endpoint therefore encloses the reciprocal by
        // allowing for the interval width and one truncation.
        let (l, h) = if exp >= 0 {
            (Int::ZERO, Int::ONE)
        } else {
            let unit = (-exp) as u64;
            let left = if i128::from(lo.bit_len()) <= -exp {
                &Int::ONE.mul_2k(unit)
            } else {
                &lo
            };
            let m = Int::ONE.mul_2k(2 * unit).div_trunc(left);
            (m.sub(&hi.sub(left)), m.add_u64(1))
        };
        let s = Bounds {
            lo: lo.sub(&h),
            hi: hi.sub(&l),
            exp: exp - 1,
        };
        let c = Bounds {
            lo: lo.add(&l),
            hi: hi.add(&h),
            exp: exp - 1,
        };
        project(s, c, w - extra)
    })
}

// Compute sinh(a)/2^e and cosh(a) for 0<a<1/2. The explicit
// exponent can be decreased by one to evaluate at half the input.
// The normalized factor is < 2. Its truncation costs at most
// two units, and truncating the product costs one.
fn small(a: &Float, e: i128, w: u64, both: bool) -> Result<(Int, Int, Int)> {
    let n = shifted_magnitude(
        a.significand().unwrap(),
        i128::from(w + 1) - i128::from(a.precision()),
    )?;
    let r = n.shr((-e) as u64);
    let (s, c, err) = small_series(r, w, both);
    Ok((
        Int::from(s.mul(&n).shr(w)),
        Int::from(c),
        Int::from_u64(2 * err + 3),
    ))
}

// Return sinh(a)/a and optionally cosh(a). Both derivatives have
// magnitude < 2 on [0,1/2], so input truncation costs < 2 units.
fn small_series(r: Nat, w: u64, both: bool) -> (Nat, Nat, u64) {
    if w <= 126 {
        // As in trig_series, the positive terms lose < 2 units each.
        // The tails after the first zero terms cost < 4 units.
        let r = r.to_u128().unwrap();
        let z = product_shift(r, r, w);
        let mut odd = 1u128 << w;
        let mut even = if both { odd } else { 0 };
        let (mut c, mut s) = (even, odd);
        for k in 1u64.. {
            if both {
                even = product_shift(even, z, w) / u128::from((2 * k - 1) * (2 * k));
            }
            odd = product_shift(odd, z, w) / u128::from((2 * k) * (2 * k + 1));
            if even == 0 && odd == 0 {
                return (Nat::from_u128(s), Nat::from_u128(c), 2 * k + 6);
            }
            c += even;
            s += odd;
        }
        unreachable!()
    }
    let z = r.square().shr(w);
    if w >= 1152 && !z.is_zero() {
        // The powers of a² and the block partition are shared.
        // Rounding a² down costs ≤ 4 units since Σ k·z^(k−1) ≤ 4.
        let (powers, error) = block_powers(z, w);
        let s = factorial_blocks(&powers, w, false, |k| (2 * k) * (2 * k + 1));
        let c = if both {
            factorial_blocks(&powers, w, false, |k| (2 * k - 1) * (2 * k))
        } else {
            Nat::zero()
        };
        return (s, c, error + 6);
    }
    let mut scratch = crate::ArithmeticScratch::new();
    let mut product = Nat::zero();
    let mut term = Nat::one().shl(w);
    let mut sum = |term: &mut Nat, z, odd| {
        trigonometry::trig_series::<true>(term, z, w, odd, &mut scratch, &mut product)
    };
    let (c, ec) = if both {
        sum(&mut term.clone(), z.clone(), false)
    } else {
        (Nat::zero(), 0)
    };
    let (s, es) = sum(&mut term, z, true);
    (s, c, es.max(ec) + 2)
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
        Function::Asinh | Function::Asinhc => {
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
