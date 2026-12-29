//! Inverse circular functions. Reduce to atan of a nonnegative ratio
//! at most one and retain the final quadrant correction in fixed point.
use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt, power_series_rect};
use RoundingMode::{TowardNegative as Down, TowardPositive as Up};

impl Float {
    checked_function!(
        checked_atan,
        checked_atan_with_limit,
        Atan,
        "Correctly rounded arctangent of a finite input, in radians."
    );
    checked_function!(
        checked_asin,
        checked_asin_with_limit,
        Asin,
        "Correctly rounded arcsine in radians on [−1,1]."
    );
    checked_function!(
        checked_acos,
        checked_acos_with_limit,
        Acos,
        "Correctly rounded arccosine in radians on [−1,1]."
    );

    /// Returns the arctangent in radians, including ±π/2 at ±∞. For
    /// fallible evaluation see [`Float::checked_atan_with_limit`].
    pub fn atan(&self, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Self::nan(p);
        }
        self.atan2(&iflt(1, 1), p, mode)
    }

    /// Returns the correctly rounded arcsine in radians or NaN outside
    /// [−1,1]. See [`Float::checked_asin_with_limit`] for errors.
    pub fn asin(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() || self.abs() > iflt(1, 1) {
            return Self::nan(p);
        }
        self.checked_asin_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("asin evaluation failed")
    }

    /// Returns the correctly rounded arccosine in radians or NaN outside
    /// [−1,1]. See [`Float::checked_acos_with_limit`] for errors.
    pub fn acos(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() || self.abs() > iflt(1, 1) {
            return Self::nan(p);
        }
        self.checked_acos_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("acos evaluation failed")
    }

    /// Returns the angle in radians of `(x, self)`, in [−π,π]. The sign
    /// of the vertical coordinate selects the sign on the negative real
    /// axis, even for ±0. See [`Float::checked_atan2`] for fallible evaluation.
    pub fn atan2(&self, x: &Float, p: u64, mode: RoundingMode) -> Float {
        if self.is_nan() || x.is_nan() {
            return Self::nan(p);
        }
        let limit = p.saturating_add(CERTIFICATION_GUARD).min(MAX_BITS);
        angle(self, x, p.max(1), mode, limit).expect("atan2 evaluation failed")
    }

    /// Correctly rounded two-argument arctangent for finite coordinates.
    /// See [`Float::checked_atan2_with_limit`] for error conditions.
    pub fn checked_atan2(&self, x: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        self.checked_atan2_with_limit(x, p, mode, p.max(1).saturating_add(EXTRA_BITS))
    }

    /// Returns the correctly rounded angle in radians. Nonfinite inputs
    /// give [`Error::Domain`], unrepresentable exponents give [`Error::Overflow`].
    /// Returns [`Error::ResourceLimit`] if the rounding cannot be certified
    /// in `max_work_bits` (capped at 2³⁰−1).
    pub fn checked_atan2_with_limit(
        &self,
        x: &Float,
        p: u64,
        mode: RoundingMode,
        limit: u64,
    ) -> Result<Float> {
        if !self.is_finite() || !x.is_finite() {
            return Err(Error::Domain);
        }
        angle(self, x, p.max(1), mode, limit.min(MAX_BITS))
    }
}

fn multiple_of_pi(quarters: i64, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    refine(p, limit, |w| {
        let q = Int::from_i64(quarters);
        agree(
            constant(true, w).mul(&q),
            q.abs().mul_u64(constant_error(true, w)),
            -i128::from(w) - 1,
            p,
            mode,
        )
    })
}

// Recover ±(offset·π/2 + factor·atan(x)), where 0 ≤ x ≤ 1.
// Input is (center ± error) · 2^(scale−w), normalized even if the
// true exponent is outside i64. Both center and error are nonnegative.
struct Ratio {
    center: Nat,
    error: u64,
    scale: i128,
}
struct Quadrant {
    offset: u64,
    factor: i64,
    negative: bool,
}

fn angle(y: &Float, x: &Float, p: u64, mode: RoundingMode, limit: u64) -> Result<Float> {
    if p > limit {
        return Err(Error::ResourceLimit);
    }
    let (yn, xn) = (y.is_sign_negative(), x.is_sign_negative());
    let sign = if yn { -1 } else { 1 };
    if y.is_infinite() && x.is_infinite() {
        return multiple_of_pi(sign * if xn { 3 } else { 1 }, p, mode, limit);
    }
    if y.is_zero() || x.is_infinite() {
        return if xn {
            multiple_of_pi(4 * sign, p, mode, limit)
        } else {
            Ok(Float::zero_signed(yn, p))
        };
    }
    if x.is_zero() || y.is_infinite() {
        return multiple_of_pi(2 * sign, p, mode, limit);
    }
    let swap = y.cmp_abs(x).is_some_and(|v| v.is_gt());
    let (a, b) = if swap { (x, y) } else { (y, x) };
    let quadrant = Quadrant {
        offset: if swap {
            1
        } else if xn {
            2
        } else {
            0
        },
        factor: if swap ^ xn { -1 } else { 1 },
        negative: yn,
    };
    let scale = top(a) - top(b);
    refine(p, limit, |w| {
        // Exact integer division of normalized significands. The exponent
        // difference is kept separate, so a huge or tiny ratio is cheap.
        let shift = i128::from(w) + i128::from(b.precision()) - i128::from(a.precision());
        let num = a.significand().unwrap().shl(shift.max(0) as u64);
        let den = b.significand().unwrap().shl((-shift).max(0) as u64);
        let (center, rem) = num.div_rem(&den).unwrap();
        if quadrant.offset == 0
            && rem.is_zero()
            && center.bit_len() >= p + 2
            && 3 * (scale + 1) <= scale - i128::from(w)
        {
            // 0 < t−atan(t) < t³. When the ratio is exact on our
            // rounding grid, decrement by half a grid step.
            let m = center.shl(1).checked_sub_u64(1).unwrap();
            return Float::round_sig(yn, Cow::Owned(m), scale - i128::from(w) - 1, p, mode)
                .map(|v| Some(v.0));
        }
        if quadrant.offset == 0
            && rem.is_zero()
            && let Some(value) = cubic_term(
                &center,
                scale - i128::from(w),
                yn,
                Function::Atan,
                p,
                mode,
                limit,
            )
        {
            return value.map(Some);
        }
        quadrant.finish(
            Ratio {
                center,
                error: 1,
                scale,
            },
            w,
            p,
            mode,
        )
    })
}

pub(super) fn evaluate_inverse(
    x: &Float,
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    let one = iflt(1, 1);
    if op == Function::Atan {
        return angle(x, &one, p, mode, limit);
    }
    let a = x.abs();
    let asin = op == Function::Asin;
    if a > one {
        return Err(Error::Domain);
    }
    if a.is_zero() {
        return if asin {
            Ok(x.round(p, mode))
        } else {
            multiple_of_pi(2, p, mode, limit)
        };
    }
    if a == one {
        return if asin {
            multiple_of_pi(if x.is_sign_negative() { -2 } else { 2 }, p, mode, limit)
        } else if x.is_sign_negative() {
            multiple_of_pi(4, p, mode, limit)
        } else {
            Ok(Float::zero(p))
        };
    }
    if asin && let Some(result) = cubic(x, true, p, mode) {
        return result;
    }
    if !asin
        && !x.is_sign_negative()
        && let Some(result) = endpoint(x, false, p, mode, limit)
    {
        return result;
    }
    let complement = !asin && x.is_sign_negative();
    let quadrant = Quadrant {
        offset: if complement { 2 } else { 0 },
        factor: if complement { -2 } else { 2 },
        negative: asin && x.is_sign_negative(),
    };
    refine(p, limit, |w| {
        // Both half-angle formulas preserve the exact distance to 1.
        // Round the ratio down. With u=2^(1−w), each directed rounding
        // loses a factor ≥ 1−u (or ≤ 1/(1−u) upwards). Monotonicity
        // and homogeneity give a lower bound (1−u)^6 times the true
        // ratio. Since it is < 2^(scale+2) for w≥4, the error is
        // < 48 units in the normalized center.
        if w < 4 {
            return Ok(None);
        }
        let r = if asin {
            let root = one
                .sub(&a, w, Up)
                .mul(&one.add(&a, w, Up), w, Up)
                .sqrt(w, Up);
            a.div(&one.add(&root, w, Up), w, Down)
        } else {
            one.sub(&a, w, Down)
                .div(&one.add(&a, w, Up), w, Down)
                .sqrt(w, Down)
        };
        quadrant.finish(
            Ratio {
                center: r.significand().unwrap().shl(1),
                error: 48,
                scale: top(&r),
            },
            w,
            p,
            mode,
        )
    })
}

impl Quadrant {
    fn finish(&self, arg: Ratio, w: u64, p: u64, mode: RoundingMode) -> Result<Option<Float>> {
        if w < 4 {
            return Ok(None);
        }
        let Ratio {
            center,
            error,
            scale,
        } = arg;
        let (mut mid, mut radius, mut exponent) = if scale < -32 {
            // Evaluate atan(z)/z near 1, then restore the normalized
            // leading factor. |d(atan(z)/z)/dz| ≤ 1 for z≤1/2 by
            // integrating 1/(1+t²z²) on [0,1]. The error in the
            // unscaled argument is < 2 units and center/S < 2.
            let t = center.shr((-scale).min(i128::from(u64::MAX)) as u64);
            let (ratio, tail) = odd_sum(&t, w, Function::Atan);
            (
                Int::from(center.mul(&ratio).shr(w)),
                Int::from_u64(error + 2 * tail + 5),
                scale - i128::from(w),
            )
        } else {
            let unit = Nat::one().shl(w);
            let mut t = center.shr((-scale) as u64).min(unit.clone());
            let mut j = 0;
            // atan(t) = 2 atan(t/(1+sqrt(1+t²))). The transformation
            // has derivative ≤ 1/2. Truncating the root and quotient
            // costs < 2 units per step, hence < 4 accumulated.
            let target = if w < 1024 {
                3
            } else {
                u64::from(w.ilog2()) / 2
            };
            while t.bit_len() + target > w {
                let root = unit.shl(w).add(&t.square()).isqrt();
                t = t.shl(w).div_rem(&unit.add(&root)).unwrap().0;
                j += 1;
            }
            let (ratio, tail) = odd_sum(&t, w, Function::Atan);
            let mid = Int::from(t.mul(&ratio).shr(w));
            let radius = Int::from_u64(error + tail + 6);
            (mid.mul_2k(j), radius.mul_2k(j), -i128::from(w))
        };
        mid = mid.mul(&Int::from_i64(self.factor));
        radius = radius.mul_u64(self.factor.unsigned_abs());
        if self.offset != 0 {
            if exponent < -i128::from(w) {
                // A tiny correction to π/2 or π. Truncate without ever
                // constructing a denominator of magnitude 2^|scale|.
                let drop = (-i128::from(w) - exponent).min(i128::from(u64::MAX)) as u64;
                mid = mid.div_2k_trunc(drop);
                radius = radius.div_2k_trunc(drop).add_u64(2);
                exponent = -i128::from(w);
            }
            mid = mid.add(&constant(true, w).mul_u64(self.offset));
            radius = radius.add_u64(constant_error(true, w) * self.offset);
        }
        agree(
            if self.negative { mid.neg() } else { mid },
            radius,
            exponent,
            p,
            mode,
        )
    }
}

// For t = M·2^(−b), M odd and 0 < t < 1/2, write f(t)/t as
// 1 ± t²/d + r. For atan and asinh the alternating terms give
// 0 < r < t⁴. For atanh the remaining tail is at most
// t⁴/(5(1−t²)) < t⁴. When 3 divides M, the first two terms
// are exactly dyadic. This can put a directed rounding boundary
// thousands of bits before the next nonzero coefficient.
pub(super) fn cubic_term(
    sig: &Nat,
    exp: i128,
    negative: bool,
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Option<Result<Float>> {
    let e = exp + i128::from(sig.bit_len()) - 1;
    // After factoring out 2^e (or 1 for the ratio), the leading
    // value lies in [1/2, 4). Its correction is below 2·t⁴.
    let tail = 4 * (e + 1) + 1;
    if tail > -i128::from(p) - 2 {
        return None;
    }
    let tz = sig.trailing_zeros();
    let b = -exp - i128::from(tz);
    let ratio = op == Function::Asinhc;
    let shift = 2 * b + i128::from(matches!(op, Function::Asinh | Function::Asinhc));
    let grid = shift + if ratio { 0 } else { b + e };
    if grid > i128::from(limit) || tail > -grid {
        return None;
    }
    let m = sig.shr(tz);
    let (third, rem) = m.divmod_small(3);
    if rem != 0 {
        return None;
    }
    let mut value = Nat::one().shl(shift as u64);
    let term = m.mul(&third);
    if op == Function::Atanh {
        value.add_assign_limbs(term.as_limbs());
    } else {
        value.sub_assign_limbs(term.as_limbs());
    }
    if ratio {
        Some(perturb_sig(false, &value, -grid, true, p, mode))
    } else {
        Some(perturb_sig(
            negative,
            &m.mul(&value),
            e - grid,
            true,
            p,
            mode,
        ))
    }
}

// The odd Taylor series divided by t, for 0 ≤ t ≤ 1/2. The
// coefficient ratio is (2k−1)/(2k+1) for atan and atanh and
// (2k−1)²/(2k(2k+1)) for asinh. Only atanh is non-alternating.
// Replacing t² by floor(t²·S)/S costs ≤ 4 units by the geometric
// majorant. Each recurrence loses < 3 units: < 1 to each of two
// truncations plus 1/4 of the previous error. The tail after the
// first zero costs < 4 units by the same geometric bound.
pub(super) fn odd_sum(t: &Nat, w: u64, op: Function) -> (Nat, u64) {
    let asinh = matches!(op, Function::Asinh | Function::Asinhc);
    let alternating = op != Function::Atanh;
    let num = |k: u64| if asinh { (2 * k - 1).pow(2) } else { 2 * k - 1 };
    let den = |k: u64| {
        if asinh {
            2 * k * (2 * k + 1)
        } else {
            2 * k + 1
        }
    };
    if w <= 126 {
        let t = t.to_u128().unwrap();
        let z = product_shift(t, t, w);
        let mut term = 1u128 << w;
        let mut sum = term;
        for k in 1u64.. {
            // Before division the product is at most
            // S·4^(−k)·(2k−1)² ≤ S. Partial sums are < 2S.
            term = product_shift(term, z, w) * u128::from(num(k)) / u128::from(den(k));
            if term == 0 {
                return (Nat::from_u128(sum), 3 * k + 8);
            }
            if alternating && k % 2 == 1 {
                sum -= term;
            } else {
                sum += term;
            }
        }
        unreachable!()
    }
    let mut z = t.square().shr(w);
    if w >= 1024 && w / (w - z.bit_len()) >= 24 {
        // All coefficient ratios are ≤ 1, so the same bounds as in
        // rectangular() apply. The leading terms decrease at least
        // as fast as the corresponding powers in block_powers().
        let (powers, error) = block_powers(z, w);
        let sum = power_series_rect(w, powers.len() - 1, &powers, alternating, true, num, den);
        return (sum, error + 4);
    }
    // Strip exact low zeros, which can dominate the length of
    // a short dyadic input at high working precision.
    let drop = if z.is_zero() { 0 } else { z.trailing_zeros() };
    z.shr_assign_bits(drop);
    let mut term = Nat::one().shl(w);
    let mut sum = term.clone();
    let mut scratch = crate::ArithmeticScratch::new();
    let mut product = Nat::zero();
    for k in 1u64.. {
        scratch.mul_shr_into(&mut product, &term, &z, w - drop);
        product.mul_assign_u64(num(k));
        term.assign_div_word(&product, den(k));
        if term.is_zero() {
            return (sum, 3 * k + 8);
        }
        if alternating && k % 2 == 1 {
            sum.sub_assign_limbs(term.as_limbs());
        } else {
            sum.add_assign_limbs(term.as_limbs());
        }
    }
    unreachable!()
}
