//! Shared argument reduction and certified trigonometric enclosures.

use super::two_over_pi::RECIPROCAL;
use super::*;
use crate::float::{CERTIFICATION_GUARD, iflt};

impl Float {
    checked_function!(
        checked_sinpi,
        checked_sinpi_with_limit,
        Sinpi,
        "Correctly rounded sine of π times a finite input."
    );
    checked_function!(
        checked_cospi,
        checked_cospi_with_limit,
        Cospi,
        "Correctly rounded cosine of π times a finite input."
    );

    /// Correctly rounded sine and cosine in radians, using a common
    /// argument reduction and Taylor evaluation. Nonfinite inputs give
    /// two NaNs. For fallible evaluation use [`Float::checked_sin_cos`].
    pub fn sin_cos(&self, p: u64, mode: RoundingMode) -> (Float, Float) {
        if !self.is_finite() {
            return (Self::nan(p), Self::nan(p));
        }
        self.checked_sin_cos_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("sin_cos evaluation failed")
    }

    /// Correctly rounded sine and cosine in radians. See
    /// [`Float::checked_sin_cos_with_limit`] for error conditions.
    pub fn checked_sin_cos(&self, p: u64, mode: RoundingMode) -> Result<(Float, Float)> {
        self.checked_sin_cos_with_limit(p, mode, p.max(1).saturating_add(EXTRA_BITS))
    }

    /// Returns both correctly rounded values or an error. Nonfinite inputs
    /// give [`Error::Domain`], exponent overflow gives [`Error::Overflow`].
    /// Both roundings must be certified within `max_work_bits` (capped at
    /// 2³⁰−1) or the call returns [`Error::ResourceLimit`].
    pub fn checked_sin_cos_with_limit(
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
            // Handle signed zeros and very small arguments before scaling.
            return Ok((
                self.checked_sin_with_limit(p, mode, limit)?,
                self.checked_cos_with_limit(p, mode, limit)?,
            ));
        }
        radians(self, p, limit, |s, c, radius, scale| {
            let Some(s) = agree(s, radius.clone(), scale, p, mode)? else {
                return Ok(None);
            };
            Ok(agree(c, radius, scale, p, mode)?.map(|c| (s, c)))
        })
    }

    /// Returns the correctly rounded sine of π times `self`. Argument
    /// reduction precedes multiplication by π, preserving exact integer
    /// and half-integer results. An integer gives zero with its input sign.
    /// Nonfinite inputs give NaN. See [`Float::checked_sinpi`] for errors.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let x = Float::from_f64(2.5, 53, Nearest);
    /// assert_eq!(x.sinpi(53, Nearest).to_f64(), 1.0);
    /// assert!(x.cospi(53, Nearest).is_zero());
    /// ```
    pub fn sinpi(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Self::nan(p);
        }
        self.checked_sinpi_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("sinpi evaluation failed")
    }

    /// Returns the correctly rounded cosine of π times `self`. Half-integers
    /// give positive zero, nonfinite inputs give NaN. For fallible evaluation
    /// use [`Float::checked_cospi`].
    pub fn cospi(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Self::nan(p);
        }
        self.checked_cospi_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("cospi evaluation failed")
    }
}

// Payne–Hanek reduction. Write x ≈ m·2^(e−k) with k retained fraction
// bits. At w=e+local bits of 2/π, m·R/2^k approximates x·(2/π)·2^local.
// Only its low local+2 bits matter. Read just that window plus k bits
// from the reciprocal, avoiding division or a huge quadrant integer.
fn window(x: &Float, w: u64, local: u64) -> Option<(u64, Int, Int)> {
    let k = (x.precision() - 1).min(w);
    let m = x.significand().unwrap().shr(x.precision() - 1 - k);
    let low = CONST_BITS - w;
    let high = (low + local + 2 + k).min(CONST_BITS);
    let limbs = &RECIPROCAL[(low / 64) as usize..high.div_ceil(64) as usize];
    let window = Nat::from_limbs(limbs).shr(low % 64);
    let phase = Int::from(m.mul(&window).shr(k).low_bits(local + 2));
    let q = phase.add(&Int::ONE.mul_2k(local - 1)).div_2k_trunc(local);
    let frac = phase.sub(&q.mul_2k(local));
    let r = frac.mul(&constant(true, local)).div_2k_trunc(local);
    // At full precision R differs by < 2 units from (2/π)·2^N
    // (see test). Dropping low bits costs < 1 more. Hence ≤ 6
    // local units from x < 2^(e+1), plus 1 each for truncating x
    // and the product. Multiplying by π/2<2, with constant error
    // ≤ 2 and |frac|≤1/2, and truncating costs ≤ 18 units total.
    let error = Int::from(18);
    if r.abs().add(&error) > Int::ONE.mul_2k(local) {
        return None;
    }
    let q = q.to_u64()? % 4;
    Some(if x.is_sign_negative() {
        ((4 - q) % 4, r.neg(), error)
    } else {
        (q, r, error)
    })
}

pub(super) fn radians<T>(
    x: &Float,
    p: u64,
    limit: u64,
    mut project: impl FnMut(Int, Int, Int, i128) -> Result<Option<T>>,
) -> Result<T> {
    let extra = reduction_bits(top(x), limit)?;
    let j = halvings(p, extra, limit, false);
    refine(p + extra + 2 * j, limit, |w| {
        let local = w - extra;
        let (q, r, error) = if extra >= 128 && extra >= local / 2 && w <= CONST_BITS {
            let Some(v) = window(x, w, local) else {
                return Ok(None);
            };
            v
        } else {
            let Some((q, r, error)) = reduce(x, w, true)? else {
                return Ok(None);
            };
            // The extra bits absorb multiplication of the uncertainty
            // in π by the possibly very large quadrant index.
            (
                q.mod_2k(2).to_u64().unwrap(),
                r.div_2k_trunc(extra),
                error.div_2k_trunc(extra).add_u64(2),
            )
        };
        let (s, c, radius) = reconstruct(r, error, local, j);
        let (s, c) = match q {
            0 => (s, c),
            1 => (c, s.neg()),
            2 => (s.neg(), c.neg()),
            _ => (c.neg(), s),
        };
        project(s, c, radius, -i128::from(local))
    })
}

// Both derivatives are bounded by 1. On [-1,1]² the maps 2sc and
// 1−2s² are 4-Lipschitz in the max norm. Clamping cannot increase
// error. Charge one extra unit before doubling for all truncations.
fn reconstruct(r: Int, error: Int, w: u64, j: u64) -> (Int, Int, Int) {
    let (r, error) = if j == 0 {
        (r, error)
    } else {
        (r.div_2k_trunc(j), error.div_2k_trunc(j).add_u64(2))
    };
    let (mut c, mut s, tail) = series(&r, w, false);
    let radius = error.add_u64(tail + 1).mul_2k(2 * j);
    if j != 0 {
        let unit = Int::ONE.mul_2k(w);
        let neg = unit.neg();
        for _ in 0..j {
            let sin = (&s).clamp(&neg, &unit);
            let cos = (&c).clamp(&neg, &unit);
            let twice = sin.mul(cos).div_2k_trunc(w - 1);
            c = unit.sub(&sin.square().div_2k_trunc(w - 1));
            s = twice;
        }
    }
    (s, c, radius)
}

// Return q mod 4 and the exact signed residual f · 2^-d, so
// 2x = q + f · 2^-d and |f · 2^-d| ≤ 1/2.
fn turns(x: &Float) -> (u64, Nat, bool, u64) {
    let sig = x.significand().unwrap();
    let shift = i128::from(x.exponent().unwrap()) + 1;
    let (q, mag, neg, d) = if shift >= 2 {
        (0, Nat::zero(), false, 0)
    } else if shift >= 0 {
        let low = sig.as_limbs()[0];
        ((low << shift) & 3, Nat::zero(), false, 0)
    } else {
        let d = (-shift) as u64;
        if d > sig.bit_len() {
            (0, sig.clone(), false, d)
        } else {
            let q = u64::from(sig.bit(d)) + 2 * u64::from(sig.bit(d + 1));
            let mag = sig.low_bits(d);
            if sig.bit(d - 1) {
                (
                    (q + 1) % 4,
                    Nat::one().shl(d).checked_sub(&mag).unwrap(),
                    true,
                    d,
                )
            } else {
                (q, mag, false, d)
            }
        }
    };
    if x.is_sign_negative() {
        ((4 - q) % 4, mag, !neg, d)
    } else {
        (q, mag, neg, d)
    }
}

pub(super) fn pi_scaled(
    x: &Float,
    sin: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    let (q, f, negative, d) = turns(x);
    let odd = sin == (q % 2 == 0);
    let negate = if sin { q >= 2 } else { q == 1 || q == 2 };
    let unit = || iflt(if negate { -1 } else { 1 }, 1);
    if f.is_zero() {
        return Ok(if odd {
            Float::zero_signed(sin && x.is_sign_negative(), p)
        } else {
            unit().round(p, mode)
        });
    }
    let e = i128::from(f.bit_len()) - 1 - i128::from(d);
    if !odd && 2 * (e + 2) < -i128::from(p) {
        return perturb(&unit(), false, p, mode);
    }
    let j = halvings(p, 0, limit, false);
    refine(p + 2 * j, limit, |w| {
        let c = constant(true, w);
        let err = constant_error(true, w);
        if odd && e < -32 {
            return tiny_sine(&f, negative ^ negate, e, w, p, mode);
        }
        let mag = shifted_magnitude(&f, i128::from(w) - i128::from(d))?;
        // Truncate the dyadic residual, multiply by π/2, truncate
        // again. Error < 2 + err/2 + 1. Magnitude is below one.
        let r = Int::from_sign_magnitude(sign_of(negative), mag)
            .mul(&c)
            .div_2k_trunc(w);
        let (s, c, radius) = reconstruct(r, Int::from_u64(3 + err / 2), w, j);
        let value = if odd { s } else { c };
        agree(
            if negate { value.neg() } else { value },
            radius,
            -i128::from(w),
            p,
            mode,
        )
    })
}

// For a tiny angle use sin(t) = t·sinc(t). Work with t normalized
// by 2^e and sinc near 1 to preserve significant bits for every e.
fn tiny_sine(
    f: &Nat,
    neg: bool,
    e: i128,
    w: u64,
    p: u64,
    mode: RoundingMode,
) -> Result<Option<Float>> {
    let m = shifted_magnitude(f, i128::from(w + 1) - i128::from(f.bit_len()))?;
    let norm = Int::from(m).mul(&constant(true, w)).div_2k_trunc(w);
    // Normalized angle magnitude ≤ 4, error ≤ 3 + 2·err units.
    // Scaling down to t absorbs that uncertainty plus a truncation,
    // giving < 2 units. |sinc'| ≤ 1 by its integral representation.
    let t = norm.div_2k_trunc((-e) as u64);
    let z = t.square().div_2k_trunc(w);
    let mut term = Int::ONE.mul_2k(w);
    let mut sum = term.clone();
    let mut k = 0;
    // A term costs < 3 units: prior error times z ≤ 3/4, one for
    // truncating t², one for division. Tail at first zero < 4.
    loop {
        k += 1;
        term = term
            .mul(&z)
            .div_2k_trunc(w)
            .div_trunc(&Int::from_u64((2 * k) * (2 * k + 1)));
        if term.is_zero() {
            break;
        }
        if k % 2 == 1 {
            sum = sum.sub(&term);
        } else {
            sum = sum.add(&term);
        }
    }
    let mid = norm.mul(&sum).div_2k_trunc(w);
    let radius = Int::from_u64(12 * k + 32 + 2 * constant_error(true, w));
    agree(
        if neg { mid.neg() } else { mid },
        radius,
        e - i128::from(w),
        p,
        mode,
    )
}

#[test]
fn certify_reciprocal() {
    // If P is within two units of π·S, and R=floor(2S²/P)<S,
    // |R·π·S−2S²| < P+2R < 6S. Divide by π·S > 3S.
    let p = Nat::from_limbs(&PI_SIG);
    let r = Nat::from_limbs(&RECIPROCAL);
    assert_eq!(r, Nat::one().shl(2 * CONST_BITS + 1).div_rem(&p).unwrap().0);
    assert!(p.bit_len() <= CONST_BITS + 2 && r.bit_len() <= CONST_BITS);
    // Independent binary-split arctangent evaluation with extra bits.
    let reference = compute_constant::<false>(true, CONST_BITS + 16);
    let residual = Int::from(r)
        .mul(&reference)
        .sub(&Int::ONE.mul_2k(2 * CONST_BITS + 16));
    assert!(
        residual.abs().add(&Int::from(20).mul_2k(CONST_BITS)) < Int::ONE.mul_2k(CONST_BITS + 17)
    );
}

#[cfg(all(test, feature = "std"))]
#[test]
#[ignore = "print the 2/π table from the crate's own integer π table"]
fn regenerate_reciprocal() {
    let p = Nat::from_limbs(&PI_SIG);
    let r = Nat::one().shl(2 * CONST_BITS + 1).div_rem(&p).unwrap().0;
    for row in r.as_limbs().chunks(4) {
        std::println!(
            "    0x{:016x}, 0x{:016x}, 0x{:016x}, 0x{:016x},",
            row[0],
            row[1],
            row[2],
            row[3]
        );
    }
}

// Prove the quotient by π only after handling dyadic outputs. For these
// inverse functions the rational multiples of π with dyadic coordinates
// that can be exact binary results are the axes and diagonals.
fn in_pi_units(
    p: u64,
    m: RoundingMode,
    mut angle: impl FnMut(u64, RoundingMode) -> Result<Float>,
) -> Result<Float> {
    use crate::special::bounds::{Bounds as B, certify};
    certify(p.saturating_add(48), p, m, |w| {
        let a = B::at(|d| angle(w, d))?;
        let pi = B::at(|d| Float::checked_pi(w, d))?;
        Ok(Some(a.div(&pi)?))
    })
}

fn quarters(n: i64, p: u64, m: RoundingMode) -> Float {
    Float::from_int_exp(&Int::from_i64(n), -2, p, m)
}

impl Float {
    /// Sine and cosine of πx. Returns two NaNs for a nonfinite x.
    pub fn sin_cospi(&self, p: u64, m: RoundingMode) -> (Self, Self) {
        if !self.is_finite() {
            return (Self::nan(p), Self::nan(p));
        }
        self.checked_sin_cospi(p, m)
            .expect("sin_cospi evaluation failed")
    }

    /// Correctly rounded sine and cosine in half turns. The two components
    /// share an exact quadrant reduction and series for ordinary arguments.
    pub fn checked_sin_cospi(&self, p: u64, m: RoundingMode) -> Result<(Self, Self)> {
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        let limit = p.saturating_add(EXTRA_BITS).min(MAX_BITS);
        if p > limit {
            return Err(Error::ResourceLimit);
        }
        if self.is_zero() {
            return Ok((Self::zero_signed(self.is_sign_negative(), p), iflt(1, p)));
        }
        let (q, f, negative, d) = turns(self);
        let e = i128::from(f.bit_len()) - 1 - i128::from(d);
        if f.is_zero() || e < -32 {
            return Ok((self.checked_sinpi(p, m)?, self.checked_cospi(p, m)?));
        }
        let j = halvings(p, 0, limit, false);
        refine(p + 2 * j, limit, |w| {
            let r = shifted_magnitude(&f, i128::from(w) - i128::from(d))?;
            let r = Int::from_sign_magnitude(sign_of(negative), r)
                .mul(&constant(true, w))
                .div_2k_trunc(w);
            let (s, c, radius) =
                reconstruct(r, Int::from_u64(3 + constant_error(true, w) / 2), w, j);
            let (s, c) = match q {
                0 => (s, c),
                1 => (c, s.neg()),
                2 => (s.neg(), c.neg()),
                _ => (c.neg(), s),
            };
            let Some(s) = agree(s, radius.clone(), -i128::from(w), p, m)? else {
                return Ok(None);
            };
            Ok(agree(c, radius, -i128::from(w), p, m)?.map(|c| (s, c)))
        })
    }

    /// Correctly rounded tan(πx). Half-integer poles and nonfinite inputs
    /// give [`Error::Domain`]. Integers and quarter turns reduce exactly.
    pub fn checked_tanpi(&self, p: u64, m: RoundingMode) -> Result<Self> {
        use crate::special::bounds::{Bounds as B, certify};
        use RoundingMode::{TowardNegative as Down, TowardPositive as Up};
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        if self.is_zero() {
            return self.checked_round(p, m);
        }
        let (q, f, neg, d) = turns(self);
        if f.is_zero() {
            if q % 2 == 1 {
                return Err(Error::Domain);
            }
            return Ok(Self::zero_signed(self.is_sign_negative() ^ (q == 2), p));
        }
        if f.trailing_zeros() == d - 1 {
            return Ok(iflt(if neg ^ (q % 2 == 1) { -1 } else { 1 }, p));
        }
        certify(p.saturating_add(48), p, m, |w| {
            let (sl, cl) = self.checked_sin_cospi(w, Down)?;
            let (sh, ch) = self.checked_sin_cospi(w, Up)?;
            let (mut s, mut c) = (B { lo: sl, hi: sh }, B { lo: cl, hi: ch });
            if c.hi.is_sign_negative() {
                s = s.neg();
                c = c.neg();
            }
            if c.lo.is_sign_negative() || c.lo.is_zero() {
                return Ok(None);
            }
            Ok(Some(s.div(&c)?))
        })
    }

    /// Tangent in half turns. Half-integer poles give signed infinity
    /// with the sine's sign. Nonfinite inputs give NaN.
    pub fn tanpi(&self, p: u64, m: RoundingMode) -> Self {
        if !self.is_finite() {
            return Self::nan(p);
        }
        match self.checked_tanpi(p, m) {
            Err(Error::Domain) => Self::inf_signed(turns(self).0 == 3, p),
            result => result.expect("tanpi evaluation failed"),
        }
    }

    /// Principal arcsine divided by π for finite x in [−1, 1].
    pub fn checked_asinpi(&self, p: u64, m: RoundingMode) -> Result<Self> {
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        if self.is_zero() {
            return self.checked_round(p, m);
        }
        if self.abs() == iflt(1, 1) {
            return Ok(quarters(if self.is_sign_negative() { -2 } else { 2 }, p, m));
        }
        in_pi_units(p.max(1), m, |w, d| self.checked_asin(w, d))
    }

    /// Principal arcsine divided by π. Out-of-domain inputs give NaN.
    pub fn asinpi(&self, p: u64, m: RoundingMode) -> Self {
        match self.checked_asinpi(p, m) {
            Err(Error::Domain) => Self::nan(p),
            r => r.expect("asinpi evaluation failed"),
        }
    }

    /// Principal arccosine divided by π for finite x in [−1, 1].
    pub fn checked_acospi(&self, p: u64, m: RoundingMode) -> Result<Self> {
        if !self.is_finite() {
            return Err(Error::Domain);
        }
        if self.is_zero() {
            return Ok(quarters(2, p, m));
        }
        if self.abs() == iflt(1, 1) {
            return Ok(iflt(i64::from(self.is_sign_negative()), p.max(1)));
        }
        in_pi_units(p.max(1), m, |w, d| self.checked_acos(w, d))
    }

    /// Principal arccosine divided by π. Out-of-domain inputs give NaN.
    pub fn acospi(&self, p: u64, m: RoundingMode) -> Self {
        match self.checked_acospi(p, m) {
            Err(Error::Domain) => Self::nan(p),
            r => r.expect("acospi evaluation failed"),
        }
    }

    /// Correctly rounded arctangent divided by π for finite x.
    pub fn checked_atanpi(&self, p: u64, m: RoundingMode) -> Result<Self> {
        self.checked_atan2pi(&iflt(1, 1), p, m)
    }

    /// Arctangent divided by π. Signed infinities map to ±1/2.
    pub fn atanpi(&self, p: u64, m: RoundingMode) -> Self {
        self.atan2pi(&iflt(1, 1), p, m)
    }

    /// Correctly rounded argument of (x, self) divided by π for finite
    /// coordinates. Signed zeros choose the side of the negative axis.
    pub fn checked_atan2pi(&self, x: &Self, p: u64, m: RoundingMode) -> Result<Self> {
        if !self.is_finite() || !x.is_finite() {
            return Err(Error::Domain);
        }
        self.atan2pi_inner(x, p.max(1), m)
    }

    /// Two-argument arctangent divided by π. The receiver is the ordinate.
    pub fn atan2pi(&self, x: &Self, p: u64, m: RoundingMode) -> Self {
        if self.is_nan() || x.is_nan() {
            return Self::nan(p);
        }
        self.atan2pi_inner(x, p.max(1), m)
            .expect("atan2pi evaluation failed")
    }

    fn atan2pi_inner(&self, x: &Self, p: u64, m: RoundingMode) -> Result<Self> {
        let neg = self.is_sign_negative();
        let a = if neg { -1 } else { 1 };
        let left = x.is_sign_negative();
        if self.is_zero() || (x.is_infinite() && !self.is_infinite()) {
            return Ok(if left {
                quarters(4 * a, p, m)
            } else {
                Self::zero_signed(neg, p)
            });
        }
        if x.is_zero() || (self.is_infinite() && !x.is_infinite()) {
            return Ok(quarters(2 * a, p, m));
        }
        if self.abs() == x.abs() {
            return Ok(quarters(if left { 3 * a } else { a }, p, m));
        }
        if p > MAX_BITS {
            return Err(Error::ResourceLimit);
        }
        let gap = top(self) - top(x);
        // atan(t) < t for t > 0. Near either axis the correction is
        // below half of either adjacent spacing.
        if gap > i128::from(p) + 4 {
            return perturb(&quarters(2 * a, 2, m), left, p, m);
        }
        if left && -gap > i128::from(p) + 4 {
            return perturb(&quarters(4 * a, 2, m), false, p, m);
        }
        in_pi_units(p, m, |w, d| self.checked_atan2(x, w, d))
    }
}
