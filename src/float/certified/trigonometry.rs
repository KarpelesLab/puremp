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
    checked_function!(
        checked_sinc,
        checked_sinc_with_limit,
        Sinc,
        "Correctly rounded sin(x)/x for finite x, extended by 1 at zero."
    );
    checked_function!(
        checked_sincpi,
        checked_sincpi_with_limit,
        Sincpi,
        "Correctly rounded sin(πx)/(πx) for finite x, extended by 1 at zero."
    );

    /// Returns sin(x)/x in radians with a single rounding. Either signed
    /// zero gives 1 and nonfinite inputs give NaN. See [`Self::checked_sinc`].
    pub fn sinc(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Self::nan(p);
        }
        self.checked_sinc_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("sinc evaluation failed")
    }

    /// Returns sin(πx)/(πx) with a single rounding. Either signed zero gives
    /// 1, nonzero integers give +0 and nonfinite inputs give NaN. Argument
    /// reduction precedes multiplication by π. See [`Self::checked_sincpi`].
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let half = Float::from_f64(0.5, 53, Nearest);
    /// assert_eq!(half.sincpi(53, Nearest).to_f64(), core::f64::consts::FRAC_2_PI);
    /// assert!(half.ldexp(1).sincpi(53, Nearest).is_zero());
    /// ```
    pub fn sincpi(&self, p: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Self::nan(p);
        }
        self.checked_sincpi_with_limit(p, mode, p.saturating_add(CERTIFICATION_GUARD))
            .expect("sincpi evaluation failed")
    }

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
        radians(self, p, limit, |q, r, error, w, j| {
            let (s, c, radius) = pair(q, r, error, w, j);
            let scale = -i128::from(w);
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

pub(super) fn circular(
    x: &Float,
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    radians(x, p, limit, |q, r, error, w, j| {
        if op == Function::Tan {
            let (s, c, radius) = pair(q, r, error, w, j);
            return tangent(s, c, radius, p, mode);
        }
        let sin = op != Function::Cos;
        let odd = sin == (q % 2 == 0);
        let negate = if sin { q >= 2 } else { q == 1 || q == 2 };
        let (value, radius) = component(r, error, w, j, odd);
        let value = if negate { -value } else { value };
        let (mid, radius, scale) = if op == Function::Sinc {
            divide_argument(x, None, value, radius, w)?
        } else {
            (value, radius, 0)
        };
        agree(mid, radius, scale - i128::from(w), p, mode)
    })
}

// Divide a sine enclosure by x or πx, factoring out 2^top(x).
// The true remaining divisor has magnitude ≥ 1. In units of 2^-w,
// truncating |x|/2^top(x) costs < 1. Multiplying it by π costs
// < 4 + 4·err + 1 including the initial truncation and final shift.
fn divide_argument(
    x: &Float,
    half_pi: Option<&Int>,
    mid: Int,
    radius: Int,
    w: u64,
) -> Result<(Int, Int, i128)> {
    let m = shifted_magnitude(
        x.significand().unwrap(),
        i128::from(w + 1) - i128::from(x.precision()),
    )?;
    let mut divisor = Int::from_sign_magnitude(sign_of(x.is_sign_negative()), m);
    let mut error = 1;
    if let Some(c) = half_pi {
        divisor = divisor.mul(c).div_2k_trunc(w - 1);
        error = 5 + 4 * constant_error(true, w);
    }
    // The unrounded quotient has magnitude < |q|+1, so the divisor
    // uncertainty adds at most (|q|+1)·error/2^w to the sine radius.
    // Charge one unit each for truncating the quotient and the bound.
    let q = mid.mul_2k(w).div_trunc(&divisor);
    let extra = q.abs().add_u64(1).mul_u64(error).div_2k_trunc(w);
    Ok((q, radius.add(&extra).add_u64(2), -top(x)))
}

// A single series needs fewer reconstruction steps. Reduce by about
// √p/3 powers for the simple recurrence and half the cube-root split
// for the rectangular series. Each step still costs two guard bits.
fn steps(p: u64, extra: u64, limit: u64) -> u64 {
    let split = if p < 1152 {
        p.isqrt() / 3
    } else {
        1 << ((p.ilog2() + 1) / 3 - 1)
    };
    halvings(p, extra, limit, false).min(split)
}

fn radians<T>(
    x: &Float,
    p: u64,
    limit: u64,
    mut project: impl FnMut(u64, Int, Int, u64, u64) -> Result<Option<T>>,
) -> Result<T> {
    let e = top(x);
    let extra = reduction_bits(e, limit)?;
    let j = steps(p, extra, limit);
    refine(p + extra + 2 * j, limit, |w| {
        let local = w - extra;
        let (q, r, error) = if e <= 0 {
            // |x| < 2. Below one the series accepts x directly. Otherwise
            // subtract a single signed π/2, leaving |r| < 0.58. Neither
            // case needs a quotient or a residual range check. Charge
            // one unit for truncating x and the π/2 error if used.
            let shift = i128::from(x.exponent().unwrap()) + i128::from(w);
            let a = shifted_magnitude(x.significand().unwrap(), shift)?;
            let neg = x.is_sign_negative();
            if e < 0 {
                (0, Int::from_sign_magnitude(sign_of(neg), a), Int::ONE)
            } else {
                let c = constant(true, w);
                let a = Int::from(a);
                let error = Int::from_u64(1 + constant_error(true, w));
                if neg {
                    (3, c.sub(&a), error)
                } else {
                    (1, a.sub(&c), error)
                }
            }
        } else if extra >= 128 && extra >= local / 2 && w <= CONST_BITS {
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
        project(q, r, error, local, j)
    })
}

fn pair(q: u64, r: Int, error: Int, w: u64, j: u64) -> (Int, Int, Int) {
    let (s, c, radius) = if use_component(w, j) {
        // The true residual has |x| ≤ 1, so cos(x) ≥ 1/2 and
        // |sin(x)| ≤ sin(1) ≤ 1−1/6+1/120 < 7/8. Clamping cannot
        // increase the sine error. On [0,7/8], |d√(1−t²)/dt| < 2.
        // Form S²−s² exactly before taking the integer square root,
        // which loses less than one more unit.
        let (s, radius) = component(r, error, w, j, true);
        let sign = sign_of(s.is_negative());
        let s = s.into_magnitude().min(Nat::from_u64(7).shl(w - 3));
        let mut square = Nat::one().shl(2 * w);
        square.sub_assign_limbs(s.square().as_limbs());
        (
            Int::from_sign_magnitude(sign, s),
            Int::from(square.isqrt()),
            radius.mul_2k(1).add_u64(1),
        )
    } else {
        reconstruct(r, error, w, j)
    };
    let (s, c) = match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (s, c, radius)
}

// Keep the register-only series for short inputs and paired doubling
// when the triple-angle divisor 3^j would exceed one word.
fn use_component(w: u64, j: u64) -> bool {
    w > 126 && j <= 40
}

fn component(r: Int, error: Int, w: u64, j: u64, sine: bool) -> (Int, Int) {
    if !use_component(w, j) {
        let (s, c, radius) = reconstruct(r, error, w, j);
        return (if sine { s } else { c }, radius);
    }
    // Divide by 3^j for the triple-angle sine, 2^j for double-angle
    // cosine. Both divisors fit in a word.
    let sign = sign_of(sine && r.is_negative());
    let mut term = r.into_magnitude();
    if j != 0 {
        if sine {
            term = term.divmod_small(3u64.pow(j as u32)).0;
        } else {
            term.shr_assign_bits(j);
        }
    }
    let mut z = term.square();
    z.shr_assign_bits(w);
    let unit = if sine { Nat::zero() } else { Nat::one().shl(w) };
    let mut scratch = crate::ArithmeticScratch::new();
    let mut product = Nat::zero();
    let (mut sum, tail) = if w >= 1152 && z.bit_len() < w {
        // z ≤ 1/2. Rounding the squared argument down costs ≤ 4
        // units because Σ k·z^(k−1) ≤ 4. The final multiplication
        // by the argument for sine costs one more unit.
        let (powers, error) = block_powers(z, w);
        if sine {
            let sinc = factorial_blocks(&powers, w, true, |k| (2 * k) * (2 * k + 1));
            scratch.mul_shr_into(&mut product, &sinc, &term, w);
            (core::mem::take(&mut product), error + 5)
        } else {
            (
                factorial_blocks(&powers, w, true, |k| (2 * k - 1) * (2 * k)),
                error + 4,
            )
        }
    } else {
        if !sine {
            term = unit.clone();
        }
        trig_series(&mut term, z, w, sine, &mut scratch, &mut product)
    };

    // The reduced angle has magnitude ≤1. Before each reconstruction,
    // |sin| ≤ 1/3 or cos ≥ 1−(1/2)²/2. Clamp to [0,1/2] or [3/4,1]
    // to keep arithmetic unsigned. On these intervals 3s−4s³ and
    // 2c²−1 are 4-Lipschitz and each step truncates by <2 units.
    // One extra initial unit covers all such truncations geometrically.
    // Two cover rounding of the scaled input and its error bound.
    let radius = error.div_2k_trunc(j).add_u64(tail + 3).mul_2k(2 * j);
    if j != 0 && sine {
        for _ in 0..j {
            if sum.bit_len() >= w {
                sum = Nat::one().shl(w - 1);
            }
            scratch.mul_shr_into(&mut product, &sum, &sum, w - 2);
            scratch.mul_shr_into(&mut term, &sum, &product, w);
            sum.mul_assign_u64(3);
            sum.sub_assign_limbs(term.as_limbs());
        }
    } else if j != 0 {
        let low = Nat::from_u64(3).shl(w - 2);
        for _ in 0..j {
            let cos = (&sum).clamp(&low, &unit);
            scratch.mul_shr_into(&mut product, cos, cos, w - 1);
            product.sub_assign_limbs(unit.as_limbs());
            core::mem::swap(&mut sum, &mut product);
        }
    }
    (Int::from_sign_magnitude(sign, sum), radius)
}

// For S=2^w and z=floor(S·u²), start with exact S·u for sin,
// S for cos and S for sinc (using sine's odd factorials). Each
// recurrence loses <1 unit to truncation (the two floors compose).
// Error in the previous term, flooring z and shortening z all get
// divided by k(k−1). Thus at k=2 the error is <1+1/2 and subsequently
// <1+(2+1+1)/6. At the first zero, the alternating tail is bounded by
// that first omitted term. The total error is at most k units.
fn trig_series(
    term: &mut Nat,
    mut z: Nat,
    w: u64,
    odd: bool,
    scratch: &mut crate::ArithmeticScratch,
    product: &mut Nat,
) -> (Nat, u64) {
    let mut k = u64::from(odd);
    let mut sum = term.clone();
    let mut shift = w;
    loop {
        // Drop whole limbs of z as terms shrink (none for k=2).
        // All dropped bits together cost <1 unit before division,
        // since term < 2^shift once we start shortening z.
        let drop = shift.saturating_sub(term.bit_len()) & !63;
        if drop != 0 {
            z.shr_assign_bits(drop);
            shift -= drop;
        }
        scratch.mul_shr_into(product, term, &z, shift);
        k += 2;
        term.assign_div_word(product, k * (k - 1));
        if term.is_zero() {
            return (sum, k);
        }
        if k & 2 == 0 {
            sum.add_assign_limbs(term.as_limbs());
        } else {
            sum.sub_assign_limbs(term.as_limbs());
        }
    }
}

// Both derivatives are bounded by 1. Before each doubling the true
// argument is in [0,1/2] in magnitude, so |sin|≤1/2 and 0≤cos≤1.
// Clamping to these bounds cannot increase error. The maps 2sc and
// 1−2s² are 4-Lipschitz in the max norm. Charge one extra unit before
// doubling for all truncations.
fn reconstruct(r: Int, error: Int, w: u64, j: u64) -> (Int, Int, Int) {
    if j == 0 {
        let (c, s, tail) = series(&r, w, false);
        return (s, c, error.add_u64(tail + 1));
    }
    let (c, s, tail) = series(&r.div_2k_trunc(j), w, false);
    let radius = error.div_2k_trunc(j).add_u64(tail + 3).mul_2k(2 * j);
    let sign = sign_of(r.is_negative());
    let (mut s, mut c) = (s.into_magnitude(), c.into_magnitude());
    let half = Nat::one().shl(w - 1);
    let unit = half.shl(1);
    let mut scratch = crate::ArithmeticScratch::new();
    let mut twice_s = Nat::zero();
    let mut twice_c = Nat::zero();
    for _ in 0..j {
        let sin = (&s).min(&half);
        let cos = (&c).min(&unit);
        scratch.mul_shr_into(&mut twice_s, sin, cos, w - 1);
        scratch.mul_shr_into(&mut twice_c, sin, sin, w - 1);
        twice_c.rsub_assign_limbs(unit.as_limbs());
        core::mem::swap(&mut s, &mut twice_s);
        core::mem::swap(&mut c, &mut twice_c);
    }
    (Int::from_sign_magnitude(sign, s), Int::from(c), radius)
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
    op: Function,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    let (q, f, negative, d) = turns(x);
    let sin = op != Function::Cospi;
    let sinc = op == Function::Sincpi;
    let odd = sin == (q % 2 == 0);
    let negate = if sin { q >= 2 } else { q == 1 || q == 2 };
    let unit = || iflt(if negate { -1 } else { 1 }, 1);
    if f.is_zero() && (!sinc || odd) {
        return Ok(if odd {
            Float::zero_signed(op == Function::Sinpi && x.is_sign_negative(), p)
        } else {
            unit().round(p, mode)
        });
    }
    let e = i128::from(f.bit_len()) - 1 - i128::from(d);
    if !sinc && !odd && 2 * (e + 2) < -i128::from(p) {
        return perturb(&unit(), false, p, mode);
    }
    if sinc && odd && e < -2 && top(x) >= -1 {
        // Near a nonzero integer n, put δ=x−n. Then |δ/x|=F/M
        // with 0<F<M and M odd of m bits, since δ and x have the
        // same binary valuation. This ratio is never dyadic. For
        // E=floor(log₂(F/M))<0 every p-bit breakpoint (including
        // midpoints) in [2^E,2^(E+1)] is a multiple of 2^(E−p).
        // Clearing M gives relative separation >2^(−m−p−1).
        // If 1−sinc(πδ)<(πδ)²/6<2^(2e+1) is smaller, the rounded
        // ratio is unchanged even thousands of bits from the root.
        let m = x.precision() - x.significand().unwrap().trailing_zeros();
        if 2 * e + 2 <= -i128::from(m) - i128::from(p) {
            let bits = f.bit_len();
            let n = Int::from_sign_magnitude(sign_of(negative ^ negate), f);
            let delta = Float::from_int_exp(&n, x.exponent().unwrap(), bits, RoundingMode::Nearest);
            return delta.checked_div(x, p, mode);
        }
    }
    let j = steps(p, 0, limit);
    refine(p + 2 * j, limit, |w| {
        let c = constant(true, w);
        let (value, radius, exp) = if f.is_zero() {
            (Int::ONE.mul_2k(w), Int::ZERO, 0)
        } else if odd && e < -32 {
            let (mid, radius) = tiny_sine(&f, negative, e, w, &c)?;
            (mid, radius, e)
        } else {
            let mag = shifted_magnitude(&f, i128::from(w) - i128::from(d))?;
            // Truncate the dyadic residual, multiply by π/2, truncate
            // again. Error < 2 + err/2 + 1. Magnitude is below one.
            let r = Int::from_sign_magnitude(sign_of(negative), mag)
                .mul(&c)
                .div_2k_trunc(w);
            let error = Int::from_u64(3 + constant_error(true, w) / 2);
            let (value, radius) = component(r, error, w, j, odd);
            (value, radius, 0)
        };
        let value = if negate { -value } else { value };
        let (mid, radius, scale) = if sinc {
            divide_argument(x, Some(&c), value, radius, w)?
        } else {
            (value, radius, 0)
        };
        agree(mid, radius, exp + scale - i128::from(w), p, mode)
    })
}

// For a tiny angle use sin(t) = t·sinc(t). Work with t normalized
// by 2^e and sinc near 1 to preserve significant bits for every e.
fn tiny_sine(f: &Nat, neg: bool, e: i128, w: u64, half_pi: &Int) -> Result<(Int, Int)> {
    let m = shifted_magnitude(f, i128::from(w + 1) - i128::from(f.bit_len()))?;
    let norm = Int::from(m).mul(half_pi).div_2k_trunc(w);
    // Normalized angle magnitude ≤ 4, error ≤ 3 + 2·err units.
    // Scaling down to t absorbs that uncertainty plus a truncation,
    // giving < 2 units. |sinc'| ≤ 1 by its integral representation.
    let t = norm.div_2k_trunc((-e) as u64);
    let (sum, error) = sinc_series(&t, w);
    let mid = norm.mul(&sum).div_2k_trunc(w);
    let radius = Int::from_u64(4 * error + 16 + 2 * constant_error(true, w));
    Ok((if neg { -mid } else { mid }, radius))
}

pub(super) fn small_sinc(
    x: &Float,
    pi: bool,
    p: u64,
    mode: RoundingMode,
    limit: u64,
) -> Result<Float> {
    // |t| < 2^k ≤ 1/2. If the correction is below the midpoint
    // immediately preceding one, only its strictly negative sign matters.
    let k = top(x) + if pi { 3 } else { 1 };
    if 2 * k <= -i128::from(p) {
        // 0 < 1−sinc(t) < t²/6 < 2^(−p−1).
        return perturb(&iflt(1, 1), false, p, mode);
    }
    refine(p, limit, |w| {
        let shift = i128::from(x.exponent().unwrap()) + i128::from(w);
        let mut t = Int::from(shifted_magnitude(x.significand().unwrap(), shift)?);
        let mut error = 1;
        if pi {
            // |x| < 1/8. Truncating x costs <4 units after multiplying
            // by π. Add one for the product and the π/2 table error.
            t = t.mul(&constant(true, w)).div_2k_trunc(w - 1);
            error = 5 + constant_error(true, w);
        }
        // sinc(t) = ∫₀¹ cos(ut) du so |sinc'| ≤ 1.
        let (sum, tail) = sinc_series(&t, w);
        agree(sum, Int::from_u64(tail + error), -i128::from(w), p, mode)
    })
}

// Evaluate 1−t²/3!+t⁴/5!−… for |t| ≤ 1/2 in units of 2^-w.
fn sinc_series(t: &Int, w: u64) -> (Int, u64) {
    if w <= 126 {
        // The same odd-factorial recurrence as trig_series, without
        // shortening z. All terms and partial sums fit in a register.
        let t = t.to_i128().unwrap().unsigned_abs();
        let z = product_shift(t, t, w);
        let mut term = 1u128 << w;
        let mut sum = term;
        let mut k = 1;
        loop {
            k += 2;
            term = product_shift(term, z, w) / u128::from(k * (k - 1));
            if term == 0 {
                return (Int::from_u128(sum), k);
            }
            if k & 2 == 0 {
                sum += term;
            } else {
                sum -= term;
            }
        }
    }
    let mut z = t.magnitude_ref().square();
    z.shr_assign_bits(w);
    if w >= 1152 && !z.is_zero() {
        // Squaring and truncating costs ≤ 4 units as in component().
        let (powers, error) = block_powers(z, w);
        let sum = factorial_blocks(&powers, w, true, |k| (2 * k) * (2 * k + 1));
        return (Int::from(sum), error + 4);
    }
    let (sum, k) = trig_series(
        &mut Nat::one().shl(w),
        z,
        w,
        true,
        &mut crate::ArithmeticScratch::new(),
        &mut Nat::zero(),
    );
    (Int::from(sum), k)
}

#[test]
fn single_and_joint_agree_across_series_boundaries() {
    use RoundingMode::*;
    // At p=103 a 24-bit guard first needs a multi-limb series. Steps
    // begin at 192, then the working precision reaches 1152 at p=1106.
    for p in [
        102, 103, 191, 192, 256, 512, 1024, 1105, 1106, 1152, 2048, 4096,
    ] {
        let near_axis = Float::pi(p + 8, Nearest).scale_pow2(-1);
        for x in [
            Float::from_f64(0.75, p, Nearest),
            Float::from_f64(-1.0, p, Nearest).next_up(),
            Float::from_f64(-1.125, p, Nearest),
            Float::from_f64(3.25, p, Nearest),
            Float::from_f64(-2.125, p, Nearest).scale_pow2(513),
            near_axis,
        ] {
            for mode in [
                Nearest,
                TowardNegative,
                TowardPositive,
                TowardZero,
                AwayFromZero,
            ] {
                assert_eq!(x.sin_cos(p, mode), (x.sin(p, mode), x.cos(p, mode)));
                assert_eq!(x.sin_cospi(p, mode), (x.sinpi(p, mode), x.cospi(p, mode)));
            }
        }
    }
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
        let j = steps(p, 0, limit);
        refine(p + 2 * j, limit, |w| {
            let r = shifted_magnitude(&f, i128::from(w) - i128::from(d))?;
            let r = Int::from_sign_magnitude(sign_of(negative), r)
                .mul(&constant(true, w))
                .div_2k_trunc(w);
            let (s, c, radius) = pair(q, r, Int::from_u64(3 + constant_error(true, w) / 2), w, j);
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
