//! Arithmetic kernels with wide intermediate exponents. Both operations
//! round only once and never allocate in proportion to an exponent gap.

use super::{Float, Repr, RoundingMode, shifted_magnitude, sqrt_word};
#[cfg(feature = "complex")]
use crate::Int;
use crate::{Error, Nat, Result};
use alloc::borrow::Cow;
use core::cmp::Ordering;

type Rounded = Result<(Float, Ordering)>;

/// Round a normalized p-bit word, allowing the increment to carry out of
/// bit 63. The caller only needs to supply the guard and sticky bits.
#[inline(always)]
pub(super) fn finish_word(
    neg: bool,
    word: u64,
    exp: i128,
    p: u64,
    mode: RoundingMode,
    (guard, sticky): (bool, bool),
) -> Rounded {
    debug_assert!((1..=64).contains(&p) && word.ilog2() as u64 + 1 == p);
    let up = crate::binary::increment(mode, neg, word & 1 != 0, guard, sticky);
    let rounded = u128::from(word) + u128::from(up);
    let carry = rounded >> p;
    let repr = Repr::Normal {
        neg,
        sig: Nat::from_u64((rounded >> carry) as u64),
        exp: i64::try_from(exp + carry as i128).map_err(|_| Error::Overflow)?,
    };
    let direction = if !(guard || sticky) {
        Ordering::Equal
    } else if up != neg {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    Ok((Float { repr, precision: p }, direction))
}

/// One exact nonzero 128-bit sum or product rounded to at most 64 bits.
#[inline(always)]
pub(super) fn round_wide(neg: bool, value: u128, exp: i128, p: u64, mode: RoundingMode) -> Rounded {
    debug_assert!(value != 0 && (1..=64).contains(&p));
    let bits = 128 - u64::from(value.leading_zeros());
    let (word, discarded) = if bits > p {
        let drop = bits - p;
        let half = 1u128 << (drop - 1);
        (
            (value >> drop) as u64,
            (value & half != 0, value & (half - 1) != 0),
        )
    } else {
        ((value << (p - bits)) as u64, (false, false))
    };
    finish_word(
        neg,
        word,
        exp + i128::from(bits) - i128::from(p),
        p,
        mode,
        discarded,
    )
}

// Exact product split at the rounding point. Each cross term with
// carry fits in u128 because (2^64−1)² + (2^64−1) < 2^128.
#[inline]
pub(super) fn mul_pair(a: u128, b: u128) -> (u128, u32, u128) {
    // A normalized 128×128 product has 255 or 256 bits.
    let (al, ah) = (u128::from(a as u64), a >> 64);
    let (bl, bh) = (u128::from(b as u64), b >> 64);
    let lo = al * bl;
    let x = ah * bl + (lo >> 64);
    let y = al * bh + u128::from(x as u64);
    let hi = ah * bh + (x >> 64) + (y >> 64);
    let low = (y << 64) | u128::from(lo as u64);
    let shift = hi.leading_zeros();
    let (sig, tail) = if shift == 0 {
        (hi, low)
    } else {
        ((hi << 1) | (low >> 127), low << 1)
    };
    (sig, shift, tail)
}

// A product of normalized p-bit significands has 2p or 2p - 1 bits.
// Read its rounding bits in place and copy just the p retained bits.
// The right shift is p or p - 1, so it starts in limb N - 1 or N.
#[inline]
fn short_product<const N: usize, const REUSE: bool>(
    a: &Nat,
    b: &Nat,
    p: u64,
    storage: &mut Nat,
) -> (Nat, u64, (bool, bool)) {
    let mut parts = [[0; N]; 2];
    let wide = parts.as_flattened_mut();
    crate::nat::mul_fixed::<N>(a.as_limbs(), b.as_limbs(), wide);
    let top = 2 * p - 1;
    let shift = p - 1 + ((wide[(top / 64) as usize] >> (top % 64)) & 1);
    let bits = crate::binary::discarded(wide, shift);
    if shift == 64 * N as u64 {
        return (
            Nat::fixed_significand::<REUSE>(storage, &wide[N..]),
            shift,
            bits,
        );
    }
    let mut out = [0; N];
    for (i, word) in out.iter_mut().enumerate() {
        let lo = wide[i + N - 1];
        let hi = wide[i + N];
        *word = ((u128::from(hi) << 64 | u128::from(lo)) >> (shift % 64)) as u64;
    }
    (Nat::fixed_significand::<REUSE>(storage, &out), shift, bits)
}

// Keep this dispatch separate from the one-word and fixed-width paths.
// Each product uses a fixed-size stack buffer.
#[inline(never)]
fn short_width<const REUSE: bool>(
    a: &Nat,
    b: &Nat,
    p: u64,
    storage: &mut Nat,
) -> (Nat, u64, (bool, bool)) {
    match p {
        65..=128 => short_product::<2, REUSE>(a, b, p, storage),
        129..=192 => short_product::<3, REUSE>(a, b, p, storage),
        193..=256 => short_product::<4, REUSE>(a, b, p, storage),
        257..=320 => short_product::<5, REUSE>(a, b, p, storage),
        321..=384 => short_product::<6, REUSE>(a, b, p, storage),
        385..=448 => short_product::<7, REUSE>(a, b, p, storage),
        449..=512 => short_product::<8, REUSE>(a, b, p, storage),
        _ => unreachable!(),
    }
}

// Normalized products for operands and output of the same precision.
// Both scalar and scratch callers round the same limbs and tail bits.
// A truncated product too close to a breakpoint falls back to more work.
#[inline(always)]
pub(super) fn fixed_product<const REUSE: bool>(
    a: &Nat,
    b: &Nat,
    p: u64,
    storage: &mut Nat,
) -> Option<(Nat, u64, (bool, bool))> {
    Some(match p {
        1..=64 => {
            // The normalizing shift is at most p, so only the low
            // word can contain discarded bits.
            let product = u128::from(a.as_limbs()[0]) * u128::from(b.as_limbs()[0]);
            let shift = 128 - u64::from(product.leading_zeros()) - p;
            let bits = crate::binary::discarded(&[product as u64], shift);
            (
                Nat::fixed_significand::<REUSE>(storage, &[(product >> shift) as u64]),
                shift,
                bits,
            )
        }
        128 => {
            let (sig, shift, tail) = mul_pair(a.to_u128().unwrap(), b.to_u128().unwrap());
            (
                Nat::fixed_significand::<REUSE>(storage, &[sig as u64, (sig >> 64) as u64]),
                128 - u64::from(shift),
                (tail >> 127 != 0, tail << 1 != 0),
            )
        }
        256 => Nat::mul_four::<REUSE>(
            a.as_limbs().try_into().unwrap(),
            b.as_limbs().try_into().unwrap(),
            storage,
        ),
        1024 => Nat::high_sixteen::<REUSE>(
            a.as_limbs().try_into().unwrap(),
            b.as_limbs().try_into().unwrap(),
            storage,
        )?,
        65..=512 => short_width::<REUSE>(a, b, p, storage),
        _ => return None,
    })
}

/// Both significands and the rounded quotient fit in one limb. Left-align
/// the operands so their ratio is in (1/2, 2). The scaled dividend then
/// needs at most 128 bits even when the requested precision is 64.
#[inline]
pub(super) fn div_word(
    neg: bool,
    a: u64,
    b: u64,
    exp: i128,
    p: u64,
    mode: RoundingMode,
) -> Rounded {
    let (az, bz) = (a.leading_zeros(), b.leading_zeros());
    let (a, b) = (a << az, b << bz);
    let shift = p - u64::from(a >= b);
    let numerator = u128::from(a) << shift;
    let q = numerator / u128::from(b);
    let r = (numerator - q * u128::from(b)) as u64;
    // Compare r to b/2 without overflowing 2*r. Only equality is a tie.
    let guard = r >= b - r;
    let sticky = r != 0 && r != b - r;
    let scale = exp + i128::from(bz) - i128::from(az) - i128::from(shift);
    finish_word(neg, q as u64, scale, p, mode, (guard, sticky))
}

#[inline]
pub(super) fn sqrt_aligned<const REUSE: bool>(
    sig: &Nat,
    exp: i128,
    p: u64,
    mode: RoundingMode,
    storage: &mut Nat,
) -> Option<Rounded> {
    // Align to whole limbs so the integer root needs no normalization.
    // Its remainder resolves rounding without another full square.
    if p <= crate::nat::SQRT_SLICE_LIMBS as u64 * 64 {
        let mut width = p.next_multiple_of(64);
        let bits = i128::from(sig.bit_len());
        let mut shift = 2 * i128::from(width) - ((exp + bits) & 1) - bits;
        // A radicand just beyond twice the output width can still use
        // the slice kernel. One more root limb keeps the exact tail and
        // avoids squaring the whole root to distinguish a tie.
        if shift < 0 && width < crate::nat::SQRT_SLICE_LIMBS as u64 * 64 {
            width += 64;
            shift += 128;
        }
        if shift >= 0 {
            let (mut root, above, inexact) = crate::nat::sqrt_aligned::<REUSE>(
                sig,
                shift as u64,
                (width / 64) as usize,
                storage,
            );
            let drop = width - p;
            let (guard, sticky) = if drop == 0 {
                // (s + 1/2)^2 = s^2 + s + 1/4. The radicand is an integer,
                // so a remainder greater than s rounds up with no ties.
                (above, inexact)
            } else {
                let (guard, lower) = crate::binary::discarded(root.as_limbs(), drop);
                root.shr_assign_bits(drop);
                (guard, lower || inexact)
            };
            let scale = (exp - shift) / 2 + i128::from(drop);
            return Some(Float::finish_limbs(
                false,
                root,
                scale,
                p,
                mode,
                (guard, sticky),
            ));
        }
    }
    None
}

pub(super) fn sqrt_scaled(sig: &Nat, exp: i128, p: u64, mode: RoundingMode) -> Rounded {
    if p <= 63 {
        return sqrt_word(sig, exp, p, mode);
    }
    if p == 64 && sig.bit_len() <= 127 {
        // Scale to 127 or 128 bits. For a root s, the rounding midpoint
        // is reached only above the integer s²+s, and no tie is possible.
        let bits = i128::from(sig.bit_len());
        let shift = 128 - ((exp + bits) & 1) - bits;
        let radicand = sig.to_u128().unwrap() << shift;
        let t = crate::nat::isqrt_u128(radicand);
        let rem = radicand - t * t;
        return finish_word(
            false,
            t as u64,
            (exp - shift) / 2,
            p,
            mode,
            (rem > t, rem != 0),
        );
    }
    if let Some(answer) = sqrt_aligned::<false>(sig, exp, p, mode, &mut Nat::zero()) {
        return answer;
    }
    // Leave an even exponent and at least two extra root bits.
    // Truncating the radicand preserves the integer square root.
    // Any discarded tail makes an otherwise exact square inexact.
    let shift = 2 * (i128::from(p) + 2) - i128::from(sig.bit_len());
    let shift = shift + ((exp - shift) & 1);
    let radicand = shifted_magnitude(sig, shift)?;
    let mut m = radicand.isqrt();
    if m.is_even()
        && ((shift < 0 && sig.trailing_zeros() < (-shift) as u64) || m.square() != radicand)
    {
        m.add_assign_u64(1);
    }
    Float::round_sig(false, Cow::Owned(m), (exp - shift) / 2, p, mode)
}

// Keep the exact sum unless the smaller operand lies entirely below
// *both* the larger operand and the common grid of rounding breakpoints.
// Then half a grid step has exactly the same effect on ties and direction.
// For p-bit rounding this grid includes midpoints in the finer binade
// immediately below a power of two. For sqrt, square the breakpoints:
// if the sum has leading exponent E then their least possible binary
// place is 2·(floor(E/2)−p) ≥ E−2p−1. Passing twice p suffices.
pub(super) fn sum_into(
    value: &mut Nat,
    a: (bool, &Nat, i128),
    b: (bool, &Nat, i128),
    bits: i128,
    mode: RoundingMode,
) -> Result<(bool, i128)> {
    let ((na, a, ea), (nb, b, eb)) = if a.2 >= b.2 { (a, b) } else { (b, a) };
    let top = ea + i128::from(a.bit_len()) - 1;
    let grid = ea.min(top - bits - 1);
    if eb + i128::from(b.bit_len()) <= grid {
        let low = grid - 1;
        value.assign_shifted(a, ea - low)?;
        if na == nb {
            value.add_assign_u64(1);
        } else {
            value.sub_assign_u64_unchecked(1);
        }
        return Ok((na, low));
    }
    value.assign_shifted(a, ea - eb)?;
    let neg = if na == nb {
        value.add_assign_limbs(b.as_limbs());
        na
    } else if &*value < b {
        value.rsub_assign_limbs(b.as_limbs());
        nb
    } else {
        value.sub_assign_limbs(b.as_limbs());
        if value.is_zero() {
            mode == RoundingMode::TowardNegative
        } else {
            na
        }
    };
    Ok((neg, eb))
}

// Squaring a p-bit rounding boundary needs at most 2(p+1)
// significant bits. The quotient's guard and sticky bits therefore
// preserve its side of every squared boundary, including exact ties.
fn sqrt_ratio(a: &Nat, ea: i64, b: &Nat, eb: i64, p: u64, mode: RoundingMode) -> Rounded {
    let p = p.max(1);
    if b.trailing_zeros() == b.bit_len() - 1 {
        let exp = i128::from(ea) - i128::from(eb) - i128::from(b.bit_len() - 1);
        return sqrt_scaled(a, exp, p, mode);
    }
    let bits = p
        .checked_add(1)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Error::Overflow)?;
    let (q, exp) = super::quotient_sig(a, ea, b, eb, bits)?;
    sqrt_scaled(&q, exp, p, mode)
}

impl Float {
    /// Correctly rounded square root of the exact quotient `self / rhs`.
    /// The quotient's exponent may exceed the range of [`Float`].
    /// Returns [`Error::DivisionByZero`] for a zero divisor, [`Error::Domain`]
    /// for nonfinite inputs or a negative nonzero quotient, and
    /// [`Error::Overflow`] for an unrepresentable result exponent.
    /// A zero result keeps the sign of the quotient.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 80, Nearest);
    /// assert_eq!(f(9.).checked_sqrt_ratio(&f(4.), 53, Nearest)?, f(1.5));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_sqrt_ratio(&self, rhs: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        if !self.is_finite() || !rhs.is_finite() {
            return Err(Error::Domain);
        }
        if rhs.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let negative = self.is_sign_negative() ^ rhs.is_sign_negative();
        if self.is_zero() {
            return Ok(Self::zero_signed(negative, p));
        }
        if negative {
            return Err(Error::Domain);
        }
        let (
            Repr::Normal {
                sig: a, exp: ea, ..
            },
            Repr::Normal {
                sig: b, exp: eb, ..
            },
        ) = (&self.repr, &rhs.repr)
        else {
            unreachable!()
        };
        sqrt_ratio(a, *ea, b, *eb, p, mode).map(|r| r.0)
    }

    /// Correctly rounded square root of an exact rational number.
    /// Returns [`Error::Domain`] for negative inputs.
    pub fn checked_sqrt_rational(x: &crate::Rational, p: u64, mode: RoundingMode) -> Result<Self> {
        if x.numerator().is_negative() {
            return Err(Error::Domain);
        }
        if x.numerator().is_zero() {
            return Ok(Self::zero(p));
        }
        sqrt_ratio(
            &x.numerator().magnitude_ref(),
            0,
            &x.denominator().magnitude_ref(),
            0,
            p,
            mode,
        )
        .map(|r| r.0)
    }

    /// Nonzero integer ratio times a power of two. The scale changes
    /// only the final exponent, including after a rounding carry.
    #[cfg(feature = "complex")]
    pub(crate) fn scaled_ratio(
        n: Int,
        d: Int,
        shift: i128,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        let exact = |x: Int| {
            debug_assert!(!x.is_zero());
            let neg = x.is_negative();
            let sig = x.into_magnitude();
            Self {
                precision: sig.bit_len(),
                repr: Repr::Normal { neg, sig, exp: 0 },
            }
        };
        let mut q = exact(n).checked_div(&exact(d), p, mode)?;
        let Repr::Normal { exp, .. } = &mut q.repr else {
            unreachable!()
        };
        *exp = i64::try_from(i128::from(*exp) + shift).map_err(|_| Error::Overflow)?;
        Ok(q)
    }

    /// Returns `self * multiplier + addend` with one final rounding.
    /// The exact product can exceed the representable exponent range.
    /// An invalid product or a sum of opposite infinities gives NaN.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let x = Float::from_f64(1.25, 3, Nearest);
    /// let c = Float::from_f64(-1.5, 3, Nearest);
    /// assert!(x.mul(&x, 3, Nearest).add(&c, 3, Nearest).is_zero());
    /// assert_eq!(x.fma(&x, &c, 3, Nearest).to_f64(), 0.0625);
    /// ```
    pub fn fma(
        &self,
        multiplier: &Float,
        addend: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> Float {
        self.fma_ternary(multiplier, addend, precision, mode).0
    }

    /// Like [`Float::fma`], also comparing the rounded answer to the exact sum.
    pub fn fma_ternary(
        &self,
        multiplier: &Float,
        addend: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        self.try_fma(multiplier, addend, precision.max(1), mode)
            .expect("Float exponent out of range")
    }

    /// Fused multiply-add for finite inputs. Returns [`Error::Domain`] for
    /// NaN or infinity and [`Error::Overflow`] if the rounded exponent is
    /// outside the representable range.
    pub fn checked_fma(
        &self,
        multiplier: &Float,
        addend: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        if !self.is_finite() || !multiplier.is_finite() || !addend.is_finite() {
            return Err(Error::Domain);
        }
        self.try_fma(multiplier, addend, precision.max(1), mode)
            .map(|v| v.0)
    }

    pub(super) fn try_fma(&self, b: &Float, c: &Float, p: u64, mode: RoundingMode) -> Rounded {
        let (
            Repr::Normal {
                neg: na,
                sig: sa,
                exp: ea,
            },
            Repr::Normal {
                neg: nb,
                sig: sb,
                exp: eb,
            },
        ) = (&self.repr, &b.repr)
        else {
            // A zero product is exact, irrespective of the target precision.
            if self.is_finite()
                && b.is_finite()
                && let Repr::Normal { neg, sig, exp } = &c.repr
            {
                return Self::round_sig(*neg, Cow::Borrowed(sig), i128::from(*exp), p, mode);
            }
            return Ok(self.mul(b, p, mode).add_ternary(c, p, mode));
        };
        let Repr::Normal {
            neg: nc,
            sig: sc,
            exp: ec,
        } = &c.repr
        else {
            return if c.is_zero() {
                self.try_mul_ternary(b, p, mode)
            } else {
                Ok(c.round_ternary(p, mode))
            };
        };
        let product = sa.mul(sb);
        // At comparable scales the aligned sum needs at most one
        // carry limb beyond the product.
        let mut value = Nat::from_limbs_with_capacity(&[], product.as_limbs().len() + 1);
        let (neg, exp) = sum_into(
            &mut value,
            (*na ^ *nb, &product, i128::from(*ea) + i128::from(*eb)),
            (*nc, sc, i128::from(*ec)),
            i128::from(p),
            mode,
        )?;
        Self::round_sig(neg, Cow::Owned(value), exp, p, mode)
    }

    /// Correctly rounded `sqrt(self² + other²)`. Infinity takes precedence
    /// over NaN, and two signed zeros yield positive zero.
    pub fn hypot(&self, other: &Float, precision: u64, mode: RoundingMode) -> Float {
        self.hypot_ternary(other, precision, mode).0
    }

    /// Like [`Float::hypot`], also comparing the rounded value to the exact norm.
    pub fn hypot_ternary(
        &self,
        other: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        self.try_hypot(other, precision.max(1), mode)
            .expect("Float exponent out of range")
    }

    /// Euclidean norm of two finite inputs. Returns [`Error::Domain`] for NaN
    /// or infinity, [`Error::Overflow`] for an unrepresentable result exponent.
    pub fn checked_hypot(
        &self,
        other: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        if !self.is_finite() || !other.is_finite() {
            return Err(Error::Domain);
        }
        self.try_hypot(other, precision.max(1), mode).map(|v| v.0)
    }

    pub(super) fn try_hypot(&self, other: &Float, p: u64, mode: RoundingMode) -> Rounded {
        use Repr::*;
        match (&self.repr, &other.repr) {
            (Inf(_), _) | (_, Inf(_)) => Ok((Self::infinity(p), Ordering::Equal)),
            (NaN, _) | (_, NaN) => Ok((Self::nan(p), Ordering::Equal)),
            (Zero(_), Zero(_)) => Ok((Self::zero(p), Ordering::Equal)),
            (Normal { sig, exp, .. }, Zero(_)) | (Zero(_), Normal { sig, exp, .. }) => {
                Self::round_sig(false, Cow::Borrowed(sig), i128::from(*exp), p, mode)
            }
            (
                Normal {
                    sig: a, exp: ea, ..
                },
                Normal {
                    sig: b, exp: eb, ..
                },
            ) => {
                if ea == eb {
                    // Same scale, so one square can hold the exact sum.
                    let mut value = a.square();
                    value.add_assign_limbs(b.square().as_limbs());
                    return sqrt_scaled(&value, 2 * i128::from(*ea), p, mode);
                }
                let mut value = Nat::zero();
                let (_, exp) = sum_into(
                    &mut value,
                    (false, &a.square(), 2 * i128::from(*ea)),
                    (false, &b.square(), 2 * i128::from(*eb)),
                    2 * i128::from(p),
                    mode,
                )?;
                sqrt_scaled(&value, exp, p, mode)
            }
        }
    }

    /// Least representable value strictly greater than `self` at the same
    /// precision. Both zeros step to the smallest positive normal. NaN and
    /// positive infinity are unchanged.
    pub fn next_up(&self) -> Float {
        self.adjacent(true)
    }

    /// Greatest representable value strictly less than `self` at the same
    /// precision. Both zeros step to the smallest negative magnitude. NaN
    /// and negative infinity are unchanged.
    pub fn next_down(&self) -> Float {
        self.adjacent(false)
    }

    fn adjacent(&self, up: bool) -> Float {
        let precision = self.precision;
        let minimum = || Nat::one().shl(precision - 1);
        let maximum = || Nat::one().shl(precision).checked_sub_u64(1).unwrap();
        let repr = match &self.repr {
            Repr::NaN => Repr::NaN,
            Repr::Inf(neg) if *neg != up => Repr::Inf(*neg),
            Repr::Inf(neg) => Repr::Normal {
                neg: *neg,
                sig: maximum(),
                exp: i64::MAX,
            },
            Repr::Zero(_) => Repr::Normal {
                neg: !up,
                sig: minimum(),
                exp: i64::MIN,
            },
            Repr::Normal { neg, sig, exp } if *neg != up => {
                let sig = sig.add_u64(1);
                if sig.bit_len() == precision {
                    Repr::Normal {
                        neg: *neg,
                        sig,
                        exp: *exp,
                    }
                } else if let Some(exp) = exp.checked_add(1) {
                    Repr::Normal {
                        neg: *neg,
                        sig: minimum(),
                        exp,
                    }
                } else {
                    Repr::Inf(*neg)
                }
            }
            Repr::Normal { neg, sig, exp } => {
                if sig.trailing_zeros() != precision - 1 {
                    Repr::Normal {
                        neg: *neg,
                        sig: sig.checked_sub_u64(1).unwrap(),
                        exp: *exp,
                    }
                } else if let Some(exp) = exp.checked_sub(1) {
                    Repr::Normal {
                        neg: *neg,
                        sig: maximum(),
                        exp,
                    }
                } else {
                    Repr::Zero(*neg)
                }
            }
        };
        Self { repr, precision }
    }

    /// The spacing to the next larger magnitude in the current binade,
    /// returned as an exact one-bit power of two so even `2^i64::MIN`
    /// is representable. For zero the spacing is the smallest positive
    /// value at the input precision. Infinities give +∞ and NaN gives NaN.
    pub fn ulp(&self) -> Float {
        let exp = match &self.repr {
            Repr::NaN => return Self::nan(1),
            Repr::Inf(_) => return Self::infinity(1),
            Repr::Zero(_) => (i128::from(i64::MIN) + i128::from(self.precision) - 1) as i64,
            Repr::Normal { exp, .. } => *exp,
        };
        Self {
            repr: Repr::Normal {
                neg: false,
                sig: Nat::one(),
                exp,
            },
            precision: 1,
        }
    }
}
