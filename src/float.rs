//! Arbitrary-precision binary floating-point numbers.
//!
//! [`Float`] carries a caller-chosen precision and models the IEEE special
//! values (signed zeros, infinities, NaN) as well as finite normals. A finite
//! non-zero value is
//!
//! ```text
//! value = (-1)^sign · significand · 2^exponent
//! ```
//!
//! with the significand normalized to exactly `precision` bits. Every arithmetic
//! operation takes an explicit output precision and a [`RoundingMode`] and
//! returns the correctly-rounded result. The `*_ternary` variants additionally
//! return the ternary flag (whether the returned value is less than, equal to,
//! or greater than the exact result), matching MPFR.
//! The normalized exponent must fit in an `i64`. Basic arithmetic operations
//! panic if their final rounded result would exceed that range. For finite
//! arithmetic with explicit errors, see [`Float::checked_from_int_exp`],
//! [`Float::checked_mul`], [`Float::checked_div`] and [`Float::checked_sqrt`].
//!
//! Exponential, logarithm, sine, cosine and tangent use certified
//! enclosures for finite in-domain inputs. For explicit control of the
//! working precision, see e.g. [`Float::checked_sin_with_limit`].
//!
//! Other transcendental functions and constants use adaptive guard
//! bits. Their rounding checks are heuristic. They can lose accuracy
//! near singularities or cancellation, especially for extreme arguments.
//! At the retry limit they use a stable rounded estimate, or NaN if
//! the last two estimates disagree. Use the checked elementary methods
//! when a certified result is required.
//!
//! ```
//! use puremp::{Error, Float, Int, RoundingMode::Nearest};
//! let x = Float::from_int_exp(&Int::ONE, 1000, 1, Nearest);
//! assert_eq!(x.checked_sin_with_limit(53, Nearest, 128), Err(Error::ResourceLimit));
//! assert_eq!(x.checked_sin(53, Nearest).unwrap(), x.sin(53, Nearest));
//! ```
//!
//! This layer is optional and separable — it is not part of the integer/rational
//! core contract, and lives behind the `float` feature.

mod certified;

use core::cmp::Ordering;
use core::fmt;
use core::str::FromStr;

use alloc::borrow::Cow;
use alloc::string::{String, ToString};

use crate::error::{Error, Result};
use crate::int::{Int, Sign};
use crate::nat::Nat;
use crate::rational::Rational;

/// A rounding direction for a floating-point result, following IEEE 754 and
/// MPFR.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RoundingMode {
    /// Round to the nearest representable value; ties to even. The default.
    #[default]
    Nearest,
    /// Round toward zero (truncate).
    TowardZero,
    /// Round toward positive infinity (ceiling).
    TowardPositive,
    /// Round toward negative infinity (floor).
    TowardNegative,
    /// Round away from zero.
    AwayFromZero,
}

#[derive(Clone, PartialEq, Eq)]
enum Repr {
    /// Not-a-number.
    NaN,
    /// Signed infinity (`true` = negative).
    Inf(bool),
    /// Signed zero (`true` = negative).
    Zero(bool),
    /// A finite non-zero value `(-1)^neg · sig · 2^exp`, `sig` normalized to
    /// `precision` bits.
    Normal { neg: bool, sig: Nat, exp: i64 },
}

/// An arbitrary-precision binary floating-point number.
#[derive(Clone)]
pub struct Float {
    repr: Repr,
    precision: u64,
}

/// The integer part of `sig · 2^shift` for the division and square root kernels.
fn shifted_magnitude(sig: &Nat, shift: i128) -> Result<Nat> {
    let distance = u64::try_from(shift.unsigned_abs()).map_err(|_| Error::Overflow)?;
    Ok(if shift < 0 {
        sig.shr(distance)
    } else {
        sig.shl(distance)
    })
}

// For p <= 63 the integer square root needs only p+1 bits, including
// the guard bit. Its radicand fits in a u128. The integer remainder and
// the discarded input bits together decide whether a tie is exact.
fn sqrt_word(sig: &Nat, exp: i64, p: u64, mode: RoundingMode) -> Result<(Float, Ordering)> {
    let bits = i128::from(sig.bit_len());
    let exp = i128::from(exp);
    let width = 2 * i128::from(p + 1) - ((exp + bits) & 1);
    let shift = width - bits;
    // Read the most significant 'width' bits, padding on the right if
    // necessary. At most three source limbs intersect the window.
    let radicand = if shift >= 0 {
        sig.to_u128().expect("at most 128 bits") << shift
    } else {
        let drop = (-shift) as u64;
        let limbs = &sig.as_limbs()[(drop / 64) as usize..];
        let offset = drop % 64;
        let low = u128::from(limbs[0]) | (u128::from(limbs.get(1).copied().unwrap_or(0)) << 64);
        let mut window = low >> offset;
        if limbs.len() == 3 {
            // With a full third limb in the window the offset cannot be zero.
            window |= u128::from(limbs[2]) << (128 - offset);
        }
        window
    };
    let root = crate::nat::isqrt_u128(radicand);
    let guard = root & 1 != 0;
    let sticky = root * root != radicand || (shift < 0 && sig.trailing_zeros() < (-shift) as u64);
    let mut mantissa = (root >> 1) as u64;
    let mut exponent = (exp - shift) / 2 + 1;
    let direction = if !guard && !sticky {
        Ordering::Equal
    } else if crate::binary::increment(mode, false, mantissa & 1 != 0, guard, sticky) {
        mantissa += 1;
        if mantissa >> p != 0 {
            mantissa >>= 1;
            exponent += 1;
        }
        Ordering::Greater
    } else {
        Ordering::Less
    };
    let repr = Repr::Normal {
        neg: false,
        sig: Nat::from_u64(mantissa),
        exp: i64::try_from(exponent).map_err(|_| Error::Overflow)?,
    };
    Ok((Float { repr, precision: p }, direction))
}

/// Round a signed magnitude after dropping `drop` low bits. The discarded
/// part only matters through the guard bit and the OR of the bits below it.
fn round_shift(neg: bool, sig: &Nat, drop: u64, mode: RoundingMode) -> (Nat, Ordering) {
    let (guard, sticky) = crate::binary::discarded(sig.as_limbs(), drop);
    let mut hi = sig.shr(drop);
    if !guard && !sticky {
        return (hi, Ordering::Equal);
    }
    let up = crate::binary::increment(mode, neg, !hi.is_even(), guard, sticky);
    if up {
        hi.add_assign_u64(1);
    }
    // Increasing a negative magnitude decreases the value.
    let flag = if up != neg {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    (hi, flag)
}

impl Float {
    // --- constructors ---

    /// Returns a NaN carried at `precision` bits.
    pub fn nan(precision: u64) -> Float {
        Float {
            repr: Repr::NaN,
            precision: precision.max(1),
        }
    }

    /// Returns positive infinity.
    pub fn infinity(precision: u64) -> Float {
        Float {
            repr: Repr::Inf(false),
            precision: precision.max(1),
        }
    }

    /// Returns negative infinity.
    pub fn neg_infinity(precision: u64) -> Float {
        Float {
            repr: Repr::Inf(true),
            precision: precision.max(1),
        }
    }

    /// Returns positive zero.
    pub fn zero(precision: u64) -> Float {
        Float {
            repr: Repr::Zero(false),
            precision: precision.max(1),
        }
    }

    /// Returns negative zero.
    pub fn neg_zero(precision: u64) -> Float {
        Float {
            repr: Repr::Zero(true),
            precision: precision.max(1),
        }
    }

    fn zero_signed(neg: bool, precision: u64) -> Float {
        Float {
            repr: Repr::Zero(neg),
            precision: precision.max(1),
        }
    }

    fn inf_signed(neg: bool, precision: u64) -> Float {
        Float {
            repr: Repr::Inf(neg),
            precision: precision.max(1),
        }
    }

    /// Rounds `(-1)^neg · mant · 2^exp` to `precision` bits under `mode`,
    /// returning the value and its ternary flag (`Less`/`Equal`/`Greater` =
    /// returned value vs. exact).
    fn round_raw(
        neg: bool,
        mant: Nat,
        exp: impl Into<i128>,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        Self::round_sig(neg, Cow::Owned(mant), exp.into(), precision, mode)
            .expect("Float exponent out of range")
    }

    // Borrow existing significands when changing precision, and reuse the
    // allocation for an owned significand that is already the right size.
    // Keep a wide exponent until normalization. Guard bits can temporarily
    // push the exponent below i64::MIN even when the result is representable.
    fn round_sig(
        neg: bool,
        mant: Cow<'_, Nat>,
        exp: i128,
        precision: u64,
        mode: RoundingMode,
    ) -> Result<(Float, Ordering)> {
        let precision = precision.max(1);
        if mant.is_zero() {
            return Ok((Float::zero_signed(neg, precision), Ordering::Equal));
        }
        let bits = mant.bit_len();
        if bits <= precision {
            let shift = precision - bits;
            let exp = i64::try_from(exp - i128::from(shift)).map_err(|_| Error::Overflow)?;
            let repr = Repr::Normal {
                neg,
                sig: if shift == 0 {
                    mant.into_owned()
                } else {
                    mant.shl(shift)
                },
                exp,
            };
            return Ok((Float { repr, precision }, Ordering::Equal));
        }
        let drop = bits - precision;
        let (mut hi, ternary) = round_shift(neg, &mant, drop, mode);
        let mut new_exp = exp + i128::from(drop);
        if hi.bit_len() > precision {
            hi = hi.shr(1);
            new_exp += 1;
        }
        let repr = Repr::Normal {
            neg,
            sig: hi,
            exp: i64::try_from(new_exp).map_err(|_| Error::Overflow)?,
        };
        Ok((Float { repr, precision }, ternary))
    }

    /// Builds a [`Float`] from an integer, rounded to `precision` bits.
    pub fn from_int(n: &Int, precision: u64, mode: RoundingMode) -> Float {
        Float::from_int_ternary(n, precision, mode).0
    }

    /// Like [`Float::from_int`], also comparing the rounded value to the exact input.
    pub fn from_int_ternary(n: &Int, precision: u64, mode: RoundingMode) -> (Float, Ordering) {
        Float::round_sig(n.is_negative(), n.magnitude_ref(), 0, precision, mode)
            .expect("Float exponent out of range")
    }

    /// Builds `n · 2^exp`, rounding once to `precision` bits under `mode`.
    /// The exponent does not affect how much storage is needed.
    ///
    /// # Panics
    /// Panics if the normalized exponent cannot fit in an `i64`.
    pub fn from_int_exp(n: &Int, exp: i64, precision: u64, mode: RoundingMode) -> Float {
        Self::checked_from_int_exp(n, exp, precision, mode).expect("Float exponent out of range")
    }

    /// Builds `n · 2^exp` as in [`Float::from_int_exp`]. Returns [`Error::Overflow`]
    /// if the exponent after rounding and normalization does not fit in `i64`.
    ///
    /// ```
    /// use puremp::{Error, Float, Int, RoundingMode::Nearest};
    /// let tiny = Float::checked_from_int_exp(&Int::ONE, i64::MIN, 1, Nearest)?;
    /// let two = Float::from_int(&Int::from(2), 1, Nearest);
    /// assert_eq!(tiny.checked_div(&two, 1, Nearest), Err(Error::Overflow));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn checked_from_int_exp(
        n: &Int,
        exp: i64,
        precision: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Float::round_sig(
            n.is_negative(),
            n.magnitude_ref(),
            i128::from(exp),
            precision,
            mode,
        )
        .map(|(value, _)| value)
    }

    /// Builds a [`Float`] from an exact rational, correctly rounded.
    pub fn from_rational(r: &Rational, precision: u64, mode: RoundingMode) -> Float {
        Float::from_rational_ternary(r, precision, mode).0
    }

    /// Like [`Float::from_rational`], also comparing the rounded value to the exact input.
    pub fn from_rational_ternary(
        r: &Rational,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        if r.is_integer() {
            return Float::from_int_ternary(r.numerator(), precision, mode);
        }
        let num = r.numerator();
        let den = r.denominator();
        let work_num = num.magnitude_ref().bit_len();
        let work_den = den.magnitude_ref().bit_len();
        // Exact integer Floats, then a single correctly-rounded division.
        let fnum = Float::from_int(num, work_num, RoundingMode::TowardZero);
        let fden = Float::from_int(den, work_den, RoundingMode::TowardZero);
        fnum.div_ternary(&fden, precision, mode)
    }

    /// Builds a [`Float`] from an `f64` (exact then rounded to `precision`).
    pub fn from_f64(x: f64, precision: u64, mode: RoundingMode) -> Float {
        Float::from_f64_ternary(x, precision, mode).0
    }

    /// Like [`Float::from_f64`], also comparing the rounded value to the exact input.
    /// Returns [`Ordering::Equal`] for NaN, infinities, and either signed zero.
    pub fn from_f64_ternary(x: f64, precision: u64, mode: RoundingMode) -> (Float, Ordering) {
        let bits = x.to_bits();
        let neg = bits >> 63 == 1;
        let exp_field = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & 0x000f_ffff_ffff_ffff;
        if exp_field == 0x7ff {
            let value = if frac == 0 {
                Float::inf_signed(neg, precision)
            } else {
                Float::nan(precision)
            };
            return (value, Ordering::Equal);
        }
        let (mantissa, exponent) = if exp_field == 0 {
            if frac == 0 {
                return (Float::zero_signed(neg, precision), Ordering::Equal);
            }
            (frac, -1074) // subnormal
        } else {
            ((1u64 << 52) | frac, exp_field - 1075)
        };
        Float::round_raw(neg, Nat::from_u64(mantissa), exponent, precision, mode)
    }

    /// Half the spacing implied by the least significant bit of a normal value.
    #[cfg(feature = "ball")]
    pub(crate) fn half_ulp(&self, precision: u64) -> Float {
        match self.exponent() {
            Some(exp) if i128::from(exp) - i128::from(precision.max(1)) >= i128::from(i64::MIN) => {
                Float::round_raw(false, Nat::one(), exp - 1, precision, RoundingMode::Nearest).0
            }
            _ => Float::infinity(precision),
        }
    }

    /// Builds a [`Float`] from an `f32`.
    pub fn from_f32(x: f32, precision: u64, mode: RoundingMode) -> Float {
        Float::from_f32_ternary(x, precision, mode).0
    }

    /// Like [`Float::from_f32`], also comparing the rounded value to the exact input.
    /// The flag follows the same conventions as [`Float::from_f64_ternary`].
    pub fn from_f32_ternary(x: f32, precision: u64, mode: RoundingMode) -> (Float, Ordering) {
        Float::from_f64_ternary(f64::from(x), precision, mode)
    }

    /// Re-rounds `self` to a (possibly different) `precision` under `mode`.
    pub fn round(&self, precision: u64, mode: RoundingMode) -> Float {
        self.round_ternary(precision, mode).0
    }

    /// Like [`Float::round`], also comparing the rounded value to the input.
    /// The flag is [`Ordering::Equal`] for NaN, infinities and signed zeros.
    pub fn round_ternary(&self, precision: u64, mode: RoundingMode) -> (Float, Ordering) {
        match &self.repr {
            Repr::NaN => (Float::nan(precision), Ordering::Equal),
            Repr::Inf(neg) => (Float::inf_signed(*neg, precision), Ordering::Equal),
            Repr::Zero(neg) => (Float::zero_signed(*neg, precision), Ordering::Equal),
            Repr::Normal { neg, sig, exp } => {
                Float::round_sig(*neg, Cow::Borrowed(sig), i128::from(*exp), precision, mode)
                    .expect("Float exponent out of range")
            }
        }
    }

    /// Rounds to an integer under `mode`, or returns `None` for NaN or infinity.
    /// [`RoundingMode::Nearest`] rounds ties to even.
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode};
    ///
    /// let x = Float::from_f64(-2.5, 53, RoundingMode::Nearest);
    /// assert_eq!(x.to_int(RoundingMode::Nearest), Some(Int::from(-2)));
    /// assert_eq!(x.to_int(RoundingMode::AwayFromZero), Some(Int::from(-3)));
    /// ```
    pub fn to_int(&self, mode: RoundingMode) -> Option<Int> {
        match &self.repr {
            Repr::NaN | Repr::Inf(_) => None,
            Repr::Zero(_) => Some(Int::ZERO),
            Repr::Normal { neg, sig, exp } => {
                let mag = if *exp >= 0 {
                    sig.shl(*exp as u64)
                } else {
                    round_shift(*neg, sig, exp.unsigned_abs(), mode).0
                };
                Some(Int::from_sign_magnitude(sign_of(*neg), mag))
            }
        }
    }

    /// Largest integer `≤ self` (`⌊self⌋`), or `None` if `self` is NaN/∞.
    pub fn floor(&self) -> Option<Int> {
        self.to_int(RoundingMode::TowardNegative)
    }

    /// Smallest integer `≥ self` (`⌈self⌉`), or `None` if `self` is NaN/∞.
    pub fn ceil(&self) -> Option<Int> {
        self.to_int(RoundingMode::TowardPositive)
    }

    /// `self` truncated toward zero, or `None` if `self` is NaN/∞.
    pub fn trunc(&self) -> Option<Int> {
        self.to_int(RoundingMode::TowardZero)
    }

    /// Nearest integer, ties to even (Mathematica's `Round`), or `None` if NaN/∞.
    pub fn round_to_int(&self) -> Option<Int> {
        self.to_int(RoundingMode::Nearest)
    }

    /// Returns `-self` (same precision).
    pub fn neg(&self) -> Float {
        let repr = match &self.repr {
            Repr::NaN => Repr::NaN,
            Repr::Inf(neg) => Repr::Inf(!neg),
            Repr::Zero(neg) => Repr::Zero(!neg),
            Repr::Normal { neg, sig, exp } => Repr::Normal {
                neg: !neg,
                sig: sig.clone(),
                exp: *exp,
            },
        };
        Float {
            repr,
            precision: self.precision,
        }
    }

    /// Returns `|self|` (same precision).
    pub fn abs(&self) -> Float {
        let repr = match &self.repr {
            Repr::NaN => Repr::NaN,
            Repr::Inf(_) => Repr::Inf(false),
            Repr::Zero(_) => Repr::Zero(false),
            Repr::Normal { sig, exp, .. } => Repr::Normal {
                neg: false,
                sig: sig.clone(),
                exp: *exp,
            },
        };
        Float {
            repr,
            precision: self.precision,
        }
    }

    // --- arithmetic ---

    /// Returns `self + rhs`, correctly rounded to `precision` bits.
    pub fn add(&self, rhs: &Float, precision: u64, mode: RoundingMode) -> Float {
        self.add_ternary(rhs, precision, mode).0
    }

    /// Like [`Float::add`], also returning the ternary flag.
    pub fn add_ternary(
        &self,
        rhs: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        use Repr::*;
        match (&self.repr, &rhs.repr) {
            (NaN, _) | (_, NaN) => (Float::nan(precision), Ordering::Equal),
            (Inf(a), Inf(b)) => {
                if a == b {
                    (Float::inf_signed(*a, precision), Ordering::Equal)
                } else {
                    (Float::nan(precision), Ordering::Equal)
                }
            }
            (Inf(a), _) => (Float::inf_signed(*a, precision), Ordering::Equal),
            (_, Inf(b)) => (Float::inf_signed(*b, precision), Ordering::Equal),
            (Zero(a), Zero(b)) => {
                let neg = if a == b {
                    *a
                } else {
                    mode == RoundingMode::TowardNegative
                };
                (Float::zero_signed(neg, precision), Ordering::Equal)
            }
            (Zero(_), _) => rhs.round_ternary(precision, mode),
            (_, Zero(_)) => self.round_ternary(precision, mode),
            (Normal { exp: ea, .. }, Normal { exp: eb, .. }) => {
                let (a, b) = if ea >= eb { (self, rhs) } else { (rhs, self) };
                let gap = ea.abs_diff(*eb);
                // The smaller operand fits below the larger operand's low
                // bit and below every rounding boundary, including midpoints
                // in the finer binade immediately below a power of two.
                if gap >= b.precision
                    && gap - b.precision
                        >= (precision.max(1).saturating_add(2)).saturating_sub(a.precision)
                {
                    return a.round_perturbed(b.is_sign_negative(), precision.max(1), mode);
                }
                self.add_normal(rhs, precision, mode)
            }
        }
    }

    // The perturbation is smaller than one unit on the common grid of
    // the input significand and rounding breakpoints. Its sign can only
    // affect a result on a breakpoint (exact value or halfway tie).
    fn round_perturbed(
        &self,
        negative: bool,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        let Repr::Normal { neg, sig, exp } = &self.repr else {
            unreachable!()
        };
        let discarded = self.precision.saturating_sub(precision);
        if discarded > 1 && sig.trailing_zeros() < discarded - 1 {
            return self.round_ternary(precision, mode);
        }

        // Keep three extra bits. Subtracting one from a power of two can
        // consume one of them, leaving a guard bit and a sticky bit.
        let shift = i128::from(precision) + 3 - i128::from(self.precision);
        let mut m = shifted_magnitude(sig, shift).expect("Float precision too large");
        if *neg == negative {
            m.add_assign_u64(1);
        } else {
            m.sub_assign_u64_unchecked(1);
        }
        Self::round_sig(
            *neg,
            Cow::Owned(m),
            i128::from(*exp) - shift,
            precision,
            mode,
        )
        .expect("Float exponent out of range")
    }

    fn add_normal(&self, rhs: &Float, precision: u64, mode: RoundingMode) -> (Float, Ordering) {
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
        ) = (&self.repr, &rhs.repr)
        else {
            unreachable!("add_normal called on non-normal operands")
        };
        let (na, sa, ea, nb, sb, eb) = if ea >= eb {
            (*na, sa, *ea, *nb, sb, *eb)
        } else {
            (*nb, sb, *eb, *na, sa, *ea)
        };
        // Near `a`, every rounding breakpoint is a multiple of 2^(top-p-1)
        // or is farther away. This grid includes the finer ties immediately
        // below a power of two. On the common grid of `a` and the breakpoints,
        // a perturbation smaller than one cell can only break a tie or make
        // an exact result inexact. Keep its sign and use half a cell instead
        // of allocating all the bits between `a` and a very small `b`.
        let top = i128::from(ea) + i128::from(sa.bit_len()) - 1;
        let grid = (top - i128::from(precision.max(1)) - 1).min(i128::from(ea));
        let sticky = grid - 1;
        let b_top = i128::from(eb) + i128::from(sb.bit_len()) - 1;
        let (emin, b) = if b_top < sticky {
            (sticky as i64, Nat::one())
        } else {
            (eb, sb.clone())
        };
        let a = Int::from_sign_magnitude(sign_of(na), sa.shl(ea.abs_diff(emin)));
        let b = Int::from_sign_magnitude(sign_of(nb), b);
        let s = a.add(&b);
        if s.is_zero() {
            let neg = mode == RoundingMode::TowardNegative;
            (Float::zero_signed(neg, precision), Ordering::Equal)
        } else {
            Float::round_raw(s.is_negative(), s.into_magnitude(), emin, precision, mode)
        }
    }

    /// Returns `self - rhs`, correctly rounded.
    pub fn sub(&self, rhs: &Float, precision: u64, mode: RoundingMode) -> Float {
        self.add(&rhs.neg(), precision, mode)
    }

    /// Like [`Float::sub`], also returning the ternary flag.
    pub fn sub_ternary(
        &self,
        rhs: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        self.add_ternary(&rhs.neg(), precision, mode)
    }

    /// Returns `self · rhs`, correctly rounded.
    pub fn mul(&self, rhs: &Float, precision: u64, mode: RoundingMode) -> Float {
        self.mul_ternary(rhs, precision, mode).0
    }

    /// Correctly rounded product of finite operands. Returns [`Error::Domain`]
    /// for NaN or infinity and [`Error::Overflow`] if the normalized exponent
    /// is out of range.
    pub fn checked_mul(&self, rhs: &Float, precision: u64, mode: RoundingMode) -> Result<Self> {
        if !self.is_finite() || !rhs.is_finite() {
            return Err(Error::Domain);
        }
        self.try_mul_ternary(rhs, precision, mode)
            .map(|(value, _)| value)
    }

    /// Like [`Float::mul`], also returning the ternary flag.
    pub fn mul_ternary(
        &self,
        rhs: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        self.try_mul_ternary(rhs, precision, mode)
            .expect("Float exponent out of range")
    }

    fn try_mul_ternary(
        &self,
        rhs: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> Result<(Float, Ordering)> {
        use Repr::*;
        Ok(match (&self.repr, &rhs.repr) {
            (NaN, _) | (_, NaN) => (Float::nan(precision), Ordering::Equal),
            (Inf(_), Zero(_)) | (Zero(_), Inf(_)) => (Float::nan(precision), Ordering::Equal),
            (Inf(a), other) | (other, Inf(a)) => (
                Float::inf_signed(*a ^ other.sign_bit(), precision),
                Ordering::Equal,
            ),
            (Zero(a), other) | (other, Zero(a)) => (
                Float::zero_signed(*a ^ other.sign_bit(), precision),
                Ordering::Equal,
            ),
            (
                Normal {
                    neg: na,
                    sig: sa,
                    exp: ea,
                },
                Normal {
                    neg: nb,
                    sig: sb,
                    exp: eb,
                },
            ) => {
                // Fold exact power-of-two factors into the exponents so
                // integer-valued operands multiply at their true size.
                let (sa, ea) = strip_pow2(sa, *ea);
                let (sb, eb) = strip_pow2(sb, *eb);
                Self::round_sig(na ^ nb, Cow::Owned(sa.mul(&sb)), ea + eb, precision, mode)?
            }
        })
    }

    /// Returns `self / rhs`, correctly rounded. `x/0` is signed infinity and
    /// `0/0` is NaN (no panic).
    pub fn div(&self, rhs: &Float, precision: u64, mode: RoundingMode) -> Float {
        self.div_ternary(rhs, precision, mode).0
    }

    /// Correctly rounded quotient of finite operands. Returns [`Error::Domain`]
    /// for NaN or infinity, [`Error::DivisionByZero`] for either signed zero
    /// divisor and [`Error::Overflow`] if the normalized exponent is out of range.
    pub fn checked_div(&self, rhs: &Float, precision: u64, mode: RoundingMode) -> Result<Self> {
        if !self.is_finite() || !rhs.is_finite() {
            return Err(Error::Domain);
        }
        if rhs.is_zero() {
            return Err(Error::DivisionByZero);
        }
        self.try_div_ternary(rhs, precision, mode)
            .map(|(value, _)| value)
    }

    /// Like [`Float::div`], also returning the ternary flag.
    pub fn div_ternary(
        &self,
        rhs: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> (Float, Ordering) {
        self.try_div_ternary(rhs, precision, mode)
            .expect("Float exponent out of range")
    }

    fn try_div_ternary(
        &self,
        rhs: &Float,
        precision: u64,
        mode: RoundingMode,
    ) -> Result<(Float, Ordering)> {
        let precision = precision.max(1);
        use Repr::*;
        Ok(match (&self.repr, &rhs.repr) {
            (NaN, _) | (_, NaN) => (Float::nan(precision), Ordering::Equal),
            (Inf(_), Inf(_)) | (Zero(_), Zero(_)) => (Float::nan(precision), Ordering::Equal),
            (Inf(a), other) => (
                Float::inf_signed(*a ^ other.sign_bit(), precision),
                Ordering::Equal,
            ),
            (other, Inf(b)) => (
                Float::zero_signed(other.sign_bit() ^ *b, precision),
                Ordering::Equal,
            ),
            (other, Zero(b)) => {
                // finite non-zero / 0 = signed infinity.
                (
                    Float::inf_signed(other.sign_bit() ^ *b, precision),
                    Ordering::Equal,
                )
            }
            (Zero(a), other) => (
                Float::zero_signed(*a ^ other.sign_bit(), precision),
                Ordering::Equal,
            ),
            (
                Normal {
                    neg: na,
                    sig: sa,
                    exp: ea,
                },
                Normal {
                    neg: nb,
                    sig: sb,
                    exp: eb,
                },
            ) => {
                // Trailing zero bits of a significand are an exact power-of-two
                // factor: fold them into the exponent so integer-valued
                // divisors (e.g. a series' `n · 2^k` at working precision)
                // reduce to a division by a small value.
                let (sa, ea) = strip_pow2(sa, *ea);
                let (sb, eb) = strip_pow2(sb, *eb);
                let (sa, sb) = (sa.as_ref(), sb.as_ref());
                // Retain at least a guard and a sticky bit in the quotient.
                // When shrinking a long numerator, floor(floor(x)/b) is
                // floor(x/b) for integer b > 0. A right shift of the odd
                // numerator always discards a nonzero tail.
                let shift =
                    i128::from(precision) + 2 + i128::from(sb.bit_len()) - i128::from(sa.bit_len());
                let num = shifted_magnitude(sa, shift)?;
                let (mut q, r) = num.div_rem(sb).expect("divisor is non-zero");
                if (shift < 0 || !r.is_zero()) && q.is_even() {
                    q.add_assign_u64(1);
                }
                Self::round_sig(na ^ nb, Cow::Owned(q), ea - eb - shift, precision, mode)?
            }
        })
    }

    /// Returns `√self`, correctly rounded. `√(negative)` is NaN, `√(±0) = ±0`.
    pub fn sqrt(&self, precision: u64, mode: RoundingMode) -> Float {
        self.sqrt_ternary(precision, mode).0
    }

    /// Correctly rounded square root of a finite nonnegative value. Preserves
    /// the sign of zero. Returns [`Error::Domain`] for negative, infinite or NaN
    /// inputs and [`Error::Overflow`] if the normalized exponent is out of range.
    pub fn checked_sqrt(&self, precision: u64, mode: RoundingMode) -> Result<Self> {
        if !self.is_finite() || self.sign() == Sign::Negative {
            return Err(Error::Domain);
        }
        self.try_sqrt_ternary(precision, mode)
            .map(|(value, _)| value)
    }

    /// Like [`Float::sqrt`], also returning the ternary flag.
    pub fn sqrt_ternary(&self, precision: u64, mode: RoundingMode) -> (Float, Ordering) {
        self.try_sqrt_ternary(precision, mode)
            .expect("Float exponent out of range")
    }

    fn try_sqrt_ternary(&self, precision: u64, mode: RoundingMode) -> Result<(Float, Ordering)> {
        let precision = precision.max(1);
        Ok(match &self.repr {
            Repr::NaN => (Float::nan(precision), Ordering::Equal),
            Repr::Inf(true) => (Float::nan(precision), Ordering::Equal),
            Repr::Inf(false) => (Float::infinity(precision), Ordering::Equal),
            Repr::Zero(neg) => (Float::zero_signed(*neg, precision), Ordering::Equal),
            Repr::Normal { neg: true, .. } => (Float::nan(precision), Ordering::Equal),
            Repr::Normal {
                neg: false,
                sig,
                exp,
            } => {
                if precision <= 63 {
                    return sqrt_word(sig, *exp, precision, mode);
                }
                // Leave an even exponent and at least two extra root bits.
                // Truncating the radicand preserves the integer square root.
                // Any discarded nonzero tail makes an otherwise exact square
                // inexact, so include it in the sticky bit.
                let exp = i128::from(*exp);
                let shift = 2 * (i128::from(precision) + 2) - i128::from(sig.bit_len());
                let shift = shift + ((exp - shift) & 1);
                let radicand = shifted_magnitude(sig, shift)?;
                let mut m = radicand.isqrt();
                if m.is_even()
                    && ((shift < 0 && sig.trailing_zeros() < (-shift) as u64)
                        || m.square() != radicand)
                {
                    m.add_assign_u64(1);
                }
                Self::round_sig(false, Cow::Owned(m), (exp - shift) / 2, precision, mode)?
            }
        })
    }

    // --- classification & accessors ---

    /// Returns `true` if this value is NaN.
    #[inline]
    pub fn is_nan(&self) -> bool {
        matches!(self.repr, Repr::NaN)
    }

    /// Returns `true` if this value is `±∞`.
    #[inline]
    pub fn is_infinite(&self) -> bool {
        matches!(self.repr, Repr::Inf(_))
    }

    /// Returns `true` if this value is finite (not NaN or `±∞`).
    #[inline]
    pub fn is_finite(&self) -> bool {
        matches!(self.repr, Repr::Zero(_) | Repr::Normal { .. })
    }

    /// Returns `true` if this value is `±0`.
    #[inline]
    pub fn is_zero(&self) -> bool {
        matches!(self.repr, Repr::Zero(_))
    }

    /// Returns `true` if the sign bit is set (includes `-0` and `-∞`; `false`
    /// for NaN).
    #[inline]
    pub fn is_sign_negative(&self) -> bool {
        self.repr.sign_bit()
    }

    /// Returns the sign as [`Sign`] (`Zero` for `±0`; `Zero` for NaN).
    pub fn sign(&self) -> Sign {
        match &self.repr {
            Repr::Normal { neg, .. } | Repr::Inf(neg) => sign_of(*neg),
            _ => Sign::Zero,
        }
    }

    /// Returns the working precision in bits.
    #[inline]
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Returns the base-2 exponent of a finite non-zero value, else `None`.
    pub fn exponent(&self) -> Option<i64> {
        match &self.repr {
            Repr::Normal { exp, .. } => Some(*exp),
            _ => None,
        }
    }

    /// Returns the unsigned significand of a finite non-zero value, else `None`.
    pub fn significand(&self) -> Option<&Nat> {
        match &self.repr {
            Repr::Normal { sig, .. } => Some(sig),
            _ => None,
        }
    }

    // --- conversions out ---

    /// Returns the exact value as a [`Rational`], or `None` for NaN/`±∞`.
    pub fn to_rational(&self) -> Option<Rational> {
        match &self.repr {
            Repr::Zero(_) => Some(Rational::ZERO),
            Repr::Normal { neg, sig, exp } => Some(Rational::from_binary(
                Int::from_sign_magnitude(sign_of(*neg), sig.clone()),
                *exp,
            )),
            _ => None,
        }
    }

    /// Returns the nearest `f64`, breaking ties to even. Preserves signed
    /// zero, infinities and NaN. Rounds subnormal results in a single step.
    #[inline]
    pub fn to_f64(&self) -> f64 {
        self.to_f64_round(RoundingMode::Nearest)
    }

    /// Converts directly to `f64` using `mode`, including for underflow and
    /// overflow. For example, a positive value larger than `f64::MAX` rounds
    /// to `f64::MAX` toward zero and to infinity toward positive infinity.
    pub fn to_f64_round(&self, mode: RoundingMode) -> f64 {
        use crate::binary::{Direction, F64};
        let magnitude = match &self.repr {
            Repr::NaN => return f64::NAN,
            Repr::Inf(_) => f64::INFINITY,
            Repr::Zero(_) => 0.0,
            Repr::Normal { neg, sig, exp } => {
                let dir = Direction::for_sign(mode, *neg);
                f64::from_bits(F64.pack(sig.as_limbs(), *exp, dir))
            }
        };
        if self.is_sign_negative() {
            -magnitude
        } else {
            magnitude
        }
    }

    /// Returns the nearest `f32`, breaking ties to even. The conversion rounds
    /// only once, even when the input has more than 53 significant bits.
    #[inline]
    pub fn to_f32(&self) -> f32 {
        self.to_f32_round(RoundingMode::Nearest)
    }

    /// Converts directly to `f32` using `mode`. See [`Float::to_f64_round`].
    pub fn to_f32_round(&self, mode: RoundingMode) -> f32 {
        use crate::binary::{Direction, F32};
        let magnitude = match &self.repr {
            Repr::NaN => return f32::NAN,
            Repr::Inf(_) => f32::INFINITY,
            Repr::Zero(_) => 0.0,
            Repr::Normal { neg, sig, exp } => {
                let dir = Direction::for_sign(mode, *neg);
                f32::from_bits(F32.pack(sig.as_limbs(), *exp, dir) as u32)
            }
        };
        if self.is_sign_negative() {
            -magnitude
        } else {
            magnitude
        }
    }

    /// Returns the shortest decimal string that, parsed back at this value's
    /// precision, recovers it exactly — the round-trip-minimal representation
    /// (like `f64`'s `Display`). NaN/`±∞` render as their tokens.
    pub fn to_shortest_string(&self) -> String {
        match &self.repr {
            Repr::NaN => return String::from("NaN"),
            Repr::Inf(true) => return String::from("-inf"),
            Repr::Inf(false) => return String::from("inf"),
            Repr::Zero(_) => return String::from("0"),
            Repr::Normal { .. } => {}
        }
        let value = self.to_rational().expect("finite non-zero");
        let abs = value.abs();

        // Decimal exponent of the leading digit: v ∈ [1, 10) with abs = v·10^e10.
        let ten = Rational::from(Int::from_i64(10));
        let one = Rational::ONE;
        let mut e10 = 0i64;
        let mut v = abs;
        while v >= ten {
            v = v.div(&ten);
            e10 += 1;
        }
        while v < one {
            v = v.mul(&ten);
            e10 -= 1;
        }

        // Try 1, 2, 3, … significant digits until the string round-trips.
        let max_digits = (self.precision as usize) / 3 + 4;
        for d in 1..=max_digits {
            let scale = Rational::from(Int::from_i64(10).pow((d - 1) as u64));
            let scaled = v.mul(&scale);
            // Round half-up to the nearest integer.
            let m = scaled.add(&Rational::power_of_two(-1)).floor();
            let mut ds = m.to_string();
            let exp = e10 + (ds.len() as i64 - d as i64);
            while ds.len() > 1 && ds.ends_with('0') {
                ds.pop();
            }
            let candidate = format_plain(self.is_sign_negative(), &ds, exp);
            if let Ok(r) = candidate.parse::<Rational>()
                && Float::from_rational(&r, self.precision, RoundingMode::Nearest) == *self
            {
                return candidate;
            }
        }
        // Fallback: the exact (long) decimal is guaranteed to round-trip.
        self.to_decimal_string(max_digits as u32)
    }

    /// Returns an exact, losslessly round-trippable string encoding
    /// (`[-]<significand>p<exp>@<precision>`, or `nan@p`/`[-]inf@p`/`[-]0@p`).
    /// See [`Float::from_exact_string`].
    pub fn to_exact_string(&self) -> String {
        match &self.repr {
            Repr::NaN => alloc::format!("nan@{}", self.precision),
            Repr::Inf(neg) => {
                alloc::format!("{}inf@{}", if *neg { "-" } else { "" }, self.precision)
            }
            Repr::Zero(neg) => {
                alloc::format!("{}0@{}", if *neg { "-" } else { "" }, self.precision)
            }
            Repr::Normal { neg, sig, exp } => alloc::format!(
                "{}{sig}p{exp}@{}",
                if *neg { "-" } else { "" },
                self.precision
            ),
        }
    }

    /// Parses the exact encoding produced by [`Float::to_exact_string`].
    /// Returns [`Error::Overflow`] if normalization puts the exponent outside `i64`.
    pub fn from_exact_string(s: &str) -> Result<Float> {
        let (body, prec_s) = s.rsplit_once('@').ok_or(Error::Parse)?;
        let precision: u64 = prec_s.parse().map_err(|_| Error::Parse)?;
        let (neg, rest) = match body.strip_prefix('-') {
            Some(r) => (true, r),
            None => (false, body),
        };
        if rest.eq_ignore_ascii_case("nan") {
            return Ok(Float::nan(precision));
        }
        if rest.eq_ignore_ascii_case("inf") {
            return Ok(Float::inf_signed(neg, precision));
        }
        if rest == "0" {
            return Ok(Float::zero_signed(neg, precision));
        }
        let (sig_s, exp_s) = rest.split_once('p').ok_or(Error::Parse)?;
        let sig = Nat::from_str(sig_s)?;
        let exp: i64 = exp_s.parse().map_err(|_| Error::Parse)?;
        Self::round_sig(
            neg,
            Cow::Owned(sig),
            i128::from(exp),
            precision,
            RoundingMode::Nearest,
        )
        .map(|(value, _)| value)
    }

    /// Formats the value as a fixed-point decimal string with `frac_digits`
    /// digits after the point, rounded half-up. NaN/`±∞` render as `"NaN"`,
    /// `"inf"`, `"-inf"`.
    pub fn to_decimal_string(&self, frac_digits: u32) -> String {
        match &self.repr {
            Repr::NaN => String::from("NaN"),
            Repr::Inf(true) => String::from("-inf"),
            Repr::Inf(false) => String::from("inf"),
            _ => self
                .to_rational()
                .expect("finite")
                .to_decimal_string(frac_digits),
        }
    }
}

/// Formats significant digits `ds` (no trailing zeros) as a plain decimal, where
/// `exp` is the base-10 exponent of the leading digit.
fn format_plain(neg: bool, ds: &str, exp: i64) -> String {
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if exp >= 0 {
        let ip_len = (exp + 1) as usize;
        if ds.len() <= ip_len {
            out.push_str(ds);
            for _ in 0..ip_len - ds.len() {
                out.push('0');
            }
        } else {
            out.push_str(&ds[..ip_len]);
            out.push('.');
            out.push_str(&ds[ip_len..]);
        }
    } else {
        out.push_str("0.");
        for _ in 0..(-exp - 1) {
            out.push('0');
        }
        out.push_str(ds);
    }
    out
}

/// Splits a non-zero significand into its odd part and an adjusted exponent:
/// trailing zero bits are an exact `2^k` factor folded into `exp`. Returns the
/// significand borrowed when there is nothing to strip.
fn strip_pow2(sig: &Nat, exp: i64) -> (Cow<'_, Nat>, i128) {
    let tz = sig.trailing_zeros();
    if tz == 0 {
        (Cow::Borrowed(sig), i128::from(exp))
    } else {
        (Cow::Owned(sig.shr(tz)), i128::from(exp) + i128::from(tz))
    }
}

/// `Sign` from a sign bit.
#[inline]
fn sign_of(neg: bool) -> Sign {
    if neg { Sign::Negative } else { Sign::Positive }
}

impl Repr {
    /// The sign bit (`false` for NaN).
    #[inline]
    fn sign_bit(&self) -> bool {
        match self {
            Repr::NaN => false,
            Repr::Inf(neg) | Repr::Zero(neg) | Repr::Normal { neg, .. } => *neg,
        }
    }
}

impl Float {
    /// Compares two finite values by magnitude-and-sign (neither NaN).
    fn cmp_finite(&self, other: &Float) -> Ordering {
        let rank = |f: &Float| -> i8 {
            match &f.repr {
                Repr::Inf(true) => -2,
                Repr::Normal { neg: true, .. } => -1,
                Repr::Zero(_) => 0,
                Repr::Normal { neg: false, .. } => 1,
                Repr::Inf(false) => 2,
                Repr::NaN => unreachable!(),
            }
        };
        match rank(self).cmp(&rank(other)) {
            Ordering::Equal => {}
            non_eq => return non_eq,
        }
        // Same class: only Normal-vs-Normal needs a magnitude compare.
        if let (
            Repr::Normal {
                neg,
                sig: sa,
                exp: ea,
            },
            Repr::Normal {
                sig: sb, exp: eb, ..
            },
        ) = (&self.repr, &other.repr)
        {
            // The leading bit decides unless the magnitudes share a binade.
            // In that case alignment needs at most the wider precision.
            let top_a = i128::from(*ea) + i128::from(self.precision);
            let top_b = i128::from(*eb) + i128::from(other.precision);
            let m = top_a
                .cmp(&top_b)
                .then_with(|| match self.precision.cmp(&other.precision) {
                    Ordering::Equal => sa.cmp(sb),
                    Ordering::Less => sa.shl(other.precision - self.precision).cmp(sb),
                    Ordering::Greater => sa.cmp(&sb.shl(self.precision - other.precision)),
                });
            return if *neg { m.reverse() } else { m };
        }
        Ordering::Equal
    }
}

impl PartialEq for Float {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl PartialOrd for Float {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            return None;
        }
        Some(self.cmp_finite(other))
    }
}

// Value-consuming operators for ergonomics (e.g. `Complex<Float>`). Precision
// policy: the result carries the larger of the two operands' precisions and
// rounds to nearest. For explicit control use the `add`/`sub`/`mul`/`div` methods.
macro_rules! float_binop {
    ($tr:ident, $method:ident, $inherent:ident) => {
        impl core::ops::$tr for Float {
            type Output = Float;
            #[inline]
            fn $method(self, rhs: Float) -> Float {
                let p = self.precision().max(rhs.precision());
                Float::$inherent(&self, &rhs, p, RoundingMode::Nearest)
            }
        }
        impl core::ops::$tr<&Float> for &Float {
            type Output = Float;
            #[inline]
            fn $method(self, rhs: &Float) -> Float {
                let p = self.precision().max(rhs.precision());
                Float::$inherent(self, rhs, p, RoundingMode::Nearest)
            }
        }
    };
}
float_binop!(Add, add, add);
float_binop!(Sub, sub, sub);
float_binop!(Mul, mul, mul);
float_binop!(Div, div, div);

impl core::ops::Neg for Float {
    type Output = Float;
    #[inline]
    fn neg(self) -> Float {
        Float::neg(&self)
    }
}
impl core::ops::Neg for &Float {
    type Output = Float;
    #[inline]
    fn neg(self) -> Float {
        Float::neg(self)
    }
}

impl FromStr for Float {
    type Err = Error;

    /// Parses a decimal (`"1.5"`, `"-3/4"`, `"42"`) at 53 bits of precision, or
    /// the tokens `inf`/`-inf`/`nan` (case-insensitive). Use
    /// [`Float::from_rational`] for an explicit precision.
    fn from_str(s: &str) -> Result<Self> {
        match s.trim() {
            t if t.eq_ignore_ascii_case("nan") => Ok(Float::nan(53)),
            t if t.eq_ignore_ascii_case("inf") || t.eq_ignore_ascii_case("+inf") => {
                Ok(Float::infinity(53))
            }
            t if t.eq_ignore_ascii_case("-inf") => Ok(Float::neg_infinity(53)),
            t => {
                let r: Rational = t.parse()?;
                Ok(Float::from_rational(&r, 53, RoundingMode::Nearest))
            }
        }
    }
}

/// Rewrites a plain decimal string (as produced by the `to_*_string` methods)
/// into scientific notation `d.dddde±X`. Special tokens pass through.
fn plain_to_scientific(s: &str, upper: bool) -> String {
    if matches!(s, "NaN" | "inf" | "-inf") {
        return String::from(s);
    }
    let (neg, body) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    let e_char = if upper { 'E' } else { 'e' };
    let (int_part, frac_part) = match body.split_once('.') {
        Some((i, f)) => (i, f),
        None => (body, ""),
    };
    let combined: String = int_part.chars().chain(frac_part.chars()).collect();
    let point = int_part.len();
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    match combined.find(|c| c != '0') {
        None => {
            // Zero.
            out.push('0');
            out.push(e_char);
            out.push('0');
        }
        Some(p) => {
            let exp = point as i64 - 1 - p as i64;
            let mut sig = &combined[p..];
            sig = sig.trim_end_matches('0');
            let bytes = sig.as_bytes();
            out.push(bytes[0] as char);
            if bytes.len() > 1 {
                out.push('.');
                out.push_str(&sig[1..]);
            }
            out.push(e_char);
            out.push_str(&alloc::format!("{exp}"));
        }
    }
    out
}

impl fmt::Display for Float {
    /// Formats the value in decimal. With a precision (`{:.N}`) it prints `N`
    /// fractional digits (correctly rounded); otherwise it prints the shortest
    /// decimal that round-trips. Special values print as `NaN`/`inf`/`-inf`/`0`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match f.precision() {
            Some(p) => self.to_decimal_string(p as u32),
            None => self.to_shortest_string(),
        };
        f.write_str(&s)
    }
}

impl fmt::LowerExp for Float {
    /// Scientific notation, e.g. `1.5e3`. The mantissa is the shortest that
    /// round-trips; the precision flag is not applied.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&plain_to_scientific(&self.to_shortest_string(), false))
    }
}

impl fmt::UpperExp for Float {
    /// Scientific notation with an uppercase `E`, e.g. `1.5E3`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&plain_to_scientific(&self.to_shortest_string(), true))
    }
}

impl fmt::Debug for Float {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Float({self} @ {}bit)", self.precision)
    }
}

// ===========================================================================
// Transcendental functions (M8).
//
// The certified kernels live in float/certified.rs. Other functions
// use the original guard-bit strategy with round-to-nearest intermediates.
// ===========================================================================

const NEAR: RoundingMode = RoundingMode::Nearest;

// Allow deeper reduction in ordinary calls than the default checked
// budget. Refuse pathological exponents without allocating by their size.
const CERTIFICATION_GUARD: u64 = 65536;

/// A finite integer Float at working precision `w`.
fn iflt(k: i64, w: u64) -> Float {
    Float::from_int(&Int::from_i64(k), w, NEAR)
}

/// A finite rational Float `num/den` at working precision `w`.
fn rflt(num: i64, den: i64, w: u64) -> Float {
    Float::from_rational(
        &Rational::new(Int::from_i64(num), Int::from_i64(den)),
        w,
        NEAR,
    )
}

impl Float {
    /// Multiplies by `2^k` exactly (adjusts the exponent).
    fn scale_pow2(&self, k: i64) -> Float {
        match &self.repr {
            Repr::Normal { neg, sig, exp } => Float {
                repr: Repr::Normal {
                    neg: *neg,
                    sig: sig.clone(),
                    exp: exp + k,
                },
                precision: self.precision,
            },
            _ => self.clone(),
        }
    }

    /// Rounds a finite value to the nearest integer (ties toward +∞ via
    /// `floor(x + 1/2)`), returned as an [`Int`].
    fn round_half_up_to_int(&self) -> Int {
        let w = self.precision + 2;
        let shifted = self.add(&rflt(1, 2, w), w, NEAR);
        shifted
            .to_rational()
            .map(|r| r.floor())
            .unwrap_or(Int::ZERO)
    }

    /// Adaptive evaluation for kernels without an explicit error interval.
    /// A guard-bit check is a heuristic, not a proof of correct rounding.
    fn ziv<F: Fn(u64) -> Float>(prec: u64, mode: RoundingMode, f: F) -> Float {
        let prec = prec.max(1);
        let mut guard = 48u64;
        let limit = prec.saturating_add(4096);
        let mut previous = None;
        loop {
            let Some(w) = prec.checked_add(guard) else {
                return Float::nan(prec);
            };
            let val = f(w);
            if let Some(r) = round_ziv(&val, prec, mode) {
                return r;
            }
            let candidate = val.round(prec, mode);
            if guard >= limit {
                // Exact dyadic values on a directed rounding boundary
                // remain ambiguous at every precision. Only retain the
                // estimate if it agrees with the preceding refinement.
                return if previous.as_ref() == Some(&candidate) {
                    candidate
                } else {
                    Float::nan(prec)
                };
            }
            previous = Some(candidate);
            guard = guard.saturating_mul(2).min(limit);
        }
    }

    // --- constants ---

    /// Returns π rounded to `precision` bits.
    pub fn pi(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, pi_at)
    }

    /// Returns ln 2 rounded to `precision` bits.
    pub fn ln2(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, ln2_at)
    }

    /// Returns Euler's number e rounded to `precision` bits.
    pub fn e(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, |w| exp_at(&iflt(1, w), w))
    }

    /// Returns the Euler–Mascheroni constant γ ≈ 0.5772 rounded to `precision`
    /// bits (Mathematica's `EulerGamma`).
    pub fn euler_gamma(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, gamma_at)
    }

    /// Returns Catalan's constant G ≈ 0.9160 rounded to `precision` bits
    /// (Mathematica's `Catalan`).
    pub fn catalan(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, catalan_at)
    }

    /// γ through the original term-by-term Brent–McMillan loop at every
    /// precision. Differential reference and benchmark baseline for the
    /// binary-split path that [`euler_gamma`](Self::euler_gamma) dispatches to.
    #[doc(hidden)]
    pub fn euler_gamma_series_reference(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, gamma_series_at)
    }

    /// γ through the binary-split refined Brent–McMillan sums at every
    /// precision (ignoring the dispatch threshold). Differential/bench hook.
    #[doc(hidden)]
    pub fn euler_gamma_bsplit(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, gamma_bsplit_at)
    }

    /// Catalan's constant through the original Ramanujan series (term by term,
    /// plus π, √3 and a logarithm) at every precision. Differential reference
    /// and benchmark baseline for the binary-split path.
    #[doc(hidden)]
    pub fn catalan_series_reference(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, catalan_series_at)
    }

    /// Catalan's constant through the binary-split Pilehrood series at every
    /// precision (ignoring the dispatch threshold). Differential/bench hook.
    #[doc(hidden)]
    pub fn catalan_bsplit(precision: u64, mode: RoundingMode) -> Float {
        Float::ziv(precision, mode, catalan_bsplit_at)
    }

    // --- functions ---

    /// Returns `e^self`, correctly rounded. `exp(±∞)`/`exp(0)` handled per IEEE.
    ///
    /// # Panics
    /// Panics if the exponent overflows or rounding cannot be certified
    /// within `precision + 65536` working bits (at most `2^30 − 1`).
    /// See [`Float::checked_exp_with_limit`] for fallible evaluation.
    pub fn exp(&self, precision: u64, mode: RoundingMode) -> Float {
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(true) => Float::zero(precision),
            Repr::Inf(false) => Float::infinity(precision),
            Repr::Zero(_) => Float::from_int(&Int::ONE, precision, mode),
            Repr::Normal { .. } => self
                .checked_exp_with_limit(
                    precision,
                    mode,
                    precision.saturating_add(CERTIFICATION_GUARD),
                )
                .expect("exp evaluation failed"),
        }
    }

    /// Returns the natural logarithm `ln(self)`, correctly rounded. `ln(x<0)` is
    /// NaN, `ln(0)` is `−∞`, `ln(+∞)` is `+∞`.
    ///
    /// # Panics
    /// Panics if the exponent overflows or rounding cannot be certified
    /// within `precision + 65536` working bits (at most `2^30 − 1`).
    /// See [`Float::checked_ln_with_limit`] for fallible evaluation.
    pub fn ln(&self, precision: u64, mode: RoundingMode) -> Float {
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(false) => Float::infinity(precision),
            Repr::Inf(true) => Float::nan(precision),
            Repr::Zero(_) => Float::neg_infinity(precision),
            Repr::Normal { neg: true, .. } => Float::nan(precision),
            Repr::Normal { .. } => self
                .checked_ln_with_limit(
                    precision,
                    mode,
                    precision.saturating_add(CERTIFICATION_GUARD),
                )
                .expect("ln evaluation failed"),
        }
    }

    /// Returns `sin(self)`, correctly rounded (finite arguments).
    ///
    /// # Panics
    /// Panics if the exponent overflows or rounding cannot be certified
    /// within `precision + 65536` working bits (at most `2^30 − 1`).
    /// See [`Float::checked_sin_with_limit`] for fallible evaluation.
    pub fn sin(&self, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        if self.is_zero() {
            return Float::zero_signed(self.is_sign_negative(), precision);
        }
        self.checked_sin_with_limit(
            precision,
            mode,
            precision.saturating_add(CERTIFICATION_GUARD),
        )
        .expect("sin evaluation failed")
    }

    /// Returns `cos(self)`, correctly rounded (finite arguments).
    ///
    /// # Panics
    /// Panics if the exponent overflows or rounding cannot be certified
    /// within `precision + 65536` working bits (at most `2^30 − 1`).
    /// See [`Float::checked_cos_with_limit`] for fallible evaluation.
    pub fn cos(&self, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        if self.is_zero() {
            return Float::from_int(&Int::ONE, precision, mode);
        }
        self.checked_cos_with_limit(
            precision,
            mode,
            precision.saturating_add(CERTIFICATION_GUARD),
        )
        .expect("cos evaluation failed")
    }

    /// Returns `tan(self)`, correctly rounded (finite arguments).
    ///
    /// # Panics
    /// Panics if the exponent overflows or rounding cannot be certified
    /// within `precision + 65536` working bits (at most `2^30 − 1`).
    /// See [`Float::checked_tan_with_limit`] for fallible evaluation.
    pub fn tan(&self, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        if self.is_zero() {
            return Float::zero_signed(self.is_sign_negative(), precision);
        }
        self.checked_tan_with_limit(
            precision,
            mode,
            precision.saturating_add(CERTIFICATION_GUARD),
        )
        .expect("tan evaluation failed")
    }

    // For |x| < 1/2, each of atan, asin, sinh, tanh, asinh and atanh
    // differs from x by less than |x|³. If this correction is smaller
    // than the common grid of the input and all rounding breakpoints,
    // only its sign matters. This includes exact and halfway inputs.
    fn cubic_correction(&self, p: u64, mode: RoundingMode, outward: bool) -> Option<Float> {
        if self.is_zero() {
            return Some(self.round(p, mode));
        }
        let Repr::Normal { sig, exp, neg } = &self.repr else {
            return None;
        };
        let e = i128::from(*exp) + i128::from(sig.bit_len()) - 1;
        if e >= -1 {
            return None;
        }
        let grid =
            (i128::from(*exp) + i128::from(sig.trailing_zeros())).min(e - i128::from(p.max(1)) - 1);
        if 3 * (e + 1) <= grid {
            Some(self.round_perturbed(*neg == outward, p.max(1), mode).0)
        } else {
            None
        }
    }

    /// Returns `atan(self)`.
    pub fn atan(&self, precision: u64, mode: RoundingMode) -> Float {
        if let Some(value) = self.cubic_correction(precision, mode, false) {
            return value;
        }
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(neg) => {
                // atan(±∞) = ±π/2
                let mode = match (*neg, mode) {
                    (true, RoundingMode::TowardNegative) => RoundingMode::TowardPositive,
                    (true, RoundingMode::TowardPositive) => RoundingMode::TowardNegative,
                    _ => mode,
                };
                let half_pi = Float::pi(precision, mode).scale_pow2(-1);
                if *neg { half_pi.neg() } else { half_pi }
            }
            Repr::Zero(_) => Float::zero_signed(self.is_sign_negative(), precision),
            Repr::Normal { .. } => {
                let x = self.clone();
                Float::ziv(precision, mode, move |w| atan_at(&x.round(w, NEAR), w))
            }
        }
    }

    /// Returns `sinh(self) = (eˣ − e⁻ˣ)/2`.
    pub fn sinh(&self, precision: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Float::nan(precision);
        }
        if self.is_infinite() {
            return self.clone().round(precision, mode);
        }
        if let Some(value) = self.cubic_correction(precision, mode, true) {
            return value;
        }
        let x = self.clone();
        Float::ziv(precision, mode, move |w| {
            // Subtraction loses about −log₂|x| bits.
            let w = w + cancellation_bits(&x, w);
            let ex = x.exp(w, NEAR);
            let emx = x.neg().exp(w, NEAR);
            ex.sub(&emx, w, NEAR).scale_pow2(-1)
        })
    }

    /// Returns `cosh(self) = (eˣ + e⁻ˣ)/2`.
    pub fn cosh(&self, precision: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Float::nan(precision);
        }
        if self.is_infinite() {
            return Float::infinity(precision);
        }
        if self.is_zero() {
            return iflt(1, precision);
        }
        // 0 < cosh(x)−1 < x² for |x| < 1/2.
        if 2 * (i128::from(float_msb(self)) + 1) < -i128::from(precision.max(1)) {
            return iflt(1, 1).round_perturbed(false, precision.max(1), mode).0;
        }
        let x = self.clone();
        Float::ziv(precision, mode, move |w| {
            let ex = x.exp(w, NEAR);
            let emx = x.neg().exp(w, NEAR);
            ex.add(&emx, w, NEAR).scale_pow2(-1)
        })
    }

    /// Returns `tanh(self) = sinh/cosh`.
    pub fn tanh(&self, precision: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Float::nan(precision);
        }
        if self.is_infinite() {
            return Float::from_int(&Int::from_i64(self.signum_i()), precision, mode);
        }
        if let Some(value) = self.cubic_correction(precision, mode, false) {
            return value;
        }
        // 0 < 1−tanh(|x|) < 2 exp(−2|x|).
        if self.abs() >= Float::from_int(&Int::from_u64(precision.saturating_add(3)), 64, NEAR) {
            return iflt(self.signum_i(), 1)
                .round_perturbed(!self.is_sign_negative(), precision.max(1), mode)
                .0;
        }
        let x = self.clone();
        Float::ziv(precision, mode, move |w| {
            x.sinh(w, NEAR).div(&x.cosh(w, NEAR), w, NEAR)
        })
    }

    /// Returns `asin(self)` (domain `[-1, 1]`; `NaN` outside).
    pub fn asin(&self, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        if let Some(value) = self.cubic_correction(precision, mode, true) {
            return value;
        }
        let x = self.clone();
        // asin(x) = atan(x / √(1 − x²)); |x| > 1 yields √(negative) = NaN.
        Float::ziv(precision, mode, move |w| {
            let one = Float::from_int(&Int::ONE, w, NEAR);
            // Preserve the distance to either endpoint before rounding.
            let denom = one
                .sub(&x, w, NEAR)
                .mul(&one.add(&x, w, NEAR), w, NEAR)
                .sqrt(w, NEAR);
            x.div(&denom, w, NEAR).atan(w, NEAR)
        })
    }

    /// Returns `acos(self) = π/2 − asin(self)`.
    pub fn acos(&self, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        let x = self.clone();
        Float::ziv(precision, mode, move |w| {
            // Half-angle form avoids π/2 − asin(x) cancellation.
            let one = iflt(1, w);
            one.sub(&x, w, NEAR)
                .div(&one.add(&x, w, NEAR), w, NEAR)
                .sqrt(w, NEAR)
                .atan(w, NEAR)
                .scale_pow2(1)
        })
    }

    /// Returns `atan2(self, x)` — the angle of the point `(x, self)` in
    /// `(-π, π]` for finite arguments.
    pub fn atan2(&self, x: &Float, precision: u64, mode: RoundingMode) -> Float {
        if self.is_nan() || x.is_nan() {
            return Float::nan(precision);
        }
        let (y, x) = (self.clone(), x.clone());
        Float::ziv(precision, mode, move |w| {
            let pi = Float::pi(w, NEAR);
            if x.is_zero() {
                // ±π/2 by the sign of y (0 if y is also zero).
                if y.is_zero() {
                    return Float::zero(w);
                }
                let hp = pi.scale_pow2(-1);
                return if y.is_sign_negative() { hp.neg() } else { hp };
            }
            let base = y.div(&x, w, NEAR).atan(w, NEAR);
            if !x.is_sign_negative() {
                base
            } else if !y.is_sign_negative() {
                base.add(&pi, w, NEAR)
            } else {
                base.sub(&pi, w, NEAR)
            }
        })
    }

    /// Returns `self` raised to the floating exponent `y` via `exp(y·ln self)`.
    /// Defined for `self > 0`; `self == 0` gives `0` (for `y > 0`), and `self < 0`
    /// gives `NaN`.
    pub fn pow(&self, y: &Float, precision: u64, mode: RoundingMode) -> Float {
        if self.is_nan() || y.is_nan() {
            return Float::nan(precision);
        }
        if y.is_zero() {
            return Float::from_int(&Int::ONE, precision, mode);
        }
        if self.is_zero() {
            return if y.is_sign_negative() {
                Float::infinity(precision)
            } else {
                Float::zero(precision)
            };
        }
        if self.is_sign_negative() {
            return Float::nan(precision);
        }
        if self == &iflt(1, 1) {
            return iflt(1, precision);
        }
        // Keep exact dyadic results, including ties, off the adaptive
        // path. Limit the intermediate power to at most one megabit.
        if let Repr::Normal { sig, exp, .. } = &self.repr
            && is_integral(y)
            && float_msb(y) < 63
        {
            let k = y.trunc().unwrap().to_i64().unwrap();
            let (odd, e) = strip_pow2(sig, *exp);
            if (k > 0 || odd.bit_len() == 1)
                && odd.bit_len().saturating_mul(k.unsigned_abs()) <= 1 << 20
            {
                let m = odd.pow(k.unsigned_abs());
                return Self::round_sig(false, Cow::Owned(m), e * i128::from(k), precision, mode)
                    .expect("Float exponent out of range")
                    .0;
            }
        }
        if y == &rflt(1, 2, 1) {
            return self.sqrt(precision, mode);
        }
        let (base, y) = (self.clone(), y.clone());
        Float::ziv(precision, mode, move |w| {
            y.mul(&base.ln(w, NEAR), w, NEAR).exp(w, NEAR)
        })
    }

    /// Returns `asinh(self) = ln(self + √(self² + 1))`.
    pub fn asinh(&self, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return self.clone().round(precision, mode);
        }
        if let Some(value) = self.cubic_correction(precision, mode, false) {
            return value;
        }
        let x = self.clone();
        Float::ziv(precision, mode, move |w| {
            let w = w + cancellation_bits(&x, w);
            let one = iflt(1, w);
            // Use odd symmetry to avoid subtraction at large negative x.
            let a = x.abs();
            let value = if i128::from(float_msb(&a)) * 2 > i128::from(w) + 8 {
                // |asinh(a)−ln(2a)| ≤ 1/(4a²). Avoid squaring a when
                // only the exponent of a² would be out of range.
                a.ln(w, NEAR).add(&ln2_at(w), w, NEAR)
            } else {
                let root = a.mul(&a, w, NEAR).add(&one, w, NEAR).sqrt(w, NEAR);
                a.add(&root, w, NEAR).ln(w, NEAR)
            };
            if x.is_sign_negative() {
                value.neg()
            } else {
                value
            }
        })
    }

    /// Returns `acosh(self) = ln(self + √(self² − 1))` for `self ≥ 1` (else
    /// `NaN`).
    pub fn acosh(&self, precision: u64, mode: RoundingMode) -> Float {
        if self.is_nan() {
            return Float::nan(precision);
        }
        let x = self.clone();
        Float::ziv(precision, mode, move |w| {
            let one = Float::from_int(&Int::ONE, w, NEAR);
            // acosh(x) = 2 asinh(sqrt((x−1)/2)), including near x=1.
            x.sub(&one, w, NEAR)
                .scale_pow2(-1)
                .sqrt(w, NEAR)
                .asinh(w, NEAR)
                .scale_pow2(1)
        })
    }

    /// Returns `atanh(self) = ½·ln((1 + self)/(1 − self))` for `|self| < 1`
    /// (else `±∞`/`NaN`).
    pub fn atanh(&self, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        if let Some(value) = self.cubic_correction(precision, mode, true) {
            return value;
        }
        let x = self.clone();
        Float::ziv(precision, mode, move |w| {
            let one = Float::from_int(&Int::ONE, w, NEAR);
            let w = w + cancellation_bits(&x, w);
            let ratio = one.add(&x, w, NEAR).div(&one.sub(&x, w, NEAR), w, NEAR);
            ratio.ln(w, NEAR).scale_pow2(-1)
        })
    }

    /// Returns the error function `erf(self) = (2/√π)∫₀ˣ e^{−t²} dt`.
    /// `erf` is odd, `erf(±0) = ±0` and `erf(±∞) = ±1`.
    ///
    /// Moderate arguments use the all-positive (Kummer) series
    /// `erf(x) = (2/√π) e^{−x²} Σ_{n≥0} 2ⁿ x^{2n+1} / (1·3·5···(2n+1))`
    /// (DLMF §7.6, no cancellation); large arguments use `1 − erfc(|x|)` via the
    /// DLMF §7.9 continued fraction.
    pub fn erf(&self, precision: u64, mode: RoundingMode) -> Float {
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(neg) => Float::from_int(
                if *neg { &Int::MINUS_ONE } else { &Int::ONE },
                precision,
                mode,
            ),
            Repr::Zero(_) => Float::zero_signed(self.is_sign_negative(), precision),
            Repr::Normal { .. } => {
                // erfc(a) < exp(−a²) for a≥1, so very large arguments
                // approach ±1 from inside without ever reaching it.
                if negligible_erfc(self, precision) {
                    return iflt(self.signum_i(), 1)
                        .round_perturbed(!self.is_sign_negative(), precision.max(1), mode)
                        .0;
                }
                Float::ziv(precision, mode, |w| erf_at(&self.round(w, NEAR), w))
            }
        }
    }

    /// Returns the complementary error function `erfc(self) = 1 − erf(self)`,
    /// using adaptive precision. `erfc(0) = 1`, `erfc(+∞) = 0`, `erfc(−∞) = 2`.
    ///
    /// For small `|x|` this is `1 − erf(|x|)` (adjusted for sign); for large
    /// `|x|` the DLMF §7.9 continued fraction is used directly, avoiding the
    /// catastrophic cancellation of `1 − erf` when `erf(x) ≈ 1`.
    pub fn erfc(&self, precision: u64, mode: RoundingMode) -> Float {
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(false) => Float::zero(precision),
            Repr::Inf(true) => Float::from_int(&Int::from_i64(2), precision, mode),
            Repr::Zero(_) => Float::from_int(&Int::ONE, precision, mode),
            Repr::Normal { .. } => {
                if self.is_sign_negative() && negligible_erfc(self, precision) {
                    return iflt(2, 1).round_perturbed(true, precision.max(1), mode).0;
                }
                // |erf(x)| < 2|x|. Keep the correction's direction
                // even when 1−erf(x) rounds to one at working precision.
                if i128::from(float_msb(self)) + 2 < -i128::from(precision.max(1)) {
                    return iflt(1, 1)
                        .round_perturbed(!self.is_sign_negative(), precision.max(1), mode)
                        .0;
                }
                Float::ziv(precision, mode, |w| erfc_at(&self.round(w, NEAR), w))
            }
        }
    }

    /// Returns the Riemann zeta function `ζ(self)` for a real argument.
    /// Uses Borwein's acceleration of the alternating eta function
    /// `η(s) = Σ_{k≥1} (−1)^{k−1} k^{−s} = (1 − 2^{1−s}) ζ(s)` (P. Borwein, 2000;
    /// Cohen–Rodriguez-Villegas–Zagier, 2000), converging geometrically with
    /// `~0.4·precision` terms, then `ζ(s) = η(s)/(1 − 2^{1−s})`.
    ///
    /// # Domain
    /// Supported for real `s > 0`, `s ≠ 1`. At the pole `s = 1` returns `+∞`;
    /// `ζ(0) = −1/2` is returned exactly; `s < 0` (and `−∞`) return NaN
    /// (unsupported — the functional equation is not implemented). `ζ(+∞) = 1`.
    /// Near `s = 1` the factor `1 − 2^{1−s}` is tiny, so extra working precision
    /// is spent on the final subtraction.
    pub fn zeta(&self, precision: u64, mode: RoundingMode) -> Float {
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(false) => Float::from_int(&Int::ONE, precision, mode),
            Repr::Inf(true) => Float::nan(precision),
            // ζ(0) = −1/2.
            Repr::Zero(_) => Float::from_rational(
                &Rational::new(Int::MINUS_ONE, Int::from_i64(2)),
                precision,
                mode,
            ),
            Repr::Normal { neg: true, .. } => Float::nan(precision),
            Repr::Normal { .. } => {
                // ζ has a simple pole at s = 1.
                if self.partial_cmp(&Float::from_int(&Int::ONE, self.precision, NEAR))
                    == Some(Ordering::Equal)
                {
                    return Float::infinity(precision);
                }
                // ζ(s)−1 ≤ 2^-s (1 + 2/(s−1)), by the integral test.
                if self >= &Float::from_int(&Int::from_u64(precision.saturating_add(5)), 64, NEAR) {
                    return iflt(1, 1).round_perturbed(false, precision.max(1), mode).0;
                }
                Float::ziv(precision, mode, |w| zeta_at(self, w))
            }
        }
    }

    /// Returns the gamma function `Γ(self)` for a real argument.
    ///
    /// # Algorithm
    /// Stirling's asymptotic series for `ln Γ(z)` (DLMF 5.11.1)
    ///
    /// ```text
    /// ln Γ(z) = (z − ½) ln z − z + ½ ln(2π) + Σ_{k≥1} B₂ₖ / (2k(2k−1) z^{2k−1})
    /// ```
    ///
    /// with the Bernoulli numbers `B₂ₖ` computed as exact rationals. The argument
    /// is first shifted upward, `Γ(x) = Γ(x+m)/(x(x+1)···(x+m−1))`, so that
    /// `z = x+m ≳ precision/4` makes the asymptotic tail fall below the target,
    /// and `Γ(x)` is recovered by `exp(ln Γ(x))`. For `x < ½` the reflection
    /// formula `Γ(x) Γ(1−x) = π / sin(πx)` (DLMF 5.5.3) maps the argument into the
    /// convergent region.
    ///
    /// # Domain
    /// Defined for all real `x` except the poles `x = 0, −1, −2, …`, which return
    /// NaN. `Γ(+∞) = +∞`; `Γ(−∞)` and NaN return NaN. Bounded positive integer
    /// arguments use `Γ(n) = (n−1)!` directly. The general case uses adaptive
    /// precision and has no certified rounding guarantee. Positive inputs
    /// of at least 2^63 exceed the exponent range and return +∞.
    pub fn gamma(&self, precision: u64, mode: RoundingMode) -> Float {
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(false) => Float::infinity(precision),
            Repr::Inf(true) => Float::nan(precision),
            // Γ has a pole at 0.
            Repr::Zero(_) => Float::nan(precision),
            Repr::Normal { .. } => {
                if is_integral(self) {
                    if self.is_sign_negative() {
                        return Float::nan(precision);
                    }
                    // Exact integer arguments may sit on a rounding
                    // boundary at every precision. Bound factorial work.
                    if float_msb(self) < 16 {
                        let k = self.trunc().unwrap().to_u64().unwrap();
                        return Float::from_int(&Int::factorial(k - 1), precision, mode);
                    }
                }
                Float::ziv(precision, mode, |w| gamma_fn_at(self, w))
            }
        }
    }

    /// Returns the natural logarithm of the gamma function `ln Γ(self)` for a
    /// real argument `x > 0`.
    ///
    /// Uses the same Stirling core as [`Float::gamma`] (see there). `ln Γ(1) =
    /// ln Γ(2) = 0`; `ln Γ(+∞) = +∞`; `x = 0` returns `+∞` (the pole). Arguments
    /// `x < 0` return NaN — this is the real log-gamma on the positive axis, not
    /// `ln|Γ|`.
    pub fn ln_gamma(&self, precision: u64, mode: RoundingMode) -> Float {
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(false) => Float::infinity(precision),
            Repr::Inf(true) => Float::nan(precision),
            Repr::Zero(_) => Float::infinity(precision),
            Repr::Normal { neg: true, .. } => Float::nan(precision),
            Repr::Normal { .. } => {
                if self == &iflt(1, 1) || self == &iflt(2, 1) {
                    return Float::zero(precision);
                }
                Float::ziv(precision, mode, |w| ln_gamma_at(self, w))
            }
        }
    }

    /// Returns the Bessel function of the first kind `Jₙ(self)` for integer order
    /// `n` and real argument `x`.
    ///
    /// # Algorithm
    /// The ascending power series (DLMF 10.2.2)
    ///
    /// ```text
    /// Jₙ(x) = Σ_{m≥0} (−1)ᵐ / (m! (m+n)!) · (x/2)^{2m+n}
    /// ```
    ///
    /// with `J₋ₙ(x) = (−1)ⁿ Jₙ(x)`. The common factor `(x/2)ⁿ/n!` is pulled out
    /// and the remaining sum is accumulated in scaled-integer arithmetic. Because
    /// the series is alternating it loses about `1.443·|x|` bits to cancellation
    /// (the partial sums reach `≈ e^{|x|}`), so that many guard bits are added.
    ///
    /// # Domain
    /// Any integer `n` and finite real `x`; `Jₙ(0) = 0` for `n ≠ 0`, `J₀(0) = 1`.
    /// Designed for moderate `|x|` (the guard budget grows linearly with
    /// `|x|`, so very large `|x|` is progressively more expensive). Non-finite `x`
    /// returns NaN.
    pub fn bessel_j(&self, n: i64, precision: u64, mode: RoundingMode) -> Float {
        self.bessel(n, precision, mode, true)
    }

    /// Returns the modified Bessel function of the first kind `Iₙ(self)` for
    /// integer order `n` and real argument `x`.
    ///
    /// Same ascending series as [`Float::bessel_j`] but without the `(−1)ᵐ` sign,
    /// so every term is positive and there is **no** cancellation (DLMF 10.25.2):
    ///
    /// ```text
    /// Iₙ(x) = Σ_{m≥0} 1 / (m! (m+n)!) · (x/2)^{2m+n}
    /// ```
    ///
    /// with `I₋ₙ(x) = Iₙ(x)`. `Iₙ(0) = 0` for `n ≠ 0`, `I₀(0) = 1`. Non-finite `x`
    /// returns NaN.
    pub fn bessel_i(&self, n: i64, precision: u64, mode: RoundingMode) -> Float {
        self.bessel(n, precision, mode, false)
    }

    /// Shared driver for [`Float::bessel_j`] (`alternating = true`) and
    /// [`Float::bessel_i`] (`alternating = false`).
    fn bessel(&self, n: i64, precision: u64, mode: RoundingMode, alternating: bool) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        let order = n.unsigned_abs();
        // Sign flip for negative order: J₋ₙ = (−1)ⁿ Jₙ, I₋ₙ = Iₙ.
        let flip = alternating && n < 0 && order % 2 == 1;
        if self.is_zero() {
            // Jₙ(0) = Iₙ(0) = 0 for n ≠ 0, and = 1 for n = 0.
            return if order == 0 {
                Float::from_int(&Int::ONE, precision, mode)
            } else {
                Float::zero(precision)
            };
        }
        let x = self.clone();
        let res = Float::ziv(precision, mode, move |w| {
            bessel_series_at(order, &x.round(w, NEAR), w, alternating)
        });
        if flip { res.neg() } else { res }
    }

    /// Returns the digamma function `ψ(x) = Γ'(x)/Γ(x)` for a real argument,
    /// using adaptive precision.
    ///
    /// # Algorithm
    /// The asymptotic series (DLMF 5.11.2)
    ///
    /// ```text
    /// ψ(z) ≈ ln z − 1/(2z) − Σ_{k≥1} B₂ₖ / (2k · z^{2k})
    /// ```
    ///
    /// with the Bernoulli numbers `B₂ₖ` as exact rationals. The argument is first
    /// shifted upward with the recurrence `ψ(x) = ψ(x+m) − Σ_{j=0}^{m−1} 1/(x+j)`
    /// so that `z = x+m ≳ precision/4` makes the asymptotic tail fall below the
    /// target. For `x < ½` the reflection `ψ(1−x) − ψ(x) = π·cot(πx)` (DLMF 5.5.4)
    /// maps the argument into the convergent region.
    ///
    /// # Domain
    /// Defined for all real `x` except the poles `x = 0, −1, −2, …`, which return
    /// NaN. `ψ(+∞) = +∞`; `ψ(−∞)` and NaN return NaN.
    pub fn digamma(&self, precision: u64, mode: RoundingMode) -> Float {
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(false) => Float::infinity(precision),
            Repr::Inf(true) => Float::nan(precision),
            Repr::Zero(_) => Float::nan(precision),
            Repr::Normal { .. } => {
                if is_nonpos_int(self) {
                    return Float::nan(precision);
                }
                Float::ziv(precision, mode, |w| digamma_at(self, w))
            }
        }
    }

    /// Returns the polygamma function `ψ⁽ⁿ⁾(x)`, the `n`-th derivative of the
    /// digamma function, for a real argument. `n = 0` is the
    /// digamma function itself.
    ///
    /// # Algorithm
    /// For `n ≥ 1` the asymptotic series (DLMF 5.15.8)
    ///
    /// ```text
    /// ψ⁽ⁿ⁾(z) ≈ (−1)^{n−1} [ (n−1)!/zⁿ + n!/(2 z^{n+1})
    ///                       + Σ_{k≥1} B₂ₖ (2k+n−1)!/(2k)! / z^{2k+n} ]
    /// ```
    ///
    /// with an upward argument shift `ψ⁽ⁿ⁾(x) = ψ⁽ⁿ⁾(x+m) − (−1)ⁿ n! Σ_{j<m}
    /// 1/(x+j)^{n+1}` (DLMF 5.15.5) pushing `z = x+m` large. Both pieces carry the
    /// sign `(−1)^{n−1}`, so no cancellation occurs.
    ///
    /// # Domain
    /// Defined for all real `x` except the poles `x = 0, −1, −2, …`, which return
    /// NaN. For `n ≥ 1`, `ψ⁽ⁿ⁾(+∞) = 0`; `ψ⁽ⁿ⁾(−∞)` and NaN return NaN.
    pub fn polygamma(&self, n: u64, precision: u64, mode: RoundingMode) -> Float {
        if n == 0 {
            return self.digamma(precision, mode);
        }
        match &self.repr {
            Repr::NaN => Float::nan(precision),
            Repr::Inf(false) => Float::zero(precision),
            Repr::Inf(true) => Float::nan(precision),
            Repr::Zero(_) => Float::nan(precision),
            Repr::Normal { .. } => {
                if is_nonpos_int(self) {
                    return Float::nan(precision);
                }
                Float::ziv(precision, mode, |w| polygamma_at(n, self, w))
            }
        }
    }

    /// Returns the beta function `B(a, b) = Γ(a)Γ(b)/Γ(a+b)`.
    ///
    /// # Algorithm
    /// Computed as `sign · exp(ln|Γ(a)| + ln|Γ(b)| − ln|Γ(a+b)|)` so intermediate
    /// gamma values never overflow, with the sign recovered from the three signs
    /// of `Γ` (via reflection for negative arguments; DLMF 5.5.3).
    ///
    /// # Domain
    /// Defined for all real `a`, `b` where neither `a` nor `b` is a non-positive
    /// integer (a pole of `Γ` in the numerator), which return NaN; if only `a+b`
    /// is a non-positive integer the result is `0` (the denominator pole). NaN or
    /// infinite arguments return NaN.
    pub fn beta(a: &Float, b: &Float, precision: u64, mode: RoundingMode) -> Float {
        if !a.is_finite() || !b.is_finite() {
            return Float::nan(precision);
        }
        if is_nonpos_int(a) || is_nonpos_int(b) {
            return Float::nan(precision);
        }
        // Denominator pole `Γ(a+b)` with a finite numerator ⇒ `B = 0` exactly.
        // A fractional sum can only be integral if both inputs have
        // the same least binary place. One extra bit covers the carry.
        if (a.is_sign_negative() || b.is_sign_negative()) && !is_integral(a) && !is_integral(b) {
            let (sum, exact) = a.add_ternary(b, a.precision.max(b.precision) + 1, NEAR);
            if exact == Ordering::Equal && is_nonpos_int(&sum) {
                return Float::zero(precision);
            }
        }
        let one = iflt(1, 1);
        if a == &one {
            return one.div(b, precision, mode);
        }
        if b == &one {
            return one.div(a, precision, mode);
        }
        Float::ziv(precision, mode, |w| beta_at(a, b, w))
    }

    /// Returns the Bessel function of the second kind `Yₙ(self)` for integer order
    /// `n` and real argument `x > 0`.
    ///
    /// # Algorithm
    /// The ascending series (DLMF 10.8.1)
    ///
    /// ```text
    /// Yₙ(x) = (2/π) ln(x/2) Jₙ(x)
    ///         − (1/π) Σ_{k=0}^{n−1} (n−k−1)!/k! (x/2)^{2k−n}
    ///         − (1/π) Σ_{k≥0} (−1)ᵏ (ψ(k+1)+ψ(n+k+1)) / (k!(n+k)!) (x/2)^{2k+n}
    /// ```
    ///
    /// with `ψ(k+1) = −γ + Hₖ` (Euler–Mascheroni constant, harmonic numbers). The
    /// second series is alternating and its partial sums reach `≈ e^{|x|}`, so
    /// about `1.443·|x|` guard bits are added for the cancellation. `Y₋ₙ =
    /// (−1)ⁿ Yₙ`.
    ///
    /// # Domain
    /// Any integer `n` and real `x > 0`. Designed for moderate `x` (the
    /// guard budget grows linearly with `x`, so very large `x` is progressively
    /// more expensive — in practice good to `x` of a few hundred at reasonable
    /// precision). `Yₙ(0) = −∞`; `x < 0` and non-finite `x` return NaN.
    pub fn bessel_y(&self, n: i64, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        if self.is_zero() {
            return Float::neg_infinity(precision);
        }
        if self.is_sign_negative() {
            return Float::nan(precision);
        }
        let order = n.unsigned_abs();
        let flip = n < 0 && order % 2 == 1;
        let x = self.clone();
        let res = Float::ziv(precision, mode, move |w| {
            bessel_y_at(order, &x.round(w, NEAR), w)
        });
        if flip { res.neg() } else { res }
    }

    /// Returns the modified Bessel function of the second kind `Kₙ(self)` for
    /// integer order `n` and real argument `x > 0`.
    ///
    /// # Algorithm
    /// The ascending series (DLMF 10.31.1)
    ///
    /// ```text
    /// Kₙ(x) = ½ (x/2)^{−n} Σ_{k=0}^{n−1} (n−k−1)!/k! (−x²/4)ᵏ
    ///         + (−1)^{n+1} ln(x/2) Iₙ(x)
    ///         + (−1)ⁿ ½ (x/2)ⁿ Σ_{k≥0} (ψ(k+1)+ψ(n+k+1)) / (k!(n+k)!) (x²/4)ᵏ
    /// ```
    ///
    /// with `ψ(k+1) = −γ + Hₖ`. The `ln(x/2) Iₙ(x)` term grows like `e^{x}` while
    /// `Kₙ(x) ~ e^{−x}`, so the pieces cancel to `≈ 2.885·x` bits; that many guard
    /// bits are added. `K₋ₙ = Kₙ`.
    ///
    /// # Domain
    /// Any integer `n` and real `x > 0`. Designed for moderate `x` (the
    /// guard budget grows linearly with `x` — in practice good to `x` of about a
    /// hundred at reasonable precision, less for very large `x`). `Kₙ(0) = +∞`;
    /// `x < 0` and non-finite `x` return NaN.
    pub fn bessel_k(&self, n: i64, precision: u64, mode: RoundingMode) -> Float {
        if !self.is_finite() {
            return Float::nan(precision);
        }
        if self.is_zero() {
            return Float::infinity(precision);
        }
        if self.is_sign_negative() {
            return Float::nan(precision);
        }
        let order = n.unsigned_abs();
        let x = self.clone();
        Float::ziv(precision, mode, move |w| {
            bessel_k_at(order, &x.round(w, NEAR), w)
        })
    }

    /// Sign as `i64` (`-1`/`0`/`1`), for internal use.
    fn signum_i(&self) -> i64 {
        match self.sign() {
            Sign::Negative => -1,
            Sign::Zero => 0,
            Sign::Positive => 1,
        }
    }
}

/// Retry when the estimate is close to a rounding boundary. Halve
/// the guard-bit count to leave room for intermediate roundoff. The
/// margin as a fraction of an output ulp must shrink on each retry.
fn round_ziv(val: &Float, prec: u64, mode: RoundingMode) -> Option<Float> {
    match &val.repr {
        Repr::Normal { sig, .. } => {
            let w = sig.bit_len();
            if w <= prec {
                return Some(val.round(prec, mode));
            }
            let drop = w - prec;
            const CHECK: u64 = 24;
            if drop <= CHECK + 1 {
                return None;
            }
            let low = sig.low_bits(drop);
            let margin = Nat::one().shl(drop / 2);
            let full = Nat::one().shl(drop);
            let ambiguous = if mode == RoundingMode::Nearest {
                let half = Nat::one().shl(drop - 1);
                let dist = if low >= half {
                    low.checked_sub(&half).unwrap()
                } else {
                    half.checked_sub(&low).unwrap()
                };
                dist < margin
            } else {
                low < margin || full.checked_sub(&low).unwrap() < margin
            };
            if ambiguous {
                None
            } else {
                Some(val.round(prec, mode))
            }
        }
        // NaN / ±∞ / ±0 are exact.
        _ => Some(val.round(prec, mode)),
    }
}

/// The working scale for an odd Taylor sum on `0 ≤ x < 1` at precision `w`, or
/// `None` when the series collapses to its first term. The scale is anchored
/// to `x`'s magnitude so a small argument keeps `w`-bit *relative* precision
/// (a fixed absolute scale would silently hand Ziv an inaccurate value).
fn odd_series_scale(x: &Float, w: u64) -> Option<u64> {
    if x.is_zero() {
        return None;
    }
    let e = float_msb(x);
    // The next term is below x·2^(2e); once that clears the guarded target
    // precision, x itself is the correctly-rounded-enough sum.
    if e <= -(w as i64) / 2 - 28 {
        return None;
    }
    Some(w + 32 + (-e).max(0) as u64)
}

/// Working precisions at or above this evaluate the odd `atanh`/`atan` series by
/// rectangular splitting ([`odd_series_rect`]); below it the term-by-term
/// `atanh_series_simple`/[`atan_series_simple`] win. From `bench_transc_rect`:
/// ~0.9× at 1024, ~1.2–1.3× at 1536, rising to ~5–6× at 64k.
const ODD_SERIES_RECT_THRESHOLD: u64 = 1536;

/// `atanh(x) = x + x³/3 + x⁵/5 + …` at working precision `w` (needs
/// `0 ≤ x < 1`; the `ln` reduction supplies `x ≤ 1/3`). Dispatches to the
/// `O(√T)` rectangular series at high precision and the `O(T)` term-by-term
/// series below the crossover; both round through the same Ziv wrapper.
#[cfg(test)]
fn atanh_series(x: &Float, w: u64) -> Float {
    if w >= ODD_SERIES_RECT_THRESHOLD {
        odd_series_rect(x, w, false)
    } else {
        atanh_series_simple(x, w)
    }
}

/// Term-by-term `atanh` series in scaled integer arithmetic: per term one small
/// multiply plus one single-limb division instead of full Float operations.
#[cfg(test)]
fn atanh_series_simple(x: &Float, w: u64) -> Float {
    debug_assert!(!x.is_sign_negative(), "atanh series needs x >= 0");
    let Some(n) = odd_series_scale(x, w) else {
        return x.round(w, NEAR);
    };
    let xs = scaled_int(x, n as i64).magnitude();
    let x2 = xs.square().shr(n);
    let mut pow = xs.clone();
    let mut sum = xs;
    let mut k = 1u64;
    loop {
        pow = pow.mul(&x2).shr(n);
        let term = pow.div_rem(&Nat::from_u64(2 * k + 1)).expect("odd > 0").0;
        if term.is_zero() {
            break;
        }
        sum = sum.add(&term);
        k += 1;
    }
    Float::round_raw(false, sum, -(n as i64), w, NEAR).0
}

/// `atan(x) = x − x³/3 + x⁵/5 − …` at working precision `w` (needs
/// `0 ≤ x ≤ 1/4`, supplied by the halving reduction). Dispatches like
/// `atanh_series` between the rectangular and term-by-term series.
fn atan_series(x: &Float, w: u64) -> Float {
    if w >= ODD_SERIES_RECT_THRESHOLD {
        odd_series_rect(x, w, true)
    } else {
        atan_series_simple(x, w)
    }
}

/// Term-by-term `atan` series in scaled integer arithmetic like
/// `atanh_series_simple`.
fn atan_series_simple(x: &Float, w: u64) -> Float {
    debug_assert!(!x.is_sign_negative(), "atan series needs x >= 0");
    let Some(n) = odd_series_scale(x, w) else {
        return x.round(w, NEAR);
    };
    let xs = scaled_int(x, n as i64).magnitude();
    let x2 = xs.square().shr(n);
    let mut pow = xs.clone();
    let mut sum = xs;
    let mut k = 1u64;
    let mut sub = true;
    loop {
        pow = pow.mul(&x2).shr(n);
        let term = pow.div_rem(&Nat::from_u64(2 * k + 1)).expect("odd > 0").0;
        if term.is_zero() {
            break;
        }
        sum = if sub {
            sum.checked_sub(&term)
                .expect("alternating partial sums stay non-negative")
        } else {
            sum.add(&term)
        };
        sub = !sub;
        k += 1;
    }
    Float::round_raw(false, sum, -(n as i64), w, NEAR).0
}

/// The odd series `x·Σ_{k≥0} σ_k x^{2k}/(2k+1)` (`atanh` for `σ_k = +1`, `atan`
/// for `σ_k = (−1)^k`) evaluated by **rectangular splitting** on `z = x²`. The
/// bracket `Σ_k σ_k z^k/(2k+1)` has term ratio `t_k/t_{k-1} = ±z·(2k−1)/(2k+1)`
/// (numerator factor `p(k)=2k−1`, denominator `q(k)=2k+1`), so it feeds directly
/// into [`power_series_rect`]. Same working scale `2^-n` and single final
/// rounding of the scaled `x·bracket` as the term-by-term versions, so the
/// correctly-rounded result is identical.
fn odd_series_rect(x: &Float, w: u64, alternating: bool) -> Float {
    debug_assert!(!x.is_sign_negative(), "odd series needs x >= 0");
    let Some(n) = odd_series_scale(x, w) else {
        return x.round(w, NEAR);
    };
    let xs = scaled_int(x, n as i64).magnitude();
    let z = xs.square().shr(n); // x² · 2^n
    let t = series_term_count(&z, n, |k| 2 * k - 1, |k| 2 * k + 1);
    let c = rect_block_width(t);
    let powers = scaled_powers(&z, n, c);
    let bracket = power_series_rect(
        n,
        c,
        &powers,
        alternating,
        true,
        |k| 2 * k - 1,
        |k| 2 * k + 1,
    );
    // sum = x · bracket, at scale 2^-n, rounded once (matches the simple series).
    let sum = xs.mul(&bracket).shr(n);
    Float::round_raw(false, sum, -(n as i64), w, NEAR).0
}

/// `⌊atan(1/q)·2^n⌋` (within a couple of ulps) via the Taylor series
/// `atan(1/q) = (1/q)·Σ (−1)^k/((2k+1)·q^2k)`, evaluated exactly by binary
/// splitting and finished with one scaled division. Requires `q² ≤ u64::MAX`.
///
/// The single truncated division loses < 1 ulp and the tail of the truncated
/// alternating series is below 1 ulp, well under the callers' guard bits.
fn atan_recip_scaled(q: u64, n: u64) -> Nat {
    let q2 = q * q;
    // Terms shrink by q² ≥ 2^l per step, so n/l + 2 of them bound the tail
    // below 2^-n (floor(log2 q²) only makes the count conservative).
    let l = 63 - q2.leading_zeros() as u64;
    let k = n / l + 2;
    let (num, o, p) = split_atan_sum(0, k, q2, true);
    // Σ = N·q²/(P·O), so atan(1/q) = Σ/q = N·q/(P·O).
    debug_assert!(num.is_positive(), "atan series sum must stay positive");
    num.magnitude()
        .mul(&Nat::from_u64(q))
        .shl(n)
        .div_rem(&p.mul(&o))
        .expect("denominator > 0")
        .0
}

/// π via Machin's formula, `16·atan(1/5) − 4·atan(1/239)`, at precision `w`,
/// evaluated in scaled integer arithmetic.
/// Rounds a precomputed constant `sig / 2^CONST_BITS` to `w` bits, using only the
/// top (significant) limbs. `sig` is little-endian, so its high limbs are last.
fn from_const(sig: &[u64], w: u64) -> Float {
    let keep = (((w + 16) / 64 + 2) as usize).min(sig.len());
    let drop = sig.len() - keep;
    let mag = Nat::from_limbs(&sig[drop..]);
    let exp = drop as i64 * 64 - crate::float_consts::CONST_BITS as i64; // value ≈ mag·2^exp
    Float::round_raw(false, mag, exp, w, NEAR).0
}

/// Euler–Mascheroni constant γ via the Brent–McMillan formula
/// `γ = A(N)/B(N) − ln N`, where `B = Σ (Nᵏ/k!)²` and `A = Σ (Nᵏ/k!)²·Hₖ` with
/// `Hₖ` the k-th harmonic number. The truncation error is `O(e^{-4N})`, so
/// `N = ⌈0.18·n⌉` (with `4N > n·ln2`) drives it below `2⁻ⁿ`. Term by term,
/// `O(n·M(n))`: used below [`GAMMA_BSPLIT_THRESHOLD`] and as the differential
/// reference for [`gamma_bsplit_at`].
fn gamma_series_at(w: u64) -> Float {
    let n = w + 32;
    let bign = (n as i64) * 185 / 1024 + 8; // ≈ 0.18·n, so 4N > n·ln2
    let scale = Int::ONE.mul_2k(n); // 2ⁿ
    let n2 = Int::from_i64(bign * bign);
    let mut t = scale.clone(); // T₀ = (N⁰/0!)²·2ⁿ = 2ⁿ
    let mut b = t.clone(); // B·2ⁿ
    let mut hs = Int::ZERO; // Hₖ·2ⁿ (H₀ = 0)
    let mut a = Int::ZERO; // A·2ⁿ
    let mut k = 1i64;
    loop {
        // Tₖ = Tₖ₋₁·N²/k², Hₖ = Hₖ₋₁ + 1/k.
        t = t.mul(&n2).div_trunc(&Int::from_i64(k * k));
        if t.is_zero() {
            break;
        }
        hs = hs.add(&scale.div_trunc(&Int::from_i64(k)));
        b = b.add(&t);
        // A·2ⁿ += Tₖ·Hₖ = (Tₖ·2ⁿ)·(Hₖ·2ⁿ)/2ⁿ / 2ⁿ.
        a = a.add(&t.mul(&hs).div_2k_trunc(n));
        k += 1;
    }
    let af = Float::round_raw(false, a.magnitude(), -(n as i64), n, NEAR).0;
    let bf = Float::round_raw(false, b.magnitude(), -(n as i64), n, NEAR).0;
    let lnn = Float::from_int(&Int::from_i64(bign), n, NEAR).ln(n, NEAR);
    af.div(&bf, n, NEAR).sub(&lnn, w, NEAR)
}

/// Catalan's constant `G = (π/8)·ln(2+√3) + (3/8)·Σ_{k≥0} 1/((2k+1)²·C(2k,k))`.
/// The sum converges geometrically (`C(2k,k) ~ 4ᵏ`), so `~n/2` terms suffice.
/// Superseded by [`catalan_bsplit_at`]; kept as its differential reference.
fn catalan_series_at(w: u64) -> Float {
    let n = w + 32;
    let mut term = Int::ONE.mul_2k(n); // k=0: 1·2ⁿ
    let mut sum = term.clone();
    let mut k = 1i64;
    loop {
        // termₖ = termₖ₋₁·(2k−1)·k / (2·(2k+1)²).
        let num = Int::from_i64((2 * k - 1) * k);
        let den = Int::from_i64(2 * (2 * k + 1) * (2 * k + 1));
        term = term.mul(&num).div_trunc(&den);
        if term.is_zero() {
            break;
        }
        sum = sum.add(&term);
        k += 1;
    }
    let s = Float::round_raw(false, sum.magnitude(), -(n as i64), n, NEAR).0;
    let sqrt3 = Float::from_int(&Int::from_i64(3), n, NEAR).sqrt(n, NEAR);
    let ln_term = Float::from_int(&Int::from_i64(2), n, NEAR)
        .add(&sqrt3, n, NEAR)
        .ln(n, NEAR);
    let eight = Float::from_int(&Int::from_i64(8), n, NEAR);
    let term1 = pi_at(n).mul(&ln_term, n, NEAR).div(&eight, n, NEAR);
    let term2 = s
        .mul(&Float::from_int(&Int::from_i64(3), n, NEAR), n, NEAR)
        .div(&eight, n, NEAR);
    term1.add(&term2, w, NEAR)
}

/// Binary-splitting node for a positive hypergeometric-type sum
/// `Σ_{j=a}^{b-1} c(j)·Π_{i=a}^{j} p(i)/q(i)`: returns `(P, Q, T)` with
/// `P = Π p(i)`, `Q = Π q(i)` over the range and the partial sum equal to `T/Q`
/// (Haible–Papanikolaou's `P, Q, T` recursion with `a(n) = c(n)`, `b(n) = 1`).
///
/// Merging `[a,m)` and `[m,b)` uses `T = T₁·Q₂ + P₁·T₂`, so every product is
/// balanced and the whole sum costs `O(M(n)·log² n)`. `P` of the rightmost node
/// is never needed by the caller; computing it anyway keeps the code simple.
fn split_pqt<FP, FQ, FC>(a: u64, b: u64, p: &FP, q: &FQ, c: &FC) -> (Nat, Nat, Nat)
where
    FP: Fn(u64) -> Nat,
    FQ: Fn(u64) -> Nat,
    FC: Fn(u64) -> Nat,
{
    if b - a == 1 {
        let pa = p(a);
        let t = pa.mul(&c(a));
        return (pa, q(a), t);
    }
    let m = a + (b - a) / 2;
    let (p1, q1, t1) = split_pqt(a, m, p, q, c);
    let (p2, q2, t2) = split_pqt(m, b, p, q, c);
    let t = t1.mul(&q2).add(&p1.mul(&t2));
    (p1.mul(&p2), q1.mul(&q2), t)
}

/// Working precisions at or above this evaluate γ with the binary-split refined
/// Brent–McMillan sums ([`gamma_bsplit_at`]); below it the original term-by-term
/// loop ([`gamma_series_at`]) is used. Measured with `examples/const_bench.rs`:
/// the binary-split path is ~0.9× at 112 working bits (public 64), ~1.1× from
/// 144 (public 96), 2.4× at public 1 kbit, 25× at 16 kbit and 85× at 64 kbit.
const GAMMA_BSPLIT_THRESHOLD: u64 = 144;

/// Catalan's constant. The binary-split Pilehrood series ([`catalan_bsplit_at`])
/// beat the original Ramanujan-series code ([`catalan_series_at`]) at every
/// measured precision (≈4.4× from 32 bits up, 7.4× at 64 kbit; see
/// `examples/const_bench.rs`), so there is no crossover.
fn catalan_at(w: u64) -> Float {
    catalan_bsplit_at(w)
}

fn gamma_at(w: u64) -> Float {
    if w >= GAMMA_BSPLIT_THRESHOLD {
        gamma_bsplit_at(w)
    } else {
        gamma_series_at(w)
    }
}

/// Catalan's constant from the Pilehrood (Gosper) series
/// `G = (1/64)·Σ_{k≥1} 256ᵏ·(580k² − 184k + 15) / (k³·(2k−1)·C(6k,3k)·C(6k,4k)·C(4k,2k))`
/// (K. & T. Hessami Pilehrood, *Series acceleration formulas for beta values*,
/// DMTCS 2010), evaluated exactly by binary splitting — no π, √3 or ln needed.
///
/// With `j = k − 1 ≥ 0` the summand is `c(j)·Π_{i=0}^{j} p(i)/q(i)` where
/// `c(j) = 580j² + 976j + 411`, `p(0) = 32`, `p(i) = 32·i³·(2i−1)`,
/// `q(i) = 9·(6i+1)²·(6i+5)²` (from `C(6k,3k)·C(6k,4k)·C(4k,2k) =
/// (6k)!²/((3k)!²·(2k)!³)`). Every ratio `p(i)/q(i)` is below `1/182 < 2^-7.5`,
/// so `n/7 + 4` terms push the (positive, geometrically decaying) tail far below
/// `2^-n` relative to `G`.
fn catalan_bsplit_at(w: u64) -> Float {
    let n = w + 32;
    let k = n / 7 + 4;
    let p = |i: u64| -> Nat {
        if i == 0 {
            Nat::from_u64(32)
        } else {
            let i = i as u128;
            Nat::from_u128(32 * i * i * i * (2 * i - 1))
        }
    };
    let q = |i: u64| -> Nat {
        let i = i as u128;
        let a = (6 * i + 1) * (6 * i + 5);
        Nat::from_u128(9 * a * a)
    };
    let c = |j: u64| -> Nat {
        let j = j as u128;
        Nat::from_u128(580 * j * j + 976 * j + 411)
    };
    assert!(
        k < (1 << 24),
        "Catalan precision beyond the u128 leaf bounds"
    );
    let (_, qq, t) = split_pqt(0, k, &p, &q, &c);
    // G = T / (64·Q).
    let g = t.shl(n).div_rem(&qq).expect("denominator > 0").0;
    Float::round_raw(false, g, -(n as i64) - 6, w, NEAR).0
}

/// Binary-splitting node for the Brent–McMillan sums over `k ∈ [a, b)`, with
/// relative terms `r(k) = Π_{j=a}^{k} N²/j²` and relative harmonic sums
/// `h(k) = Σ_{j=a}^{k} 1/j`. Returns `(P, D, T, C, V)` where `P = N^{2(b−a)}`,
/// `D = Π j`, `Q = D²` (implicit), `Σ r(k) = T/Q`, `Σ 1/j = C/D` and
/// `Σ r(k)·h(k) = V/(Q·D)`.
///
/// Merging uses `T = T₁Q₂ + P₁T₂`, `C = C₁D₂ + C₂D₁` and
/// `V = V₁Q₂D₂ + P₁(V₂D₁ + C₁D₂T₂)` (from `r = R₁·r₂`, `h = H₁ + h₂` on the right
/// half).
fn split_bm(a: u64, b: u64, n2: &Nat) -> (Nat, Nat, Nat, Nat, Nat) {
    if b - a == 1 {
        // r = N²/a², h = 1/a: T = N², C = 1, V = N².
        return (
            n2.clone(),
            Nat::from_u64(a),
            n2.clone(),
            Nat::from_u64(1),
            n2.clone(),
        );
    }
    let m = a + (b - a) / 2;
    let (p1, d1, t1, c1, v1) = split_bm(a, m, n2);
    let (p2, d2, t2, c2, v2) = split_bm(m, b, n2);
    let q2 = d2.square();
    let c1d2 = c1.mul(&d2);
    let t = t1.mul(&q2).add(&p1.mul(&t2));
    let v = v1
        .mul(&q2.mul(&d2))
        .add(&p1.mul(&v2.mul(&d1).add(&c1d2.mul(&t2))));
    let c = c1d2.add(&c2.mul(&d1));
    (p1.mul(&p2), d1.mul(&d2), t, c, v)
}

/// Euler–Mascheroni γ via the refined Brent–McMillan formula (Brent & McMillan
/// 1980, algorithm B3)
/// `γ = A/B − W/B² − ln N + O(e^{−8N})`, with `B = Σ_{k≥0} (Nᵏ/k!)²`,
/// `A = Σ_{k≥0} (Nᵏ/k!)²·Hₖ` and `W = (1/(4N))·Σ_{k=0}^{2N} (2k)!³/(k!⁴·(16N)^{2k})`,
/// all three sums evaluated exactly by binary splitting.
///
/// `N = ⌈(n+8)·ln2/8⌉ + 1` makes `e^{−8N} < 2^{−n−8}` (the refined error was
/// measured below `e^{−8N}` for N = 10…80). The `A`, `B` terms relative to `B`
/// are `≈ e^{−2N(α ln α − α + 1)}` at `k = αN`; `α = 5` gives `e^{−8.09N}`, and
/// the 16 extra terms (each ≤ 1/25 of the previous) cover the `Hₖ` factor.
fn gamma_bsplit_at(w: u64) -> Float {
    let n = w + 32;
    let bign = ((n + 8) * 710).div_ceil(8192) + 1; // 710/8192 > ln2/8
    let kmax = 5 * bign + 16;
    let n2 = Nat::from_u64(bign).square();
    // A/B = V/(D·(Q+T)) over k = 1..kmax (the k = 0 term is B's leading 1).
    let (_, d, t, _, v) = split_bm(1, kmax + 1, &n2);
    let q = d.square();
    let qt = q.add(&t);
    let wp = n + 16;
    // The exact integers run to several times `n` bits; round each to `wp`
    // bits before combining (a handful of half-ulp errors at `wp = n + 16`).
    let fl = |x: &Nat| Float::from_int(&Int::from(x.clone()), wp, NEAR);
    let qf = fl(&q);
    let qtf = fl(&qt);
    let a_over_b = fl(&v).div(&fl(&d).mul(&qtf, wp, NEAR), wp, NEAR);
    // W·4N = 1 + Σ_{k=1}^{2N} Π (2j−1)³/(32N²j)  →  (Qw + Tw)/Qw.
    let n2x32 = n2.shl(5);
    let (_, qw, tw) = split_pqt(
        1,
        2 * bign + 1,
        &|j: u64| Nat::from_u64(2 * j - 1).pow(3),
        &|j: u64| n2x32.mul(&Nat::from_u64(j)),
        &|_| Nat::from_u64(1),
    );
    // W/B² = (Qw + Tw)/(4N·Qw) · Q²/(Q+T)².
    let binv = qf.div(&qtf, wp, NEAR); // 1/B
    let wv = fl(&qw.add(&tw)).div(&fl(&qw.mul(&Nat::from_u64(4 * bign))), wp, NEAR);
    let corr = wv.mul(&binv.mul(&binv, wp, NEAR), wp, NEAR);
    let lnn = Float::from_int(&Int::from_u64(bign), wp, NEAR).ln(wp, NEAR);
    a_over_b
        .sub(&corr, wp, NEAR)
        .sub(&lnn, wp, NEAR)
        .round(w, NEAR)
}

fn pi_at(w: u64) -> Float {
    if w + 16 <= crate::float_consts::CONST_BITS {
        return from_const(&crate::float_consts::PI_SIG, w);
    }
    let n = w + 32; // guard bits over the series' truncation error
    let a1 = atan_recip_scaled(5, n);
    let a2 = atan_recip_scaled(239, n);
    let pi_scaled = a1
        .shl(4)
        .checked_sub(&a2.shl(2))
        .expect("16·atan(1/5) > 4·atan(1/239)");
    Float::round_raw(false, pi_scaled, -(n as i64), w, NEAR).0
}

/// `⌊log₂|x|⌋` for a finite non-zero [`Float`]; `i64::MIN` for zero/NaN/∞.
#[cfg(test)]
fn floor_log2(x: &Float) -> i64 {
    match &x.repr {
        Repr::Normal { sig, exp, .. } => exp + sig.bit_len() as i64 - 1,
        _ => i64::MIN,
    }
}

/// `⌊log₂ w⌋` for `w ≥ 1` (guard-bit budget grows with the iteration count).
#[cfg(test)]
fn ilog2(w: u64) -> u64 {
    63 - w.max(1).leading_zeros() as u64
}

/// Arithmetic–geometric mean `M(a, b)` at working precision `w`, for `a, b > 0`.
///
/// Iterates `(a, b) ← ((a+b)/2, √(ab))`; the two sequences converge
/// quadratically to a common limit, so `~log₂ w` steps (one multiply + one
/// square root each) suffice. Stops once the pair agrees to `w` bits.
#[cfg(test)]
fn agm(a: &Float, b: &Float, w: u64) -> Float {
    let mut a = a.round(w, NEAR);
    let mut b = b.round(w, NEAR);
    // The two sequences converge quadratically; the initial slow phase (when b
    // starts tiny, as in `ln_agm_at`) adds a further ~log₂ w linear steps, so
    // this cap is never binding in practice. It only guards against a 1-ulp
    // rounding limit cycle near the fixed point, where the values agree to
    // working precision but never become bit-identical.
    let max_iters = 2 * ilog2(w) + 16;
    for _ in 0..max_iters {
        let a1 = a.add(&b, w, NEAR).scale_pow2(-1);
        let b1 = a.mul(&b, w, NEAR).sqrt(w, NEAR);
        let d = a1.sub(&b1, w, NEAR);
        a = a1;
        b = b1;
        // Once |a1 − b1| ≤ 2^(⌊log₂ a1⌋ − w) the two agree to w bits.
        if d.is_zero() || floor_log2(&d) <= floor_log2(&a) - w as i64 {
            return a;
        }
    }
    a.add(&b, w, NEAR).scale_pow2(-1)
}

/// `ln(x)` for finite `x > 0` (and not within `2^-32` of 1) at precision `w`,
/// via the AGM.
///
/// With `s = x·2^m` scaled so `s > 2^{n/2}` (`n` the guarded working precision),
/// Brent's formula gives `ln(s) = π / (2·M(1, 4/s))` to `n` bits, so
/// `ln(x) = ln(s) − m·ln2`. Costs one AGM (`O(M(n)·log n)`) plus a π and a ln2.
///
/// The subtraction cancels `~log₂ n` leading bits (both terms are `~n/2` in
/// magnitude); the wide guard `n − w` absorbs that plus the per-iteration
/// rounding, and the reference test excludes inputs where the result is
/// too small for any fixed guard.
#[cfg(test)]
fn ln_agm_at(x: &Float, w: u64) -> Float {
    let n = w + 64 + 4 * ilog2(w);
    // Scale x up so s ≈ 2^{n/2 + margin}: 4/s is then below 2^{-n/2}, which
    // bounds the formula's O((4/s)²·ln s) error well under 2^{-n}.
    let e = floor_log2(x);
    let target = n as i64 / 2 + 16 + ilog2(n) as i64;
    let m = target - e;
    let s = x.scale_pow2(m); // exact
    let four_over_s = iflt(4, n).div(&s, n, NEAR);
    let agm = agm(&iflt(1, n), &four_over_s, n);
    let ln_s = pi_at(n).div(&agm.scale_pow2(1), n, NEAR); // π/(2·M)
    let m_ln2 = iflt(m, n).mul(&ln2_at(n), n, NEAR);
    ln_s.sub(&m_ln2, n, NEAR).round(w, NEAR)
}

/// Binary-splitting node for `Σ_{k=a}^{b-1} σ^k / ((2k+1)·m^k)` (`σ = −1` when
/// `alternating`, else `+1`): returns `(N, O, P)` with the partial sum equal to
/// `N / (m^(b−1)·O)`, where `O = Π (2k+1)` over the range and `P = m^(b−a)`.
///
/// Splitting the range keeps every multiplication balanced, so the whole sum
/// costs `O(M(n)·log n)` instead of the `O(n²/64)` of term-by-term division.
fn split_atan_sum(a: u64, b: u64, m: u64, alternating: bool) -> (Int, Nat, Nat) {
    // Leaf: fold up to 4 terms in machine words. With `m < 2^16` and
    // `2k+1 < 2^24` every intermediate fits: `|N| ≤ 4·(m·(2b+1))³ < 2^123`,
    // `O < 2^96`, `P ≤ 2^64`.
    if b - a <= 4 && m < (1 << 16) && 2 * b + 1 < (1 << 24) {
        let mut n: i128 = 0;
        let mut o: u128 = 1;
        let mut p: u128 = 1;
        for k in a..b {
            let odd = 2 * k + 1;
            // Append term k: N ← N·m·(2k+1) + σ^k·O, O ← O·(2k+1), P ← P·m.
            let t = if alternating && k & 1 == 1 {
                -(o as i128)
            } else {
                o as i128
            };
            n = n * m as i128 * odd as i128 + t;
            o *= odd as u128;
            p *= m as u128;
        }
        return (Int::from_i128(n), Nat::from_u128(o), Nat::from_u128(p));
    }
    if b - a == 1 {
        // Fallback single-term leaf for parameters beyond the machine-word
        // bounds (astronomical precisions).
        let n = if alternating && a & 1 == 1 {
            Int::MINUS_ONE
        } else {
            Int::ONE
        };
        return (n, Nat::from_u64(2 * a + 1), Nat::from_u64(m));
    }
    let c = a + (b - a) / 2;
    let (n1, o1, p1) = split_atan_sum(a, c, m, alternating);
    let (n2, o2, p2) = split_atan_sum(c, b, m, alternating);
    // N(a,b)/ (m^(b−1)·O1·O2) = N1/(m^(c−1)·O1) + N2/(m^(b−1)·O2).
    let n = n1
        .mul(&Int::from(p2.mul(&o2)))
        .add(&n2.mul(&Int::from(o1.clone())));
    (n, o1.mul(&o2), p1.mul(&p2))
}

/// ln 2 via `2·atanh(1/3) = (2/3)·Σ 1/((2k+1)·9^k)` at precision `w`, evaluated
/// exactly by binary splitting and finished with one scaled division.
fn ln2_at(w: u64) -> Float {
    if w + 16 <= crate::float_consts::CONST_BITS {
        return from_const(&crate::float_consts::LN2_SIG, w);
    }
    let n = w + 32;
    // Each term shrinks by 9 > 2^3, so n/3 + 2 terms push the tail below 2^-n.
    let k = n / 3 + 2;
    let (num, o, p) = split_atan_sum(0, k, 9, false);
    // Σ = N·9/(P·O), so ln 2 = (2/3)·Σ = 6·N/(P·O).
    let sum = num
        .magnitude()
        .mul(&Nat::from_u64(6))
        .shl(n)
        .div_rem(&p.mul(&o))
        .expect("denominator > 0")
        .0;
    Float::round_raw(false, sum, -(n as i64), w, NEAR).0
}

/// Working precisions at or above this evaluate the `exp` Taylor sum by
/// rectangular splitting ([`exp_taylor_sum_rect`]); below it the term-by-term
/// recurrence ([`exp_taylor_sum_simple`]) wins. (After the `√w` argument
/// halvings the sum is only `O(√w)` terms, so the rectangular win is smaller
/// than for the odd series and it briefly regresses near 1k bits.) From
/// `bench_transc_rect`: ~1× at ≤512, a dip at 1024, then ~1.8× at 1536 rising
/// to ~10× at 64k.
const EXP_RECT_THRESHOLD: u64 = 1536;

/// `exp(R/2^n) · 2^n` as a scaled integer, term by term: per term one small
/// multiplication and one single-limb division. `R = rs` may be negative.
fn exp_taylor_sum_simple(rs: &Int, n: u64) -> Int {
    let mut sum = Int::ONE.mul_2k(n);
    let mut term = sum.clone();
    let mut kk: i64 = 1;
    loop {
        term = term.mul(rs).div_2k_trunc(n).div_trunc(&Int::from_i64(kk));
        if term.is_zero() {
            break;
        }
        sum = sum.add(&term);
        kk += 1;
    }
    sum
}

/// `exp(R/2^n) · 2^n` as a scaled integer, by rectangular splitting. `exp` has
/// `p(k)=1, q(k)=k`; a negative `R` is folded into the alternating flag (the
/// baby-step powers run on `|R|`), so the sum stays non-negative.
fn exp_taylor_sum_rect(rs: &Int, n: u64) -> Int {
    let zmag = rs.magnitude();
    if zmag.is_zero() {
        return Int::ONE.mul_2k(n); // exp(0) = 1
    }
    let t = series_term_count(&zmag, n, |_| 1, |k| k);
    let c = rect_block_width(t);
    let powers = scaled_powers(&zmag, n, c);
    let sum = power_series_rect(n, c, &powers, rs.is_negative(), false, |_| 1, |k| k);
    Int::from(sum)
}

/// `e^x` at precision `w` via range reduction `x = k·ln2 + r` and a Taylor sum.
///
/// A second reduction stage `exp(r) = exp(r/2^j)^(2^j)` with `j ≈ √w` balances
/// series length against squaring count: each halving of `r` removes ~1 term
/// per remaining `w/j` bits, so the term count drops from `O(w/log w)` to
/// `O(√w)` at the cost of `√w` cheap squarings.
fn exp_at(x: &Float, w: u64) -> Float {
    // The squarings amplify rounding error by ~2^j ulps, so work at w + j + 8
    // bits; the returned extra bits keep Ziv's ambiguity check sound.
    let j = w.isqrt().max(1);
    let n = w + j + 8;
    let ln2 = ln2_at(n);
    let k = x.div(&ln2, n, NEAR).round_half_up_to_int();
    let ki = k.to_i64().unwrap_or(0);
    let r = x.sub(&Float::from_int(&k, n, NEAR).mul(&ln2, n, NEAR), n, NEAR);
    let r = r.scale_pow2(-(j as i64)); // exact
    // The Taylor sum runs in scaled integer arithmetic (everything is an
    // integer multiple of 2^-n): per-term cost is one small multiplication and
    // one single-limb division instead of full Float operations. Truncations
    // lose < 1 ulp each, well inside the guard bits above.
    // R = ⌊r·2^n⌋; |r| < ln2/2^(j+1), so |R| < 2^(n−j−1).
    let rs = scaled_int(&r, n as i64);
    // exp(R/2^n) = Σ (R/2^n)^k/k!, all terms scaled by 2^n. The high-precision
    // path evaluates it by rectangular splitting; below the crossover the cheap
    // term-by-term recurrence wins.
    let mut sum = if w >= EXP_RECT_THRESHOLD {
        exp_taylor_sum_rect(&rs, n)
    } else {
        exp_taylor_sum_simple(&rs, n)
    };
    // Undo the argument halvings: exp(r) = exp(r/2^j)^(2^j). The sum stays
    // near 2^n (r is tiny), so each squaring is one n-bit multiply.
    for _ in 0..j {
        sum = sum.square().div_2k_trunc(n);
    }
    debug_assert!(sum.is_positive(), "exp series sum must stay positive");
    Float::round_raw(false, sum.magnitude(), -(n as i64), n, NEAR)
        .0
        .scale_pow2(ki)
}

/// `⌊x·2^n⌋` (truncated toward zero) as a signed integer.
fn scaled_int(x: &Float, n: i64) -> Int {
    match &x.repr {
        Repr::Normal { neg, sig, exp } => {
            let e = exp + n;
            let mag = if e >= 0 {
                sig.shl(e as u64)
            } else {
                sig.shr((-e) as u64)
            };
            let v = Int::from(mag);
            if *neg { v.neg() } else { v }
        }
        _ => Int::ZERO,
    }
}

/// `ln(m) = 2·atanh((m−1)/(m+1))` for `1/2 ≤ m ≤ 2`.
#[cfg(test)]
fn ln_reduced_at(m: &Float, w: u64) -> Float {
    let one = iflt(1, w);
    let y = m.sub(&one, w, NEAR).div(&m.add(&one, w, NEAR), w, NEAR);
    if y.is_sign_negative() {
        atanh_series(&y.neg(), w).scale_pow2(1).neg()
    } else {
        atanh_series(&y, w).scale_pow2(1)
    }
}

/// Evaluate directly on both sides of one. For x just below one the usual
/// reduction would lose significant bits subtracting ln(2) from ln(2x).
#[cfg(test)]
fn ln_series_at(x: &Float, w: u64) -> Float {
    let e = floor_log2(x);
    if (-1..=0).contains(&e) {
        return ln_reduced_at(x, w);
    }
    let m = x.round(w, NEAR).scale_pow2(-e);
    let ln_m = ln_reduced_at(&m, w);
    iflt(e, w).mul(&ln2_at(w), w, NEAR).add(&ln_m, w, NEAR)
}

/// `(sin r, cos r)` by Taylor series for small `|r| ≤ π/4`, at precision `w`,
/// in scaled integer arithmetic (see `atanh_series`). Handles the sign of
/// `r` explicitly: both sums run on `z = r² ≥ 0`, whose alternating partial
/// sums stay non-negative.
#[cfg(test)]
fn sin_cos_series_simple(r: &Float, w: u64) -> (Float, Float) {
    if r.is_zero() {
        // Exact: sin(±0) = ±0, cos(0) = 1.
        return (r.round(w, NEAR), iflt(1, w));
    }
    let n = w + 32;
    // Both sums run on z = r² at absolute scale 2^-n; they stay in [0.7, 1],
    // so absolute precision is relative precision. The final sin = r·B keeps
    // r's full relative precision (and its sign) through one Float multiply.
    // A tiny r collapses z to zero and the sums to exactly 1: Ziv's boundary
    // test then either rounds correctly (Nearest) or retries (directed modes).
    let z = scaled_int(r, n as i64).magnitude().square().shr(n);
    // cos = Σ (−1)^m z^m/(2m)! : term ← term·z/((2m−1)(2m)).
    let mut term = Nat::one().shl(n);
    let mut cos = term.clone();
    let mut m = 1u64;
    let mut sub = true;
    loop {
        term = term
            .mul(&z)
            .shr(n)
            .div_rem(&Nat::from_u64((2 * m - 1) * (2 * m)))
            .expect("> 0")
            .0;
        if term.is_zero() {
            break;
        }
        cos = if sub {
            cos.checked_sub(&term)
                .expect("alternating partial sums stay non-negative")
        } else {
            cos.add(&term)
        };
        sub = !sub;
        m += 1;
    }
    // sin = r·B(z), B = Σ (−1)^k z^k/(2k+1)! : term ← term·z/((2k)(2k+1)).
    let mut term = Nat::one().shl(n);
    let mut bracket = term.clone();
    let mut k = 1u64;
    let mut sub = true;
    loop {
        term = term
            .mul(&z)
            .shr(n)
            .div_rem(&Nat::from_u64((2 * k) * (2 * k + 1)))
            .expect("> 0")
            .0;
        if term.is_zero() {
            break;
        }
        bracket = if sub {
            bracket
                .checked_sub(&term)
                .expect("alternating partial sums stay non-negative")
        } else {
            bracket.add(&term)
        };
        sub = !sub;
        k += 1;
    }
    let bracket_f = Float::round_raw(false, bracket, -(n as i64), w, NEAR).0;
    (
        r.mul(&bracket_f, w, NEAR),
        Float::round_raw(false, cos, -(n as i64), w, NEAR).0,
    )
}

/// `(sin r, cos r)` for `|r| ≤ π/4` via **rectangular series splitting**
/// (Brent & Zimmermann, *MCA* §4.4.3 / Paterson–Stockmeyer).
///
/// Both `cos = Σ (−1)^m z^m/(2m)!` and `sin/r = Σ (−1)^k z^k/(2k+1)!` (with
/// `z = r²`) have the shape `S = Σ_{m≥0} (−1)^m z^m / ∏_{j=1}^m d(j)` for a
/// small `d(·)`. Splitting the `T`-term sum into `⌈T/C⌉` blocks of width
/// `C ≈ √(2T)` evaluates it with `O(√T)` full-width `z`-multiplies (the `C`
/// baby-step powers `z^j` plus two per block) instead of one per term; the
/// remaining work is small `Nat` products/divides by the block coefficients.
/// Same working scale `2^-n` (`n = w + 32`) and Ziv wrapper as
/// [`sin_cos_series_simple`], so the correctly-rounded result is identical.
#[cfg(test)]
fn sin_cos_series_rect(r: &Float, w: u64) -> (Float, Float) {
    if r.is_zero() {
        return (r.round(w, NEAR), iflt(1, w));
    }
    let n = w + 32;
    let z = scaled_int(r, n as i64).magnitude().square().shr(n);
    if z.is_zero() {
        // r so tiny that z underflows the scale: cos = 1, sin = r exactly.
        return (r.round(w, NEAR), iflt(1, w));
    }
    // Block width C ≈ √(2·#terms), shared by both series (same powers of z).
    let t_est = sin_cos_term_count(&z, n);
    let two_t = 2 * t_est;
    let mut c = two_t.isqrt();
    if c * c < two_t {
        c += 1;
    }
    let c = (c as usize).max(2);
    // Baby steps: powers[j] ≈ z^j · 2^n for j = 0..=C (C full-width multiplies).
    let mut powers = alloc::vec::Vec::with_capacity(c + 1);
    powers.push(Nat::one().shl(n)); // z^0 = 1
    powers.push(z.clone()); // z^1
    for j in 2..=c {
        powers.push(powers[j - 1].mul(&z).shr(n));
    }
    // cos: q(m) = (2m−1)(2m); sin bracket: q(k) = (2k)(2k+1); both alternating,
    // no numerator factor (p ≡ 1).
    let cos = power_series_rect(n, c, &powers, true, false, |_| 1, |m| (2 * m - 1) * (2 * m));
    let bracket = power_series_rect(n, c, &powers, true, false, |_| 1, |k| (2 * k) * (2 * k + 1));
    let bracket_f = Float::round_raw(false, bracket, -(n as i64), w, NEAR).0;
    (
        r.mul(&bracket_f, w, NEAR),
        Float::round_raw(false, cos, -(n as i64), w, NEAR).0,
    )
}

/// Number of terms until `z^m/(2m)! < 2^-n`, i.e. the series has converged to
/// the working scale. A cheap integer magnitude recurrence (log₂ tracked in
/// half-bit units) — only used to size the block width; the block loop itself
/// terminates exactly when its leading term underflows, so an inexact estimate
/// costs at most a few baby-step multiplies. No-`std`-safe (no `f64` intrinsics).
#[cfg(test)]
fn sin_cos_term_count(z: &Nat, n: u64) -> u64 {
    // 2·log₂(z/2^n) ≈ 2·bit_len(z) − 1 − 2n  (negative, since z < 2^n).
    let log2z_x2 = 2 * z.bit_len() as i64 - 1 - 2 * n as i64;
    let mut lg2 = 0i64; // running 2·log₂|term|
    let mut m = 0u64;
    loop {
        m += 1;
        let dm = (2 * m - 1) * (2 * m);
        // 2·log₂(dm) ≈ 2·bit_len(dm) − 1.
        let log2dm_x2 = 2 * (64 - dm.leading_zeros() as i64) - 1;
        lg2 += log2z_x2 - log2dm_x2;
        if lg2 < -2 * n as i64 || m >= n {
            return m;
        }
    }
}

/// Evaluates the power series `S = Σ_{k≥0} σ_k · z^k · ∏_{j=1}^k p(j)/q(j)` at
/// scale `2^-n` by rectangular splitting (Brent & Zimmermann, *MCA* §4.4.3),
/// returning the non-negative scaled sum. The consecutive-term ratio is the
/// rational function `t_k/t_{k-1} = ±z·p(k)/q(k)` (the sign alternates when
/// `alternating`), which covers every ascending transcendental series here:
/// `exp` (`p=1, q(k)=k`), `atan`/`atanh` (`p(k)=2k−1, q(k)=2k+1`), `erf`
/// (`p=1, q(k)=2k+1`), `sin`/`cos` (`p=1`, `q` a quadratic). `powers[j]` must
/// hold `z^j · 2^n` for `j = 0..=c`, with `z < 1` and `q` growing so the sum
/// converges; the leading term is `t_0 = 1`. The running block-leading term
/// `b = t_{iC}·2^n` is advanced by a single full multiply by `z^C` per block;
/// each block sum is one full multiply `b·W` plus small products/divides by the
/// block's integer coefficients — `O(√T)` full-width multiplies for `T` terms.
///
/// `has_numer` must be `true` iff `p` is non-trivial; the common `p ≡ 1` case
/// (every series except `atan`/`atanh`) then skips the numerator prefix products
/// entirely, so that path is exactly the pure-denominator recurrence.
fn power_series_rect(
    n: u64,
    c: usize,
    powers: &[Nat],
    alternating: bool,
    has_numer: bool,
    p: impl Fn(u64) -> u64,
    q: impl Fn(u64) -> u64,
) -> Nat {
    let acc = power_series_rect_signed(n, c, powers, alternating, has_numer, p, q);
    debug_assert!(!acc.is_negative(), "series partial sum stays non-negative");
    acc.magnitude()
}

/// Signed core of [`power_series_rect`]: returns the scaled sum `S·2^n` as a
/// signed [`Int`] instead of a magnitude, so it also serves series whose partial
/// **and** final sums oscillate in sign — the ascending Bessel `Jₙ` series, where
/// the running total dips negative before the block-leading term passes its
/// `m ≈ x/2` peak, and the final `0F1` bracket itself may be negative. The block
/// machinery already carries each block's sign (`w_acc`/`block_neg`) into a signed
/// `acc`; this variant simply publishes that signed accumulator rather than
/// asserting it stayed non-negative, which [`power_series_rect`] does for its
/// non-negative callers (`exp`/`atanh`/`atan`/`erf`/`sin`/`cos`).
fn power_series_rect_signed(
    n: u64,
    c: usize,
    powers: &[Nat],
    alternating: bool,
    has_numer: bool,
    p: impl Fn(u64) -> u64,
    q: impl Fn(u64) -> u64,
) -> Int {
    let y = &powers[c]; // z^C · 2^n
    let mut acc = Int::ZERO; // Σ block sums, scale 2^n
    let mut b_mag = powers[0].clone(); // |t_{iC}|·2^n, starts at t_0 = 1 → 2^n
    let mut b_neg = false;
    let mut base = 0u64; // iC, first term index of the current block
    let cap = 2 * (base_cap(c) + c as u64);
    while !b_mag.is_zero() && base <= cap {
        // Block covers k = base .. base+C−1 (local index j = k−base). Prefix
        // products of the numerator factor p: prep[j] = ∏_{l=1}^{j} p(base+l)
        // (empty, i.e. all 1, when the series has no numerator factor).
        let mut prep = alloc::vec::Vec::new();
        if has_numer {
            prep.reserve(c);
            prep.push(Nat::one());
            for j in 1..c {
                prep.push(prep[j - 1].mul(&Nat::from_u64(p(base + j as u64))));
            }
        }
        // Build, from the top down,
        //   W     = Σ_{j=0}^{C−1} (±)^j · prep[j] · suf_j · powers[j]   (signed)
        //   suf_j = ∏_{l=base+j+1}^{base+C−1} q(l),  suf_{C−1} = 1,  suf_0 = Den
        // so that the block sum = b · W / (2^n · Den), Den = ∏ q over the block.
        let mut w_acc = Int::ZERO;
        let mut suf = Nat::one();
        for j in (0..c).rev() {
            let coef = if has_numer {
                prep[j].mul(&suf)
            } else {
                suf.clone()
            };
            let contrib = Int::from(coef.mul(&powers[j]));
            w_acc = if alternating && j % 2 == 1 {
                w_acc.sub(&contrib)
            } else {
                w_acc.add(&contrib)
            };
            if j > 0 {
                suf = suf.mul(&Nat::from_u64(q(base + j as u64)));
            }
        }
        let den = suf; // = ∏_{l=base+1}^{base+C−1} q(l)
        // Block sum magnitude = (|b|·|W| ≫ n) / Den, sign = b_neg ⊕ (W<0).
        let block_mag = b_mag
            .mul(&w_acc.magnitude())
            .shr(n)
            .div_rem(&den)
            .expect("den > 0")
            .0;
        let block_neg = b_neg ^ w_acc.is_negative();
        let block = Int::from(block_mag);
        acc = if block_neg {
            acc.sub(&block)
        } else {
            acc.add(&block)
        };
        // Advance b to t_{(i+1)C}·2^n = b·(±)^C·z^C·prep[C−1]·p(base+C) /
        // (Den·q(base+C)).
        let den_adv = den.mul(&Nat::from_u64(q(base + c as u64)));
        let mut num = b_mag.mul(y);
        if has_numer {
            let num_adv = prep[c - 1].mul(&Nat::from_u64(p(base + c as u64)));
            num = num.mul(&num_adv);
        }
        b_mag = num.shr(n).div_rem(&den_adv).expect("> 0").0;
        if alternating && c % 2 == 1 {
            b_neg = !b_neg;
        }
        base += c as u64;
    }
    acc
}

/// A generous hard cap on how many terms the block loop may span, in case the
/// leading-term underflow that normally halts it is delayed by rounding.
fn base_cap(c: usize) -> u64 {
    4 * c as u64 * c as u64 + 64
}

/// Baby-step powers `z^j · 2^n` for `j = 0..=c` (the giant step `z^C` is the
/// last entry), given `z` as its scaled representation `z·2^n` with `z < 1`.
fn scaled_powers(z: &Nat, n: u64, c: usize) -> alloc::vec::Vec<Nat> {
    let mut powers = alloc::vec::Vec::with_capacity(c + 1);
    powers.push(Nat::one().shl(n)); // z^0 = 1
    if c >= 1 {
        powers.push(z.clone()); // z^1
    }
    for j in 2..=c {
        powers.push(powers[j - 1].mul(z).shr(n));
    }
    powers
}

/// Rectangular block width `C ≈ √(2T)` (at least 2) for a `T`-term series.
fn rect_block_width(t: u64) -> usize {
    let two_t = 2 * t.max(1);
    let mut c = two_t.isqrt();
    if c * c < two_t {
        c += 1;
    }
    (c as usize).max(2)
}

/// Number of terms until `|t_k| < 2^-n` for `t_k = z^k·∏p/∏q` (with `z` given as
/// `z·2^n`, `z < 1`), tracking `log₂|t_k|` in a running integer. Used only to
/// size the block width, so a rough estimate is fine — the block loop itself
/// stops exactly when its leading term underflows. No-`std`-safe (integer only).
fn series_term_count(z: &Nat, n: u64, p: impl Fn(u64) -> u64, q: impl Fn(u64) -> u64) -> u64 {
    // log₂(z·2^n / 2^n) ≈ bit_len(z) − 1 − n  (negative, since z < 1).
    let log2z = z.bit_len() as i64 - 1 - n as i64;
    let mut lg = 0i64; // running log₂|t_k|
    let mut k = 0u64;
    loop {
        k += 1;
        let pk = p(k).max(1);
        let qk = q(k).max(1);
        // ⌊log₂⌋ of the u64 factors.
        let log2p = 63 - pk.leading_zeros() as i64;
        let log2q = 63 - qk.leading_zeros() as i64;
        lg += log2z + log2p - log2q;
        if lg < -(n as i64) || k >= n.max(1) {
            return k;
        }
    }
}

/// `atan(x)` for finite non-zero `x` at precision `w`.
///
/// Reduces `|x| > 1` by the complement `atan(x) = π/2 − atan(1/x)`, then halves
/// the argument via `atan(t) = 2·atan(t/(1+√(1+t²)))` until it is small enough
/// for the Taylor series to converge quickly (the raw series is linear near 1).
fn atan_at(x: &Float, w: u64) -> Float {
    let one = iflt(1, w);
    let neg = x.is_sign_negative();
    let ax = x.abs();
    // |π/2 − atan(a)| < 1/a. A reciprocal can itself be outside
    // the exponent range for very large inputs.
    if i128::from(float_msb(&ax)) > i128::from(w) + 8 {
        let hp = pi_at(w).scale_pow2(-1);
        return if neg { hp.neg() } else { hp };
    }
    let complement = ax.partial_cmp(&one) == Some(Ordering::Greater);
    let mut arg = if complement {
        one.div(&ax, w, NEAR)
    } else {
        ax
    };

    let quarter = rflt(1, 4, w);
    let mut halvings = 0u32;
    while arg.partial_cmp(&quarter) == Some(Ordering::Greater) {
        let root = one.add(&arg.mul(&arg, w, NEAR), w, NEAR).sqrt(w, NEAR);
        arg = arg.div(&one.add(&root, w, NEAR), w, NEAR);
        halvings += 1;
    }

    let mut result = atan_series(&arg, w);
    for _ in 0..halvings {
        result = result.scale_pow2(1); // × 2
    }
    if complement {
        result = pi_at(w).scale_pow2(-1).sub(&result, w, NEAR);
    }
    if neg { result.neg() } else { result }
}

// Above these `x²` bounds a method switches: the Kummer series stays cheap and
// stable while it must carry ~1.44·x² extra bits (its terms peak near e^{x²}),
// and the continued fraction converges quickly only once x is not small.
/// Use the Kummer series for `erf` while `x² ≤` this; else `1 − erfc` (CF).
const ERF_SERIES_MAX_X2: i64 = 25;
/// Compute `erfc = 1 − erf(series)` while `x² ≤` this; else the CF directly.
const ERFC_SERIES_MAX_X2: i64 = 4;

/// `⌈x²⌉` as an `i64`, saturating to `i64::MAX` when it overflows (only reached
/// for enormous arguments, which every caller routes to the "large" branch).
fn ceil_sq_i64(x: &Float, w: u64) -> i64 {
    match float_msb(x) {
        ..=-1 => return i64::from(!x.is_zero()),
        32.. => return i64::MAX,
        _ => {}
    }
    x.mul(x, w, NEAR)
        .ceil()
        .and_then(|i| i.to_i64())
        .unwrap_or(i64::MAX)
}

fn negligible_erfc(x: &Float, p: u64) -> bool {
    // |x| ≥ ceil(√(p+2)) suffices, using e > 2.
    let threshold = p.saturating_add(2).isqrt() + 1;
    x.abs() >= Float::from_int(&Int::from_u64(threshold), 64, NEAR)
}

/// `erf(x)` for finite non-zero `x` at working precision `w`. Odd in `x`.
fn erf_at(x: &Float, w: u64) -> Float {
    let neg = x.is_sign_negative();
    let a = x.abs();
    let res = if ceil_sq_i64(&a, w) <= ERF_SERIES_MAX_X2 {
        erf_series(&a, w)
    } else {
        // erf(a) = 1 − erfc(a); erfc is tiny here, so no cancellation.
        iflt(1, w).sub(&erfc_cf(&a, w), w, NEAR)
    };
    if neg { res.neg() } else { res }
}

/// `erfc(x)` for finite non-zero `x` at working precision `w`.
fn erfc_at(x: &Float, w: u64) -> Float {
    let neg = x.is_sign_negative();
    let a = x.abs();
    let core = if ceil_sq_i64(&a, w) <= ERFC_SERIES_MAX_X2 {
        // Small a: erfc(a) = 1 − erf(a); erf(a) is well below 1, mild cancel.
        iflt(1, w).sub(&erf_series(&a, w), w, NEAR)
    } else {
        erfc_cf(&a, w)
    };
    // erfc(−a) = 2 − erfc(a).
    if neg {
        iflt(2, w).sub(&core, w, NEAR)
    } else {
        core
    }
}

/// `erf(a)` for `a ≥ 0` via the all-positive Kummer series
/// `erf(a) = (2/√π) e^{−a²} Σ_{n≥0} 2ⁿ a^{2n+1}/(1·3·5···(2n+1))` (DLMF 7.6.2).
///
/// The sum `S = Σ …` is accumulated in scaled-integer arithmetic (every value an
/// integer multiple of `2^-n`, like [`exp_at`]); its terms peak near `e^{a²}`, so
/// the scale carries `⌈1.44·a²⌉` bits beyond `w` to keep the result accurate.
fn erf_series(a: &Float, w: u64) -> Float {
    if 2 * (i128::from(float_msb(a)) + 1) < -i128::from(w) - 8 {
        // Relative error of the linear term is bounded by a².
        return a.mul(&iflt(2, w).div(&pi_at(w).sqrt(w, NEAR), w, NEAR), w, NEAR);
    }
    let a2c = ceil_sq_i64(a, w).max(0) as u64;
    // 1.4427 ≈ log₂ e, so a2c·185/128 ≥ a²·log₂ e bounds the peak-term growth.
    let n = w + cancellation_bits(a, w) + a2c.saturating_mul(185) / 128 + 16;
    // The Kummer sum `a·Σ (2a²)ⁿ/(1·3···(2n+1))`, scaled by 2ⁿ.
    let as_ = scaled_int(a, n as i64).magnitude();
    let sum = if w >= ERF_RECT_THRESHOLD {
        erf_kummer_sum_rect(&as_, n)
    } else {
        erf_kummer_sum_simple(&as_, n)
    };
    let s = Float::round_raw(false, sum, -(n as i64), n, NEAR).0;
    // erf = (2/√π)·e^{−a²}·S.
    let sqrtpi = pi_at(n).sqrt(n, NEAR);
    let factor = iflt(2, n).div(&sqrtpi, n, NEAR);
    let em = a.mul(a, n, NEAR).neg().exp(n, NEAR);
    factor.mul(&em, n, NEAR).mul(&s, n, NEAR).round(w, NEAR)
}

/// Working precisions at or above this evaluate the `erf` Kummer sum by
/// rectangular splitting; below it the term-by-term recurrence wins. From
/// `bench_transc_rect`: ~1.1× at 1024, rising to ~11× at 64k.
const ERF_RECT_THRESHOLD: u64 = 1024;

/// The Kummer sum `a·Σ (2a²)ⁿ/(1·3···(2n+1)) · 2ⁿ`, term by term. Term ratio
/// `tₙ/tₙ₋₁ = 2a²/(2n+1)`, `t₀ = a`; `as_ = a·2ⁿ`.
fn erf_kummer_sum_simple(as_: &Nat, n: u64) -> Nat {
    let two_a2 = as_.square().shr(n).shl(1); // 2a² · 2ⁿ
    let mut term = as_.clone();
    let mut sum = as_.clone();
    let mut k = 1u64;
    loop {
        term = term
            .mul(&two_a2)
            .shr(n)
            .div_rem(&Nat::from_u64(2 * k + 1))
            .expect("odd > 0")
            .0;
        if term.is_zero() {
            break;
        }
        sum = sum.add(&term);
        k += 1;
    }
    sum
}

/// The Kummer sum by rectangular splitting: bracket `Σ z^k/∏(2j+1)` on
/// `z = 2a²` (`p=1, q(k)=2k+1`, non-alternating), then `sum = a·bracket`.
fn erf_kummer_sum_rect(as_: &Nat, n: u64) -> Nat {
    let z = as_.square().shr(n).shl(1); // 2a² · 2ⁿ
    if z.is_zero() {
        return as_.clone(); // a so tiny the sum collapses to its first term
    }
    let t = series_term_count(&z, n, |_| 1, |k| 2 * k + 1);
    let c = rect_block_width(t);
    let powers = scaled_powers(&z, n, c);
    let bracket = power_series_rect(n, c, &powers, false, false, |_| 1, |k| 2 * k + 1);
    as_.mul(&bracket).shr(n)
}

/// `erfc(a)` for `a > 0` via the continued fraction (DLMF 7.9.3)
/// `√π e^{a²} erfc(a) = 1/(a + ½/(a + 1/(a + 3⁄2/(a + …))))`, evaluated by the
/// modified Lentz algorithm. Converges quickly for the `a > 2` callers.
fn erfc_cf(a: &Float, w: u64) -> Float {
    let n = w + 16;
    let one = iflt(1, n);
    let tiny = one.scale_pow2(-4 * (n as i64)); // stand-in for a zero pivot
    let x = a.round(n, NEAR);
    let stop = one.scale_pow2(-(w as i64) - 4);
    // f = b₀ + a₁/(b₁ + a₂/(b₂ + …)) with b₀ = 0, bⱼ = x, a₁ = 1,
    // aⱼ = (j−1)/2 for j ≥ 2.
    let mut f = tiny.clone();
    let mut c = f.clone();
    let mut d = Float::zero(n);
    let mut j = 1u64;
    let cap = 8 * w + 200;
    loop {
        let aj = if j == 1 {
            one.clone()
        } else {
            rflt((j - 1) as i64, 2, n)
        };
        d = x.add(&aj.mul(&d, n, NEAR), n, NEAR);
        if d.is_zero() {
            d = tiny.clone();
        }
        d = one.div(&d, n, NEAR);
        c = x.add(&aj.div(&c, n, NEAR), n, NEAR);
        if c.is_zero() {
            c = tiny.clone();
        }
        let delta = c.mul(&d, n, NEAR);
        f = f.mul(&delta, n, NEAR);
        let conv = delta.sub(&one, n, NEAR).abs().partial_cmp(&stop) == Some(Ordering::Less);
        j += 1;
        if conv || j > cap {
            break;
        }
    }
    // erfc(a) = e^{−a²}/√π · f.
    let sqrtpi = pi_at(n).sqrt(n, NEAR);
    let em = a.mul(a, n, NEAR).neg().exp(n, NEAR);
    em.div(&sqrtpi, n, NEAR).mul(&f, n, NEAR).round(w, NEAR)
}

/// `ζ(s)` for real `s > 0`, `s ≠ 1`, at working precision `w`.
///
/// Computes the alternating eta function `η(s) = Σ_{k≥0} (−1)ᵏ (k+1)^{−s}` by the
/// Cohen–Rodriguez-Villegas–Zagier / Borwein acceleration (error `≤ (3+√8)^{−N}`
/// for the totally-monotonic terms `(k+1)^{−s}`, `s > 0`), then returns
/// `ζ(s) = η(s)/(1 − 2^{1−s})`.
fn zeta_at(s: &Float, w: u64) -> Float {
    // Terms decay like (3+√8)^{−N}, log₂(3+√8) ≈ 2.543; N·2/5 > (w+16)/2.543.
    let nt = ((w + 16) * 2 / 5 + 4) as i128;
    // Exact d = ((3+√8)ᴺ + (3−√8)ᴺ)/2: Dₖ = 6Dₖ₋₁ − Dₖ₋₂, D₀ = 2, D₁ = 6.
    let mut dprev = Int::from_i64(2);
    let mut dcur = Int::from_i64(6);
    let six = Int::from_i64(6);
    for _ in 2..=nt {
        let next = dcur.mul(&six).sub(&dprev);
        dprev = dcur;
        dcur = next;
    }
    let d_int = dcur.div_trunc(&Int::from_i64(2));
    let df = Float::from_int(&d_int, w, NEAR);

    let neg_s = s.neg();
    let ln2 = ln2_at(w);
    // CVZ Algorithm 1: b := −1, c := −d, s := 0; loop; η ≈ Σ cₖ aₖ / d.
    let mut b = Float::from_int(&Int::MINUS_ONE, w, NEAR);
    let mut c = df.neg();
    let mut sum = Float::zero(w);
    for k in 0..nt {
        c = b.sub(&c, w, NEAR);
        // aₖ = (k+1)^{−s} = exp(−s·ln(k+1)).
        let base = Float::from_int(&Int::from_i128(k + 1), w, NEAR);
        let ak = neg_s.mul(&base.ln(w, NEAR), w, NEAR).exp(w, NEAR);
        sum = sum.add(&c.mul(&ak, w, NEAR), w, NEAR);
        // b ← b·(k+N)(k−N)·2 / ((2k+1)(k+1)).
        let num = (k + nt) * (k - nt) * 2;
        let den = (2 * k + 1) * (k + 1);
        b = b
            .mul(&Float::from_int(&Int::from_i128(num), w, NEAR), w, NEAR)
            .div(&Float::from_int(&Int::from_i128(den), w, NEAR), w, NEAR);
    }
    let eta = sum.div(&df, w, NEAR);
    // ζ(s) = η(s) / (1 − 2^{1−s}); 2^{1−s} = exp((1−s)·ln2).
    let one = iflt(1, w);
    let t = one.sub(s, w, NEAR).mul(&ln2, w, NEAR);
    // For tiny t the relative correction to 1−exp(t) ≈ −t is
    // O(|t|). Otherwise explicitly cover the subtraction's lost bits.
    let factor = if float_msb(&t) < -(w as i64) - 8 {
        t.neg()
    } else {
        let n = w + cancellation_bits(&t, w) + 8;
        one.sub(&t.exp(n, NEAR), n, NEAR)
    };
    eta.div(&factor, w, NEAR)
}

/// `⌊log₂|x|⌋` for a finite non-zero `x`, or `i64::MIN` for ±0/±∞/NaN.
fn float_msb(x: &Float) -> i64 {
    match &x.repr {
        Repr::Normal { sig, exp, .. } => exp.saturating_add((sig.bit_len() - 1) as i64),
        _ => i64::MIN,
    }
}

// At most w extra bits: a smaller value either takes the linear
// approximation or is handled as a signed perturbation before this.
fn cancellation_bits(x: &Float, w: u64) -> u64 {
    float_msb(x).min(0).unsigned_abs().min(w)
}

/// An incrementally-extended table of Bernoulli numbers `B₀, B₁, B₂, …` as exact
/// rationals, built via the standard recurrence
/// `B_m = −1/(m+1) · Σ_{j=0}^{m−1} C(m+1, j) B_j` (clean-room; e.g. MCA §4.7.2).
struct BernoulliTable {
    b: alloc::vec::Vec<Rational>,
}

impl BernoulliTable {
    fn new() -> Self {
        BernoulliTable {
            b: alloc::vec![Rational::from_integer(Int::ONE)], // B₀ = 1
        }
    }

    /// Returns `B_{2k}` (`k ≥ 1`), extending the table as needed.
    fn even(&mut self, k: u64) -> Rational {
        let idx = (2 * k) as usize;
        while self.b.len() <= idx {
            let m = self.b.len() as u64; // index of the value being computed
            if m > 1 && m % 2 == 1 {
                // Odd-index Bernoulli numbers (past B₁) vanish.
                self.b.push(Rational::from_integer(Int::ZERO));
                continue;
            }
            // B_m = −1/(m+1) Σ_{j=0}^{m−1} C(m+1, j) B_j.
            let mut sum = Rational::from_integer(Int::ZERO);
            let mut c = Int::ONE; // C(m+1, 0)
            for (j, bj) in self.b.iter().enumerate().take(m as usize) {
                sum = sum.add(&bj.mul(&Rational::from_integer(c.clone())));
                // C(m+1, j+1) = C(m+1, j) · (m+1−j) / (j+1).
                c = c
                    .mul(&Int::from_u64(m + 1 - j as u64))
                    .div_trunc(&Int::from_u64(j as u64 + 1));
            }
            let bm = sum.neg().div(&Rational::from_integer(Int::from_u64(m + 1)));
            self.b.push(bm);
        }
        self.b[idx].clone()
    }
}

/// Stirling's asymptotic tail `Σ_{k≥1} B₂ₖ / (2k(2k−1) z^{2k−1})` at working
/// precision `w`, for a large positive `z`. Terms are added until one falls below
/// `2^{-w}` (absolute); the series being asymptotic, accumulation also stops if a
/// term stops shrinking (a safety net — `z ≳ w/4` keeps that from happening
/// before convergence).
fn stirling_tail(z: &Float, w: u64) -> Float {
    let z2 = z.mul(z, w, NEAR);
    let mut zpow = z.clone(); // z^{2k−1}, starts at z¹ (k = 1)
    let mut sum = Float::zero(w);
    let mut table = BernoulliTable::new();
    let mut prev_msb = i64::MAX;
    let mut k = 1u64;
    loop {
        // coeff = B₂ₖ / (2k(2k−1)).
        let denom = Int::from_u64(2 * k).mul(&Int::from_u64(2 * k - 1));
        let coeff = table.even(k).div(&Rational::from_integer(denom));
        let term = Float::from_rational(&coeff, w, NEAR).div(&zpow, w, NEAR);
        let msb = float_msb(&term);
        if msb < -(w as i64) {
            break;
        }
        if msb >= prev_msb {
            // Asymptotic minimum reached before convergence — stop (safety).
            break;
        }
        prev_msb = msb;
        sum = sum.add(&term, w, NEAR);
        zpow = zpow.mul(&z2, w, NEAR); // z^{2k+1}
        k += 1;
    }
    sum
}

/// `ln Γ(x)` for finite `x > 0` at working precision `w`, via Stirling with an
/// upward argument shift `Γ(x) = Γ(z)/∏_{j<m}(x+j)`, `z = x+m ≳ w/4`.
fn ln_gamma_at(x: &Float, w: u64) -> Float {
    let mut extra = 0;
    if (-1..=1).contains(&float_msb(x)) {
        // Γ(1)=Γ(2)=1. Near these roots of ln Γ the subtraction in
        // Stirling's formula loses about −log₂|x−k| significant bits.
        for k in [1, 2] {
            let d = x.sub(&iflt(k, 1), w, NEAR);
            if d.is_zero() {
                return Float::zero(w);
            }
            if float_msb(&d) < -(w as i64) - 12 {
                // ln Γ(k+d) = ψ(k)·d + O(d²), ψ(k) = k−1−γ for k=1,2.
                return d.mul(&iflt(k - 1, w).sub(&gamma_at(w), w, NEAR), w, NEAR);
            }
            extra = extra.max(cancellation_bits(&d, w));
        }
    }
    // Guard against the cancellation in ln Γ(z) − ln P (both ≈ z ln z) and the
    // O(m) rounding of the shift product; both are bounded by a few ·bitlen(w).
    let bw = 64 - w.leading_zeros() as u64;
    let n = w + 2 * bw + 48 + extra;
    // Shift so that z = x + m reaches the numeric threshold Z ≈ n/4.
    let z_thresh = (n / 4 + 8) as i64;
    let fx = if float_msb(x) >= 63 {
        z_thresh
    } else {
        x.floor().and_then(|i| i.to_i64()).unwrap_or(z_thresh)
    };
    let m = if fx >= z_thresh { 0 } else { z_thresh - fx };
    let z = x.add(&iflt(m, n), n, NEAR);
    // P = ∏_{j=0}^{m−1} (x + j); ln Γ(x) = ln Γ(z) − ln P.
    let mut p = iflt(1, n);
    for j in 0..m {
        p = p.mul(&x.add(&iflt(j, n), n, NEAR), n, NEAR);
    }
    let ln_p = if m > 0 { p.ln(n, NEAR) } else { Float::zero(n) };
    // ln Γ(z) = (z − ½) ln z − z + ½ ln(2π) + tail.
    let ln_z = z.ln(n, NEAR);
    let half = rflt(1, 2, n);
    let ln_2pi_half = pi_at(n).scale_pow2(1).ln(n, NEAR).scale_pow2(-1);
    let ln_gamma_z = z
        .sub(&half, n, NEAR)
        .mul(&ln_z, n, NEAR)
        .sub(&z, n, NEAR)
        .add(&ln_2pi_half, n, NEAR)
        .add(&stirling_tail(&z, n), n, NEAR);
    ln_gamma_z.sub(&ln_p, n, NEAR).round(w, NEAR)
}

/// `Γ(x)` for finite `x ≥ ½` at working precision `w`, via `exp(ln Γ(x))`.
fn gamma_pos_at(x: &Float, w: u64) -> Float {
    // exp needs its argument to ~2^{-w} absolute; ln Γ(x) can be as large as
    // ≈ x·ln x, so carry log₂|ln Γ(x)| extra bits.
    // For x ≥ 2^63, even the exponent of Γ(x) exceeds i64::MAX.
    // Do not allocate a working precision proportional to the exponent.
    if float_msb(x) >= 63 {
        return Float::infinity(w);
    }
    let extra = float_msb(x).max(0) as u64 + 40;
    let ln_g = ln_gamma_at(x, w + extra);
    ln_g.exp(w, NEAR)
}

/// `Γ(x)` for finite `x` (not a non-positive integer) at working precision `w`.
fn gamma_fn_at(x: &Float, w: u64) -> Float {
    let half = rflt(1, 2, w + 8);
    if x.partial_cmp(&half) == Some(Ordering::Less) {
        // Reflection: Γ(x) = π / (sin(πx) · Γ(1−x)), with 1−x > ½.
        // Extra bits cover the tiny sin(πx) near integer arguments.
        let n = w + 40 + float_msb(x).max(0) as u64;
        let one = iflt(1, n);
        let one_minus_x = one.sub(x, n, NEAR);
        let g1 = gamma_pos_at(&one_minus_x, n);
        let sin_pix = sin_pi(x, n);
        return pi_at(n)
            .div(&sin_pix.mul(&g1, n, NEAR), n, NEAR)
            .round(w, NEAR);
    }
    gamma_pos_at(x, w)
}

/// `Jₙ(x)` (`alternating`) or `Iₙ(x)` at working precision `w`, for finite
/// non-zero `x` and order `n ≥ 0`. The common factor `(x/2)ⁿ/n!` is pulled out
/// so the accumulated sum stays anchored near its leading term `1`; the sum runs
/// in scaled-integer arithmetic like [`exp_at`].
/// Working precisions at or above this evaluate the ascending Bessel bracket
/// `U = Σ (∓1)ᵐ z^m/∏_{j≤m} j(j+n)` (`z = (x/2)²`) by **signed** rectangular
/// splitting ([`bessel_bracket_rect`]); below it the term-by-term recurrence
/// ([`bessel_bracket_simple`]) wins (its per-term bookkeeping is cheaper than the
/// block setup). From `bench_bessel_rect`: ~break-even at 256, ~1.1–1.4× at 512,
/// ~2.8× at 4k, ~5.5× at 16k, up to ~9× at 64k (across `J`/`I`, small/large `x`,
/// orders 0–2).
const BESSEL_RECT_THRESHOLD: u64 = 512;

fn bessel_series_at(n: u64, x: &Float, w: u64, alternating: bool) -> Float {
    // Cancellation guard for the alternating (J) case: partial sums reach
    // ≈ e^{|x|}, i.e. ~1.4427·|x| bits (log₂e ≈ 185/128); harmless for I.
    let ax_floor = x.abs().floor().and_then(|i| i.to_i64()).unwrap_or(i64::MAX);
    let x_guard = (((ax_floor as u128 + 1) * 185 / 128).min(u64::MAX as u128)) as u64;
    let ns = w + x_guard + 64;
    // h2 = (x/2)² scaled by 2^{ns} (always non-negative).
    let half = x.scale_pow2(-1);
    let hs = scaled_int(&half, ns as i64);
    let h2 = hs.square().div_2k_trunc(ns); // (x/2)² · 2^{ns}
    // U = Σ_{m≥0} (∓1)ᵐ cₘ, c₀ = 1, cₘ = cₘ₋₁·(x/2)²/(m(m+n)), scaled by 2^{ns}.
    // High precision evaluates the bracket by O(√T) rectangular splitting; the
    // cheap term-by-term recurrence wins below the crossover.
    let sum = if w >= BESSEL_RECT_THRESHOLD {
        bessel_bracket_rect(n, &h2, ns, alternating)
    } else {
        bessel_bracket_simple(n, &h2, ns, alternating)
    };
    let uf = Float::round_raw(sum.is_negative(), sum.magnitude(), -(ns as i64), ns, NEAR).0;
    // prefactor = (x/2)ⁿ / n!.
    let pref = float_powi(&half, n, ns).div(&factorial_float(n, ns), ns, NEAR);
    uf.mul(&pref, ns, NEAR).round(w, NEAR)
}

/// The ascending Bessel bracket `U = Σ_{m≥0} (∓1)ᵐ cₘ · 2^{ns}`, term by term:
/// `c₀ = 1`, `cₘ = cₘ₋₁·(x/2)²/(m(m+n))`, with `h2 = (x/2)²·2^{ns}`. The sign is
/// carried in the signed [`Int`] accumulator (`sub` on odd `m` for the `J` case),
/// so the partial sums may go negative — hence [`Int`], not [`Nat`].
fn bessel_bracket_simple(n: u64, h2: &Int, ns: u64, alternating: bool) -> Int {
    let scale = Int::ONE.mul_2k(ns);
    let mut c = scale.clone();
    let mut sum = scale.clone();
    let mut m = 1u64;
    loop {
        // divisor = m·(m+n).
        let divisor = Int::from_u128(m as u128 * (m as u128 + n as u128));
        c = c.mul(h2).div_2k_trunc(ns).div_trunc(&divisor);
        if c.is_zero() {
            break;
        }
        if alternating && m % 2 == 1 {
            sum = sum.sub(&c);
        } else {
            sum = sum.add(&c);
        }
        m += 1;
    }
    sum
}

/// The ascending Bessel bracket by **signed** rectangular splitting: the same
/// `U = Σ (∓1)ᵐ z^m/∏_{j=1}^m q(j)` with `z = (x/2)²` and `q(j) = j(j+n)` (a
/// power series with a rational term ratio, `p ≡ 1`), evaluated through
/// [`power_series_rect_signed`]. Unlike the non-negative callers, `z = (x/2)²`
/// may exceed 1, so the leading term grows through its `m ≈ x/2` peak before the
/// quadratic denominator forces convergence; the block-count estimate
/// ([`series_term_count`]) already tracks that growth phase, and the signed
/// accumulator absorbs the sign oscillation of the `Jₙ` partial sums.
fn bessel_bracket_rect(n: u64, h2: &Int, ns: u64, alternating: bool) -> Int {
    let z = h2.magnitude();
    if z.is_zero() {
        // (x/2)² underflowed the working scale: U collapses to its first term, 1.
        return Int::ONE.mul_2k(ns);
    }
    // q(j) = j(j+n), computed in u128 and saturated so an astronomically large
    // (never-reached) index cannot overflow; the term is long dead by then.
    let q =
        |k: u64| -> u64 { ((k as u128) * (k as u128 + n as u128)).min(u64::MAX as u128) as u64 };
    let t = series_term_count(&z, ns, |_| 1, q);
    let c = rect_block_width(t);
    let powers = scaled_powers(&z, ns, c);
    power_series_rect_signed(ns, c, &powers, alternating, false, |_| 1, q)
}

/// `base^e` (integer exponent) at working precision `w`, by binary exponentiation.
fn float_powi(base: &Float, e: u64, w: u64) -> Float {
    let mut acc = iflt(1, w);
    let mut b = base.clone();
    let mut e = e;
    while e > 0 {
        if e & 1 == 1 {
            acc = acc.mul(&b, w, NEAR);
        }
        e >>= 1;
        if e > 0 {
            b = b.mul(&b, w, NEAR);
        }
    }
    acc
}

/// `n!` as a [`Float`] at working precision `w`.
fn factorial_float(n: u64, w: u64) -> Float {
    Float::from_int(&Int::factorial(n), w, NEAR)
}

/// `n!` as an exact [`Int`].
fn factorial_int(n: u64) -> Int {
    Int::factorial(n)
}

/// The `n`-th harmonic number `Hₙ = Σ_{j=1}^{n} 1/j` as a [`Float`] at precision
/// `w` (`H₀ = 0`).
fn harmonic_float(n: u64, w: u64) -> Float {
    let mut s = Float::zero(w);
    for j in 1..=n {
        s = s.add(&iflt(1, w).div(&iflt(j as i64, w), w, NEAR), w, NEAR);
    }
    s
}

/// True if `x` is a non-positive integer (`0, −1, −2, …`), i.e. a pole of `Γ`.
fn is_nonpos_int(x: &Float) -> bool {
    x.is_zero() || (x.is_sign_negative() && is_integral(x))
}

fn is_integral(x: &Float) -> bool {
    match &x.repr {
        Repr::Normal { sig, exp, .. } => *exp >= 0 || sig.trailing_zeros() >= exp.unsigned_abs(),
        Repr::Zero(_) => true,
        _ => false,
    }
}

// Reduce the exact argument modulo one before multiplying by π. This
// preserves tiny distances from a pole even when x rounds to an integer.
fn reduced_pi_argument(x: &Float, w: u64) -> (Float, bool) {
    let k = x.round_to_int().expect("finite argument");
    let nearest = Float::from_int(&k, u64::from(k.bit_len()).max(1), NEAR);
    (pi_at(w).mul(&x.sub(&nearest, w, NEAR), w, NEAR), k.is_odd())
}

fn sin_pi(x: &Float, w: u64) -> Float {
    let (r, odd) = reduced_pi_argument(x, w);
    let s = r.sin(w, NEAR);
    if odd { s.neg() } else { s }
}

/// Digamma asymptotic tail `Σ_{k≥1} B₂ₖ / (2k·z^{2k})` at precision `w`, for a
/// large positive `z`; mirrors [`stirling_tail`] (asymptotic, with the same
/// safety net if a term stops shrinking).
fn digamma_tail(z: &Float, w: u64) -> Float {
    let z2 = z.mul(z, w, NEAR);
    let mut zpow = z2.clone(); // z^{2k}, starts at z² (k = 1)
    let mut sum = Float::zero(w);
    let mut table = BernoulliTable::new();
    let mut prev_msb = i64::MAX;
    let mut k = 1u64;
    loop {
        // coeff = B₂ₖ / (2k).
        let coeff = table
            .even(k)
            .div(&Rational::from_integer(Int::from_u64(2 * k)));
        let term = Float::from_rational(&coeff, w, NEAR).div(&zpow, w, NEAR);
        let msb = float_msb(&term);
        if msb < -(w as i64) {
            break;
        }
        if msb >= prev_msb {
            break;
        }
        prev_msb = msb;
        sum = sum.add(&term, w, NEAR);
        zpow = zpow.mul(&z2, w, NEAR); // z^{2k+2}
        k += 1;
    }
    sum
}

/// `ψ(x)` for finite `x` at precision `w`, via the upward recurrence
/// `ψ(x) = ψ(z) − Σ_{j<m} 1/(x+j)` with `z = x+m ≳ w/4`.
fn digamma_pos_at(x: &Float, w: u64) -> Float {
    let bw = 64 - w.leading_zeros() as u64;
    let n = w + 2 * bw + 48;
    let z_thresh = (n / 4 + 8) as i64;
    let fx = if float_msb(x) >= 63 {
        z_thresh
    } else {
        x.floor().and_then(|i| i.to_i64()).unwrap_or(z_thresh)
    };
    let m = if fx >= z_thresh { 0 } else { z_thresh - fx };
    let z = x.add(&iflt(m, n), n, NEAR);
    // Σ_{j=0}^{m−1} 1/(x+j).
    let mut s = Float::zero(n);
    for j in 0..m {
        let d = x.add(&iflt(j, n), n, NEAR);
        s = s.add(&iflt(1, n).div(&d, n, NEAR), n, NEAR);
    }
    // ψ(z) = ln z − 1/(2z) − tail.
    let ln_z = z.ln(n, NEAR);
    let half_over_z = iflt(1, n).div(&z, n, NEAR).scale_pow2(-1);
    let psi_z = ln_z
        .sub(&half_over_z, n, NEAR)
        .sub(&digamma_tail(&z, n), n, NEAR);
    psi_z.sub(&s, n, NEAR).round(w, NEAR)
}

/// `ψ(x)` for finite `x` (not a non-positive integer) at precision `w`.
fn digamma_at(x: &Float, w: u64) -> Float {
    let half = rflt(1, 2, w + 8);
    if x.partial_cmp(&half) == Some(Ordering::Less) {
        // Reflection: ψ(x) = ψ(1−x) − π·cot(πx), with 1−x > ½.
        let n = w + 48 + float_msb(x).max(0) as u64;
        let one = iflt(1, n);
        let one_minus_x = one.sub(x, n, NEAR);
        let psi1 = digamma_pos_at(&one_minus_x, n);
        let pix = reduced_pi_argument(x, n).0;
        let cot = pix.cos(n, NEAR).div(&pix.sin(n, NEAR), n, NEAR);
        let pcot = pi_at(n).mul(&cot, n, NEAR);
        return psi1.sub(&pcot, n, NEAR).round(w, NEAR);
    }
    digamma_pos_at(x, w)
}

/// `ψ⁽ⁿ⁾(z)` for order `n ≥ 1` and large positive `z`, via the asymptotic series
/// (DLMF 5.15.8).
fn polygamma_asymp(order: u64, z: &Float, w: u64) -> Float {
    let n = order;
    let zn = float_powi(z, n, w); // zⁿ
    let znp1 = zn.mul(z, w, NEAR); // z^{n+1}
    // (n−1)!/zⁿ + n!/(2 z^{n+1}).
    let mut acc = Float::from_int(&factorial_int(n - 1), w, NEAR).div(&zn, w, NEAR);
    acc = acc.add(
        &Float::from_int(&factorial_int(n), w, NEAR)
            .div(&znp1, w, NEAR)
            .scale_pow2(-1),
        w,
        NEAR,
    );
    // Tail Σ_{k≥1} B₂ₖ (2k+n−1)!/(2k)! / z^{2k+n}.
    let z2 = z.mul(z, w, NEAR);
    let mut zpow = znp1.mul(z, w, NEAR); // z^{n+2} (k = 1)
    let mut table = BernoulliTable::new();
    let mut prev_msb = i64::MAX;
    let mut k = 1u64;
    loop {
        // ratio = (2k+n−1)!/(2k)! = ∏_{i=1}^{n−1} (2k+i).
        let mut ratio = Int::ONE;
        for i in 1..n {
            ratio = ratio.mul(&Int::from_u64(2 * k + i));
        }
        let coeff = table.even(k).mul(&Rational::from_integer(ratio));
        let term = Float::from_rational(&coeff, w, NEAR).div(&zpow, w, NEAR);
        let msb = float_msb(&term);
        if msb < -(w as i64) {
            break;
        }
        if msb >= prev_msb {
            break;
        }
        prev_msb = msb;
        acc = acc.add(&term, w, NEAR);
        zpow = zpow.mul(&z2, w, NEAR);
        k += 1;
    }
    // Overall sign (−1)^{n−1}.
    if n % 2 == 1 { acc } else { acc.neg() }
}

/// `ψ⁽ⁿ⁾(x)` for order `n ≥ 1` and finite `x` (not a non-positive integer) at
/// precision `w`, via the upward recurrence
/// `ψ⁽ⁿ⁾(x) = ψ⁽ⁿ⁾(z) − (−1)ⁿ n! Σ_{j<m} 1/(x+j)^{n+1}`, `z = x+m` large.
fn polygamma_at(order: u64, x: &Float, w: u64) -> Float {
    let bw = 64 - w.leading_zeros() as u64;
    let n = w + 2 * bw + 48;
    let z_thresh = ((n / 4 + 8) as i64).max(2 * order as i64 + 8);
    let fx = if float_msb(x) >= 63 {
        z_thresh
    } else {
        x.floor().and_then(|i| i.to_i64()).unwrap_or(z_thresh)
    };
    let m = if fx >= z_thresh { 0 } else { z_thresh - fx };
    let z = x.add(&iflt(m, n), n, NEAR);
    let psi_z = polygamma_asymp(order, &z, n);
    // S = n! · Σ_{j<m} 1/(x+j)^{n+1}.
    let fact = Float::from_int(&factorial_int(order), n, NEAR);
    let mut s = Float::zero(n);
    for j in 0..m {
        let d = x.add(&iflt(j, n), n, NEAR);
        let dpow = float_powi(&d, order + 1, n);
        s = s.add(&fact.div(&dpow, n, NEAR), n, NEAR);
    }
    // ψ⁽ⁿ⁾(x) = ψ⁽ⁿ⁾(z) − (−1)ⁿ S.
    let raw = if order.is_multiple_of(2) {
        psi_z.sub(&s, n, NEAR)
    } else {
        psi_z.add(&s, n, NEAR)
    };
    raw.round(w, NEAR)
}

/// `(sign_negative, ln|Γ(x)|)` at precision `w` for finite `x` that is not a
/// non-positive integer; uses reflection (DLMF 5.5.3) for `x < 0`.
fn signed_ln_gamma_at(x: &Float, w: u64) -> (bool, Float) {
    if x.sign() == Sign::Positive {
        return (false, ln_gamma_at(x, w));
    }
    // x < 0: |Γ(x)| = π / (|sin πx| · Γ(1−x)); sign(Γ(x)) = sign(sin πx).
    let n = w + 48 + float_msb(x).max(0) as u64;
    let one = iflt(1, n);
    let one_minus_x = one.sub(x, n, NEAR);
    let lg = ln_gamma_at(&one_minus_x, n);
    let sinpix = sin_pi(x, n);
    let ln_pi = pi_at(n).ln(n, NEAR);
    let ln_abs_sin = sinpix.abs().ln(n, NEAR);
    let lnabs = ln_pi
        .sub(&ln_abs_sin, n, NEAR)
        .sub(&lg, n, NEAR)
        .round(w, NEAR);
    (sinpix.is_sign_negative(), lnabs)
}

/// `B(a, b) = Γ(a)Γ(b)/Γ(a+b)` at precision `w` via `exp` of log-gammas.
fn beta_at(a: &Float, b: &Float, w: u64) -> Float {
    let n = w + 16;
    let ab = a.add(b, n, NEAR);
    let (sa, la) = signed_ln_gamma_at(a, n);
    let (sb, lb) = signed_ln_gamma_at(b, n);
    let (sab, lab) = signed_ln_gamma_at(&ab, n);
    let v = la.add(&lb, n, NEAR).sub(&lab, n, NEAR);
    let mag = v.exp(n, NEAR);
    let neg = sa ^ sb ^ sab;
    if neg { mag.neg() } else { mag }.round(w, NEAR)
}

/// `Yₙ(x)` for order `n ≥ 0` and finite `x > 0` at precision `w` (DLMF 10.8.1).
fn bessel_y_at(n: u64, x: &Float, w: u64) -> Float {
    let ax_floor = x.abs().floor().and_then(|i| i.to_i64()).unwrap_or(i64::MAX);
    // Alternating series reaches ≈ e^{|x|} → ~1.4427·|x| guard bits.
    let x_guard = (((ax_floor as u128 + 1) * 185 / 128).min(u64::MAX as u128)) as u64;
    let ns = w + x_guard + n.saturating_mul(4) + 96;
    let half = x.scale_pow2(-1); // x/2
    let h2 = half.mul(&half, ns, NEAR); // (x/2)²
    let ln_half = half.ln(ns, NEAR);
    let jn = bessel_series_at(n, x, ns, true); // Jₙ(x)
    let pi = pi_at(ns);
    // (2/π) ln(x/2) Jₙ.
    let term_a = ln_half.mul(&jn, ns, NEAR).scale_pow2(1).div(&pi, ns, NEAR);
    // S1 = (x/2)^{−n} Σ_{k=0}^{n−1} (n−k−1)!/k! (x/2)^{2k}.
    let half_neg_n = if n == 0 {
        iflt(1, ns)
    } else {
        iflt(1, ns).div(&float_powi(&half, n, ns), ns, NEAR)
    };
    let mut s1 = Float::zero(ns);
    let mut hp = iflt(1, ns); // (x/2)^{2k}
    for k in 0..n {
        let coef = Float::from_int(&factorial_int(n - k - 1), ns, NEAR).div(
            &Float::from_int(&factorial_int(k), ns, NEAR),
            ns,
            NEAR,
        );
        s1 = s1.add(&coef.mul(&hp, ns, NEAR), ns, NEAR);
        hp = hp.mul(&h2, ns, NEAR);
    }
    let s1 = s1.mul(&half_neg_n, ns, NEAR);
    // S2 = Σ_{k≥0} (−1)ᵏ (Hₖ + H_{n+k} − 2γ) (x/2)^{2k+n}/(k!(n+k)!).
    let two_gamma = gamma_at(ns).scale_pow2(1);
    let mut e =
        float_powi(&half, n, ns).div(&Float::from_int(&factorial_int(n), ns, NEAR), ns, NEAR);
    let mut hk = Float::zero(ns); // H₀
    let mut hnk = harmonic_float(n, ns); // Hₙ
    let mut s2 = Float::zero(ns);
    let kmin = (ax_floor.max(0) as u64) + 2;
    let mut k = 0u64;
    loop {
        let psi = hk.add(&hnk, ns, NEAR).sub(&two_gamma, ns, NEAR);
        let mut term = psi.mul(&e, ns, NEAR);
        if k % 2 == 1 {
            term = term.neg();
        }
        s2 = s2.add(&term, ns, NEAR);
        if k > kmin && float_msb(&term) < -(ns as i64) {
            break;
        }
        k += 1;
        hk = hk.add(&iflt(1, ns).div(&iflt(k as i64, ns), ns, NEAR), ns, NEAR);
        hnk = hnk.add(
            &iflt(1, ns).div(&iflt((n + k) as i64, ns), ns, NEAR),
            ns,
            NEAR,
        );
        let denom = Int::from_u128(k as u128 * (n as u128 + k as u128));
        e = e
            .mul(&h2, ns, NEAR)
            .div(&Float::from_int(&denom, ns, NEAR), ns, NEAR);
        if e.is_zero() {
            break;
        }
    }
    // Yₙ = term_a − (1/π)(S1 + S2).
    let bracket = s1.add(&s2, ns, NEAR).div(&pi, ns, NEAR);
    term_a.sub(&bracket, ns, NEAR).round(w, NEAR)
}

/// `Kₙ(x)` for order `n ≥ 0` and finite `x > 0` at precision `w` (DLMF 10.31.1).
fn bessel_k_at(n: u64, x: &Float, w: u64) -> Float {
    let ax_floor = x.abs().floor().and_then(|i| i.to_i64()).unwrap_or(i64::MAX);
    // ln(x/2)·Iₙ ≈ e^{x} must cancel to Kₙ ≈ e^{−x} → ~2.885·x guard bits.
    let x_guard = (((ax_floor as u128 + 1) * 370 / 128).min(u64::MAX as u128)) as u64;
    let ns = w + x_guard + n.saturating_mul(4) + 96;
    let half = x.scale_pow2(-1);
    let h2 = half.mul(&half, ns, NEAR);
    let ln_half = half.ln(ns, NEAR);
    let in_ = bessel_series_at(n, x, ns, false); // Iₙ(x)
    // piece1 = ½ (x/2)^{−n} Σ_{k=0}^{n−1} (n−k−1)!/k! (−1)ᵏ (x/2)^{2k}.
    let half_neg_n = if n == 0 {
        iflt(1, ns)
    } else {
        iflt(1, ns).div(&float_powi(&half, n, ns), ns, NEAR)
    };
    let mut t1 = Float::zero(ns);
    let mut hp = iflt(1, ns);
    for k in 0..n {
        let mut coef = Float::from_int(&factorial_int(n - k - 1), ns, NEAR).div(
            &Float::from_int(&factorial_int(k), ns, NEAR),
            ns,
            NEAR,
        );
        if k % 2 == 1 {
            coef = coef.neg();
        }
        t1 = t1.add(&coef.mul(&hp, ns, NEAR), ns, NEAR);
        hp = hp.mul(&h2, ns, NEAR);
    }
    let piece1 = t1.mul(&half_neg_n, ns, NEAR).scale_pow2(-1);
    // piece2 = (−1)^{n+1} ln(x/2) Iₙ.
    let mut piece2 = ln_half.mul(&in_, ns, NEAR);
    if n.is_multiple_of(2) {
        piece2 = piece2.neg();
    }
    // piece3 = (−1)ⁿ ½ Σ_{k≥0} (Hₖ + H_{n+k} − 2γ) (x/2)^{2k+n}/(k!(n+k)!).
    let two_gamma = gamma_at(ns).scale_pow2(1);
    let mut e =
        float_powi(&half, n, ns).div(&Float::from_int(&factorial_int(n), ns, NEAR), ns, NEAR);
    let mut hk = Float::zero(ns);
    let mut hnk = harmonic_float(n, ns);
    let mut t2 = Float::zero(ns);
    let kmin = (ax_floor.max(0) as u64) + 2;
    let mut k = 0u64;
    loop {
        let psi = hk.add(&hnk, ns, NEAR).sub(&two_gamma, ns, NEAR);
        let term = psi.mul(&e, ns, NEAR);
        t2 = t2.add(&term, ns, NEAR);
        if k > kmin && float_msb(&term) < -(ns as i64) {
            break;
        }
        k += 1;
        hk = hk.add(&iflt(1, ns).div(&iflt(k as i64, ns), ns, NEAR), ns, NEAR);
        hnk = hnk.add(
            &iflt(1, ns).div(&iflt((n + k) as i64, ns), ns, NEAR),
            ns,
            NEAR,
        );
        let denom = Int::from_u128(k as u128 * (n as u128 + k as u128));
        e = e
            .mul(&h2, ns, NEAR)
            .div(&Float::from_int(&denom, ns, NEAR), ns, NEAR);
        if e.is_zero() {
            break;
        }
    }
    let mut piece3 = t2.scale_pow2(-1);
    if n % 2 == 1 {
        piece3 = piece3.neg();
    }
    piece1
        .add(&piece2, ns, NEAR)
        .add(&piece3, ns, NEAR)
        .round(w, NEAR)
}

#[cfg(test)]
mod agm_tests {
    extern crate std;
    use std::println;

    use super::*;
    use crate::RoundingMode::{AwayFromZero, Nearest, TowardNegative, TowardPositive, TowardZero};

    const MODES: [RoundingMode; 5] = [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ];

    // π via the Machin binary-split series (the production `pi_at` body without
    // the embedded-constant shortcut) — kept here only to benchmark against and
    // differentially validate the AGM π below, which is *not* wired into
    // production because the series matches or beats it at every precision.
    fn pi_series_at(w: u64) -> Float {
        let n = w + 32;
        let a1 = super::atan_recip_scaled(5, n);
        let a2 = super::atan_recip_scaled(239, n);
        let pi_scaled = a1.shl(4).checked_sub(&a2.shl(2)).unwrap();
        Float::round_raw(false, pi_scaled, -(n as i64), w, NEAR).0
    }

    // π via the Gauss–Legendre / Brent–Salamin AGM iteration (test-only; see
    // above). a₀=1, b₀=1/√2, t₀=1/4, p₀=1; step: a←(a+b)/2, b←√(ab),
    // t←t−p(a−a')², p←2p; π≈(a+b)²/(4t).
    fn pi_agm_at(w: u64) -> Float {
        let n = w + 32 + 2 * ilog2(w);
        let mut a = iflt(1, n);
        let mut b = rflt(1, 2, n).sqrt(n, NEAR);
        let mut t = rflt(1, 4, n);
        for p_exp in 0..(2 * ilog2(w) as i64 + 16) {
            let a1 = a.add(&b, n, NEAR).scale_pow2(-1);
            let b1 = a.mul(&b, n, NEAR).sqrt(n, NEAR);
            let diff = a.sub(&a1, n, NEAR);
            let d2 = diff.mul(&diff, n, NEAR).scale_pow2(p_exp);
            t = t.sub(&d2, n, NEAR);
            let conv = a1.sub(&b1, n, NEAR);
            a = a1;
            b = b1;
            if conv.is_zero() || floor_log2(&conv) <= -(w as i64) {
                break;
            }
        }
        let s = a.add(&b, n, NEAR);
        s.mul(&s, n, NEAR)
            .div(&t.scale_pow2(2), n, NEAR)
            .round(w, NEAR)
    }

    // Correctly-rounded π/ln through Ziv, but forcing a specific inner method,
    // so the differential tests can compare the two implementations end-to-end.
    fn pi_series(prec: u64, mode: RoundingMode) -> Float {
        Float::ziv(prec, mode, pi_series_at)
    }
    fn pi_agm(prec: u64, mode: RoundingMode) -> Float {
        Float::ziv(prec, mode, pi_agm_at)
    }
    fn ln_series(x: &Float, prec: u64, mode: RoundingMode) -> Float {
        let x = x.clone();
        Float::ziv(prec, mode, move |w| ln_series_at(&x.round(w, NEAR), w))
    }
    fn ln_agm(x: &Float, prec: u64, mode: RoundingMode) -> Float {
        let x = x.clone();
        Float::ziv(prec, mode, move |w| ln_agm_at(&x.round(w, NEAR), w))
    }

    fn same(a: &Float, b: &Float) -> bool {
        a.to_exact_string() == b.to_exact_string()
    }

    #[test]
    fn agm_quick_sanity() {
        // Fast low-precision checks that the AGM math is correct at all (these
        // call the `_at` functions directly regardless of the wiring
        // thresholds). ln is exercised only for x bounded away from 1, where
        // the AGM formula is accurate.
        for &prec in &[53u64, 200, 2000] {
            for &mode in &MODES {
                assert!(
                    same(&pi_agm(prec, mode), &pi_series(prec, mode)),
                    "quick pi_agm != series at {prec} bits, {mode:?}"
                );
            }
            for k in [2i64, 3, 7, 100, 1000] {
                let x = iflt(k, prec + 64);
                assert!(
                    same(&ln_agm(&x, prec, Nearest), &ln_series(&x, prec, Nearest)),
                    "quick ln_agm != series at {prec} bits, x={k}"
                );
            }
            let half = rflt(1, 2, prec + 64); // 0.5, far enough from 1
            assert!(same(
                &ln_agm(&half, prec, Nearest),
                &ln_series(&half, prec, Nearest)
            ));
        }
        // Known values.
        assert!(same(
            &ln_agm(&iflt(2, 2064), 2000, Nearest),
            &Float::ln2(2000, Nearest)
        ));
        assert!(same(&pi_agm(2000, Nearest), &Float::pi(2000, Nearest)));
    }

    #[test]
    fn ln_preserves_tiny_distances_from_one() {
        for k in [128, 16_384] {
            let p = 24;
            let one = iflt(1, 1);
            let delta = one.scale_pow2(-k);
            let above = one.add(&delta, k as u64 + 1, NEAR);
            let below = one.sub(&delta, k as u64 + 1, NEAR);
            // ln(1+d) lies immediately below d for either sign of d.
            let next_down = delta.sub(&delta.scale_pow2(-24), p, NEAR);
            let more_negative = delta.neg().sub(&delta.scale_pow2(-23), p, NEAR);
            for mode in MODES {
                let pos = match mode {
                    TowardNegative | TowardZero => &next_down,
                    _ => &delta,
                };
                let neg = match mode {
                    TowardNegative | AwayFromZero => more_negative.clone(),
                    _ => delta.neg(),
                };
                assert_eq!(&above.ln(p, mode), pos, "k={k}, {mode:?}");
                assert_eq!(below.ln(p, mode), neg, "k={k}, {mode:?}");
            }
        }
    }

    #[test]
    fn ln_near_one_matches_series() {
        // Absolute errors in the AGM formula are magnified near one.
        // Compare the certified implementation with a direct series.
        let prec = 4596;
        let ref_prec = prec;
        // x = 1 exactly (ln = 0), and x = 1 ± 2^-k for k straddling the fence.
        let mut xs = alloc::vec::Vec::new();
        xs.push(iflt(1, prec + 64));
        for k in [10i64, 33, 60, 200] {
            let d = iflt(1, prec + 64).scale_pow2(-k);
            xs.push(iflt(1, prec + 64).add(&d, prec + 64, NEAR));
            xs.push(iflt(1, prec + 64).sub(&d, prec + 64, NEAR));
        }
        for x in &xs {
            for &mode in &MODES {
                assert!(
                    same(&x.ln(prec, mode), &ln_series(x, ref_prec, mode)),
                    "wired ln != series near 1 at {prec} bits, {mode:?}, x={}",
                    x.to_exact_string()
                );
            }
        }
    }

    #[test]
    fn ln_agm_matches_series_all_modes() {
        // A spread of x > 0 (including < 1) and precisions crossing the AGM
        // threshold. LCG for reproducibility.
        let mut state: u64 = 0x1234_5678_9abc_def1;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        for &prec in &[64u64, 777, 9000] {
            let cases = if prec >= 40000 { 3 } else { 8 };
            for _ in 0..cases {
                // x = mantissa · 2^scale, scale in [-40, 40].
                let mant = Int::from_u64(next() | 1);
                let scale = (next() % 81) as i64 - 40;
                let x = Float::from_int(&mant, prec + 64, NEAR).scale_pow2(scale);
                for &mode in &MODES {
                    let s = ln_series(&x, prec, mode);
                    let a = ln_agm(&x, prec, mode);
                    assert!(
                        same(&s, &a),
                        "ln_agm != series at {prec} bits, {mode:?}, x={}",
                        x.to_exact_string()
                    );
                    assert!(
                        same(&x.ln(prec, mode), &s),
                        "Float::ln != series at {prec} bits, {mode:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn ln_agm_known_values() {
        // ln(2) equals the embedded constant; ln(e) = 1; ln(1) = 0.
        for &prec in &[500u64, 3000] {
            let two = iflt(2, prec + 64);
            assert!(
                same(&ln_agm(&two, prec, Nearest), &Float::ln2(prec, Nearest)),
                "ln_agm(2) != ln2 at {prec}"
            );
            let e = Float::e(prec + 64, Nearest);
            let one = iflt(1, prec);
            assert!(
                same(&ln_agm(&e, prec, Nearest), &one),
                "ln_agm(e) != 1 at {prec}"
            );
        }
    }

    #[test]
    #[ignore = "high-precision differential (slow); run with --ignored"]
    fn ln_agm_high_precision_matches_series() {
        // Above the wired threshold, so Float::ln itself takes the AGM path.
        for &prec in &[40000u64, 70000] {
            let x = iflt(3, prec + 64).scale_pow2(-1); // 1.5
            for &mode in &MODES {
                assert!(same(&ln_agm(&x, prec, mode), &ln_series(&x, prec, mode)));
                assert!(same(&x.ln(prec, mode), &ln_series(&x, prec, mode)));
            }
        }
    }

    #[test]
    #[ignore = "timing benchmark; run with --ignored --nocapture"]
    fn agm_crossover() {
        use std::time::Instant;
        fn t<F: Fn() -> Float>(f: F) -> f64 {
            let start = Instant::now();
            let _ = f();
            start.elapsed().as_secs_f64() * 1e3
        }
        println!("\n== π: Machin series vs Brent–Salamin AGM (ms) ==");
        println!(
            "{:>10}  {:>12}  {:>12}  {:>8}",
            "bits", "series", "agm", "speedup"
        );
        for &w in &[
            1u64 << 12,
            1 << 14,
            1 << 15,
            1 << 16,
            1 << 17,
            1 << 18,
            1 << 19,
        ] {
            let ts = t(|| pi_series_at(w));
            let ta = t(|| pi_agm_at(w));
            println!("{w:>10}  {ts:>12.2}  {ta:>12.2}  {:>7.2}x", ts / ta);
        }
        println!("\n== ln: atanh series vs AGM (ms) ==");
        println!(
            "{:>10}  {:>12}  {:>12}  {:>8}",
            "bits", "series", "agm", "speedup"
        );
        let x = iflt(3, 1 << 20).scale_pow2(-1); // 1.5
        for &w in &[
            1u64 << 12,
            1 << 13,
            1 << 14,
            1 << 15,
            1 << 16,
            1 << 17,
            1 << 18,
        ] {
            let xw = x.round(w, NEAR);
            let ts = t(|| ln_series_at(&xw, w));
            let ta = t(|| ln_agm_at(&xw, w));
            println!("{w:>10}  {ts:>12.2}  {ta:>12.2}  {:>7.2}x", ts / ta);
        }
    }
}

#[cfg(test)]
mod sin_cos_rect_tests {
    extern crate std;
    use std::println;

    use super::*;
    use crate::RoundingMode::{AwayFromZero, Nearest, TowardNegative, TowardPositive, TowardZero};

    const MODES: [RoundingMode; 5] = [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ];

    /// `sin_cos_at` with a forced choice of series, so the two implementations
    /// can be compared through the identical quadrant reduction + Ziv wrapper.
    fn sin_cos_full(x: &Float, prec: u64, mode: RoundingMode, rect: bool) -> (Float, Float) {
        let series = move |r: &Float, w: u64| {
            if rect {
                sin_cos_series_rect(r, w)
            } else {
                sin_cos_series_simple(r, w)
            }
        };
        let at = move |x: &Float, w: u64| -> (Float, Float) {
            let pi = pi_at(w);
            let half_pi = pi.scale_pow2(-1);
            let q = x.div(&half_pi, w, NEAR).round_half_up_to_int();
            let r = x.sub(
                &Float::from_int(&q, w, NEAR).mul(&half_pi, w, NEAR),
                w,
                NEAR,
            );
            let (sr, cr) = series(&r, w);
            let quad = q.rem_euclid(&Int::from_i64(4)).to_i64().unwrap_or(0);
            match quad {
                0 => (sr, cr),
                1 => (cr, sr.neg()),
                2 => (sr.neg(), cr.neg()),
                _ => (cr.neg(), sr),
            }
        };
        let xs = x.clone();
        let at2 = at;
        let s = Float::ziv(prec, mode, move |w| at2(&xs.round(w, NEAR), w).0);
        let xc = x.clone();
        let c = Float::ziv(prec, mode, move |w| at(&xc.round(w, NEAR), w).1);
        (s, c)
    }

    fn bit_identical(a: &Float, b: &Float) -> bool {
        a.repr == b.repr && a.precision == b.precision
    }

    /// A crude xorshift so tests stay dependency-free and deterministic.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        /// A random finite float at precision `p`, magnitude scaled by `scale`.
        fn float(&mut self, p: u64, scale: i64) -> Float {
            let mant = Int::from_i64((self.next() >> 1) as i64);
            let f = Float::from_int(&mant, p, NEAR);
            let e = (self.next() % 30) as i64 - 15 + scale;
            let f = f.scale_pow2(e);
            if self.next() & 1 == 0 { f.neg() } else { f }
        }
    }

    fn differential(precisions: &[u64], per_prec: usize) {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for &p in precisions {
            for _ in 0..per_prec {
                // Mix tiny, ~1, and large (big quadrant reduction) magnitudes.
                for &scale in &[-20i64, 0, 30] {
                    let x = rng.float(p, scale);
                    for &mode in &MODES {
                        let (ss, sc) = sin_cos_full(&x, p, mode, false);
                        let (rs, rc) = sin_cos_full(&x, p, mode, true);
                        assert!(
                            bit_identical(&ss, &rs),
                            "sin mismatch p={p} mode={mode:?} x={x:?}"
                        );
                        assert!(
                            bit_identical(&sc, &rc),
                            "cos mismatch p={p} mode={mode:?} x={x:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rect_matches_simple_fast() {
        // Small-w edge cases (few blocks) plus a straddle of the 1024 crossover.
        differential(&[300, 900, 1024, 1536, 2048], 5);
    }

    #[test]
    fn rect_known_values() {
        let p = 2048;
        let n = Nearest;
        // sin 0 = 0, cos 0 = 1.
        let (s0, c0) = sin_cos_series_rect(&Float::zero(p + 32), p);
        assert!(s0.is_zero());
        assert!(c0.sub(&iflt(1, p), p, n).is_zero());
        // sin²+cos² = 1 at a generic argument.
        let x = Float::from_int(&Int::from_i64(7), p, n).div(
            &Float::from_int(&Int::from_i64(10), p, n),
            p,
            n,
        );
        let s = x.sin(p, n);
        let c = x.cos(p, n);
        let one = s.mul(&s, p, n).add(&c.mul(&c, p, n), p, n);
        assert!(one.sub(&iflt(1, p), p, n).abs() < rflt(1, 1i64 << 60, p));
        // sin(π/6) ≈ 1/2.
        let pi6 = Float::pi(p, n).div(&Float::from_int(&Int::from_i64(6), p, n), p, n);
        let half = pi6.sin(p, n);
        assert!(half.sub(&rflt(1, 2, p), p, n).abs() < rflt(1, 1i64 << 60, p));
    }

    #[test]
    #[ignore = "heavy: run with --release --ignored"]
    fn rect_matches_simple_heavy() {
        differential(&[3000, 4096, 8192, 16384], 4);
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -- --ignored bench_sin_cos_rect --nocapture"]
    fn bench_sin_cos_rect() {
        use std::time::Instant;
        let n = Nearest;
        fn t(iters: u32, mut f: impl FnMut()) -> f64 {
            f();
            let mut best = f64::MAX;
            for _ in 0..3 {
                let s = Instant::now();
                for _ in 0..iters {
                    f();
                }
                best = best.min(s.elapsed().as_secs_f64() / iters as f64);
            }
            best
        }
        println!("\n  w        simple(ms)   rect(ms)   speedup   Cblock");
        for &w in &[
            256u64, 512, 1024, 1500, 2048, 4096, 8192, 16384, 32768, 65536,
        ] {
            let x = Float::from_int(&Int::from_i64(12345), w + 64, n).div(
                &Float::from_int(&Int::from_i64(10000), w + 64, n),
                w + 64,
                n,
            );
            let iters: u32 = if w <= 1024 {
                200
            } else if w <= 4096 {
                40
            } else if w <= 16384 {
                8
            } else {
                2
            };
            // Reduce once to r ∈ [−π/4, π/4] to time the series itself.
            let z = scaled_int(&x, (w + 32) as i64)
                .magnitude()
                .square()
                .shr(w + 32);
            let c = ((2 * sin_cos_term_count(&z, w + 32)) as f64).sqrt().ceil() as u64;
            let ts = t(iters, || {
                std::hint::black_box(sin_cos_series_simple(&x, w));
            });
            let tr = t(iters, || {
                std::hint::black_box(sin_cos_series_rect(&x, w));
            });
            println!(
                "{w:>6}   {:>10.4} {:>10.4}   {:>6.2}x   {c:>5}",
                ts * 1e3,
                tr * 1e3,
                ts / tr
            );
        }
    }
}

#[cfg(test)]
mod transc_rect_tests {
    extern crate std;
    use std::println;

    use super::*;
    use crate::RoundingMode::{AwayFromZero, Nearest, TowardNegative, TowardPositive, TowardZero};

    const MODES: [RoundingMode; 5] = [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ];

    fn bit_identical(a: &Float, b: &Float) -> bool {
        a.repr == b.repr && a.precision == b.precision
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        /// A positive fraction `num/den ∈ (0, 1)` at precision `p` (`den ≥ 2`);
        /// strictly below 1 so the odd series (which diverge at `x = 1`)
        /// converge.
        fn frac(&mut self, p: u64, den: u64) -> Float {
            let num = 1 + self.next() % (den - 1);
            Float::from_int(&Int::from_u64(num), p, NEAR).div(
                &Float::from_int(&Int::from_u64(den), p, NEAR),
                p,
                NEAR,
            )
        }
    }

    /// Correctly-rounded value of a raw series through the shared Ziv wrapper.
    fn crr(prec: u64, mode: RoundingMode, f: impl Fn(u64) -> Float) -> Float {
        Float::ziv(prec, mode, f)
    }

    /// exp(r) for small |r| < 1, forcing the rectangular or term-by-term sum.
    fn exp_small(r: &Float, prec: u64, mode: RoundingMode, rect: bool) -> Float {
        crr(prec, mode, |w| {
            let rs = scaled_int(r, w as i64);
            let sum = if rect {
                exp_taylor_sum_rect(&rs, w)
            } else {
                exp_taylor_sum_simple(&rs, w)
            };
            Float::round_raw(false, sum.magnitude(), -(w as i64), w, NEAR).0
        })
    }

    /// The erf Kummer pre-factor sum a·Σ…, forcing the path.
    fn erf_kummer(a: &Float, prec: u64, mode: RoundingMode, rect: bool) -> Float {
        crr(prec, mode, |w| {
            let as_ = scaled_int(a, w as i64).magnitude();
            let sum = if rect {
                erf_kummer_sum_rect(&as_, w)
            } else {
                erf_kummer_sum_simple(&as_, w)
            };
            Float::round_raw(false, sum, -(w as i64), w, NEAR).0
        })
    }

    /// The raw ascending Bessel series through the Ziv wrapper, forcing the
    /// rectangular or term-by-term bracket path (bypassing the dispatch
    /// threshold) so both can be compared at the same precision. Mirrors
    /// [`bessel_series_at`] exactly apart from that forced choice.
    fn bessel_forced(
        order: u64,
        x: &Float,
        prec: u64,
        mode: RoundingMode,
        alternating: bool,
        rect: bool,
    ) -> Float {
        crr(prec, mode, |w| {
            let ax_floor = x.abs().floor().and_then(|i| i.to_i64()).unwrap_or(i64::MAX);
            let x_guard = (((ax_floor as u128 + 1) * 185 / 128).min(u64::MAX as u128)) as u64;
            let ns = w + x_guard + 64;
            let half = x.scale_pow2(-1);
            let hs = scaled_int(&half, ns as i64);
            let h2 = hs.square().div_2k_trunc(ns);
            let sum = if rect {
                bessel_bracket_rect(order, &h2, ns, alternating)
            } else {
                bessel_bracket_simple(order, &h2, ns, alternating)
            };
            let uf = Float::round_raw(sum.is_negative(), sum.magnitude(), -(ns as i64), ns, NEAR).0;
            let pref = float_powi(&half, order, ns).div(&factorial_float(order, ns), ns, NEAR);
            uf.mul(&pref, ns, NEAR).round(w, NEAR)
        })
    }

    /// Differential check: forced-rect vs forced-simple Bessel bracket are
    /// bit-identical after correct rounding, across random `x`/order and modes.
    fn bessel_differential(precisions: &[u64], per_prec: usize, modes: &[RoundingMode]) {
        let mut rng = Rng(0x0be5_5e1c_0de0_1234);
        let orders = [0u64, 1, 2, 5];
        for &p in precisions {
            for _ in 0..per_prec {
                for &mode in modes {
                    // Small argument x ∈ (0, 2) and a larger x ∈ (0, 12) that
                    // drives the alternating J series well past its peak.
                    let xs = rng.frac(p + 96, 6).mul(
                        &Float::from_int(&Int::from_i64(12), p + 96, NEAR),
                        p + 96,
                        NEAR,
                    );
                    let xl = rng.frac(p + 96, 3).mul(
                        &Float::from_int(&Int::from_i64(36), p + 96, NEAR),
                        p + 96,
                        NEAR,
                    );
                    let order = orders[(rng.next() as usize) % orders.len()];
                    for x in [&xs, &xl] {
                        for alternating in [true, false] {
                            let s = bessel_forced(order, x, p, mode, alternating, false);
                            let r = bessel_forced(order, x, p, mode, alternating, true);
                            assert!(
                                bit_identical(&s, &r),
                                "bessel alt={alternating} n={order} p={p} mode={mode:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn differential(precisions: &[u64], per_prec: usize) {
        differential_modes(precisions, per_prec, &MODES);
    }

    fn differential_modes(precisions: &[u64], per_prec: usize, modes: &[RoundingMode]) {
        let mut rng = Rng(0x0bad_c0de_1234_5678);
        for &p in precisions {
            for _ in 0..per_prec {
                for &mode in modes {
                    // atanh: x ∈ (0, 1/3); atan: x ∈ (0, 1/4).
                    let xa = rng.frac(p + 96, 3);
                    let s = crr(p, mode, |w| atanh_series_simple(&xa, w));
                    let r = crr(p, mode, |w| odd_series_rect(&xa, w, false));
                    assert!(bit_identical(&s, &r), "atanh p={p} mode={mode:?}");
                    let xt = rng.frac(p + 96, 4);
                    let s = crr(p, mode, |w| atan_series_simple(&xt, w));
                    let r = crr(p, mode, |w| odd_series_rect(&xt, w, true));
                    assert!(bit_identical(&s, &r), "atan p={p} mode={mode:?}");
                    // exp: r ∈ (−1, 1), scaled small to mirror the reduced argument.
                    let mut re = rng.frac(p + 96, 1 << 20).scale_pow2(-1);
                    if rng.next() & 1 == 0 {
                        re = re.neg();
                    }
                    let s = exp_small(&re, p, mode, false);
                    let r = exp_small(&re, p, mode, true);
                    assert!(bit_identical(&s, &r), "exp p={p} mode={mode:?}");
                    // erf pre-factor: a ∈ (0, 3).
                    let a = rng.frac(p + 96, 3000).mul(
                        &Float::from_int(&Int::from_i64(3), p + 96, NEAR),
                        p + 96,
                        NEAR,
                    );
                    let s = erf_kummer(&a, p, mode, false);
                    let r = erf_kummer(&a, p, mode, true);
                    assert!(bit_identical(&s, &r), "erf p={p} mode={mode:?}");
                }
            }
        }
    }

    #[test]
    fn rect_matches_simple_fast() {
        // The rect and simple series are compared directly (not via the
        // threshold dispatch), so modest precisions already exercise every
        // rect block path (C ≥ 2); heavier straddles live in the ignored test.
        differential(&[256, 640, 1200], 2);
    }

    #[test]
    #[ignore = "heavy: run with --release --ignored"]
    fn rect_matches_simple_heavy() {
        // All five rounding modes, straddling every crossover (1536 odd,
        // 2048 erf, 3072 exp) and well beyond.
        differential(&[1536, 2048, 3072, 4096, 12000, 48000], 3);
    }

    #[test]
    fn bessel_rect_matches_simple_fast() {
        // Compared path-vs-path (not via the dispatch threshold), so modest
        // precisions already exercise the signed rect blocks (C ≥ 2).
        bessel_differential(&[256, 640, 1200], 2, &MODES);
    }

    #[test]
    #[ignore = "heavy: run with --release --ignored"]
    fn bessel_rect_matches_simple_heavy() {
        // All five modes, straddling the 1024 crossover and well beyond.
        bessel_differential(&[1024, 1536, 3072, 8192, 32000], 3, &MODES);
    }

    #[test]
    fn known_values() {
        let p = 4096; // above every crossover → exercises the rect paths
        let n = Nearest;
        // exp(1) = e; ln(e) = 1.
        let e = iflt(1, p).exp(p, n);
        assert!(bit_identical(&e.ln(p, n), &iflt(1, p)));
        // atan(1) = π/4.
        let at1 = iflt(1, p).atan(p, n);
        let pi4 = Float::pi(p, n).scale_pow2(-2);
        assert!(at1.sub(&pi4, p, n).abs() < rflt(1, 1i64 << 60, p));
        // ln(e^x) = x for a generic x (drives atanh).
        let x = rflt(7, 10, p);
        assert!(x.exp(p, n).ln(p, n).sub(&x, p, n).abs() < rflt(1, 1i64 << 60, p));
        // erf(0) = 0, erf(1) known.
        assert!(Float::zero(p).erf(p, n).is_zero());
        let erf1 = iflt(1, p).erf(p, n);
        assert!(erf1 > rflt(842, 1000, p) && erf1 < rflt(843, 1000, p));
        // Bessel (rect path at p = 4096): J₀(0) = I₀(0) = 1, Jₙ(0) = Iₙ(0) = 0.
        assert!(bit_identical(
            &Float::zero(p).bessel_j(0, p, n),
            &iflt(1, p)
        ));
        assert!(bit_identical(
            &Float::zero(p).bessel_i(0, p, n),
            &iflt(1, p)
        ));
        assert!(Float::zero(p).bessel_j(3, p, n).is_zero());
        assert!(Float::zero(p).bessel_i(2, p, n).is_zero());
        // J₀(1) ≈ 0.7651976865579665…, I₀(1) ≈ 1.2660658777520083…
        let j0 = iflt(1, p).bessel_j(0, p, n);
        assert!(j0 > rflt(76519, 100000, p) && j0 < rflt(76520, 100000, p));
        let i0 = iflt(1, p).bessel_i(0, p, n);
        assert!(i0 > rflt(126606, 100000, p) && i0 < rflt(126607, 100000, p));
        // J₁(5) ≈ −0.32757913759146522… (sign oscillation past the peak).
        let j1_5 = iflt(5, p).bessel_j(1, p, n);
        assert!(j1_5 < rflt(-32757, 100000, p) && j1_5 > rflt(-32758, 100000, p));
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -- --ignored bench_transc_rect --nocapture"]
    fn bench_transc_rect() {
        use std::time::Instant;
        fn t(iters: u32, mut f: impl FnMut()) -> f64 {
            f();
            let mut best = f64::MAX;
            for _ in 0..3 {
                let s = Instant::now();
                for _ in 0..iters {
                    f();
                }
                best = best.min(s.elapsed().as_secs_f64() / iters as f64);
            }
            best
        }
        let widths = [
            256u64, 512, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 65536,
        ];
        for &w in &widths {
            let iters: u32 = if w <= 1024 {
                200
            } else if w <= 4096 {
                40
            } else if w <= 16384 {
                8
            } else {
                2
            };
            // atanh at x = 1/3, atan at x = 1/4 (worst-case series length).
            let xa = rflt(1, 3, w + 96);
            let xt = rflt(1, 4, w + 96);
            let re = rflt(1, 3, w + 96); // exp reduced arg ~ ln2/2
            let a = rflt(3, 2, w + 96); // erf argument
            let rows: [(&str, f64, f64); 4] = [
                (
                    "atanh",
                    t(iters, || {
                        std::hint::black_box(atanh_series_simple(&xa, w));
                    }),
                    t(iters, || {
                        std::hint::black_box(odd_series_rect(&xa, w, false));
                    }),
                ),
                (
                    "atan ",
                    t(iters, || {
                        std::hint::black_box(atan_series_simple(&xt, w));
                    }),
                    t(iters, || {
                        std::hint::black_box(odd_series_rect(&xt, w, true));
                    }),
                ),
                (
                    "exp  ",
                    {
                        let rs = scaled_int(&re, (w + 16) as i64);
                        t(iters, || {
                            std::hint::black_box(exp_taylor_sum_simple(&rs, w + 16));
                        })
                    },
                    {
                        let rs = scaled_int(&re, (w + 16) as i64);
                        t(iters, || {
                            std::hint::black_box(exp_taylor_sum_rect(&rs, w + 16));
                        })
                    },
                ),
                (
                    "erf  ",
                    {
                        let as_ = scaled_int(&a, (w + 32) as i64).magnitude();
                        t(iters, || {
                            std::hint::black_box(erf_kummer_sum_simple(&as_, w + 32));
                        })
                    },
                    {
                        let as_ = scaled_int(&a, (w + 32) as i64).magnitude();
                        t(iters, || {
                            std::hint::black_box(erf_kummer_sum_rect(&as_, w + 32));
                        })
                    },
                ),
            ];
            for (name, ts, tr) in rows {
                println!(
                    "{name}  w={w:>6}   simple {:>9.4}ms   rect {:>9.4}ms   {:>5.2}x",
                    ts * 1e3,
                    tr * 1e3,
                    ts / tr
                );
            }
        }
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -- --ignored bench_bessel_rect --nocapture"]
    fn bench_bessel_rect() {
        use std::time::Instant;
        fn t(iters: u32, mut f: impl FnMut()) -> f64 {
            f();
            let mut best = f64::MAX;
            for _ in 0..3 {
                let s = Instant::now();
                for _ in 0..iters {
                    f();
                }
                best = best.min(s.elapsed().as_secs_f64() / iters as f64);
            }
            best
        }
        let widths = [256u64, 512, 768, 1024, 1536, 2048, 4096, 8192, 16384, 65536];
        // (label, argument x, order n, alternating). Small and large arguments,
        // orders 0/2, both J (alternating) and I (positive).
        let cases: [(&str, i64, u64, bool); 4] = [
            ("J0 x=2 ", 2, 0, true),
            ("J2 x=15", 15, 2, true),
            ("I0 x=2 ", 2, 0, false),
            ("I0 x=15", 15, 0, false),
        ];
        for &w in &widths {
            let iters: u32 = if w <= 1024 {
                100
            } else if w <= 4096 {
                30
            } else if w <= 16384 {
                6
            } else {
                2
            };
            for (name, xi, order, alternating) in cases {
                // Build h2 = (x/2)²·2^{ns} at the working scale the series uses.
                let ax = (xi as u128 * 185 / 128 + 1) as u64;
                let ns = w + ax + 64;
                let x = iflt(xi, ns);
                let half = x.scale_pow2(-1);
                let h2 = scaled_int(&half, ns as i64).square().div_2k_trunc(ns);
                let ts = t(iters, || {
                    std::hint::black_box(bessel_bracket_simple(order, &h2, ns, alternating));
                });
                let tr = t(iters, || {
                    std::hint::black_box(bessel_bracket_rect(order, &h2, ns, alternating));
                });
                println!(
                    "{name}  w={w:>6}   simple {:>9.4}ms   rect {:>9.4}ms   {:>5.2}x",
                    ts * 1e3,
                    tr * 1e3,
                    ts / tr
                );
            }
        }
    }
}
