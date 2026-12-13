//! Arbitrary-precision base-10 floating point.
//!
//! [`Decimal`] stores `coefficient · 10^exponent` with an arbitrary-precision
//! [`Int`] coefficient and an `i64` exponent — the exact analog of Python's
//! `Decimal` / Java's `BigDecimal`. Addition, subtraction, and multiplication
//! are **exact** (base-10 numbers are closed under them); division and explicit
//! rounding take a target number of significant digits (or a fixed exponent,
//! via [`Decimal::quantize`]) and a [`Rounding`] mode.
//!
//! Because trailing zeros are preserved, `"1.50"` and `"1.5"` are distinct
//! representations that compare *equal* — handy for money, where the scale is
//! meaningful.
//!
//! Use [`Decimal::div_quantized`] to divide directly at a fixed scale or
//! [`DecimalContext`] for a sequence of calculations at one precision.
//! The checked arithmetic methods return errors for exponent overflow,
//! division by zero and invalid square roots. For checked addition,
//! subtraction, quantization, rounded division and square root, a scale
//! adjustment or precision request can grow the working numerator by at
//! most `u32::MAX / 4` decimal places. Smaller operations can still require
//! substantial memory.

use core::cmp::Ordering;
use core::fmt;

use alloc::string::{String, ToString};

use crate::binary::{Direction, F32, F64, Format};
use crate::error::{Error, Result};
use crate::int::Int;
use crate::nat::cmp_limbs;

mod context;
mod format;
pub use context::{DecimalContext, DecimalStatus};

// The boolean records whether any nonzero digits were discarded.
type Calculation = Result<(Decimal, bool)>;

/// Rounding modes for [`Decimal`] division and rounding.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Rounding {
    /// Round toward zero (truncate).
    Down,
    /// Round away from zero.
    Up,
    /// Round toward negative infinity.
    Floor,
    /// Round toward positive infinity.
    Ceiling,
    /// Round to nearest; ties away from zero.
    HalfUp,
    /// Round to nearest; ties toward zero.
    HalfDown,
    /// Round to nearest; ties to even (banker's rounding). The default.
    #[default]
    HalfEven,
}

/// An arbitrary-precision base-10 floating-point number, `coefficient · 10^exponent`.
#[derive(Clone)]
pub struct Decimal {
    coeff: Int,
    exp: i64,
}

/// Small powers fit inline, including every power up to 10^19.
fn pow10(n: u64) -> Int {
    if n <= 19 {
        Int::from_u64(10u64.pow(n as u32))
    } else {
        Int::pow10(n)
    }
}

fn scale(n: &Int, places: u64) -> Int {
    if n.is_zero() || places == 0 {
        n.clone()
    } else if places <= 19 {
        n.mul(&pow10(places))
    } else {
        n.mul_pow10(places)
    }
}

// Four bits per new decimal digit is a conservative upper bound for growth.
// Keep the estimate within Int::bit_len's u32 range before exponentiation.
const MAX_EXPANSION: u64 = u32::MAX as u64 / 4;

fn checked_scale(n: &Int, places: i128, max_expansion: u64) -> Result<Int> {
    if n.is_zero() {
        return Ok(Int::ZERO);
    }
    if places > i128::from(max_expansion) {
        return Err(Error::Overflow);
    }
    Ok(scale(
        n,
        u64::try_from(places).map_err(|_| Error::Overflow)?,
    ))
}

/// Number of decimal digits in `|n|` (`1` for zero).
fn digit_count(n: &Int) -> u64 {
    match n.limbs() {
        [] => return 1,
        [x] => return u64::from(x.ilog10() + 1),
        _ => {}
    }
    // Floor(log10(2) * 2^64). Even over u64::MAX bits this underestimates
    // log10(2^(bits-1)) by < 0.29. The leading bit accounts for another
    // < 0.31, so one exact comparison settles the digit count.
    let bits = n.magnitude_ref().bit_len();
    let digits = (((bits - 1) as u128 * 5_553_023_288_523_357_132) >> 64) as u64 + 1;
    digits + u64::from(cmp_limbs(n.limbs(), pow10(digits).limbs()) != Ordering::Less)
}

/// Compares |a|·10^k with |b| for nonzero operands. Each 64-bit limb
/// contributes at most 20 decimal digits, so distant exponents are cheap.
fn cmp_scaled(a: &Int, k: u64, b: &Int) -> Ordering {
    if k == 0 {
        cmp_limbs(a.limbs(), b.limbs())
    } else if k >= 20 * b.limbs().len() as u64 {
        Ordering::Greater
    } else {
        cmp_limbs(scale(a, k).limbs(), b.limbs())
    }
}

/// Rounds an inexact truncated quotient, given the fractional magnitude
/// compared with 1/2. The exact sign matters even when q is zero.
fn round_inexact(q: Int, neg: bool, half: Ordering, mode: Rounding) -> Int {
    let increment = match mode {
        Rounding::Down => false,
        Rounding::Up => true,
        Rounding::Floor => neg,
        Rounding::Ceiling => !neg,
        Rounding::HalfUp => half != Ordering::Less,
        Rounding::HalfDown => half == Ordering::Greater,
        Rounding::HalfEven => match half {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => q.is_odd(),
        },
    };
    if increment {
        if neg {
            q.sub(&Int::ONE)
        } else {
            q.add(&Int::ONE)
        }
    } else {
        q
    }
}

fn round_ratio(num: &Int, den: &Int, mode: Rounding) -> (Int, bool) {
    let (q, r) = num.div_rem_trunc(den);
    if r.is_zero() {
        return (q, false);
    }
    let half = cmp_limbs(r.mul_u64(2).limbs(), den.limbs());
    let neg = num.is_negative() != den.is_negative();
    (round_inexact(q, neg, half, mode), true)
}

impl Decimal {
    /// The value zero.
    pub fn zero() -> Decimal {
        Decimal {
            coeff: Int::ZERO,
            exp: 0,
        }
    }

    /// The value one.
    pub fn one() -> Decimal {
        Decimal {
            coeff: Int::ONE,
            exp: 0,
        }
    }

    /// Builds `coefficient · 10^exponent` (kept as given; not normalized).
    pub fn new(coefficient: Int, exponent: i64) -> Decimal {
        Decimal {
            coeff: coefficient,
            exp: exponent,
        }
    }

    /// Builds the decimal value of an integer.
    #[inline]
    pub fn from_int(n: Int) -> Decimal {
        Decimal { coeff: n, exp: 0 }
    }

    /// Converts a finite `f64` to its exact decimal expansion. Both zeros
    /// become zero. Returns `None` for NaN and infinities.
    ///
    /// ```
    /// use puremp::Decimal;
    /// let x = Decimal::from_f64(0.1).unwrap();
    /// assert_eq!(x.to_string(), "0.1000000000000000055511151231257827021181583404541015625");
    /// ```
    pub fn from_f64(x: f64) -> Option<Decimal> {
        let (mant, exp) = crate::binary::decode(x)?;
        let n = Int::from_i64(mant);
        Some(if exp >= 0 {
            Decimal::from_int(n.mul_2k(exp as u64))
        } else {
            // 2^-k = 5^k · 10^-k
            Decimal::new(n.mul(&Int::from(5).pow((-exp) as u64)), exp.into())
        })
    }

    /// Converts a finite `f32` exactly, with the same rules as [`Self::from_f64`].
    pub fn from_f32(x: f32) -> Option<Decimal> {
        Self::from_f64(x.into())
    }

    /// Returns the coefficient.
    #[inline]
    pub fn coefficient(&self) -> &Int {
        &self.coeff
    }

    /// Returns the base-10 exponent.
    #[inline]
    pub fn exponent(&self) -> i64 {
        self.exp
    }

    /// Number of digits in the coefficient, including trailing zeros.
    /// Zero has one digit at any scale.
    pub fn precision(&self) -> u64 {
        digit_count(&self.coeff)
    }

    /// Returns `true` if this value is zero (any exponent).
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coeff.is_zero()
    }

    /// Returns `-1`, `0`, or `1` according to the sign.
    #[inline]
    pub fn signum(&self) -> i32 {
        self.coeff.signum()
    }

    /// Returns `-self`.
    pub fn neg(&self) -> Decimal {
        Decimal {
            coeff: self.coeff.neg(),
            exp: self.exp,
        }
    }

    /// Returns `|self|`.
    pub fn abs(&self) -> Decimal {
        Decimal {
            coeff: self.coeff.abs(),
            exp: self.exp,
        }
    }

    /// Returns `self · 10^n` (exact; adjusts only the exponent).
    /// Panics if the new exponent does not fit in `i64`.
    pub fn scaleb(&self, n: i64) -> Decimal {
        self.checked_scaleb(n).expect("Decimal exponent overflow")
    }

    /// Like [`Self::scaleb`], returning [`Error::Overflow`] for an invalid exponent.
    pub fn checked_scaleb(&self, n: i64) -> Result<Decimal> {
        let exp = self.exp.checked_add(n).ok_or(Error::Overflow)?;
        Ok(Decimal::new(self.coeff.clone(), exp))
    }

    /// Removes trailing zeros from the coefficient (raising the exponent), giving
    /// the minimal-length equal representation (`"1.500"` → `"1.5"`).
    pub fn normalized(&self) -> Decimal {
        Self::normalize(self.coeff.clone(), self.exp.into()).expect("existing exponent fits")
    }

    // The temporary exponent in division may be below i64::MIN until
    // trailing zeros introduced by the working precision have been removed.
    fn normalize(mut coeff: Int, mut exp: i128) -> Option<Decimal> {
        if coeff.is_zero() {
            return Some(Decimal::zero());
        }
        while coeff.is_even() && exp < i128::from(i64::MAX) {
            // Strip a full limb's worth at once in long runs of zeros.
            if coeff.trailing_zeros() >= 19 && exp + 19 <= i128::from(i64::MAX) {
                let (q, r) = coeff.div_rem_trunc(&pow10(19));
                if r.is_zero() {
                    coeff = q;
                    exp += 19;
                    continue;
                }
            }
            let (q, r) = coeff.div_rem_trunc(&Int::from(10));
            if !r.is_zero() {
                break;
            }
            coeff = q;
            exp += 1;
        }
        Some(Decimal::new(coeff, exp.try_into().ok()?))
    }

    /// Returns `self + rhs` (exact).
    pub fn add(&self, rhs: &Decimal) -> Decimal {
        let gap = self.exp.abs_diff(rhs.exp);
        let coeff = match self.exp.cmp(&rhs.exp) {
            Ordering::Equal => self.coeff.add(&rhs.coeff),
            Ordering::Less => self.coeff.add(&scale(&rhs.coeff, gap)),
            Ordering::Greater => scale(&self.coeff, gap).add(&rhs.coeff),
        };
        Decimal::new(coeff, self.exp.min(rhs.exp))
    }

    /// Adds exactly, checking the size of the required scale adjustment.
    pub fn checked_add(&self, rhs: &Decimal) -> Result<Decimal> {
        let higher = if self.exp >= rhs.exp { self } else { rhs };
        if !higher.is_zero() && self.exp.abs_diff(rhs.exp) > MAX_EXPANSION {
            return Err(Error::Overflow);
        }
        Ok(self.add(rhs))
    }

    /// Returns `self - rhs` (exact).
    pub fn sub(&self, rhs: &Decimal) -> Decimal {
        self.add(&rhs.neg())
    }

    /// Subtracts exactly, checking the size of the required scale adjustment.
    pub fn checked_sub(&self, rhs: &Decimal) -> Result<Decimal> {
        self.checked_add(&rhs.neg())
    }

    /// Returns `self · rhs` (exact).
    /// Panics if the exponent sum does not fit in `i64`.
    pub fn mul(&self, rhs: &Decimal) -> Decimal {
        self.checked_mul(rhs).expect("Decimal exponent overflow")
    }

    /// Multiplies exactly, checking the sum of the exponents.
    pub fn checked_mul(&self, rhs: &Decimal) -> Result<Decimal> {
        let exp = self.exp.checked_add(rhs.exp).ok_or(Error::Overflow)?;
        Ok(Decimal::new(self.coeff.mul(&rhs.coeff), exp))
    }

    /// Exact nonnegative integer power, preserving scale. The zeroth power
    /// is one, including for zero. Panics on overflow.
    ///
    /// ```
    /// use puremp::Decimal;
    /// let x: Decimal = "1.20".parse().unwrap();
    /// assert_eq!(x.pow(2).to_string(), "1.4400");
    /// ```
    pub fn pow(&self, power: u32) -> Decimal {
        self.checked_pow(power).expect("Decimal power overflow")
    }

    /// Like [`Self::pow`], checking the exponent and requiring the estimated
    /// coefficient bit count to fit in `u32` before exponentiation.
    pub fn checked_pow(&self, power: u32) -> Result<Decimal> {
        let exp = self
            .exp
            .checked_mul(i64::from(power))
            .ok_or(Error::Overflow)?;
        if self.coeff.bit_len().checked_mul(power).is_none() {
            return Err(Error::Overflow);
        }
        Ok(Decimal::new(self.coeff.pow(power.into()), exp))
    }

    /// Rounds to at most `sig_digits` significant digits under `mode`
    /// (zero requests one digit). Panics if the rounded exponent overflows.
    pub fn round_to_digits(&self, sig_digits: u32, mode: Rounding) -> Decimal {
        self.checked_round_to_digits(sig_digits, mode)
            .expect("Decimal exponent overflow")
    }

    /// Like [`Self::round_to_digits`], checking the result exponent after rounding.
    pub fn checked_round_to_digits(&self, sig_digits: u32, mode: Rounding) -> Result<Decimal> {
        self.rounded(sig_digits, mode).map(|(value, _)| value)
    }

    fn rounded(&self, sig_digits: u32, mode: Rounding) -> Calculation {
        let keep = sig_digits.max(1);
        let drop = self.precision().saturating_sub(u64::from(keep));
        if drop == 0 {
            return Ok((self.clone(), false));
        }
        let (mut coeff, inexact) = round_ratio(&self.coeff, &pow10(drop), mode);
        let mut exp = self.exp.checked_add_unsigned(drop).ok_or(Error::Overflow)?;
        // A carry through all retained digits adds one extra digit.
        // The binary trailing-zero test quickly rules out most results.
        if coeff.trailing_zeros() >= keep
            && cmp_limbs(coeff.limbs(), pow10(keep.into()).limbs()) == Ordering::Equal
        {
            coeff = coeff.div_trunc(&Int::from(10));
            exp = exp.checked_add(1).ok_or(Error::Overflow)?;
        }
        Ok((Decimal::new(coeff, exp), inexact))
    }

    /// Rounds to the fixed exponent `target_exp` under `mode` (like Python's
    /// `quantize`): scaling up is exact, scaling down rounds.
    pub fn quantize(&self, target_exp: i64, mode: Rounding) -> Decimal {
        if target_exp <= self.exp {
            return Decimal::new(
                scale(&self.coeff, self.exp.abs_diff(target_exp)),
                target_exp,
            );
        }
        self.checked_quantize(target_exp, mode)
            .expect("coarser scale cannot overflow")
    }

    /// Like [`Self::quantize`], checking the required coefficient expansion.
    pub fn checked_quantize(&self, target_exp: i64, mode: Rounding) -> Result<Decimal> {
        self.checked_div_quantized(&Decimal::one(), target_exp, mode)
    }

    /// Divides and rounds once at `target_exp`. The result always has the
    /// requested exponent. Panics on a zero divisor or excessive expansion.
    ///
    /// ```
    /// use puremp::{Decimal, Rounding};
    /// let price = Decimal::from(12451);
    /// let units = Decimal::from(10000);
    /// // 1.2451 rounds to 1.25, even though rounding first to 1.245
    /// // and then to two places with ties to even would give 1.24.
    /// let each = price.div_quantized(&units, -2, Rounding::HalfEven);
    /// assert_eq!(each.to_string(), "1.25");
    /// ```
    pub fn div_quantized(&self, rhs: &Decimal, target_exp: i64, mode: Rounding) -> Decimal {
        self.checked_div_quantized(rhs, target_exp, mode)
            .expect("Decimal::div_quantized")
    }

    /// Like [`Self::div_quantized`], checking for division by zero and overflow.
    pub fn checked_div_quantized(
        &self,
        rhs: &Decimal,
        target_exp: i64,
        mode: Rounding,
    ) -> Result<Decimal> {
        self.quantized_ratio(rhs, target_exp, mode)
            .map(|(value, _)| value)
    }

    fn quantized_ratio(&self, rhs: &Decimal, target_exp: i64, mode: Rounding) -> Calculation {
        if rhs.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let shift = i128::from(self.exp) - i128::from(rhs.exp) - i128::from(target_exp);
        let (q, inexact) = if self.is_zero() {
            (Int::ZERO, false)
        } else if shift >= 0 {
            let num = checked_scale(&self.coeff, shift, MAX_EXPANSION)?;
            if rhs.coeff.is_one() {
                (num, false)
            } else {
                round_ratio(&num, &rhs.coeff, mode)
            }
        } else if -shift >= 20 * self.coeff.limbs().len() as i128 {
            // Even twice the magnitude is below 10^(-shift).
            let neg = self.coeff.is_negative() != rhs.coeff.is_negative();
            (round_inexact(Int::ZERO, neg, Ordering::Less, mode), true)
        } else {
            round_ratio(&self.coeff, &scale(&rhs.coeff, (-shift) as u64), mode)
        };
        Ok((Decimal::new(q, target_exp), inexact))
    }

    /// Returns `self / rhs` rounded to `sig_digits` significant digits under
    /// `mode` (zero requests one digit). The quotient is normalized.
    /// Panics if `rhs` is zero or the result exponent overflows.
    pub fn div(&self, rhs: &Decimal, sig_digits: u32, mode: Rounding) -> Decimal {
        assert!(!rhs.is_zero(), "Decimal::div: division by zero");
        let exp = i128::from(self.exp) - i128::from(rhs.exp);
        Self::divide(&self.coeff, &rhs.coeff, exp, sig_digits, mode, u64::MAX)
            .expect("Decimal exponent overflow")
            .0
    }

    /// Like [`Self::div`], checking for division by zero and overflow.
    pub fn checked_div(&self, rhs: &Decimal, sig_digits: u32, mode: Rounding) -> Result<Decimal> {
        self.quotient(rhs, sig_digits, mode).map(|(value, _)| value)
    }

    fn quotient(&self, rhs: &Decimal, sig_digits: u32, mode: Rounding) -> Calculation {
        if rhs.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let exp = i128::from(self.exp) - i128::from(rhs.exp);
        Self::divide(
            &self.coeff,
            &rhs.coeff,
            exp,
            sig_digits,
            mode,
            MAX_EXPANSION,
        )
    }

    /// Returns `1/self` rounded to `sig_digits` significant digits as in
    /// [`Self::div`]. Panics on zero or overflow.
    pub fn recip(&self, sig_digits: u32, mode: Rounding) -> Decimal {
        self.checked_recip(sig_digits, mode)
            .expect("Decimal::recip")
    }

    /// Like [`Self::recip`], checking for division by zero and overflow.
    pub fn checked_recip(&self, sig_digits: u32, mode: Rounding) -> Result<Decimal> {
        Decimal::one().checked_div(self, sig_digits, mode)
    }

    /// Square root rounded once to `sig_digits` significant digits (at
    /// least one), normalized like [`Self::div`]. Panics for negative inputs
    /// or excessive precision.
    ///
    /// ```
    /// use puremp::{Decimal, Rounding};
    /// let root = Decimal::from(2).sqrt(10, Rounding::HalfEven);
    /// assert_eq!(root.to_string(), "1.414213562");
    /// ```
    pub fn sqrt(&self, sig_digits: u32, mode: Rounding) -> Decimal {
        self.checked_sqrt(sig_digits, mode).expect("Decimal::sqrt")
    }

    /// Like [`Self::sqrt`], returning [`Error::Domain`] for negative inputs
    /// or [`Error::Overflow`] for excessive precision.
    pub fn checked_sqrt(&self, sig_digits: u32, mode: Rounding) -> Result<Decimal> {
        self.square_root(sig_digits, mode).map(|(value, _)| value)
    }

    fn square_root(&self, sig_digits: u32, mode: Rounding) -> Calculation {
        if self.coeff.is_negative() {
            return Err(Error::Domain);
        }
        if self.is_zero() {
            return Ok((Decimal::zero(), false));
        }
        // Factor out an even power of ten, including for odd negative
        // exponents. The integer part of sqrt(c) has ceil(digits(c)/2) digits.
        let e = i128::from(self.exp.div_euclid(2));
        let c = scale(&self.coeff, self.exp.rem_euclid(2) as u64);
        let shift = i128::from(sig_digits.max(1)) - i128::from(digit_count(&c).div_ceil(2));
        if shift > 64
            && let Some(root) = c.sqrt_exact()
        {
            return Ok((Self::normalize(root, e).ok_or(Error::Overflow)?, false));
        }
        // Find q = floor(sqrt(c · 10^(2·shift))). Preserve any fractional
        // part when the input has many more digits than the desired result.
        let (whole, frac_vs_quarter, fractional) = if shift >= 0 {
            (
                checked_scale(&c, 2 * shift, MAX_EXPANSION)?,
                Ordering::Less,
                false,
            )
        } else {
            let den = pow10((-2 * shift) as u64);
            let (w, r) = c.div_rem_trunc(&den);
            (w, r.mul_u64(4).cmp(&den), !r.is_zero())
        };
        let q = Int::from(whole.magnitude_ref().isqrt());
        let rem = whole.sub(&q.square());
        let inexact = fractional || !rem.is_zero();
        let root = if inexact {
            // (q + 1/2)^2 = q^2 + q + 1/4. This comparison distinguishes
            // exact midpoints from arbitrarily close values on either side.
            let half = rem.cmp(&q).then(frac_vs_quarter);
            round_inexact(q, false, half, mode)
        } else {
            q
        };
        Ok((
            Self::normalize(root, e - shift).ok_or(Error::Overflow)?,
            inexact,
        ))
    }

    /// Returns an exact terminating quotient without specifying a precision.
    /// Returns `None` for a zero divisor, a repeating expansion, or overflow
    /// of the result exponent.
    ///
    /// ```
    /// use puremp::Decimal;
    /// let one = Decimal::one();
    /// assert_eq!(one.checked_div_exact(&Decimal::from(8)).unwrap().to_string(), "0.125");
    /// assert!(one.checked_div_exact(&Decimal::from(3)).is_none());
    /// ```
    pub fn checked_div_exact(&self, rhs: &Decimal) -> Option<Decimal> {
        if rhs.is_zero() {
            return None;
        }
        let (q, places) = Self::terminating(&self.coeff, &rhs.coeff)?;
        Self::normalize(
            q,
            i128::from(self.exp) - i128::from(rhs.exp) - i128::from(places),
        )
    }

    // A terminating reduced denominator is 2^a · 5^b. Both exponents are
    // bounded by the factors of the original denominator. After stripping
    // the twos, 5^b >= 2^(2b) bounds b without trial division or a gcd.
    fn terminating(num: &Int, den: &Int) -> Option<(Int, u64)> {
        let (bits, twos) = match den.limbs() {
            [d] => (u64::from(d.ilog2()), u64::from(d.trailing_zeros())),
            _ => {
                let d = den.magnitude_ref();
                (d.bit_len() - 1, d.trailing_zeros())
            }
        };
        let places = twos.max((bits - twos) / 2);
        let (q, r) = scale(num, places).div_rem_trunc(den);
        r.is_zero().then_some((q, places))
    }

    fn divide(
        num: &Int,
        den: &Int,
        exp: i128,
        sig_digits: u32,
        mode: Rounding,
        max_expansion: u64,
    ) -> Calculation {
        if num.is_zero() {
            return Ok((Decimal::zero(), false));
        }
        // The leading digit of |num/den| is at 10^k or 10^(k-1).
        // Compare once to select the exact scale, then round directly
        // from the division remainder, even for a very large integer part.
        let k = digit_count(num) as i64 - digit_count(den) as i64;
        let below = if k >= 0 {
            cmp_scaled(den, k as u64, num) == Ordering::Greater
        } else {
            cmp_scaled(num, k.unsigned_abs(), den) == Ordering::Less
        };
        let shift = i64::from(sig_digits.max(1)) - 1 - k + i64::from(below);
        let result_exp = exp - i128::from(shift);
        if result_exp > i128::from(i64::MAX) {
            return Err(Error::Overflow);
        }
        // Once the requested scale exceeds the divisor's entire bit width,
        // an exact quotient necessarily fits. Avoid building and stripping
        // a potentially enormous string of trailing zeros for such results.
        if shift > 64 * den.limbs().len() as i64
            && let Some((q, places)) = Self::terminating(num, den)
        {
            let exact_exp = exp - i128::from(places);
            // At the exponent ceiling the ordinary path would retain some
            // trailing zeros. This padding is bounded by the requested shift.
            let excess = exact_exp - i128::from(i64::MAX);
            if excess > 0 {
                return Ok((
                    Decimal::new(checked_scale(&q, excess, max_expansion)?, i64::MAX),
                    false,
                ));
            }
            return Ok((Self::normalize(q, exact_exp).ok_or(Error::Overflow)?, false));
        }
        let (q, inexact) = if shift >= 0 {
            round_ratio(&checked_scale(num, shift.into(), max_expansion)?, den, mode)
        } else {
            round_ratio(num, &scale(den, shift.unsigned_abs()), mode)
        };
        Ok((
            Self::normalize(q, result_exp).ok_or(Error::Overflow)?,
            inexact,
        ))
    }

    /// Returns the coefficient and exponent separated by `e`, for example
    /// `150e-2` for `1.50`. Parsing the string preserves both fields even
    /// for zero and for positive or extreme exponents.
    pub fn to_exact_string(&self) -> String {
        alloc::format!("{}e{}", self.coeff, self.exp)
    }

    // Round the exact magnitude once at the target precision. Avoid
    // constructing enormous powers of ten outside the binary64 range.
    fn binary_bits(&self, format: Format) -> u64 {
        let limbs = self.coeff.limbs().len() as u64;
        if self.is_zero() || self.exp < 0 && self.exp.unsigned_abs() >= 20 * limbs + 324 {
            return 0;
        }
        if self.exp < 0 {
            format.ratio(&self.coeff, &pow10(self.exp.unsigned_abs()))
        } else if self.exp > 308 || limbs > 16 {
            format.infinity()
        } else {
            let n = scale(&self.coeff, self.exp as u64);
            format.pack(n.limbs(), 0, Direction::Nearest)
        }
    }

    /// Returns the nearest `f64`, with ties to even and overflow to signed infinity.
    pub fn to_f64(&self) -> f64 {
        if self.exp == 0 {
            return self.coeff.to_f64();
        }
        if self.exp.unsigned_abs() <= 19
            && self.coeff.limbs().len() <= 1
            && self.coeff.least_significant_limb() <= 1 << 53
        {
            // Both operands are exact, so one hardware operation suffices.
            let n = self.coeff.to_f64();
            let scale = 10u64.pow(self.exp.unsigned_abs() as u32) as f64;
            return if self.exp < 0 { n / scale } else { n * scale };
        }
        let sign = u64::from(self.coeff.is_negative()) << 63;
        f64::from_bits(sign | self.binary_bits(F64))
    }

    /// Returns the nearest `f32` directly, avoiding double rounding via `f64`.
    pub fn to_f32(&self) -> f32 {
        if self.exp == 0 {
            return self.coeff.to_f32();
        }
        let sign = u32::from(self.coeff.is_negative()) << 31;
        f32::from_bits(sign | self.binary_bits(F32) as u32)
    }
}

impl PartialEq for Decimal {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Decimal {}

impl PartialOrd for Decimal {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.exp == other.exp {
            return self.coeff.cmp(&other.coeff);
        }
        let sign = self.signum();
        if sign == 0 || sign != other.signum() {
            return sign.cmp(&other.signum());
        }
        let gap = self.exp.abs_diff(other.exp);
        let order = if self.exp > other.exp {
            cmp_scaled(&self.coeff, gap, &other.coeff)
        } else {
            cmp_scaled(&other.coeff, gap, &self.coeff).reverse()
        };
        if sign < 0 { order.reverse() } else { order }
    }
}

impl Default for Decimal {
    #[inline]
    fn default() -> Decimal {
        Decimal::zero()
    }
}

impl From<Int> for Decimal {
    #[inline]
    fn from(n: Int) -> Decimal {
        Decimal::from_int(n)
    }
}

impl From<i64> for Decimal {
    #[inline]
    fn from(v: i64) -> Decimal {
        Decimal::from_int(Int::from_i64(v))
    }
}

impl core::str::FromStr for Decimal {
    type Err = crate::error::Error;

    /// Parses `"123"`, `"-0.001"`, `"1.5"`, or scientific `"1.5e10"` / `"2E-8"`.
    fn from_str(s: &str) -> crate::error::Result<Decimal> {
        let s = s.trim();
        // Split off an optional exponent.
        let (mantissa, exp) = match s.split_once(['e', 'E']) {
            Some((m, e)) => (m, e.parse::<i128>().map_err(|_| Error::Parse)?),
            None => (s, 0),
        };
        let (neg, body) = match mantissa.strip_prefix('-') {
            Some(r) => (true, r),
            None => (false, mantissa.strip_prefix('+').unwrap_or(mantissa)),
        };
        // Integer and fractional digit runs.
        let (int_part, frac_part) = match body.find('.') {
            Some(i) => (&body[..i], &body[i + 1..]),
            None => (body, ""),
        };
        let exp = exp
            .checked_sub(frac_part.len() as i128)
            .and_then(|e| i64::try_from(e).ok())
            .ok_or(Error::Parse)?;
        let mut digits = String::with_capacity(int_part.len() + frac_part.len());
        digits.push_str(int_part);
        digits.push_str(frac_part);
        let mag = digits.parse()?;
        let coeff = Int::from_sign_magnitude(
            if neg {
                crate::int::Sign::Negative
            } else {
                crate::int::Sign::Positive
            },
            mag,
        );
        Ok(Decimal::new(coeff, exp))
    }
}

impl fmt::Display for Decimal {
    /// Formats in plain (non-scientific) decimal notation, preserving the scale.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.coeff.is_zero() && self.exp >= 0 {
            return f.write_str("0");
        }
        if self.coeff.is_negative() {
            f.write_str("-")?;
        }
        let digits = self.coeff.magnitude_ref().to_string();
        if self.exp >= 0 {
            f.write_str(&digits)?;
            for _ in 0..self.exp {
                f.write_str("0")?;
            }
            Ok(())
        } else {
            let k = self.exp.unsigned_abs();
            if digits.len() as u64 > k {
                let point = digits.len() - k as usize;
                f.write_str(&digits[..point])?;
                f.write_str(".")?;
                f.write_str(&digits[point..])
            } else {
                f.write_str("0.")?;
                for _ in 0..k - digits.len() as u64 {
                    f.write_str("0")?;
                }
                f.write_str(&digits)
            }
        }
    }
}

impl fmt::Debug for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Decimal({} · 10^{})", self.coeff, self.exp)
    }
}

macro_rules! dec_binop {
    ($tr:ident, $m:ident, $atr:ident, $am:ident) => {
        impl core::ops::$tr for Decimal {
            type Output = Decimal;
            #[inline]
            fn $m(self, rhs: Decimal) -> Decimal {
                Decimal::$m(&self, &rhs)
            }
        }
        impl core::ops::$tr<&Decimal> for &Decimal {
            type Output = Decimal;
            #[inline]
            fn $m(self, rhs: &Decimal) -> Decimal {
                Decimal::$m(self, rhs)
            }
        }
        impl core::ops::$atr for Decimal {
            #[inline]
            fn $am(&mut self, rhs: Decimal) {
                *self = Decimal::$m(self, &rhs);
            }
        }
    };
}

dec_binop!(Add, add, AddAssign, add_assign);
dec_binop!(Sub, sub, SubAssign, sub_assign);
dec_binop!(Mul, mul, MulAssign, mul_assign);

impl core::ops::Neg for Decimal {
    type Output = Decimal;
    #[inline]
    fn neg(self) -> Decimal {
        Decimal::neg(&self)
    }
}

// --- conversions to the exact rational, when available ---

#[cfg(feature = "rational")]
impl Decimal {
    /// Converts a rational exactly when its decimal expansion terminates.
    /// Returns `None` if the reduced denominator has any prime factor besides
    /// 2 and 5. Use [`Self::from_rational`] to round a repeating expansion.
    pub fn from_rational_exact(r: &crate::rational::Rational) -> Option<Decimal> {
        let (q, places) = Self::terminating(r.numerator(), r.denominator())?;
        Self::normalize(q, -i128::from(places))
    }

    /// Converts an exact rational, rounding once to `sig_digits` significant
    /// digits (zero requests one digit). The result is normalized as in [`Self::div`].
    ///
    /// ```
    /// use puremp::{Decimal, Rational, Rounding};
    /// let two_thirds = Rational::new(2.into(), 3.into());
    /// let d = Decimal::from_rational(&two_thirds, 4, Rounding::HalfEven);
    /// assert_eq!(d.to_string(), "0.6667");
    /// ```
    pub fn from_rational(
        r: &crate::rational::Rational,
        sig_digits: u32,
        mode: Rounding,
    ) -> Decimal {
        Self::divide(
            r.numerator(),
            r.denominator(),
            0,
            sig_digits,
            mode,
            u64::MAX,
        )
        .expect("Decimal::from_rational")
        .0
    }

    /// Returns the exact value as a [`Rational`](crate::rational::Rational).
    pub fn to_rational(&self) -> crate::rational::Rational {
        use crate::rational::Rational;
        if self.is_zero() {
            Rational::ZERO
        } else if self.exp >= 0 {
            Rational::from_integer(scale(&self.coeff, self.exp as u64))
        } else {
            Rational::new(self.coeff.clone(), pow10(self.exp.unsigned_abs()))
        }
    }
}
