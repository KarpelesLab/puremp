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

use core::cmp::Ordering;
use core::fmt;

use alloc::string::{String, ToString};

use crate::binary::{Direction, F32, F64, Format};
use crate::int::Int;
use crate::nat::cmp_limbs;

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

fn round_ratio(num: &Int, den: &Int, mode: Rounding) -> Int {
    let (q, r) = num.div_rem_trunc(den);
    if r.is_zero() {
        return q;
    }
    let half = cmp_limbs(r.mul_u64(2).limbs(), den.limbs());
    round_inexact(q, num.is_negative() != den.is_negative(), half, mode)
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
        Decimal {
            coeff: self.coeff.clone(),
            exp: self.exp.checked_add(n).expect("Decimal exponent overflow"),
        }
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

    /// Returns `self - rhs` (exact).
    pub fn sub(&self, rhs: &Decimal) -> Decimal {
        self.add(&rhs.neg())
    }

    /// Returns `self · rhs` (exact).
    /// Panics if the exponent sum does not fit in `i64`.
    pub fn mul(&self, rhs: &Decimal) -> Decimal {
        Decimal {
            coeff: self.coeff.mul(&rhs.coeff),
            exp: self
                .exp
                .checked_add(rhs.exp)
                .expect("Decimal exponent overflow"),
        }
    }

    /// Rounds to at most `sig_digits` significant digits under `mode`
    /// (zero requests one digit). Panics if the rounded exponent overflows.
    pub fn round_to_digits(&self, sig_digits: u32, mode: Rounding) -> Decimal {
        let keep = sig_digits.max(1);
        let drop = self.precision().saturating_sub(u64::from(keep));
        if drop == 0 {
            return self.clone();
        }
        let mut coeff = round_ratio(&self.coeff, &pow10(drop), mode);
        let mut exp = self
            .exp
            .checked_add_unsigned(drop)
            .expect("Decimal exponent overflow");
        // A carry through all retained digits adds one extra digit.
        // The binary trailing-zero test quickly rules out most results.
        if coeff.trailing_zeros() >= keep
            && cmp_limbs(coeff.limbs(), pow10(keep.into()).limbs()) == Ordering::Equal
        {
            coeff = coeff.div_trunc(&Int::from(10));
            exp = exp.checked_add(1).expect("Decimal exponent overflow");
        }
        Decimal::new(coeff, exp)
    }

    /// Rounds to the fixed exponent `target_exp` under `mode` (like Python's
    /// `quantize`): scaling up is exact, scaling down rounds.
    pub fn quantize(&self, target_exp: i64, mode: Rounding) -> Decimal {
        let gap = self.exp.abs_diff(target_exp);
        let coeff = if target_exp <= self.exp || self.is_zero() {
            scale(&self.coeff, gap)
        } else if gap >= 20 * self.coeff.limbs().len() as u64 {
            // 10^20 > 2 · 2^64, so even twice the magnitude is below 10^gap.
            round_inexact(Int::ZERO, self.coeff.is_negative(), Ordering::Less, mode)
        } else {
            round_ratio(&self.coeff, &pow10(gap), mode)
        };
        Decimal::new(coeff, target_exp)
    }

    /// Returns `self / rhs` rounded to `sig_digits` significant digits under
    /// `mode` (zero requests one digit). The quotient is normalized.
    /// Panics if `rhs` is zero or the result exponent overflows.
    pub fn div(&self, rhs: &Decimal, sig_digits: u32, mode: Rounding) -> Decimal {
        assert!(!rhs.is_zero(), "Decimal::div: division by zero");
        let exp = i128::from(self.exp) - i128::from(rhs.exp);
        Self::divide(&self.coeff, &rhs.coeff, exp, sig_digits, mode)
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

    fn divide(num: &Int, den: &Int, exp: i128, sig_digits: u32, mode: Rounding) -> Decimal {
        if num.is_zero() {
            return Decimal::zero();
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
        assert!(
            result_exp <= i128::from(i64::MAX),
            "Decimal exponent overflow"
        );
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
                return Decimal::new(scale(&q, excess as u64), i64::MAX);
            }
            return Self::normalize(q, exact_exp).expect("Decimal exponent overflow");
        }
        let q = if shift >= 0 {
            round_ratio(&scale(num, shift as u64), den, mode)
        } else {
            round_ratio(num, &scale(den, shift.unsigned_abs()), mode)
        };
        Self::normalize(q, result_exp).expect("Decimal exponent overflow")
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
        use crate::error::Error;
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
        Self::divide(r.numerator(), r.denominator(), 0, sig_digits, mode)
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
