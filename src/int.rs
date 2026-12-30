//! Arbitrary-precision signed integers with small-value inlining.
//!
//! [`Int`] is a tagged representation: values whose magnitude fits in a single
//! 64-bit limb are stored inline (no heap allocation), and only larger
//! magnitudes spill to a heap-backed [`Nat`]. Every operation takes the inline
//! fast path when it can, and every result is re-canonicalized — demoted back to
//! inline form whenever it again fits a limb — so the representation is unique
//! and the derived [`PartialEq`]/[`Eq`]/[`Hash`] are correct.
//!
//! ```text
//! Repr::Small { neg, mag: u64 }   // value = ±mag, 0 ≤ mag ≤ u64::MAX
//! Repr::Large { sign, mag: Nat }  // |value| > u64::MAX
//! ```
//!
//! This is the type the specification calls `Integer`.

use core::cmp::Ordering;
use core::fmt;
use core::str::FromStr;

use alloc::borrow::Cow;
use alloc::vec::Vec;

use crate::error::{Error, Result};
use crate::nat::{Nat, cmp_limbs};

/// The sign of an [`Int`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Sign {
    /// A value strictly less than zero.
    Negative,
    /// The value zero.
    Zero,
    /// A value strictly greater than zero.
    Positive,
}

impl Default for Sign {
    #[inline]
    fn default() -> Self {
        Sign::Zero
    }
}

impl core::ops::Neg for Sign {
    type Output = Sign;
    #[inline]
    fn neg(self) -> Sign {
        match self {
            Sign::Negative => Sign::Positive,
            Sign::Zero => Sign::Zero,
            Sign::Positive => Sign::Negative,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Repr {
    /// Inline: `value = (if neg { -1 } else { 1 }) * mag`. Invariant: `mag == 0`
    /// implies `neg == false` (so zero is unique).
    Small { neg: bool, mag: u64 },
    /// Heap-backed: invariant `|value| > u64::MAX`, so `mag` has ≥ 2 limbs and
    /// `sign` is never [`Sign::Zero`].
    Large { sign: Sign, mag: Nat },
}

/// An arbitrary-precision signed integer (the spec's `Integer`).
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Int(Repr);

impl Int {
    /// The value `0`.
    pub const ZERO: Int = Int(Repr::Small { neg: false, mag: 0 });
    /// The value `1`.
    pub const ONE: Int = Int(Repr::Small { neg: false, mag: 1 });
    /// The value `-1`.
    pub const MINUS_ONE: Int = Int(Repr::Small { neg: true, mag: 1 });

    /// Builds an inline value, canonicalizing the sign of zero.
    #[inline]
    const fn small(neg: bool, mag: u64) -> Int {
        Int(Repr::Small {
            neg: neg && mag != 0,
            mag,
        })
    }

    /// Returns the integer zero.
    #[inline]
    pub const fn zero() -> Int {
        Int::ZERO
    }

    /// Returns the integer one.
    #[inline]
    pub const fn one() -> Int {
        Int::ONE
    }

    /// Builds an integer from a sign and an unsigned magnitude, demoting to the
    /// inline representation when the magnitude fits a limb.
    pub fn from_sign_magnitude(sign: Sign, mag: Nat) -> Int {
        if mag.is_zero() {
            return Int::ZERO;
        }
        let neg = sign == Sign::Negative;
        match mag.to_u64() {
            Some(u) => Int::small(neg, u),
            None => Int(Repr::Large {
                sign: if neg { Sign::Negative } else { Sign::Positive },
                mag,
            }),
        }
    }

    /// Builds an integer from a `i64`.
    pub fn from_i64(v: i64) -> Int {
        if v < 0 {
            Int::small(true, v.unsigned_abs())
        } else {
            Int::small(false, v as u64)
        }
    }

    /// Builds an integer from a `i128`.
    pub fn from_i128(v: i128) -> Int {
        let mag = v.unsigned_abs();
        if mag <= u64::MAX as u128 {
            Int::small(v < 0, mag as u64)
        } else {
            Int::from_sign_magnitude(
                if v < 0 {
                    Sign::Negative
                } else {
                    Sign::Positive
                },
                Nat::from_u128(mag),
            )
        }
    }

    /// Builds a non-negative integer from a `u64`.
    #[inline]
    pub fn from_u64(v: u64) -> Int {
        Int::small(false, v)
    }

    /// Builds a non-negative integer from a `u128`.
    pub fn from_u128(v: u128) -> Int {
        if v <= u64::MAX as u128 {
            Int::small(false, v as u64)
        } else {
            Int::from_sign_magnitude(Sign::Positive, Nat::from_u128(v))
        }
    }

    /// Truncates a finite `f64` toward zero. NaN and infinities return `None`.
    pub fn from_f64(x: f64) -> Option<Int> {
        if x.abs() < (1u128 << 64) as f64 {
            return Some(Int::small(x.is_sign_negative(), x.abs() as u64));
        }
        let (mant, exp) = crate::binary::decode(x)?;
        // Above the single-limb range every finite f64 is an integer.
        Some(Int::from_i64(mant).mul_2k(exp as u64))
    }

    /// Truncates a finite `f32` toward zero. NaN and infinities return `None`.
    pub fn from_f32(x: f32) -> Option<Int> {
        Self::from_f64(f64::from(x))
    }

    /// Builds an integer from a sign and little-endian magnitude limbs.
    pub fn from_limbs(sign: Sign, limbs: &[u64]) -> Int {
        Int::from_sign_magnitude(sign, Nat::from_limbs(limbs))
    }

    /// Builds an integer from a sign and an owned vector of little-endian
    /// magnitude limbs, taking the vector over without copying.
    pub fn from_limb_vec(sign: Sign, limbs: Vec<u64>) -> Int {
        Int::from_sign_magnitude(sign, Nat::from_limb_vec(limbs))
    }

    /// Expands to sign-magnitude form for the slow path.
    fn to_sign_mag(&self) -> (Sign, Nat) {
        match &self.0 {
            Repr::Small { neg, mag } => {
                if *mag == 0 {
                    (Sign::Zero, Nat::zero())
                } else {
                    (
                        if *neg { Sign::Negative } else { Sign::Positive },
                        Nat::from_u64(*mag),
                    )
                }
            }
            Repr::Large { sign, mag } => (*sign, mag.clone()),
        }
    }

    /// The magnitude's little-endian limbs, borrowed when heap-backed and
    /// placed in `tmp` (no allocation) when inline.
    #[inline]
    fn mag_limbs<'a>(&'a self, tmp: &'a mut [u64; 1]) -> &'a [u64] {
        match &self.0 {
            Repr::Small { mag, .. } => {
                tmp[0] = *mag;
                if *mag == 0 { &tmp[..0] } else { &tmp[..] }
            }
            Repr::Large { mag, .. } => mag.as_limbs(),
        }
    }

    /// `self + (−1)^negate · rhs` without cloning either operand.
    fn add_signed(&self, rhs: &Int, negate: bool) -> Int {
        if let (Repr::Small { neg: na, mag: ma }, Repr::Small { neg: nb, mag: mb }) =
            (&self.0, &rhs.0)
        {
            let nb = *nb ^ negate;
            if *na == nb {
                if let Some(s) = ma.checked_add(*mb) {
                    return Int::small(*na, s);
                }
            } else if ma >= mb {
                return Int::small(*na, ma - mb);
            } else {
                return Int::small(nb, mb - ma);
            }
        }
        let sa = self.sign();
        let sb = if negate { -rhs.sign() } else { rhs.sign() };
        if sb == Sign::Zero {
            return self.clone();
        }
        if sa == Sign::Zero {
            return if negate { rhs.neg() } else { rhs.clone() };
        }
        let (mut ta, mut tb) = ([0u64; 1], [0u64; 1]);
        let a = self.mag_limbs(&mut ta);
        let b = rhs.mag_limbs(&mut tb);
        if sa == sb {
            let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
            let mut n = Nat::from_limbs_with_capacity(long, long.len() + 1);
            n.add_assign_limbs(short);
            return Int::from_sign_magnitude(sa, n);
        }
        match cmp_limbs(a, b) {
            Ordering::Equal => Int::ZERO,
            Ordering::Greater => {
                let mut n = Nat::from_limbs_with_capacity(a, a.len());
                n.sub_assign_limbs(b);
                Int::from_sign_magnitude(sa, n)
            }
            Ordering::Less => {
                let mut n = Nat::from_limbs_with_capacity(b, b.len());
                n.sub_assign_limbs(a);
                Int::from_sign_magnitude(sb, n)
            }
        }
    }

    /// `self += (−1)^negate · rhs` in place, reusing `self`'s buffer.
    fn add_assign_signed(&mut self, rhs: &Int, negate: bool) {
        if matches!((&self.0, &rhs.0), (Repr::Small { .. }, Repr::Small { .. })) {
            *self = self.add_signed(rhs, negate);
            return;
        }
        let sb = if negate { -rhs.sign() } else { rhs.sign() };
        if sb == Sign::Zero {
            return;
        }
        let sa = self.sign();
        if sa == Sign::Zero {
            *self = if negate { rhs.neg() } else { rhs.clone() };
            return;
        }
        let mut tb = [0u64; 1];
        let b = rhs.mag_limbs(&mut tb);
        let mut mag = match core::mem::replace(&mut self.0, Repr::Small { neg: false, mag: 0 }) {
            Repr::Small { mag, .. } => Nat::from_limbs_with_capacity(&[mag], b.len() + 1),
            Repr::Large { mag, .. } => mag,
        };
        let sign = if sa == sb {
            mag.add_assign_limbs(b);
            sa
        } else {
            match cmp_limbs(mag.as_limbs(), b) {
                Ordering::Equal => return, // self is already ZERO
                Ordering::Greater => {
                    mag.sub_assign_limbs(b);
                    sa
                }
                Ordering::Less => {
                    mag.rsub_assign_limbs(b);
                    sb
                }
            }
        };
        *self = Int::from_sign_magnitude(sign, mag);
    }

    /// Returns `self + v`.
    #[inline]
    pub fn add_u64(&self, v: u64) -> Int {
        self.add_signed(&Int::from_u64(v), false)
    }

    /// Returns `self − v`.
    #[inline]
    pub fn sub_u64(&self, v: u64) -> Int {
        self.add_signed(&Int::from_u64(v), true)
    }

    /// Returns `self · v`.
    #[inline]
    pub fn mul_u64(&self, v: u64) -> Int {
        self.mul(&Int::from_u64(v))
    }

    /// `self += v` in place.
    #[inline]
    pub fn add_assign_u64(&mut self, v: u64) {
        self.add_assign_signed(&Int::from_u64(v), false);
    }

    /// `self −= v` in place.
    #[inline]
    pub fn sub_assign_u64(&mut self, v: u64) {
        self.add_assign_signed(&Int::from_u64(v), true);
    }

    /// `self ·= v` in place (reusing the buffer when heap-backed).
    pub fn mul_assign_u64(&mut self, v: u64) {
        match &mut self.0 {
            Repr::Large { mag, .. } if v != 0 => mag.mul_assign_u64(v),
            _ => *self = self.mul_u64(v),
        }
    }

    // --- sign & predicates ---

    /// Returns the sign of this integer.
    #[inline]
    pub fn sign(&self) -> Sign {
        match &self.0 {
            Repr::Small { neg, mag } => {
                if *mag == 0 {
                    Sign::Zero
                } else if *neg {
                    Sign::Negative
                } else {
                    Sign::Positive
                }
            }
            Repr::Large { sign, .. } => *sign,
        }
    }

    /// Returns `-1`, `0`, or `1` according to the sign.
    #[inline]
    pub fn signum(&self) -> i32 {
        match self.sign() {
            Sign::Negative => -1,
            Sign::Zero => 0,
            Sign::Positive => 1,
        }
    }

    /// Returns the unsigned magnitude `|self|`.
    ///
    /// This always clones; see [`Int::magnitude_ref`] to borrow it and
    /// [`Int::into_magnitude`] to take it, and [`Int::limbs`] for its limbs.
    #[inline]
    pub fn magnitude(&self) -> Nat {
        self.to_sign_mag().1
    }

    /// Returns the unsigned magnitude `|self|`, borrowed when it is heap-backed
    /// (more than one limb) and only materialized for single-limb values.
    pub fn magnitude_ref(&self) -> Cow<'_, Nat> {
        match &self.0 {
            Repr::Small { mag, .. } => Cow::Owned(Nat::from_u64(*mag)),
            Repr::Large { mag, .. } => Cow::Borrowed(mag),
        }
    }

    /// Borrow a large magnitude or write the inline word to reusable storage.
    #[cfg(feature = "rational")]
    pub(crate) fn magnitude_in<'a>(&'a self, word: &'a mut Nat) -> &'a Nat {
        match &self.0 {
            Repr::Large { mag, .. } => mag,
            Repr::Small { mag, .. } => {
                word.assign_u128(u128::from(*mag));
                word
            }
        }
    }

    /// Consumes `self` and returns its unsigned magnitude `|self|` without
    /// copying the limbs.
    pub fn into_magnitude(self) -> Nat {
        match self.0 {
            Repr::Small { mag, .. } => Nat::from_u64(mag),
            Repr::Large { mag, .. } => mag,
        }
    }

    /// Returns `true` if this value is zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        matches!(self.0, Repr::Small { mag: 0, .. })
    }

    /// Returns `true` if this value is one.
    #[inline]
    pub fn is_one(&self) -> bool {
        matches!(self.0, Repr::Small { neg: false, mag: 1 })
    }

    /// Returns `true` if this value is minus one.
    #[inline]
    pub fn is_minus_one(&self) -> bool {
        matches!(self.0, Repr::Small { neg: true, mag: 1 })
    }

    /// Returns `true` if this value is strictly positive.
    #[inline]
    pub fn is_positive(&self) -> bool {
        self.sign() == Sign::Positive
    }

    /// Returns `true` if this value is strictly negative.
    #[inline]
    pub fn is_negative(&self) -> bool {
        self.sign() == Sign::Negative
    }

    /// Returns `true` if this value is even (including zero).
    #[inline]
    pub fn is_even(&self) -> bool {
        match &self.0 {
            Repr::Small { mag, .. } => mag & 1 == 0,
            Repr::Large { mag, .. } => mag.is_even(),
        }
    }

    /// Returns `true` if this value is odd.
    #[inline]
    pub fn is_odd(&self) -> bool {
        !self.is_even()
    }

    // --- basic arithmetic ---

    /// Returns the absolute value `|self|`.
    pub fn abs(&self) -> Int {
        match &self.0 {
            Repr::Small { mag, .. } => Int::small(false, *mag),
            Repr::Large { mag, .. } => Int::from_sign_magnitude(Sign::Positive, mag.clone()),
        }
    }

    /// Returns `-self`.
    pub fn neg(&self) -> Int {
        match &self.0 {
            Repr::Small { neg, mag } => Int::small(!*neg, *mag),
            Repr::Large { sign, mag } => Int(Repr::Large {
                sign: -*sign,
                mag: mag.clone(),
            }),
        }
    }

    /// Returns `self + rhs`.
    #[inline]
    pub fn add(&self, rhs: &Int) -> Int {
        self.add_signed(rhs, false)
    }

    /// Returns `self - rhs`.
    #[inline]
    pub fn sub(&self, rhs: &Int) -> Int {
        self.add_signed(rhs, true)
    }

    /// Returns `self · rhs`.
    pub fn mul(&self, rhs: &Int) -> Int {
        if let (Repr::Small { neg: na, mag: ma }, Repr::Small { neg: nb, mag: mb }) =
            (&self.0, &rhs.0)
            && let Some(p) = ma.checked_mul(*mb)
        {
            return Int::small(na ^ nb, p);
        }
        let sign = match (self.sign(), rhs.sign()) {
            (Sign::Zero, _) | (_, Sign::Zero) => return Int::ZERO,
            (x, y) if x == y => Sign::Positive,
            _ => Sign::Negative,
        };
        let mag = match (&self.0, &rhs.0) {
            (Repr::Large { mag: a, .. }, Repr::Large { mag: b, .. }) => a.mul(b),
            (Repr::Large { mag: a, .. }, Repr::Small { mag: b, .. })
            | (Repr::Small { mag: b, .. }, Repr::Large { mag: a, .. }) => a.mul_u64(*b),
            (Repr::Small { mag: a, .. }, Repr::Small { mag: b, .. }) => {
                Nat::from_u128(*a as u128 * *b as u128)
            }
        };
        Int::from_sign_magnitude(sign, mag)
    }

    /// Returns `self²` (always non-negative), via the fast squaring path.
    pub fn square(&self) -> Int {
        Int::from(self.magnitude_ref().square())
    }

    /// Returns `self` raised to `exp` (`self^0 == 1`), by square-and-multiply.
    ///
    /// Bases `0`, `±1` and `±2^k` are answered directly, so their exponent may
    /// be any `u64` (as long as the result fits in memory).
    pub fn pow(&self, exp: u64) -> Int {
        let odd_neg = self.is_negative() && exp & 1 == 1;
        if exp == 0 {
            return Int::ONE;
        }
        if self.is_zero() {
            return Int::ZERO;
        }
        if let Some(k) = self.is_power_of_two() {
            let shift = (k as u64).checked_mul(exp).expect("pow: result too large");
            let r = Int::ONE.mul_2k(shift);
            return if odd_neg { r.neg() } else { r };
        }
        let mut result = Int::ONE;
        let mut base = self.clone();
        let mut e = exp;
        while e > 0 {
            if e & 1 == 1 {
                result = result.mul(&base);
            }
            e >>= 1;
            if e > 0 {
                base = base.square();
            }
        }
        result
    }

    /// Returns `10^k`.
    pub fn pow10(k: u64) -> Int {
        Int::from(Nat::pow10(k))
    }

    /// Returns `self · 10^k`.
    pub fn mul_pow10(&self, k: u64) -> Int {
        Int::from_sign_magnitude(self.sign(), self.magnitude_ref().mul_pow10(k))
    }

    /// Fused multiply-add: `self += a · b`.
    pub fn addmul(&mut self, a: &Int, b: &Int) {
        if let (
            Repr::Small { neg: ns, mag: ms },
            Repr::Small { neg: na, mag: ma },
            Repr::Small { neg: nb, mag: mb },
        ) = (&self.0, &a.0, &b.0)
        {
            let s = if *ns { -(*ms as i128) } else { *ms as i128 };
            let x = if *na { -(*ma as i128) } else { *ma as i128 };
            let y = if *nb { -(*mb as i128) } else { *mb as i128 };
            // |x·y| < 2^128 can overflow i128; only the in-range case is fast.
            if let Some(r) = x.checked_mul(y).and_then(|p| s.checked_add(p))
                && let Ok(v) = i64::try_from(r)
            {
                *self = Int::from_i64(v);
                return;
            }
        }
        self.add_assign_signed(&a.mul(b), false);
    }

    /// Fused multiply-subtract: `self -= a · b`.
    pub fn submul(&mut self, a: &Int, b: &Int) {
        if let (
            Repr::Small { neg: ns, mag: ms },
            Repr::Small { neg: na, mag: ma },
            Repr::Small { neg: nb, mag: mb },
        ) = (&self.0, &a.0, &b.0)
        {
            let s = if *ns { -(*ms as i128) } else { *ms as i128 };
            let x = if *na { -(*ma as i128) } else { *ma as i128 };
            let y = if *nb { -(*mb as i128) } else { *mb as i128 };
            // |x·y| < 2^128 can overflow i128; only the in-range case is fast.
            if let Some(r) = x.checked_mul(y).and_then(|p| s.checked_sub(p))
                && let Ok(v) = i64::try_from(r)
            {
                *self = Int::from_i64(v);
                return;
            }
        }
        self.add_assign_signed(&a.mul(b), true);
    }

    // --- division (three conventions: truncated, floor, Euclidean) ---

    /// Truncated division, returning `(quotient, remainder)` with the quotient
    /// rounded toward zero and the remainder taking the sign of `self`, or
    /// `None` if `d` is zero.
    pub fn div_rem(&self, d: &Int) -> Option<(Int, Int)> {
        // Keep single-word quotients and remainders inline. Constructing
        // temporary Naturals here would allocate just to demote them again.
        match (&self.0, &d.0) {
            (_, Repr::Small { mag: 0, .. }) => None,
            (Repr::Small { mag: a, neg: na }, Repr::Small { mag: b, neg: nb }) => {
                Some((Self::small(na ^ nb, a / b), Self::small(*na, a % b)))
            }
            // |self| < 2^64 ≤ |d|.
            (Repr::Small { .. }, Repr::Large { .. }) => Some((Self::ZERO, self.clone())),
            (Repr::Large { mag: a, sign }, Repr::Small { mag: b, neg }) => {
                let (q, r) = a.divmod_small(*b);
                Some((
                    Self::from_sign_magnitude(if *neg { -*sign } else { *sign }, q),
                    Self::small(*sign == Sign::Negative, r),
                ))
            }
            (Repr::Large { mag: a, sign: sa }, Repr::Large { mag: b, sign: sb }) => {
                let (q, r) = a.div_rem(b)?;
                let sign = if sa == sb {
                    Sign::Positive
                } else {
                    Sign::Negative
                };
                Some((
                    Self::from_sign_magnitude(sign, q),
                    Self::from_sign_magnitude(*sa, r),
                ))
            }
        }
    }

    /// Truncated `(quotient, remainder)`; panics if `d` is zero.
    #[inline]
    pub fn div_rem_trunc(&self, d: &Int) -> (Int, Int) {
        self.div_rem(d).expect("division by zero")
    }

    /// Truncated quotient (rounds toward zero); panics if `d` is zero.
    #[inline]
    pub fn div_trunc(&self, d: &Int) -> Int {
        if let (Repr::Large { mag: a, sign: sa }, Repr::Large { mag: b, sign: sb }) =
            (&self.0, &d.0)
        {
            let sign = if sa == sb {
                Sign::Positive
            } else {
                Sign::Negative
            };
            return Self::from_sign_magnitude(sign, a.quotient_large(b));
        }
        self.div_rem_trunc(d).0
    }

    /// Truncated remainder (sign of `self`); panics if `d` is zero.
    #[inline]
    pub fn rem_trunc(&self, d: &Int) -> Int {
        match (&self.0, &d.0) {
            (Repr::Large { sign, mag }, Repr::Large { mag: b, .. }) => {
                Self::from_sign_magnitude(*sign, mag.remainder_large(b))
            }
            (Repr::Large { sign, mag }, Repr::Small { mag: b, .. }) => {
                assert!(*b != 0, "division by zero");
                Self::small(*sign == Sign::Negative, mag.rem_small(*b))
            }
            _ => self.div_rem_trunc(d).1,
        }
    }

    /// Euclidean `(quotient, remainder)` with `0 ≤ remainder < |d|`; panics if
    /// `d` is zero.
    pub fn div_rem_euclid(&self, d: &Int) -> (Int, Int) {
        let (q, r) = self.div_rem_trunc(d);
        if r.is_negative() {
            // r += |d|; q moves one step so that a == q·d + r still holds.
            let q2 = if d.is_negative() {
                q.add(&Int::ONE)
            } else {
                q.sub(&Int::ONE)
            };
            (q2, r.add(&d.abs()))
        } else {
            (q, r)
        }
    }

    /// Euclidean quotient; panics if `d` is zero.
    #[inline]
    pub fn div_euclid(&self, d: &Int) -> Int {
        self.div_rem_euclid(d).0
    }

    /// Euclidean remainder, always in `[0, |d|)`; panics if `d` is zero.
    #[inline]
    pub fn rem_euclid(&self, d: &Int) -> Int {
        let r = self.rem_trunc(d);
        if r.is_negative() { r.add(&d.abs()) } else { r }
    }

    /// Floored `(quotient, remainder)`: quotient rounds toward −∞, remainder
    /// takes the sign of `d`; panics if `d` is zero.
    pub fn div_rem_floor(&self, d: &Int) -> (Int, Int) {
        let (q, r) = self.div_rem_trunc(d);
        if !r.is_zero() && (r.is_negative() != d.is_negative()) {
            (q.sub(&Int::ONE), r.add(d))
        } else {
            (q, r)
        }
    }

    /// Floored quotient (rounds toward −∞); panics if `d` is zero.
    #[inline]
    pub fn div_floor(&self, d: &Int) -> Int {
        self.div_rem_floor(d).0
    }

    /// Exact division for the case where `d` divides `self` exactly.
    /// Panics if `d` is zero. A nonzero remainder triggers a debug assertion.
    /// In release builds the result is unspecified for inexact division.
    pub fn div_exact(&self, d: &Int) -> Int {
        if let (Repr::Large { mag: a, sign: sa }, Repr::Large { mag: b, sign: sb }) =
            (&self.0, &d.0)
        {
            let sign = if sa == sb {
                Sign::Positive
            } else {
                Sign::Negative
            };
            let mut q = Nat::zero();
            crate::ArithmeticScratch::new()
                .div_exact_into(&mut q, a, b)
                .expect("nonzero divisor");
            return Self::from_sign_magnitude(sign, q);
        }
        if let (Repr::Large { mag: a, sign }, Repr::Small { mag: b, neg }) = (&self.0, &d.0) {
            assert!(*b != 0, "division by zero");
            let mut q = Nat::zero();
            q.assign_div_exact_word(a.as_limbs(), *b);
            return Self::from_sign_magnitude(if *neg { -*sign } else { *sign }, q);
        }
        let (q, r) = self.div_rem_trunc(d);
        debug_assert!(r.is_zero(), "div_exact: divisor does not divide dividend");
        q
    }

    /// Returns `true` if `self` divides `other` exactly. `0` divides only `0`.
    pub fn divides(&self, other: &Int) -> bool {
        if self.is_zero() {
            other.is_zero()
        } else {
            other.rem_trunc(self).is_zero()
        }
    }

    // --- number theory & roots ---

    /// Greatest common divisor (non-negative). `gcd(0, 0) == 0`.
    pub fn gcd(&self, b: &Int) -> Int {
        if let Repr::Small { mag: d, .. } = b.0 {
            return self.gcd_word(d);
        }
        if let Repr::Small { mag: d, .. } = self.0 {
            return b.gcd_word(d);
        }
        Int::from(self.magnitude_ref().gcd(&b.magnitude_ref()))
    }

    fn gcd_word(&self, d: u64) -> Int {
        if d == 0 {
            return self.abs();
        }
        let x = match &self.0 {
            Repr::Small { mag, .. } => *mag,
            Repr::Large { mag, .. } => mag.rem_small(d),
        };
        Int::from_u64(crate::nat::u64_gcd(x, d))
    }

    /// Least common multiple (non-negative). `lcm(x, 0) == 0`.
    pub fn lcm(&self, b: &Int) -> Int {
        if self.is_zero() || b.is_zero() {
            return Int::ZERO;
        }
        let ma = self.magnitude_ref();
        let mb = b.magnitude_ref();
        let g = ma.gcd(&mb);
        let reduced = ma.div_rem(&g).expect("gcd is non-zero").0;
        Int::from(reduced.mul(&mb))
    }

    /// Returns `self^exp mod modulus`, a non-negative value in `[0, |modulus|)`.
    /// Panics if `exp` is negative (use [`Int::modinv`] first) or `modulus` is
    /// zero.
    pub fn modpow(&self, exp: &Int, modulus: &Int) -> Int {
        assert!(!exp.is_negative(), "modpow: negative exponent");
        assert!(!modulus.is_zero(), "modpow: zero modulus");
        let m = modulus.magnitude_ref();
        // ModContext reduces unsigned bases on demand and can borrow
        // an already reduced magnitude through the initial conversion.
        let base = if self.is_negative() {
            Cow::Owned(self.rem_euclid(modulus).into_magnitude())
        } else {
            self.magnitude_ref()
        };
        Int::from(base.modpow(&exp.magnitude_ref(), &m))
    }

    /// Returns the modular inverse of `self` mod `modulus` (in `[0, |modulus|)`),
    /// or `None` if `self` is not invertible (`gcd(self, modulus) != 1`).
    ///
    /// Large operands use the subquadratic Half-GCD cofactor driver
    /// (`O(M(n)·log n)` vs. plain extended Euclid's `O(n²)`); small ones use
    /// Euclid, which wins there. The result is **identical on either path**:
    /// only `x mod modulus` is observed, and that inverse is unique regardless
    /// of which Bézout pair the reduction happens to yield.
    pub fn modinv(&self, modulus: &Int) -> Option<Int> {
        if modulus.is_zero() {
            return None;
        }
        let m = modulus.magnitude_ref();
        // Reduce to a non-negative representative in [0, m); the inverse depends
        // only on `self mod m`, and any Bézout cofactor of `a` gives it.
        let a = self.rem_euclid(modulus).into_magnitude();
        if a.is_zero() {
            return m.is_one().then_some(Int::ZERO);
        }
        let (g, x) = a.extgcd_cofactor(&m);
        g.is_one().then(|| x.rem_euclid(modulus))
    }

    /// Deterministic Baillie–PSW primality test (`false` for `self < 2`).
    pub fn is_prime_bpsw(&self) -> bool {
        !self.is_negative() && self.magnitude().is_prime_bpsw()
    }

    /// Returns the prime factorization of `|self|` as a sorted list of prime
    /// factors with multiplicity (empty for `0`/`±1`; the sign is ignored).
    pub fn factorize(&self) -> alloc::vec::Vec<Int> {
        self.magnitude()
            .factorize()
            .into_iter()
            .map(Int::from)
            .collect()
    }

    /// Prime factorization of `|self|` as `(prime, exponent)` pairs, sorted by
    /// prime (empty for `0`/`±1`). This is Mathematica's `FactorInteger`.
    pub fn factor_exponents(&self) -> alloc::vec::Vec<(Int, u32)> {
        let mut out: alloc::vec::Vec<(Int, u32)> = alloc::vec::Vec::new();
        for p in self.factorize() {
            match out.last_mut() {
                Some((q, e)) if *q == p => *e += 1,
                _ => out.push((p, 1)),
            }
        }
        out
    }

    /// Euler's totient `φ(|self|)`: the count of integers in `[1, n]` coprime to
    /// `n`, via `∏ pᵢ^{eᵢ−1}·(pᵢ−1)`. `φ(1) = 1`; `φ(0) = 0` by convention.
    pub fn euler_phi(&self) -> Int {
        if self.is_zero() {
            return Int::ZERO;
        }
        let mut phi = Int::ONE;
        for (p, e) in self.factor_exponents() {
            phi = phi.mul(&p.pow(u64::from(e - 1))).mul(&p.sub(&Int::ONE));
        }
        phi
    }

    /// The positive divisors of `|self|`, sorted ascending (empty for `0`;
    /// `[1]` for `±1`).
    pub fn divisors(&self) -> alloc::vec::Vec<Int> {
        if self.is_zero() {
            return alloc::vec::Vec::new();
        }
        let mut divs = alloc::vec![Int::ONE];
        for (p, e) in self.factor_exponents() {
            let base = divs.clone();
            let mut pk = Int::ONE;
            for _ in 0..e {
                pk = pk.mul(&p);
                for d in &base {
                    divs.push(d.mul(&pk));
                }
            }
        }
        divs.sort();
        divs
    }

    /// Number of positive divisors, `∏(eᵢ+1)` — Mathematica's `DivisorSigma[0,n]`
    /// / `DivisorCount`. `0` for `self == 0`.
    pub fn divisor_count(&self) -> Int {
        if self.is_zero() {
            return Int::ZERO;
        }
        let mut c = Int::ONE;
        for (_, e) in self.factor_exponents() {
            c = c.mul(&Int::from_i64((e + 1) as i64));
        }
        c
    }

    /// Divisor function `σₖ(n) = Σ_{d|n} dᵏ` — Mathematica's `DivisorSigma[k,n]`.
    /// `σ₀` is the divisor count, `σ₁` the sum of divisors. `0` for `self == 0`.
    pub fn divisor_sigma(&self, k: u32) -> Int {
        if self.is_zero() {
            return Int::ZERO;
        }
        if k == 0 {
            return self.divisor_count();
        }
        let mut sigma = Int::ONE;
        for (p, e) in self.factor_exponents() {
            // Σ_{j=0}^{e} p^{jk} = (p^{k(e+1)} − 1) / (p^k − 1).
            let pk = p.pow(u64::from(k));
            let num = pk.pow(u64::from(e + 1)).sub(&Int::ONE);
            sigma = sigma.mul(&num.div_trunc(&pk.sub(&Int::ONE)));
        }
        sigma
    }

    /// Möbius function `μ(n)`: `0` if `n` is divisible by a square `> 1`, else
    /// `(−1)^ω` where `ω` is the number of distinct primes. `μ(1) = 1`; `μ(0) = 0`.
    pub fn moebius_mu(&self) -> i32 {
        if self.is_zero() {
            return 0;
        }
        let mut sign = 1i32;
        for (_, e) in self.factor_exponents() {
            if e > 1 {
                return 0;
            }
            sign = -sign;
        }
        sign
    }

    /// The radical (square-free kernel) of `|self|`: the product of its distinct
    /// prime factors. `rad(1) = 1`; `rad(0) = 0`.
    pub fn radical(&self) -> Int {
        if self.is_zero() {
            return Int::ZERO;
        }
        let mut r = Int::ONE;
        for (p, _) in self.factor_exponents() {
            r = r.mul(&p);
        }
        r
    }

    /// Generates a uniformly random prime with exactly `bits` bits (`bits >= 2`),
    /// verified with Baillie–PSW.
    pub fn random_prime(bits: u32, rng: &mut impl crate::random::RandomSource) -> Int {
        assert!(bits >= 2, "random_prime: need at least 2 bits");
        let high = Int::ONE.mul_2k(u64::from(bits - 1)); // top bit set
        let limit = Int::ONE.mul_2k(u64::from(bits));
        loop {
            // Random odd candidate with the high bit set.
            let base = Int::from(Nat::random_bits(bits as u64, rng))
                .bitor(&high)
                .bitor(&Int::ONE);
            let mut c = base;
            while c < limit {
                if c.is_prime_bpsw() {
                    return c;
                }
                c = c.add(&Int::from_i64(2));
            }
            // Ran past 2^bits without a prime; draw a fresh candidate.
        }
    }

    /// Returns the smallest prime strictly greater than `self` (at least 2).
    /// Deterministic (Baillie–PSW); no RNG needed.
    pub fn next_prime(&self) -> Int {
        if self < &Int::from_i64(2) {
            return Int::from_i64(2);
        }
        Int::from(self.magnitude().next_prime())
    }

    /// Returns the largest prime strictly less than `self`, or `None` if there
    /// is none (`self <= 2`). Deterministic (Baillie–PSW); no RNG needed.
    pub fn prev_prime(&self) -> Option<Int> {
        if self <= &Int::from_i64(2) {
            return None;
        }
        self.magnitude().prev_prime().map(Int::from)
    }

    /// Extended GCD: returns `(g, x, y)` with `g == self·x + b·y` and `g ≥ 0`.
    ///
    /// The cofactors follow GMP's `mpz_gcdext` normalization: `|x| < |b|/(2g)`
    /// and `|y| < |self|/(2g)`, which define them uniquely, except that
    /// `x = 0, y = sgn(b)` when `|self| == |b|`, `x = sgn(self)` when `b = 0`
    /// or `|b| = 2g`, `y = sgn(b)` when `self = 0` or `|self| = 2g`, and
    /// `(0, 0, 0)` for `self = b = 0`.
    ///
    /// The work is done by Lehmer's algorithm, whose cofactors are plain
    /// extended Euclid's (already canonical in the common case), or on large
    /// operands by the subquadratic Half-GCD driver tracking only `self`'s
    /// cofactor, which is reduced to the canonical one; `y` then follows from
    /// one exact division.
    pub fn extended_gcd(&self, b: &Int) -> (Int, Int, Int) {
        let (sa, sb) = (self.signum(), b.signum());
        let (ma, mb) = (self.magnitude_ref(), b.magnitude_ref());
        if sb == 0 {
            return (self.abs(), Int::from_i64(sa as i64), Int::ZERO);
        }
        if sa == 0 || ma == mb {
            return (b.abs(), Int::ZERO, Int::from_i64(sb as i64));
        }
        // Below the Half-GCD threshold, Lehmer reproduces plain extended
        // Euclid's cofactors, which are already canonical whenever
        // 2·|x| < |b|/g (always so for coprime operands, bar tiny edge cases):
        // then `y` is the tracked one and no normalization is needed. That
        // canonical pair is unique, so the output is identical either way.
        if ma.as_limbs().len().min(mb.as_limbs().len()) < crate::nat::HGCD_MODINV_THRESHOLD {
            let (g, x, y) = ma.extgcd_lehmer_full(&mb);
            if g.is_one() && x.magnitude_ref().shl(1) < *mb {
                let x = if sa < 0 { -x } else { x };
                let y = if sb < 0 { -y } else { y };
                return (Int::from(g), x, y);
            }
            return Self::extended_gcd_normalize(self, b, g, x);
        }
        let (g, x) = ma.extgcd_cofactor(&mb);
        Self::extended_gcd_normalize(self, b, g, x)
    }

    /// Reduces any Bézout cofactor `x` (`x·|self| ≡ g (mod |b|)`) to the
    /// canonical pair returned by [`Int::extended_gcd`].
    fn extended_gcd_normalize(&self, b: &Int, g: Nat, x: Int) -> (Int, Int, Int) {
        let sa = self.signum();
        let mb = b.magnitude_ref();
        // x·|a| ≡ g (mod |b|): the canonical cofactor is the residue of x mod
        // m = |b|/g in (−m/2, m/2] (only m = 2 can reach m/2, the `|b| = 2g`
        // case, where it gives 1 as required).
        let m = Int::from(mb.div_rem(&g).expect("g > 0").0);
        let mut s = x.rem_euclid(&m);
        if s.mul_2k(1) > m {
            s -= &m;
        }
        if sa < 0 {
            s = -s;
        }
        let g = Int::from(g);
        let t = g.sub(&s.mul(self)).div_exact(b);
        (g, s, t)
    }

    /// The plain extended Euclidean algorithm, kept as the independent
    /// reference the fast paths are tested against.
    #[cfg(test)]
    pub(crate) fn extended_gcd_euclid(&self, b: &Int) -> (Int, Int, Int) {
        if self.is_zero() && b.is_zero() {
            return (Int::ZERO, Int::ZERO, Int::ZERO);
        }
        let (mut old_r, mut r) = (self.clone(), b.clone());
        let (mut old_s, mut s) = (Int::ONE, Int::ZERO);
        let (mut old_t, mut t) = (Int::ZERO, Int::ONE);
        while !r.is_zero() {
            let q = old_r.div_trunc(&r);
            let nr = old_r.sub(&q.mul(&r));
            old_r = core::mem::replace(&mut r, nr);
            let ns = old_s.sub(&q.mul(&s));
            old_s = core::mem::replace(&mut s, ns);
            let nt = old_t.sub(&q.mul(&t));
            old_t = core::mem::replace(&mut t, nt);
        }
        if old_r.is_negative() {
            (old_r.neg(), old_s.neg(), old_t.neg())
        } else {
            (old_r, old_s, old_t)
        }
    }

    /// Returns `Some(r)` if `self == r²` for a nonnegative `r`, or `None`
    /// for negatives and non-squares.
    pub fn sqrt_exact(&self) -> Option<Int> {
        if self.is_negative() {
            return None;
        }
        let (r, rem) = self.isqrt_rem();
        rem.is_zero().then_some(r)
    }

    /// Returns the exact `n`th root, `Some(r)` iff `self == rⁿ`. Even roots of
    /// negatives, and `n == 0`, return `None`.
    pub fn nth_root_exact(&self, n: u32) -> Option<Int> {
        if n == 0 {
            return None;
        }
        if n == 1 {
            return Some(self.clone());
        }
        if n == 2 {
            return self.sqrt_exact();
        }
        let neg = self.is_negative();
        if neg && n.is_multiple_of(2) {
            return None;
        }
        let m = self.magnitude();
        let r = m.nth_root_floor(n);
        (r.pow(u64::from(n)) == m)
            .then(|| Int::from_sign_magnitude(if neg { Sign::Negative } else { Sign::Positive }, r))
    }

    // --- power-of-two & bit access ---

    /// Returns `self << k` (multiply by `2^k`).
    pub fn mul_2k(&self, k: u64) -> Int {
        Int::from_sign_magnitude(self.sign(), self.magnitude_ref().shl(k))
    }

    /// Returns the truncated `self / 2^k` (rounds toward zero).
    pub fn div_2k_trunc(&self, k: u64) -> Int {
        Int::from_sign_magnitude(self.sign(), self.magnitude_ref().shr(k))
    }

    /// Returns `self mod 2^k`, the non-negative value in `[0, 2^k)` (the low `k`
    /// bits, Euclidean).
    pub fn mod_2k(&self, k: u64) -> Int {
        let s = self.sign();
        let r = self.magnitude_ref().low_bits(k);
        if s == Sign::Negative && !r.is_zero() {
            let modulus = Nat::one().shl(k);
            Int::from(modulus.checked_sub(&r).expect("2^k > low_bits"))
        } else {
            Int::from(r)
        }
    }

    /// If `|self|` is a power of two `2^k`, returns `Some(k)`; otherwise `None`.
    pub fn is_power_of_two(&self) -> Option<u32> {
        match &self.0 {
            Repr::Small { mag, .. } => mag.is_power_of_two().then_some(mag.trailing_zeros()),
            Repr::Large { mag, .. } => {
                let tz = mag.trailing_zeros();
                (mag.bit_len() == tz + 1).then_some(tz as u32)
            }
        }
    }

    /// Returns `⌈log2 |self|⌉` (the exponent of the smallest power of two that is
    /// `≥ |self|`); `0` for zero.
    pub fn next_power_of_two(&self) -> u32 {
        match self.is_power_of_two() {
            Some(k) => k,
            None => self.bit_len(),
        }
    }

    /// Returns `⌊log2 |self|⌋` (the exponent of the largest power of two that is
    /// `≤ |self|`); `0` for zero.
    #[inline]
    pub fn prev_power_of_two(&self) -> u32 {
        self.bit_len().saturating_sub(1)
    }

    /// Returns the number of trailing zero bits of `|self|`; `0` for zero.
    pub fn trailing_zeros(&self) -> u32 {
        match &self.0 {
            Repr::Small { mag, .. } => {
                if *mag == 0 {
                    0
                } else {
                    mag.trailing_zeros()
                }
            }
            Repr::Large { mag, .. } => mag.trailing_zeros() as u32,
        }
    }

    /// Returns the number of bits in `|self|`; `0` for zero.
    pub fn bit_len(&self) -> u32 {
        match &self.0 {
            Repr::Small { mag, .. } => u64::BITS - mag.leading_zeros(),
            Repr::Large { mag, .. } => mag.bit_len() as u32,
        }
    }

    /// Returns `⌊log2 |self|⌋`; `0` for zero and one.
    #[inline]
    pub fn log2_floor(&self) -> u32 {
        self.bit_len().saturating_sub(1)
    }

    /// Returns bit `i` of `|self|` (little-endian; `false` past the top bit).
    pub fn bit(&self, i: u64) -> bool {
        match &self.0 {
            Repr::Small { mag, .. } => i < u64::BITS as u64 && (mag >> i) & 1 == 1,
            Repr::Large { mag, .. } => mag.bit(i),
        }
    }

    /// Returns the little-endian limb slice of `|self|` (empty for zero).
    pub fn limbs(&self) -> &[u64] {
        match &self.0 {
            Repr::Small { mag, .. } => {
                if *mag == 0 {
                    &[]
                } else {
                    core::slice::from_ref(mag)
                }
            }
            Repr::Large { mag, .. } => mag.as_limbs(),
        }
    }

    /// Returns the least-significant limb of `|self|` (`0` for zero).
    pub fn least_significant_limb(&self) -> u64 {
        match &self.0 {
            Repr::Small { mag, .. } => *mag,
            Repr::Large { mag, .. } => mag.as_limbs().first().copied().unwrap_or(0),
        }
    }

    // --- width-aware two's-complement bitwise ops ---

    /// Bitwise AND on the two's-complement representation.
    pub fn bitand(&self, b: &Int) -> Int {
        self.bitwise(b, |x, y| x & y)
    }

    /// Bitwise OR on the two's-complement representation.
    pub fn bitor(&self, b: &Int) -> Int {
        self.bitwise(b, |x, y| x | y)
    }

    /// Bitwise XOR on the two's-complement representation.
    pub fn bitxor(&self, b: &Int) -> Int {
        self.bitwise(b, |x, y| x ^ y)
    }

    fn bitwise<F: Fn(u64, u64) -> u64>(&self, b: &Int, op: F) -> Int {
        let len = self.limbs().len().max(b.limbs().len()) + 1;
        let x = twos_complement(self, len);
        let y = twos_complement(b, len);
        let r: Vec<u64> = x.iter().zip(&y).map(|(&a, &b)| op(a, b)).collect();
        from_twos_complement(&r)
    }

    /// Bitwise NOT within an explicit `width`-bit two's-complement window. The
    /// result is interpreted as a `width`-bit signed value (so `bitnot(x, w)`
    /// flips the low `w` bits of `x`'s two's-complement form and reads the top
    /// bit as the sign).
    pub fn bitnot(&self, width: u32) -> Int {
        if width == 0 {
            return Int::ZERO;
        }
        let len = (width as usize).div_ceil(64);
        let mut v = twos_complement(self, len);
        for limb in v.iter_mut() {
            *limb = !*limb;
        }
        mask_to_width(&mut v, width);
        // Interpret as width-bit two's complement.
        let sign_bit = ((width - 1) / 64) as usize;
        let negative = sign_bit < v.len() && (v[sign_bit] >> ((width - 1) % 64)) & 1 == 1;
        if negative {
            let modulus = Nat::one().shl(width as u64);
            let unsigned = Nat::from_limbs(&v);
            Int::from_sign_magnitude(
                Sign::Negative,
                modulus.checked_sub(&unsigned).expect("2^width > value"),
            )
        } else {
            Int::from(Nat::from_limbs(&v))
        }
    }

    // --- bounded conversions ---

    /// Returns `true` if the value fits in an `i64`.
    #[inline]
    pub fn fits_i64(&self) -> bool {
        self.to_i64().is_some()
    }

    /// Returns `true` if the value fits in a `u64` (non-negative and small).
    #[inline]
    pub fn fits_u64(&self) -> bool {
        self.to_u64().is_some()
    }

    /// Returns the value as an `i64` if it fits.
    pub fn to_i64(&self) -> Option<i64> {
        match &self.0 {
            Repr::Small { neg, mag } => {
                if *neg {
                    // -mag fits iff mag <= 2^63.
                    (*mag <= (i64::MAX as u64) + 1).then(|| -(*mag as i128) as i64)
                } else {
                    (*mag <= i64::MAX as u64).then_some(*mag as i64)
                }
            }
            Repr::Large { .. } => None,
        }
    }

    /// Returns the value as a `u64` if it is non-negative and fits.
    pub fn to_u64(&self) -> Option<u64> {
        match &self.0 {
            Repr::Small { neg, mag } => (!*neg).then_some(*mag),
            Repr::Large { .. } => None,
        }
    }

    /// Returns the value as an `i128` if it fits.
    pub fn to_i128(&self) -> Option<i128> {
        let sign = self.sign();
        let m = match &self.0 {
            Repr::Small { mag, .. } => u128::from(*mag),
            Repr::Large { mag, .. } => mag.to_u128()?,
        };
        match sign {
            Sign::Zero => Some(0),
            Sign::Positive => (m <= i128::MAX as u128).then_some(m as i128),
            Sign::Negative => (m <= (i128::MAX as u128) + 1).then(|| (m as i128).wrapping_neg()),
        }
    }

    /// Returns the value as a `u128` if it is non-negative and fits.
    pub fn to_u128(&self) -> Option<u128> {
        if self.is_negative() {
            None
        } else {
            match &self.0 {
                Repr::Small { mag, .. } => Some(u128::from(*mag)),
                Repr::Large { mag, .. } => mag.to_u128(),
            }
        }
    }

    /// Returns the nearest `f64` (ties to even), or `±∞` when `|self|` rounds
    /// past `f64::MAX`.
    pub fn to_f64(&self) -> f64 {
        let f = crate::nat::limbs_to_f64(self.limbs(), true);
        if self.is_negative() { -f } else { f }
    }

    /// Returns the nearest `f32` (ties to even), or `±∞` on overflow.
    pub fn to_f32(&self) -> f32 {
        let f = crate::nat::limbs_to_f32(self.limbs());
        if self.is_negative() { -f } else { f }
    }

    /// Returns the `f64` obtained by truncating toward zero, like GMP's
    /// `mpz_get_d`; `±∞` when `|self| ≥ 2^1024`.
    pub fn to_f64_trunc(&self) -> f64 {
        let f = crate::nat::limbs_to_f64(self.limbs(), false);
        if self.is_negative() { -f } else { f }
    }
}

/// `TryFrom<&Int>`/`TryFrom<Int>` for the primitive integer types, going through
/// the widest fitting accessor and range-checking the target.
macro_rules! try_from_int {
    ($($ty:ty => $via:ident),* $(,)?) => {$(
        impl TryFrom<&Int> for $ty {
            type Error = Error;
            fn try_from(v: &Int) -> Result<$ty> {
                v.$via()
                    .and_then(|w| <$ty>::try_from(w).ok())
                    .ok_or(Error::Overflow)
            }
        }
        impl TryFrom<Int> for $ty {
            type Error = Error;
            #[inline]
            fn try_from(v: Int) -> Result<$ty> {
                <$ty>::try_from(&v)
            }
        }
    )*};
}

// Signed targets range-check against i128; unsigned against u128.
try_from_int!(i8 => to_i128, i16 => to_i128, i32 => to_i128, i64 => to_i128, i128 => to_i128, isize => to_i128);
try_from_int!(u8 => to_u128, u16 => to_u128, u32 => to_u128, u64 => to_u128, u128 => to_u128, usize => to_u128);

/// Little-endian two's-complement limbs of `x` in exactly `len` limbs.
fn twos_complement(x: &Int, len: usize) -> Vec<u64> {
    let sign = x.sign();
    let mag = x.magnitude_ref();
    let mut v = alloc::vec![0u64; len];
    for (slot, &limb) in v.iter_mut().zip(mag.as_limbs()) {
        *slot = limb;
    }
    if sign == Sign::Negative {
        let mut carry = 1u64;
        for limb in v.iter_mut() {
            let (s, c) = (!*limb).overflowing_add(carry);
            *limb = s;
            carry = c as u64;
        }
    }
    v
}

/// Interprets `len` little-endian two's-complement limbs as an [`Int`].
fn from_twos_complement(v: &[u64]) -> Int {
    let negative = v.last().is_some_and(|&top| top >> 63 == 1);
    if negative {
        let mut m = alloc::vec![0u64; v.len()];
        let mut carry = 1u64;
        for (slot, &limb) in m.iter_mut().zip(v) {
            let (s, c) = (!limb).overflowing_add(carry);
            *slot = s;
            carry = c as u64;
        }
        Int::from_sign_magnitude(Sign::Negative, Nat::from_limbs(&m))
    } else {
        Int::from(Nat::from_limbs(v))
    }
}

/// Zeroes all bits at index `>= width`.
fn mask_to_width(v: &mut [u64], width: u32) {
    let w = width as usize;
    for (i, limb) in v.iter_mut().enumerate() {
        let lo = i * 64;
        if lo >= w {
            *limb = 0;
        } else if lo + 64 > w {
            *limb &= (1u64 << (w - lo)) - 1;
        }
    }
}

/// The Legendre symbol via Euler's criterion `a^((p-1)/2) mod p`, on naturals.
fn legendre_symbol(a: &Nat, p: &Nat) -> i32 {
    let a = a.div_rem(p).expect("odd prime modulus").1;
    if a.is_zero() {
        return 0;
    }
    let exp = p.checked_sub(&Nat::one()).unwrap().shr(1); // (p-1)/2
    if a.modpow(&exp, p).is_one() { 1 } else { -1 }
}

/// Tonelli–Shanks modular square root of `a` mod the odd prime `p`.
fn tonelli_shanks(a: &Nat, p: &Nat) -> Option<Nat> {
    let one = Nat::one();
    let a = a.div_rem(p).expect("non-zero modulus").1;
    if a.is_zero() {
        return Some(Nat::zero());
    }
    if legendre_symbol(&a, p) != 1 {
        return None; // quadratic non-residue
    }
    let modp = |x: Nat| x.div_rem(p).unwrap().1;
    let p1 = p.checked_sub(&one).unwrap();
    let s = p1.trailing_zeros();
    let q = p1.shr(s); // odd

    if s == 1 {
        // r = a^((p+1)/4)
        return Some(a.modpow(&p.add(&one).shr(2), p));
    }
    // A quadratic non-residue z.
    let mut z = Nat::from_u64(2);
    while legendre_symbol(&z, p) != -1 {
        z = z.add(&one);
    }
    let mut m = s;
    let mut c = z.modpow(&q, p);
    let mut t = a.modpow(&q, p);
    let mut r = a.modpow(&q.add(&one).shr(1), p); // a^((q+1)/2)
    loop {
        if t.is_one() {
            return Some(r);
        }
        // Least i in (0, m) with t^(2^i) == 1.
        let mut i = 1u64;
        let mut t2 = modp(t.square());
        while !t2.is_one() {
            t2 = modp(t2.square());
            i += 1;
        }
        let b = c.modpow(&one.shl(m - i - 1), p); // c^(2^(m-i-1))
        m = i;
        c = modp(b.square());
        t = modp(t.mul(&c)); // t·b²
        r = modp(r.mul(&b));
    }
}

/// `(F(n), F(n+1))` by fast doubling.
fn fib_pair(n: u64) -> (Int, Int) {
    if n == 0 {
        return (Int::ZERO, Int::ONE);
    }
    let (a, b) = fib_pair(n >> 1); // (F(k), F(k+1)), k = n >> 1
    let c = a.mul(&b.mul_2k(1).sub(&a)); // F(2k)   = F(k)·(2·F(k+1) − F(k))
    let d = a.square().add(&b.square()); // F(2k+1) = F(k)² + F(k+1)²
    if n & 1 == 0 {
        (c, d)
    } else {
        let next = c.add(&d);
        (d, next)
    }
}

/// Consecutive products split into balanced subtrees with fixed-width leaves.
fn product_range(lo: u64, hi: u64) -> Int {
    let count = hi - lo + 1;
    if count <= 128 && count * u64::from(64 - hi.leading_zeros()) <= 128 {
        // Every factor has at most bit_length(hi) bits.
        let mut acc = u128::from(hi);
        for i in lo..hi {
            acc *= u128::from(i);
        }
        return Int::from_u128(acc);
    }
    let mid = lo + (hi - lo) / 2;
    product_range(lo, mid).mul(&product_range(mid + 1, hi))
}

#[cfg(any(feature = "matrix", feature = "lattice"))]
mod bareiss;
#[cfg(any(feature = "matrix", feature = "lattice"))]
pub(crate) use bareiss::Bareiss;
mod products;

/// `top·(top-1)·…·(top-count+1)` for `count ≥ 1`, as a balanced product tree.
fn falling_product(top: &Int, count: u64) -> Int {
    if count == 1 {
        return top.clone();
    }
    let half = count / 2;
    falling_product(top, half).mul(&falling_product(
        &top.sub(&Int::from_u64(half)),
        count - half,
    ))
}

impl Int {
    /// Returns `n!` (`0! == 1! == 1`).
    ///
    /// Uses a prime swing recurrence for large inputs within the sieve
    /// limit and balanced product trees elsewhere.
    pub fn factorial(n: u64) -> Int {
        if n < 2 {
            return Int::ONE;
        }
        if products::use_sieve(n, n) {
            return products::factorial::<false>(n as u32);
        }
        product_range(2, n)
    }

    /// Returns the binomial coefficient `C(n, k)` (`0` if `k > n`).
    ///
    /// For large central coefficients a prime sieve gives the factors
    /// directly. Other inputs use two product trees and an exact division.
    pub fn binomial(n: u64, k: u64) -> Int {
        if k > n {
            return Int::ZERO;
        }
        let k = k.min(n - k);
        if k == 0 {
            return Int::ONE;
        }
        if products::use_sieve(n, k) {
            return products::binomial::<false>(n as u32, k as u32);
        }
        // num / den = C(n, k) is an integer, so the division is exact.
        let num = product_range(n - k + 1, n);
        let den = product_range(1, k);
        num.div_exact(&den)
    }

    /// Returns the binomial coefficient `C(n, k)` for an arbitrary integer `n`
    /// (GMP's `mpz_bin_ui`): the falling product `n·(n-1)·…·(n-k+1) / k!`,
    /// so `C(n, k) = (-1)^k·C(k-n-1, k)` for negative `n`, and `0` for
    /// `0 ≤ n < k`.
    pub fn binomial_int(n: &Int, k: u64) -> Int {
        if let Some(n) = n.to_u64() {
            return Int::binomial(n, k);
        }
        if k == 0 {
            return Int::ONE;
        }
        if n.is_negative() {
            let r = Int::binomial_int(&Int::from_u64(k).sub(n).sub(&Int::ONE), k);
            return if k & 1 == 1 { r.neg() } else { r };
        }
        // n > u64::MAX ≥ k: every factor of the falling product is positive.
        falling_product(n, k).div_exact(&product_range(1, k))
    }

    /// Returns the multinomial coefficient `(Σkᵢ)! / ∏(kᵢ!)`.
    pub fn multinomial(ks: &[u64]) -> Int {
        let mut total = 0u64;
        let mut result = Int::ONE;
        for &k in ks {
            total += k;
            result = result.mul(&Int::binomial(total, k));
        }
        result
    }

    /// Returns the `n`th Fibonacci number `F(n)` (`F(0) = 0`, `F(1) = 1`), by
    /// fast doubling.
    pub fn fibonacci(n: u64) -> Int {
        fib_pair(n).0
    }

    /// Returns the `n`th Lucas number `L(n)` (`L(0) = 2`, `L(1) = 1`).
    pub fn lucas(n: u64) -> Int {
        let (f_n, f_n1) = fib_pair(n);
        f_n1.mul_2k(1).sub(&f_n) // L(n) = 2·F(n+1) − F(n)
    }

    /// Returns the Jacobi symbol `(self / n)` (`-1`, `0`, `1`).
    ///
    /// Defined for odd `n > 0`; any other `n` is answered by the Kronecker
    /// extension (see [`Int::kronecker`]), as GMP's `mpz_jacobi` does.
    #[inline]
    pub fn jacobi(&self, n: &Int) -> i32 {
        self.kronecker(n)
    }

    /// Returns the Kronecker symbol `(self / n)` (`-1`, `0`, `1`) for any `n`:
    /// the Jacobi symbol extended by `(a/2) = 0` for even `a`, `1` for
    /// `a ≡ ±1 (mod 8)`, `-1` for `a ≡ ±3 (mod 8)`; `(a/-1) = sgn(a)` (with
    /// `(0/-1) = 1`); and `(a/0) = 1` iff `a = ±1`, else `0`.
    pub fn kronecker(&self, n: &Int) -> i32 {
        if n.is_zero() {
            return i32::from(self.magnitude_ref().is_one());
        }
        let mut result = if n.is_negative() && self.is_negative() {
            -1
        } else {
            1
        };
        let tz = n.trailing_zeros();
        if tz > 0 {
            if self.is_even() {
                return 0;
            }
            // (a/2) = −1 iff a ≡ ±3 (mod 8); two's-complement low bits give
            // `a mod 8` for negative `a` as well.
            let lo = self.least_significant_limb();
            let a8 = if self.is_negative() {
                lo.wrapping_neg()
            } else {
                lo
            } & 7;
            if tz & 1 == 1 && (a8 == 3 || a8 == 5) {
                result = -result;
            }
        }
        let odd = n.magnitude_ref().shr(tz as u64);
        if odd.is_one() {
            return result;
        }
        result * crate::nat::jacobi(self, &odd)
    }

    /// Returns the Legendre symbol `(self / p)` for an odd prime `p`. (Same
    /// computation as [`Int::jacobi`]; correct as a Legendre symbol only when
    /// `p` is prime.)
    #[inline]
    pub fn legendre(&self, p: &Int) -> i32 {
        self.jacobi(p)
    }

    /// Returns a modular square root of `self` mod the prime `p`, i.e. some `r`
    /// with `r² ≡ self (mod p)`, or `None` if `self` is a quadratic non-residue.
    /// The result lies in `[0, p)`. `p` must be prime.
    pub fn sqrt_mod(&self, p: &Int) -> Option<Int> {
        assert!(p.is_positive(), "sqrt_mod: modulus must be positive");
        let pn = p.magnitude();
        if pn == Nat::from_u64(2) {
            return Some(self.rem_euclid(p)); // 0→0, 1→1
        }
        tonelli_shanks(&self.rem_euclid(p).magnitude(), &pn).map(Int::from)
    }

    /// Solves the system `x ≡ residues[i] (mod moduli[i])` by the Chinese
    /// Remainder Theorem, returning the unique `x` in `[0, ∏ moduli)`, or `None`
    /// if the moduli are not pairwise coprime. Panics if the slices differ in
    /// length.
    pub fn crt(residues: &[Int], moduli: &[Int]) -> Option<Int> {
        assert_eq!(residues.len(), moduli.len(), "crt: mismatched lengths");
        let mut x = Int::ZERO;
        let mut m = Int::ONE;
        for (r, mi) in residues.iter().zip(moduli) {
            let mi = mi.abs();
            let diff = r.sub(&x).rem_euclid(&mi);
            let inv = m.modinv(&mi)?; // requires gcd(m, mi) == 1
            let t = diff.mul(&inv).rem_euclid(&mi);
            x = x.add(&m.mul(&t));
            m = m.mul(&mi);
        }
        Some(x.rem_euclid(&m))
    }
}

impl PartialOrd for Int {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Int {
    fn cmp(&self, other: &Self) -> Ordering {
        if let (Repr::Small { neg: na, mag: ma }, Repr::Small { neg: nb, mag: mb }) =
            (&self.0, &other.0)
        {
            let va = if *ma == 0 {
                0i128
            } else if *na {
                -(*ma as i128)
            } else {
                *ma as i128
            };
            let vb = if *mb == 0 {
                0i128
            } else if *nb {
                -(*mb as i128)
            } else {
                *mb as i128
            };
            return va.cmp(&vb);
        }
        let (sa, sb) = (self.sign(), other.sign());
        let (mut ta, mut tb) = ([0u64; 1], [0u64; 1]);
        let a = self.mag_limbs(&mut ta);
        let b = other.mag_limbs(&mut tb);
        match (sa, sb) {
            (Sign::Negative, Sign::Zero | Sign::Positive) | (Sign::Zero, Sign::Positive) => {
                Ordering::Less
            }
            (Sign::Zero, Sign::Zero) => Ordering::Equal,
            (Sign::Positive, Sign::Zero | Sign::Negative) | (Sign::Zero, Sign::Negative) => {
                Ordering::Greater
            }
            (Sign::Positive, Sign::Positive) => cmp_limbs(a, b),
            (Sign::Negative, Sign::Negative) => cmp_limbs(b, a),
        }
    }
}

impl Default for Int {
    #[inline]
    fn default() -> Int {
        Int::ZERO
    }
}

macro_rules! from_signed {
    ($($t:ty)*) => {$(
        impl From<$t> for Int {
            #[inline]
            fn from(v: $t) -> Int { Int::from_i64(v as i64) }
        }
    )*};
}
from_signed!(i8 i16 i32 i64);

macro_rules! from_unsigned {
    ($($t:ty)*) => {$(
        impl From<$t> for Int {
            #[inline]
            fn from(v: $t) -> Int { Int::from_u64(v as u64) }
        }
    )*};
}
from_unsigned!(u8 u16 u32 u64 usize);

impl From<i128> for Int {
    #[inline]
    fn from(v: i128) -> Int {
        Int::from_i128(v)
    }
}

impl From<Nat> for Int {
    #[inline]
    fn from(mag: Nat) -> Int {
        Int::from_sign_magnitude(Sign::Positive, mag)
    }
}

impl Int {
    /// Parses an integer in the given `radix` (2–62), with an optional leading
    /// `+`/`-`. See [`Nat::write_radix`] for the digit alphabet.
    pub fn from_str_radix(s: &str, radix: u32) -> Result<Int> {
        Self::from_ascii_radix(s.as_bytes(), radix)
    }

    /// Parse the coefficient of a decimal literal without concatenating
    /// the digit runs or allocating a temporary Nat for inline values.
    pub(crate) fn from_decimal_parts(neg: bool, high: &[u8], low: &[u8]) -> Result<Int> {
        use crate::nat::{decimal_chunk, decimal_magnitude};
        if high.is_empty() && low.is_empty() {
            return Err(Error::Parse);
        }
        if high.len() + low.len() <= 19 {
            let mut n = decimal_chunk(high)?;
            if !low.is_empty() {
                n = n * 10u64.pow(low.len() as u32) + decimal_chunk(low)?;
            }
            return Ok(Self::small(neg, n));
        }
        let sign = if neg { Sign::Negative } else { Sign::Positive };
        Ok(Self::from_sign_magnitude(
            sign,
            decimal_magnitude(high, low)?,
        ))
    }

    /// Borrow inline decimal digits from the supplied stack buffer or take
    /// ownership of the conversion's output buffer for a large coefficient.
    #[cfg(feature = "decimal")]
    pub(crate) fn decimal_digits<'a>(&self, buf: &'a mut [u8; 20]) -> Cow<'a, str> {
        match &self.0 {
            Repr::Small { mag, .. } => {
                let n = mag.checked_ilog10().unwrap_or(0) as usize + 1;
                crate::nat::fill_decimal(&mut buf[..n], *mag);
                Cow::Borrowed(core::str::from_utf8(&buf[..n]).expect("ASCII digits"))
            }
            Repr::Large { mag, .. } => Cow::Owned(mag.to_radix_string(10)),
        }
    }

    /// Writes `self` in the given `radix` (2–62) to `out`. See
    /// [`Nat::write_radix`] for the digit alphabet.
    pub fn write_radix(&self, out: &mut impl fmt::Write, radix: u32) -> fmt::Result {
        if radix == 10 {
            return write!(out, "{self}");
        }
        if self.is_negative() {
            out.write_str("-")?;
        }
        self.magnitude_ref().write_radix(out, radix)
    }

    /// Parses ASCII digits in the given `radix` (2–62) from a byte slice, with
    /// an optional leading `+`/`-`, without going through `&str`. See
    /// [`Nat::from_ascii_radix`].
    pub fn from_ascii_radix(bytes: &[u8], radix: u32) -> Result<Int> {
        let (sign, digits) = match bytes {
            [b'-', rest @ ..] => (Sign::Negative, rest),
            [b'+', rest @ ..] => (Sign::Positive, rest),
            _ => (Sign::Positive, bytes),
        };
        if radix == 10 {
            return Self::from_decimal_parts(sign == Sign::Negative, digits, &[]);
        }
        let mag = crate::nat::parse_radix_bytes(digits, radix)?;
        Ok(Int::from_sign_magnitude(sign, mag))
    }

    /// Appends `self` in the given `radix` (2–62) as ASCII to `out` (a leading
    /// `-` when negative). See [`Nat::write_ascii_radix`].
    pub fn write_ascii_radix(&self, out: &mut Vec<u8>, radix: u32) {
        if self.is_negative() {
            out.push(b'-');
        }
        if radix == 10
            && let Repr::Small { mag, .. } = &self.0
        {
            let pos = out.len();
            out.resize(pos + mag.checked_ilog10().unwrap_or(0) as usize + 1, 0);
            crate::nat::fill_decimal(&mut out[pos..], *mag);
            return;
        }
        self.magnitude_ref().write_ascii_radix(out, radix);
    }

    /// Returns `self` in the given `radix` (2–62) as ASCII bytes. See
    /// [`Int::write_ascii_radix`].
    pub fn to_ascii_radix(&self, radix: u32) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_ascii_radix(&mut out, radix);
        out
    }
}

impl FromStr for Int {
    type Err = Error;

    /// Parses a decimal integer with an optional leading `+` or `-`.
    fn from_str(s: &str) -> Result<Self> {
        Int::from_str_radix(s, 10)
    }
}

impl fmt::Display for Int {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Small { neg, mag } => {
                if *neg {
                    f.write_str("-")?;
                }
                write!(f, "{mag}")
            }
            Repr::Large { sign, mag } => {
                if *sign == Sign::Negative {
                    f.write_str("-")?;
                }
                fmt::Display::fmt(mag, f)
            }
        }
    }
}

impl fmt::Debug for Int {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Int({self})")
    }
}

macro_rules! binops {
    ($tr:ident, $m:ident, $atr:ident, $am:ident) => {
        impl core::ops::$tr<Int> for Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: Int) -> Int {
                Int::$m(&self, &rhs)
            }
        }
        impl core::ops::$tr<&Int> for Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: &Int) -> Int {
                Int::$m(&self, rhs)
            }
        }
        impl core::ops::$tr<Int> for &Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: Int) -> Int {
                Int::$m(self, &rhs)
            }
        }
        impl core::ops::$tr<&Int> for &Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: &Int) -> Int {
                Int::$m(self, rhs)
            }
        }
        impl core::ops::$tr<i64> for Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: i64) -> Int {
                Int::$m(&self, &Int::from_i64(rhs))
            }
        }
        impl core::ops::$tr<i64> for &Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: i64) -> Int {
                Int::$m(self, &Int::from_i64(rhs))
            }
        }
        impl core::ops::$atr<Int> for Int {
            #[inline]
            fn $am(&mut self, rhs: Int) {
                *self = Int::$m(self, &rhs);
            }
        }
        impl core::ops::$atr<&Int> for Int {
            #[inline]
            fn $am(&mut self, rhs: &Int) {
                *self = Int::$m(self, rhs);
            }
        }
        impl core::ops::$atr<i64> for Int {
            #[inline]
            fn $am(&mut self, rhs: i64) {
                *self = Int::$m(self, &Int::from_i64(rhs));
            }
        }
    };
}

/// `+`/`-`: like [`binops!`], but an owned left operand (and the assign
/// forms) are updated in place, reusing their buffer.
macro_rules! addsub_binops {
    ($tr:ident, $m:ident, $atr:ident, $am:ident, $negate:expr) => {
        impl core::ops::$tr<Int> for Int {
            type Output = Int;
            #[inline]
            fn $m(mut self, rhs: Int) -> Int {
                self.add_assign_signed(&rhs, $negate);
                self
            }
        }
        impl core::ops::$tr<&Int> for Int {
            type Output = Int;
            #[inline]
            fn $m(mut self, rhs: &Int) -> Int {
                self.add_assign_signed(rhs, $negate);
                self
            }
        }
        impl core::ops::$tr<Int> for &Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: Int) -> Int {
                Int::$m(self, &rhs)
            }
        }
        impl core::ops::$tr<&Int> for &Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: &Int) -> Int {
                Int::$m(self, rhs)
            }
        }
        impl core::ops::$tr<i64> for Int {
            type Output = Int;
            #[inline]
            fn $m(mut self, rhs: i64) -> Int {
                self.add_assign_signed(&Int::from_i64(rhs), $negate);
                self
            }
        }
        impl core::ops::$tr<i64> for &Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: i64) -> Int {
                Int::$m(self, &Int::from_i64(rhs))
            }
        }
        impl core::ops::$atr<Int> for Int {
            #[inline]
            fn $am(&mut self, rhs: Int) {
                self.add_assign_signed(&rhs, $negate);
            }
        }
        impl core::ops::$atr<&Int> for Int {
            #[inline]
            fn $am(&mut self, rhs: &Int) {
                self.add_assign_signed(rhs, $negate);
            }
        }
        impl core::ops::$atr<i64> for Int {
            #[inline]
            fn $am(&mut self, rhs: i64) {
                self.add_assign_signed(&Int::from_i64(rhs), $negate);
            }
        }
    };
}

addsub_binops!(Add, add, AddAssign, add_assign, false);
addsub_binops!(Sub, sub, SubAssign, sub_assign, true);
binops!(Mul, mul, MulAssign, mul_assign);
// Two's-complement bitwise ops (see `Int::bitand`).
binops!(BitAnd, bitand, BitAndAssign, bitand_assign);
binops!(BitOr, bitor, BitOrAssign, bitor_assign);
binops!(BitXor, bitxor, BitXorAssign, bitxor_assign);

/// `/` and `%` use truncated (toward-zero) division, matching `i64`/`i128`. Use
/// the `div_rem_euclid`/`div_rem_floor` methods for the other conventions.
macro_rules! div_binops {
    ($tr:ident, $m:ident, $method:ident, $atr:ident, $am:ident) => {
        impl core::ops::$tr for Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: Int) -> Int {
                Int::$method(&self, &rhs)
            }
        }
        impl core::ops::$tr<&Int> for &Int {
            type Output = Int;
            #[inline]
            fn $m(self, rhs: &Int) -> Int {
                Int::$method(self, rhs)
            }
        }
        impl core::ops::$atr for Int {
            #[inline]
            fn $am(&mut self, rhs: Int) {
                *self = Int::$method(self, &rhs);
            }
        }
    };
}

div_binops!(Div, div, div_trunc, DivAssign, div_assign);
div_binops!(Rem, rem, rem_trunc, RemAssign, rem_assign);

impl core::ops::Neg for Int {
    type Output = Int;
    #[inline]
    fn neg(self) -> Int {
        match self.0 {
            Repr::Small { neg, mag } => Int::small(!neg, mag),
            Repr::Large { sign, mag } => Int(Repr::Large { sign: -sign, mag }),
        }
    }
}

impl core::ops::Neg for &Int {
    type Output = Int;
    #[inline]
    fn neg(self) -> Int {
        Int::neg(self)
    }
}

impl core::iter::Sum for Int {
    fn sum<I: Iterator<Item = Int>>(iter: I) -> Int {
        iter.fold(Int::ZERO, |acc, x| acc.add(&x))
    }
}

impl<'a> core::iter::Sum<&'a Int> for Int {
    fn sum<I: Iterator<Item = &'a Int>>(iter: I) -> Int {
        iter.fold(Int::ZERO, |acc, x| acc.add(x))
    }
}

impl core::iter::Product for Int {
    fn product<I: Iterator<Item = Int>>(iter: I) -> Int {
        iter.fold(Int::ONE, |acc, x| acc.mul(&x))
    }
}

impl<'a> core::iter::Product<&'a Int> for Int {
    fn product<I: Iterator<Item = &'a Int>>(iter: I) -> Int {
        iter.fold(Int::ONE, |acc, x| acc.mul(x))
    }
}
