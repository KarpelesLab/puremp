//! Arbitrary-precision rational numbers (exact `p/q` fractions).
//!
//! [`Rational`] keeps a signed numerator and a strictly-positive denominator (both
//! [`Int`]) in canonical form: `den > 0`, `gcd(|num|, den) == 1`, and integers
//! have `den == 1` (so zero is `0/1`). Every value therefore has a unique
//! representation, which makes the derived [`PartialEq`]/[`Eq`]/[`Hash`] correct.

use core::cmp::Ordering;
use core::fmt;
use core::str::FromStr;

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use crate::error::{Error, Result};
use crate::int::{Int, Sign};
use crate::nat::Nat;

pub(crate) mod bernoulli;
mod scratch;
mod word;
pub use scratch::RationalScratch;

/// An arbitrary-precision rational number kept in lowest terms.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Rational {
    /// Signed numerator (carries the sign of the whole value).
    num: Int,
    /// Strictly-positive denominator, coprime with `|num|`.
    den: Int,
}

impl Rational {
    /// The value `0` (`0/1`).
    pub const ZERO: Rational = Rational {
        num: Int::ZERO,
        den: Int::ONE,
    };
    /// The value `1` (`1/1`).
    pub const ONE: Rational = Rational {
        num: Int::ONE,
        den: Int::ONE,
    };
    /// The value `-1` (`-1/1`).
    pub const MINUS_ONE: Rational = Rational {
        num: Int::MINUS_ONE,
        den: Int::ONE,
    };

    /// Reduces `num/den` (with `den != 0`) to canonical form.
    fn normalize(mut num: Int, mut den: Int) -> Rational {
        debug_assert!(!den.is_zero(), "Rational::normalize with zero denominator");
        if den.is_negative() {
            num = -num;
            den = -den;
        }
        if num.is_zero() {
            return Rational::ZERO;
        }
        // A unit denominator is already canonical: skip the gcd entirely (the
        // common case for integer-valued rationals, e.g. integer polynomials
        // and matrices).
        if den.is_one() {
            return Rational { num, den };
        }
        let g = num.gcd(&den);
        if !g.is_one() {
            num = num.div_exact(&g);
            den = den.div_exact(&g);
        }
        Rational { num, den }
    }

    /// Builds `num / den`, reduced to lowest terms. Panics if `den` is zero.
    pub fn new(num: Int, den: Int) -> Rational {
        assert!(!den.is_zero(), "Rational::new: zero denominator");
        Rational::normalize(num, den)
    }

    /// Builds `num / den`, reduced; returns `None` if `den` is zero.
    pub fn checked_new(num: Int, den: Int) -> Option<Rational> {
        if den.is_zero() {
            None
        } else {
            Some(Rational::normalize(num, den))
        }
    }

    /// Builds the rational `n/1` from an integer.
    #[inline]
    pub fn from_integer(n: Int) -> Rational {
        Rational {
            num: n,
            den: Int::ONE,
        }
    }

    /// The exact binary value of a finite `f64`, or `None` for NaN and infinities.
    /// Both signed zeros become [`Rational::ZERO`].
    ///
    /// ```
    /// use puremp::Rational;
    /// assert_eq!(Rational::from_f64(0.1).unwrap().to_string(),
    ///            "3602879701896397/36028797018963968");
    /// assert_eq!("0.1".parse::<Rational>().unwrap().to_string(), "1/10");
    /// ```
    pub fn from_f64(x: f64) -> Option<Rational> {
        let (mant, exp) = crate::binary::decode(x)?;
        Some(Self::from_binary(Int::from_i64(mant), i64::from(exp)))
    }

    /// The exact value of a finite `f32`, or `None` for NaN and infinities.
    pub fn from_f32(x: f32) -> Option<Rational> {
        Self::from_f64(f64::from(x))
    }

    /// Construct n · 2^exp without a general GCD. Cancel common powers of
    /// two before constructing what may be a very large denominator.
    pub(crate) fn from_binary(n: Int, exp: i64) -> Rational {
        if exp >= 0 || n.is_zero() {
            return Self::from_integer(if exp > 0 { n.mul_2k(exp as u64) } else { n });
        }
        let scale = exp.unsigned_abs();
        let cancel = scale.min(u64::from(n.trailing_zeros()));
        Rational {
            num: if cancel == 0 {
                n
            } else {
                n.div_2k_trunc(cancel)
            },
            den: Int::ONE.mul_2k(scale - cancel),
        }
    }

    /// Builds `2^k`; `k` may be negative.
    pub fn power_of_two(k: i32) -> Rational {
        if k >= 0 {
            Rational {
                num: Int::ONE.mul_2k(k as u64),
                den: Int::ONE,
            }
        } else {
            Rational {
                num: Int::ONE,
                den: Int::ONE.mul_2k((-(k as i64)) as u64),
            }
        }
    }

    /// Returns the (signed, reduced) numerator.
    #[inline]
    pub fn numerator(&self) -> &Int {
        &self.num
    }

    /// Returns the (positive, reduced) denominator.
    #[inline]
    pub fn denominator(&self) -> &Int {
        &self.den
    }

    // --- predicates ---

    /// Returns `true` if this value is zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// Returns `true` if this value is one.
    #[inline]
    pub fn is_one(&self) -> bool {
        self.num.is_one() && self.den.is_one()
    }

    /// Returns `true` if this value is minus one.
    #[inline]
    pub fn is_minus_one(&self) -> bool {
        self.num.is_minus_one() && self.den.is_one()
    }

    /// Returns `true` if this value is strictly positive.
    #[inline]
    pub fn is_positive(&self) -> bool {
        self.num.is_positive()
    }

    /// Returns `true` if this value is strictly negative.
    #[inline]
    pub fn is_negative(&self) -> bool {
        self.num.is_negative()
    }

    /// Returns `true` if the denominator is one (i.e. the value is an integer).
    #[inline]
    pub fn is_integer(&self) -> bool {
        self.den.is_one()
    }

    /// Returns `-1`, `0`, or `1` according to the sign.
    #[inline]
    pub fn signum(&self) -> i32 {
        self.num.signum()
    }

    // --- arithmetic ---

    /// Returns `-self`.
    pub fn neg(&self) -> Rational {
        Rational {
            num: self.num.neg(),
            den: self.den.clone(),
        }
    }

    /// Returns `|self|`.
    pub fn abs(&self) -> Rational {
        Rational {
            num: self.num.abs(),
            den: self.den.clone(),
        }
    }

    /// Returns `1/self`. Panics if `self` is zero.
    pub fn recip(&self) -> Rational {
        assert!(!self.is_zero(), "Rational::recip: reciprocal of zero");
        Self::coprime(self.den.clone(), self.num.clone())
    }

    // Swapping coprime factors or raising them to the same power preserves
    // coprimality. Only the sign of the new denominator needs attention.
    pub(crate) fn coprime(num: Int, den: Int) -> Self {
        debug_assert!(!den.is_zero());
        if den.is_negative() {
            Self {
                num: -num,
                den: -den,
            }
        } else {
            Self { num, den }
        }
    }

    /// Divides `x` by `g` exactly, but skips the division when `g == 1` (the
    /// common outcome of the cross-reduction gcds — dividing by a unit is pure
    /// overhead). `g` must be a positive divisor of `x`.
    #[inline]
    pub(crate) fn div_by_gcd<'a>(x: &'a Int, g: &Int) -> Cow<'a, Int> {
        if g.is_one() {
            Cow::Borrowed(x)
        } else {
            Cow::Owned(x.div_exact(g))
        }
    }

    // After the inline path, use a single gcd for small products. Larger
    // operands still benefit from cross-cancelling before multiplying.
    #[inline]
    fn is_small(&self) -> bool {
        self.num.limbs().len() <= 2 && self.den.limbs().len() <= 2
    }

    // Identify a denominator 2^k (k > 0) without cloning its magnitude.
    fn binary_scale(&self) -> Option<u64> {
        if self.den.is_odd() {
            return None;
        }
        let (&hi, rest) = self.den.limbs().split_last()?;
        (hi.is_power_of_two() && rest.iter().all(|&x| x == 0))
            .then(|| rest.len() as u64 * 64 + u64::from(hi.trailing_zeros()))
    }

    // Keep shifts by a small power of two allocation-free when n and the
    // product fit inline.
    fn scale_up(n: &Int, k: u64) -> Int {
        if k < 64 {
            n.mul_u64(1 << k)
        } else {
            n.mul_2k(k)
        }
    }

    // A sum over a common nontrivial power of two has an even numerator.
    // Both inputs are reduced, so at least one bit cancels.
    fn reduce_binary_sum(num: &Int, den: &Int, scale: u64) -> Self {
        let zeros = match num.limbs() {
            [word] => u64::from(word.trailing_zeros()),
            _ => num.magnitude_ref().trailing_zeros(),
        };
        let k = zeros.min(scale);
        let reduce = |x: &Int| {
            if k < 64 {
                x.div_exact(&Int::from_u64(1 << k))
            } else {
                x.div_2k_trunc(k)
            }
        };
        Self {
            num: reduce(num),
            den: reduce(den),
        }
    }

    /// Returns `self + rhs`.
    #[inline]
    pub fn add(&self, rhs: &Rational) -> Rational {
        self.add_sub(rhs, false)
    }

    /// Returns `self - rhs`.
    #[inline]
    pub fn sub(&self, rhs: &Rational) -> Rational {
        self.add_sub(rhs, true)
    }

    /// Shared core of `add`/`sub` using Henrici's gcd-of-denominators reduction:
    /// with `a/b ± c/d` (`b, d > 0`), let `g1 = gcd(b, d)` and
    /// `t = a·(d/g1) ± c·(b/g1)`; then the reduced result is `(t/g2) / (den/g2)`
    /// where `den = b·(d/g1) = lcm(b, d)` and `g2 = gcd(|t|, g1)`. This keeps the
    /// shared denominator factor out of the big cross product and shrinks both
    /// gcds versus reducing `(a·d ± c·b)/(b·d)` as a whole. The canonical result
    /// is identical to that of the naive path (canonical form is unique).
    fn add_sub(&self, rhs: &Rational, subtract: bool) -> Rational {
        if self.num.is_zero() {
            return if subtract { rhs.neg() } else { rhs.clone() };
        }
        if rhs.num.is_zero() {
            return self.clone();
        }
        let combine = |x: &Int, y: &Int| if subtract { x.sub(y) } else { x.add(y) };
        if self.is_integer() && rhs.is_integer() {
            return Self::from_integer(combine(&self.num, &rhs.num));
        }
        if let Some(sum) = self.sum_words(rhs, subtract) {
            return sum;
        }
        if self.den == rhs.den {
            let num = combine(&self.num, &rhs.num);
            if num.is_zero() {
                return Self::ZERO;
            }
            if let Some(k) = self.binary_scale() {
                return Self::reduce_binary_sum(&num, &self.den, k);
            }
            return Self::normalize(num, self.den.clone());
        }
        // Adding an integer preserves coprimality with the other denominator.
        if self.is_integer() {
            return Self {
                num: combine(&self.num.mul(&rhs.den), &rhs.num),
                den: rhs.den.clone(),
            };
        }
        if rhs.is_integer() {
            return Self {
                num: combine(&self.num, &rhs.num.mul(&self.den)),
                den: self.den.clone(),
            };
        }
        // Distinct dyadic denominators leave one odd and one even term at
        // the larger scale. Their sum is already reduced.
        if let Some(b) = self.binary_scale()
            && let Some(d) = rhs.binary_scale()
        {
            return if b > d {
                Self {
                    num: combine(&self.num, &Self::scale_up(&rhs.num, b - d)),
                    den: self.den.clone(),
                }
            } else {
                Self {
                    num: combine(&Self::scale_up(&self.num, d - b), &rhs.num),
                    den: rhs.den.clone(),
                }
            };
        }
        let g1 = self.den.gcd(&rhs.den); // gcd(b, d) > 0
        if g1.is_one() {
            // A sum with coprime denominators is already reduced.
            return Self {
                num: combine(&self.num.mul(&rhs.den), &rhs.num.mul(&self.den)),
                den: self.den.mul(&rhs.den),
            };
        }
        let d_over = rhs.den.div_exact(&g1);
        let b_over = self.den.div_exact(&g1);
        let ad = self.num.mul(&d_over);
        let cb = rhs.num.mul(&b_over);
        let t = combine(&ad, &cb);
        // Unequal reduced denominators rule out exact cancellation.
        let den = self.den.mul(&d_over); // b · (d/g1) = lcm(b, d) > 0
        let g2 = t.gcd(&g1); // the only remaining common factor divides g1
        if g2.is_one() {
            return Rational { num: t, den };
        }
        Rational {
            num: t.div_exact(&g2),
            den: den.div_exact(&g2),
        }
    }

    // An integer that can scale a fraction using only a one-word gcd.
    fn is_word_integer(&self) -> bool {
        self.is_integer() && self.num.limbs().len() == 1
    }

    // Reduce n · (a/b). Only the integer n can cancel factors of b.
    // Return both components so division can also use the reciprocal.
    fn scale_ratio(n: &Int, a: &Int, b: &Int) -> (Int, Int) {
        if n.is_one() || n.is_minus_one() {
            return (if n.is_negative() { a.neg() } else { a.clone() }, b.clone());
        }
        let g = match (n.limbs(), b.limbs()) {
            ([x], [y]) => Int::from_u64(word::gcd(*x, *y)),
            _ => n.gcd(b),
        };
        (
            a.mul(&Self::div_by_gcd(n, &g)),
            Self::div_by_gcd(b, &g).into_owned(),
        )
    }

    /// Returns `self · rhs`.
    pub fn mul(&self, rhs: &Rational) -> Rational {
        if self.num.is_zero() || rhs.num.is_zero() {
            return Rational::ZERO;
        }
        if core::ptr::eq(self, rhs) {
            return self.square();
        }
        // Both numerators are coprime with a common denominator.
        if self.den == rhs.den {
            return Self {
                num: self.num.mul(&rhs.num),
                den: self.den.mul(&self.den),
            };
        }
        if let Some(product) = self.product_words(rhs, false) {
            return product;
        }
        if self.is_word_integer() {
            let (num, den) = Self::scale_ratio(&self.num, &rhs.num, &rhs.den);
            return Self { num, den };
        }
        if rhs.is_word_integer() {
            let (num, den) = Self::scale_ratio(&rhs.num, &self.num, &self.den);
            return Self { num, den };
        }
        // Two nonintegral dyadics multiply without cancellation.
        if let Some(b) = self.binary_scale()
            && let Some(d) = rhs.binary_scale()
        {
            // Shift the wider denominator, avoiding a temporary Nat for
            // a single-word operand.
            let den = if b < d {
                Self::scale_up(&rhs.den, b)
            } else {
                Self::scale_up(&self.den, d)
            };
            return Self {
                num: self.num.mul(&rhs.num),
                den,
            };
        }
        if self.is_small() && rhs.is_small() {
            return Rational::normalize(self.num.mul(&rhs.num), self.den.mul(&rhs.den));
        }
        // Cross-cancel before multiplying: with `a/b · c/d`, cancel `gcd(|a|, d)`
        // and `gcd(|c|, b)` so both products are formed from already-coprime
        // factors — no final gcd over the full product is needed.
        let g1 = self.num.gcd(&rhs.den);
        let g2 = rhs.num.gcd(&self.den);
        let num = Self::div_by_gcd(&self.num, &g1).mul(&Self::div_by_gcd(&rhs.num, &g2));
        let den = Self::div_by_gcd(&self.den, &g2).mul(&Self::div_by_gcd(&rhs.den, &g1));
        Rational { num, den } // den > 0; already in lowest terms
    }

    /// Returns `self / rhs`. Panics if `rhs` is zero.
    pub fn div(&self, rhs: &Rational) -> Rational {
        assert!(!rhs.is_zero(), "Rational::div: division by zero");
        if self.num.is_zero() {
            return Rational::ZERO;
        }
        if let Some(quotient) = self.product_words(rhs, true) {
            return quotient;
        }
        if self.den == rhs.den {
            if self.num.limbs() == rhs.num.limbs() {
                return if self.is_negative() == rhs.is_negative() {
                    Self::ONE
                } else {
                    Self::MINUS_ONE
                };
            }
            let g = self.num.gcd(&rhs.num);
            return Self::coprime(
                Self::div_by_gcd(&self.num, &g).into_owned(),
                Self::div_by_gcd(&rhs.num, &g).into_owned(),
            );
        }
        if self.is_word_integer() {
            let (num, den) = Self::scale_ratio(&self.num, &rhs.den, &rhs.num);
            return Self::coprime(num, den);
        }
        if rhs.is_word_integer() {
            let (den, num) = Self::scale_ratio(&rhs.num, &self.den, &self.num);
            return Self::coprime(num, den);
        }
        if let Some(b) = self.binary_scale()
            && let Some(d) = rhs.binary_scale()
        {
            // Only the two odd numerators can have common factors.
            let g = self.num.gcd(&rhs.num);
            let a = Self::div_by_gcd(&self.num, &g);
            let c = Self::div_by_gcd(&rhs.num, &g);
            return if b > d {
                Self::coprime(a.into_owned(), Self::scale_up(&c, b - d))
            } else {
                Self::coprime(Self::scale_up(&a, d - b), c.into_owned())
            };
        }
        if self.is_small() && rhs.is_small() {
            return Rational::normalize(self.num.mul(&rhs.den), self.den.mul(&rhs.num));
        }
        // `self / rhs = (a·d)/(b·c)`; cross-cancel `gcd(|a|, |c|)` and
        // `gcd(d, b)` (`b, d > 0`) before multiplying. `c` may be negative, so
        // the denominator sign is fixed up to keep `den > 0`.
        let g1 = self.num.gcd(&rhs.num);
        let g2 = rhs.den.gcd(&self.den);
        let num = Self::div_by_gcd(&self.num, &g1).mul(&Self::div_by_gcd(&rhs.den, &g2));
        let den = Self::div_by_gcd(&self.den, &g2).mul(&Self::div_by_gcd(&rhs.num, &g1));
        Self::coprime(num, den)
    }

    /// Returns the remainder `self − rhs·trunc(self/rhs)` (the truncated-division
    /// remainder; consistent with `Int`'s `%`). Panics if `rhs` is zero.
    pub fn rem(&self, rhs: &Rational) -> Rational {
        let q = self.div(rhs).trunc(); // integer part of the quotient
        self.sub(&rhs.mul(&Rational::from_integer(q)))
    }

    /// Returns the exact square without reducing the fraction again.
    pub fn square(&self) -> Self {
        Self {
            num: self.num.mul(&self.num),
            den: self.den.mul(&self.den),
        }
    }

    /// Returns `self` raised to `n` (negative `n` via the reciprocal). Panics on
    /// `0` to a negative power.
    pub fn pow(&self, n: i32) -> Rational {
        if n < 0 {
            assert!(!self.is_zero(), "Rational::pow: zero to a negative power");
        }
        let power = match n.unsigned_abs() {
            0 => return Self::ONE,
            1 => self.clone(),
            2 => self.square(),
            m => Self {
                num: self.num.pow(u64::from(m)),
                den: self.den.pow(u64::from(m)),
            },
        };
        if n < 0 {
            Self::coprime(power.den, power.num)
        } else {
            power
        }
    }

    /// Fused multiply-add: `self += a · b`.
    pub fn addmul(&mut self, a: &Rational, b: &Rational) {
        *self = self.add(&a.mul(b));
    }

    /// Fused multiply-subtract: `self -= a · b`.
    pub fn submul(&mut self, a: &Rational, b: &Rational) {
        *self = self.sub(&a.mul(b));
    }

    // --- rounding to Int ---

    /// Returns the greatest integer `≤ self`.
    #[inline]
    pub fn floor(&self) -> Int {
        let q = self.trunc();
        // An integer is the only canonical fraction with no remainder.
        if self.is_negative() && !self.is_integer() {
            q.sub(&Int::ONE)
        } else {
            q
        }
    }

    /// Returns the least integer `≥ self`.
    pub fn ceil(&self) -> Int {
        let q = self.trunc();
        if self.is_positive() && !self.is_integer() {
            q.add(&Int::ONE)
        } else {
            q
        }
    }

    /// Returns `self` truncated toward zero.
    #[inline]
    pub fn trunc(&self) -> Int {
        if self.is_integer() {
            self.num.clone()
        } else {
            self.num.div_trunc(&self.den)
        }
    }

    /// Returns the nearest integer, rounding halves to even (banker's rounding,
    /// matching Mathematica's `Round`). E.g. `5/2 → 2`, `7/2 → 4`, `-5/2 → -2`.
    pub fn round(&self) -> Int {
        if self.is_integer() {
            return self.num.clone();
        }
        let (floor, rem) = self.num.div_rem_floor(&self.den);
        let twice = rem.mul_u64(2);
        match twice.cmp(&self.den) {
            core::cmp::Ordering::Less => floor,
            core::cmp::Ordering::Greater => floor.add(&Int::ONE),
            core::cmp::Ordering::Equal => {
                if floor.is_even() {
                    floor
                } else {
                    floor.add(&Int::ONE)
                }
            }
        }
    }

    /// Returns `Some(n)` if this value is the integer `n`, else `None`.
    pub fn to_integer(&self) -> Option<Int> {
        self.is_integer().then(|| self.num.clone())
    }

    // --- continued fractions ---

    /// Returns the (finite) simple continued-fraction expansion `[a₀; a₁, a₂, …]`.
    /// `a₀ = ⌊self⌋` and the remaining terms are positive.
    pub fn continued_fraction(&self) -> alloc::vec::Vec<Int> {
        let mut terms = alloc::vec::Vec::new();
        let mut num = self.num.clone();
        let mut den = self.den.clone(); // > 0
        while !den.is_zero() {
            let (q, r) = num.div_rem_floor(&den);
            terms.push(q);
            num = den;
            den = r;
        }
        terms
    }

    /// Reconstructs a rational from a continued-fraction expansion. Panics on an
    /// empty slice.
    pub fn from_continued_fraction(terms: &[Int]) -> Rational {
        let (last, rest) = terms.split_last().expect("empty continued fraction");
        let mut acc = Rational::from_integer(last.clone());
        for t in rest.iter().rev() {
            acc = Rational::from_integer(t.clone()).add(&acc.recip());
        }
        acc
    }

    /// Returns the best rational approximation to `self` whose denominator does
    /// not exceed `max_denominator` (via continued fractions / semiconvergents).
    /// Returns `self` unchanged if it already fits. Panics if `max_denominator`
    /// is not positive. Ties favor the smaller denominator, then
    /// the smaller numerator.
    pub fn approximate(&self, max_denominator: &Int) -> Rational {
        assert!(
            max_denominator.is_positive(),
            "approximate: max_denominator must be positive"
        );
        if self.den <= *max_denominator {
            return self.clone();
        }
        // Stop the Euclidean algorithm at the first denominator over
        // budget, even when the input has a very long expansion.
        let mut num = self.num.clone();
        let mut den = self.den.clone();
        // Convergent recurrence: hₖ = aₖ·hₖ₋₁ + hₖ₋₂, likewise kₖ.
        let (mut h2, mut h1) = (Int::ZERO, Int::ONE); // h₋₂, h₋₁
        let (mut k2, mut k1) = (Int::ONE, Int::ZERO); // k₋₂, k₋₁
        loop {
            let (a, rem) = num.div_rem_floor(&den);
            let k = a.mul(&k1).add(&k2);
            if k > *max_denominator {
                // Largest semiconvergent coefficient that still fits.
                let a_prime = max_denominator.sub(&k2).div_trunc(&k1);
                let semi_den = a_prime.mul(&k1).add(&k2);
                // The last two convergents have opposite signed residuals
                // p·k − q·h (self = p/q) of magnitudes den and num. Compare
                // errors without reconstructing and reducing two fractions.
                let semi_residual = num.sub(&a_prime.mul(&den));
                // The determinant of consecutive convergents is ±1, so
                // both candidates are already in lowest terms.
                return if den.mul(&semi_den) <= semi_residual.mul(&k1) {
                    Rational { num: h1, den: k1 }
                } else {
                    Rational {
                        num: a_prime.mul(&h1).add(&h2),
                        den: semi_den,
                    }
                };
            }
            num = den;
            den = rem;
            let h = a.mul(&h1).add(&h2);
            h2 = h1;
            h1 = h;
            k2 = k1;
            k1 = k;
        }
    }

    // --- integer division of rationals ---

    /// Returns `⌊self / b⌋` as an integer. Panics if `b` is zero.
    pub fn div_floor(&self, b: &Rational) -> Int {
        self.div(b).floor()
    }

    /// Returns `self / b` truncated toward zero, as an integer. Panics if `b` is
    /// zero.
    pub fn div_trunc(&self, b: &Rational) -> Int {
        self.div(b).trunc()
    }

    /// Returns the Euclidean remainder `self - b·⌊self/b⌋`-style value in
    /// `[0, |b|)`. Panics if `b` is zero.
    pub fn rem_euclid(&self, b: &Rational) -> Rational {
        let n = self.div(b);
        // Pick the quotient that drives the remainder non-negative.
        let q = if b.is_negative() { n.ceil() } else { n.floor() };
        self.sub(&b.mul(&Rational::from_integer(q)))
    }

    // --- bounded conversion ---

    /// Returns `true` if this value is an integer that fits in an `i64`.
    pub fn fits_i64(&self) -> bool {
        self.is_integer() && self.num.fits_i64()
    }

    /// Returns the value as an `i64` if it is an integer that fits.
    pub fn to_i64(&self) -> Option<i64> {
        self.is_integer().then(|| self.num.to_i64()).flatten()
    }

    /// Returns the nearest `f64` (ties to even), or signed infinity on overflow.
    /// Rounds the ratio once, even when both operands exceed the `f64` range.
    pub fn to_f64(&self) -> f64 {
        if self.is_integer() {
            return self.num.to_f64();
        }
        // Hardware division suffices when both operands are exactly representable.
        if let ([n], [d]) = (self.num.limbs(), self.den.limbs())
            && (*n | *d) < 1 << 53
        {
            let q = *n as f64 / *d as f64;
            return if self.is_negative() { -q } else { q };
        }
        let q = f64::from_bits(crate::binary::F64.ratio(&self.num, &self.den));
        if self.is_negative() { -q } else { q }
    }

    /// Returns the nearest `f32` (ties to even), or signed infinity on overflow.
    pub fn to_f32(&self) -> f32 {
        if self.is_integer() {
            return self.num.to_f32();
        }
        if let ([n], [d]) = (self.num.limbs(), self.den.limbs())
            && (*n | *d) < 1 << 24
        {
            let q = *n as f32 / *d as f32;
            return if self.is_negative() { -q } else { q };
        }
        let q = f32::from_bits(crate::binary::F32.ratio(&self.num, &self.den) as u32);
        if self.is_negative() { -q } else { q }
    }

    /// Writes exactly `precision` fractional digits in base 10. If `truncate`
    /// is true, rounds toward zero. Otherwise rounds to nearest, breaking ties
    /// away from zero. Negative values keep their sign even if rounded to zero.
    pub fn write_decimal(
        &self,
        out: &mut impl fmt::Write,
        precision: u32,
        truncate: bool,
    ) -> fmt::Result {
        fn zeros(out: &mut impl fmt::Write, mut count: usize) -> fmt::Result {
            const ZEROS: &str = "0000000000000000000000000000000000000000000000000000000000000000";
            while count > 0 {
                let n = count.min(ZEROS.len());
                out.write_str(&ZEROS[..n])?;
                count -= n;
            }
            Ok(())
        }

        let width = precision as usize;
        if self.is_integer() {
            write!(out, "{}", self.num)?;
            if width > 0 {
                out.write_str(".")?;
                zeros(out, width)?;
            }
            return Ok(());
        }
        if self.is_negative() {
            out.write_str("-")?;
        }

        // 10^19 fits a limb, so scaling a single limb and adding half the
        // divisor fits u128. If d divides 10^19, later digits are all zero.
        if let ([n], [d]) = (self.num.limbs(), self.den.limbs())
            && (precision <= 19 || 10u64.pow(19).is_multiple_of(*d))
        {
            let places = width.min(19);
            let scale = u128::from(10u64.pow(places as u32));
            let bias = if truncate { 0 } else { d / 2 };
            let q = (u128::from(*n) * scale + u128::from(bias)) / u128::from(*d);
            if places == 0 {
                return write!(out, "{q}");
            }
            write!(out, "{}.{:0places$}", q / scale, q % scale)?;
            return zeros(out, width - places);
        }

        // One exact division at the requested scale, then use the integer
        // radix converter for all digits (including any carry across the point).
        let scaled = self.num.magnitude_ref().mul_pow10(u64::from(precision));
        let d = self.den.magnitude_ref();
        let (mut q, rem) = scaled.div_rem(&d).expect("positive denominator");
        if !truncate && rem.shl(1) >= *d {
            q = q.add(&Nat::one());
        }
        if width == 0 {
            return write!(out, "{q}");
        }
        let digits = String::from_utf8(q.to_ascii_radix(10)).expect("decimal digits are ASCII");
        if digits.len() <= width {
            out.write_str("0.")?;
            zeros(out, width - digits.len())?;
            out.write_str(&digits)
        } else {
            let (ip, fp) = digits.split_at(digits.len() - width);
            out.write_str(ip)?;
            out.write_str(".")?;
            out.write_str(fp)
        }
    }

    /// Returns a decimal string with exactly `frac_digits` fractional digits,
    /// rounded to nearest with ties away from zero. For truncation or writing
    /// into an existing buffer use [`Rational::write_decimal`].
    ///
    /// ```
    /// use puremp::Rational;
    /// let eighth = "-1/8".parse::<Rational>().unwrap();
    /// assert_eq!(eighth.to_decimal_string(2), "-0.13");
    /// assert_eq!(eighth.to_decimal_string(4), "-0.1250");
    /// ```
    pub fn to_decimal_string(&self, frac_digits: u32) -> String {
        let mut out = String::new();
        self.write_decimal(&mut out, frac_digits, false)
            .expect("writing to a String is infallible");
        out
    }
}

impl PartialOrd for Rational {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.den == other.den {
            return self.num.cmp(&other.num);
        }
        // a/b vs c/d, with b, d > 0: compare a·d against c·b.
        self.num.mul(&other.den).cmp(&other.num.mul(&self.den))
    }
}

impl Default for Rational {
    #[inline]
    fn default() -> Rational {
        Rational::ZERO
    }
}

impl From<Int> for Rational {
    #[inline]
    fn from(n: Int) -> Rational {
        Rational::from_integer(n)
    }
}

impl From<i64> for Rational {
    #[inline]
    fn from(v: i64) -> Rational {
        Rational::from_integer(Int::from_i64(v))
    }
}

impl FromStr for Rational {
    type Err = Error;

    /// Parses `"3"`, `"-3/4"`, or an exact decimal like `"1.5e-7"`.
    /// See [`Rational::from_str_radix`] for the exponent limit.
    fn from_str(s: &str) -> Result<Self> {
        Rational::from_str_radix(s, 10)
    }
}

impl Rational {
    /// Construct an exact decimal without joining digit runs or rounding to
    /// a binary float. Shared with the real expression parser.
    pub(crate) fn decimal_literal(
        negative: bool,
        whole: &str,
        fraction: &str,
        exponent: Option<&str>,
    ) -> Result<Self> {
        if whole.is_empty() && fraction.is_empty() {
            return Err(Error::Parse);
        }
        let mut scale = 0i64;
        if let Some(text) = exponent {
            let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(Error::Parse);
            }
            for d in digits.bytes() {
                scale = scale * 10 + i64::from(d - b'0');
                if scale > 65_536 {
                    return Err(Error::ResourceLimit);
                }
            }
            if text.starts_with('-') {
                scale = -scale;
            }
        }
        let fraction = fraction.trim_end_matches('0');
        if whole.is_empty() && fraction.is_empty() {
            return Ok(Self::ZERO);
        }
        let num = Int::from_decimal_parts(negative, whole.as_bytes(), fraction.as_bytes())?;
        if num.is_zero() {
            return Ok(Self::ZERO);
        }
        let scale = scale
            .checked_sub(fraction.len() as i64)
            .ok_or(Error::ResourceLimit)?;
        if scale == 0 {
            return Ok(Self::from_integer(num));
        }
        if scale > 0 {
            return Ok(Self::from_integer(num.mul_pow10(scale as u64)));
        }
        let den = Int::pow10(scale.unsigned_abs());
        // The only possible common prime divisors are 2 and 5.
        let last = fraction
            .as_bytes()
            .last()
            .or_else(|| whole.as_bytes().last());
        if matches!(last, Some(b'1' | b'3' | b'7' | b'9')) {
            Ok(Self { num, den })
        } else {
            Ok(Self::normalize(num, den))
        }
    }

    /// Parses an integer, fraction or fixed-point number in `radix` (2–62).
    /// A single leading `+` or `-` is optional. Digits follow
    /// [`Nat::write_radix`]. The denominator must be unsigned and nonzero.
    /// In base ten a decimal or integer may end with `e` or `E` followed
    /// by a signed decimal exponent of magnitude at most 65,536. Fractions
    /// written using `/` still require integer digit strings on both sides.
    ///
    /// Returns [`Error::Parse`] for an invalid radix or malformed input and
    /// [`Error::DivisionByZero`] for a zero denominator. An exponent outside
    /// the supported range gives [`Error::ResourceLimit`].
    ///
    /// ```
    /// use puremp::Rational;
    /// let x = Rational::from_str_radix("-a.8", 16).unwrap();
    /// assert_eq!("1.25e-2".parse::<Rational>().unwrap().to_string(), "1/80");
    /// assert_eq!(x.to_string(), "-21/2");
    /// let mut s = String::new();
    /// x.write_radix(&mut s, 16).unwrap();
    /// assert_eq!(s, "-15/2");
    /// ```
    pub fn from_str_radix(s: &str, radix: u32) -> Result<Self> {
        let (sign, body) = match s.strip_prefix('-') {
            Some(rest) => (Sign::Negative, rest),
            None => (Sign::Positive, s.strip_prefix('+').unwrap_or(s)),
        };
        let signed = |digits: &[u8]| {
            Nat::from_ascii_radix(digits, radix).map(|mag| Int::from_sign_magnitude(sign, mag))
        };

        if let Some((num, den)) = body.split_once('/') {
            let num = signed(num.as_bytes())?;
            let den = Nat::from_ascii_radix(den.as_bytes(), radix)?;
            return Rational::checked_new(num, Int::from(den)).ok_or(Error::DivisionByZero);
        }

        if radix == 10 {
            let (mantissa, exponent) = body
                .split_once(['e', 'E'])
                .map_or((body, None), |(s, e)| (s, Some(e)));
            let (high, low) = mantissa.split_once('.').unwrap_or((mantissa, ""));
            return Self::decimal_literal(sign == Sign::Negative, high, low, exponent);
        }

        if let Some((ip, fp)) = body.split_once('.') {
            if ip.is_empty() && fp.is_empty() {
                return Err(Error::Parse);
            }
            // Remove fractional padding before constructing the denominator.
            let fp = fp.trim_end_matches('0');
            if fp.is_empty() {
                let digits = if ip.is_empty() { "0" } else { ip };
                return signed(digits.as_bytes()).map(Rational::from_integer);
            }
            let mut digits = Vec::with_capacity(ip.len() + fp.len());
            digits.extend_from_slice(ip.as_bytes());
            digits.extend_from_slice(fp.as_bytes());
            let num = signed(&digits)?;
            let den = Int::from(radix).pow(fp.len() as u64);
            return Ok(Rational::normalize(num, den));
        }

        signed(body.as_bytes()).map(Rational::from_integer)
    }

    /// Writes the reduced fraction in `radix` (2–62), omitting `/1` for an
    /// integer. The result round-trips via [`Rational::from_str_radix`].
    /// Panics if the radix is out of range.
    pub fn write_radix(&self, out: &mut impl fmt::Write, radix: u32) -> fmt::Result {
        self.num.write_radix(out, radix)?;
        if !self.is_integer() {
            out.write_str("/")?;
            self.den.write_radix(out, radix)?;
        }
        Ok(())
    }
}

impl fmt::Display for Rational {
    /// Formats as `numerator/denominator`, or just `numerator` when integer.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_integer() {
            fmt::Display::fmt(&self.num, f)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl fmt::Debug for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Rational({self})")
    }
}

macro_rules! rat_binops {
    ($tr:ident, $m:ident, $atr:ident, $am:ident) => {
        impl core::ops::$tr<Rational> for Rational {
            type Output = Rational;
            #[inline]
            fn $m(self, rhs: Rational) -> Rational {
                Rational::$m(&self, &rhs)
            }
        }
        impl core::ops::$tr<&Rational> for &Rational {
            type Output = Rational;
            #[inline]
            fn $m(self, rhs: &Rational) -> Rational {
                Rational::$m(self, rhs)
            }
        }
        impl core::ops::$atr<Rational> for Rational {
            #[inline]
            fn $am(&mut self, rhs: Rational) {
                *self = Rational::$m(self, &rhs);
            }
        }
        impl core::ops::$atr<&Rational> for Rational {
            #[inline]
            fn $am(&mut self, rhs: &Rational) {
                *self = Rational::$m(self, rhs);
            }
        }
    };
}

rat_binops!(Add, add, AddAssign, add_assign);
rat_binops!(Sub, sub, SubAssign, sub_assign);
rat_binops!(Mul, mul, MulAssign, mul_assign);
rat_binops!(Div, div, DivAssign, div_assign);
rat_binops!(Rem, rem, RemAssign, rem_assign);

impl core::ops::Neg for Rational {
    type Output = Rational;
    #[inline]
    fn neg(self) -> Rational {
        Rational {
            num: -self.num,
            den: self.den,
        }
    }
}

impl core::ops::Neg for &Rational {
    type Output = Rational;
    #[inline]
    fn neg(self) -> Rational {
        Rational::neg(self)
    }
}

impl core::iter::Sum for Rational {
    fn sum<I: Iterator<Item = Rational>>(iter: I) -> Rational {
        iter.fold(Rational::ZERO, |acc, x| acc.add(&x))
    }
}

impl<'a> core::iter::Sum<&'a Rational> for Rational {
    fn sum<I: Iterator<Item = &'a Rational>>(iter: I) -> Rational {
        iter.fold(Rational::ZERO, |acc, x| acc.add(x))
    }
}

impl core::iter::Product for Rational {
    fn product<I: Iterator<Item = Rational>>(iter: I) -> Rational {
        iter.fold(Rational::ONE, |acc, x| acc.mul(&x))
    }
}

impl<'a> core::iter::Product<&'a Rational> for Rational {
    fn product<I: Iterator<Item = &'a Rational>>(iter: I) -> Rational {
        iter.fold(Rational::ONE, |acc, x| acc.mul(x))
    }
}
