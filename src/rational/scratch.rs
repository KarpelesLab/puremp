//! Reusable exact arithmetic on reduced fractions.

use super::{Int, Nat, Rational, Sign};
use crate::{ArithmeticScratch, Error, Result};
use core::mem;

/// Workspace for repeated arithmetic on [`Rational`] values.
///
/// Keep the workspace and output between calls to reuse numerator, denominator,
/// GCD and product buffers. Results are always in lowest terms. Changing sizes,
/// transitions between inline and large integers and some large GCD or division
/// algorithms can require additional allocations.
///
/// ```
/// use puremp::{Rational, RationalScratch};
/// let mut scratch = RationalScratch::new();
/// let mut out = Rational::ZERO;
/// let a: Rational = "2/3".parse()?;
/// let b: Rational = "-3/5".parse()?;
/// scratch.mul_into(&mut out, &a, &b);
/// assert_eq!(out.to_string(), "-2/5");
/// scratch.addmul(&mut out, &a, &b);
/// assert_eq!(out.to_string(), "-4/5");
/// scratch.div_into(&mut out, &a, &b)?;
/// assert_eq!(out.to_string(), "-10/9");
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Default)]
pub struct RationalScratch {
    arithmetic: ArithmeticScratch,
    // Int stores one-word magnitudes inline. Only those need materializing.
    words: [Nat; 4],
    common: Nat,
    factors: [[Nat; 2]; 2],
    num: Nat,
    den: Nat,
    product: Rational,
}

impl RationalScratch {
    /// Start with no reserved storage.
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop all retained buffers. Previously written results are unaffected.
    pub fn release(&mut self) {
        *self = Self::new();
    }

    /// Write `a + b` into `out`.
    pub fn add_into(&mut self, out: &mut Rational, a: &Rational, b: &Rational) {
        let negative = self.sum(a, b, false);
        self.store(out, negative);
    }

    /// Write `a − b` into `out`.
    pub fn sub_into(&mut self, out: &mut Rational, a: &Rational, b: &Rational) {
        let negative = self.sum(a, b, true);
        self.store(out, negative);
    }

    /// Write `a × b` into `out`, cancelling common factors before multiplication.
    pub fn mul_into(&mut self, out: &mut Rational, a: &Rational, b: &Rational) {
        if core::ptr::eq(a, b) {
            self.square_into(out, a);
        } else {
            self.product_into(out, a, b, false);
        }
    }

    /// Write `a²` into `out`. The squared components remain coprime.
    pub fn square_into(&mut self, out: &mut Rational, a: &Rational) {
        let [n, d, ..] = &mut self.words;
        self.arithmetic
            .square_into(&mut self.num, a.num.magnitude_in(n));
        self.arithmetic
            .square_into(&mut self.den, a.den.magnitude_in(d));
        self.store(out, false);
    }

    /// Write `a / b` into `out`. A zero divisor returns [`Error::DivisionByZero`]
    /// and leaves `out` unchanged.
    pub fn div_into(&mut self, out: &mut Rational, a: &Rational, b: &Rational) -> Result<()> {
        if b.is_zero() {
            return Err(Error::DivisionByZero);
        }
        self.product_into(out, a, b, true);
        Ok(())
    }

    /// Accumulate `out += a × b`, reusing the intermediate product.
    pub fn addmul(&mut self, out: &mut Rational, a: &Rational, b: &Rational) {
        self.accumulate(out, a, b, false);
    }

    /// Accumulate `out −= a × b`, reusing the intermediate product.
    pub fn submul(&mut self, out: &mut Rational, a: &Rational, b: &Rational) {
        self.accumulate(out, a, b, true);
    }

    /// Write the exact sum of a slice into `out`. An empty slice gives zero.
    pub fn sum_into(&mut self, out: &mut Rational, xs: &[Rational]) {
        let mut terms = xs.iter().filter(|x| !x.is_zero());
        let Some(first) = terms.next() else {
            *out = Rational::ZERO;
            return;
        };
        self.add_into(out, first, terms.next().unwrap_or(&Rational::ZERO));
        for x in terms {
            let negative = self.sum(out, x, false);
            self.store(out, negative);
        }
    }

    /// Write the exact dot product into `out`. Two empty slices give zero.
    /// Unequal lengths return [`Error::Domain`] and leave `out` unchanged.
    ///
    /// ```
    /// use puremp::{Rational, RationalScratch};
    /// let xs = ["1/3".parse()?, "2/3".parse()?];
    /// let mut scratch = RationalScratch::new();
    /// let mut out = Rational::ZERO;
    /// scratch.sum_into(&mut out, &xs);
    /// assert_eq!(out, Rational::ONE);
    /// scratch.dot_into(&mut out, &xs, &xs)?;
    /// assert_eq!(out.to_string(), "5/9");
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn dot_into(&mut self, out: &mut Rational, xs: &[Rational], ys: &[Rational]) -> Result<()> {
        if xs.len() != ys.len() {
            return Err(Error::Domain);
        }
        let mut pairs = xs.iter().zip(ys);
        // Start with a nonzero product to reuse the old destination's storage.
        if let Some((x, y)) = pairs.find(|(x, y)| !x.is_zero() && !y.is_zero()) {
            self.mul_into(out, x, y);
            for (x, y) in pairs {
                self.addmul(out, x, y);
            }
        } else {
            *out = Rational::ZERO;
        }
        Ok(())
    }

    fn accumulate(&mut self, out: &mut Rational, a: &Rational, b: &Rational, sub: bool) {
        if a.is_zero() || b.is_zero() {
            return;
        }
        let mut product = mem::take(&mut self.product);
        self.mul_into(&mut product, a, b);
        let negative = self.sum(out, &product, sub);
        self.product = product;
        self.store(out, negative);
    }

    // For (a/b)(c/d), cancel (a,d) and (c,b) separately. Division just
    // exchanges the magnitudes of c and d. The result sign is unchanged.
    fn product_into(&mut self, out: &mut Rational, x: &Rational, y: &Rational, div: bool) {
        if x.is_zero() || y.is_zero() {
            *out = Rational::ZERO;
            return;
        }
        let [a, b, c, d] = &mut self.words;
        let a = x.num.magnitude_in(a);
        let b = x.den.magnitude_in(b);
        let c = y.num.magnitude_in(c);
        let d = y.den.magnitude_in(d);
        let (c, d) = if div { (d, c) } else { (c, d) };
        let [left, right] = &mut self.factors;
        let ws = &mut self.arithmetic;
        let (a, d) = cancel(ws, &mut self.common, left, a, d);
        let (c, b) = cancel(ws, &mut self.common, right, c, b);
        ws.mul_into(&mut self.num, a, c);
        ws.mul_into(&mut self.den, b, d);
        self.store(out, x.is_negative() ^ y.is_negative());
    }

    // Compute the magnitudes first so an accumulator can also be an input.
    fn sum(&mut self, x: &Rational, y: &Rational, sub: bool) -> bool {
        if x.is_zero() || y.is_zero() {
            let (v, negate) = if x.is_zero() { (y, sub) } else { (x, false) };
            copy_limbs(&mut self.num, v.num.limbs());
            copy_limbs(&mut self.den, v.den.limbs());
            return v.is_negative() ^ negate;
        }
        let [a, b, c, d] = &mut self.words;
        let a = x.num.magnitude_in(a);
        let b = x.den.magnitude_in(b);
        let c = y.num.magnitude_in(c);
        let d = y.den.magnitude_in(d);
        let [factors, [other, h]] = &mut self.factors;
        let ws = &mut self.arithmetic;

        // With g = gcd(b,d), form t = a(d/g) ± c(b/g). Only factors
        // of g can still cancel against the common denominator b(d/g).
        let (b1, d1) = cancel(ws, &mut self.common, factors, b, d);
        ws.mul_into(&mut self.num, a, d1);
        ws.mul_into(other, c, b1);
        let mut negative = x.is_negative();
        if negative == (y.is_negative() ^ sub) {
            self.num.add_assign_limbs(other.as_limbs());
        } else if self.num < *other {
            self.num.rsub_assign_limbs(other.as_limbs());
            negative = !negative;
        } else {
            self.num.sub_assign_limbs(other.as_limbs());
        }
        if self.num.is_zero() {
            self.den.assign_u128(1);
            return false;
        }
        if !self.common.is_one() {
            ws.gcd_into(h, &self.num, &self.common);
            if !h.is_one() {
                ws.div_exact_into(other, &self.num, h).unwrap();
                mem::swap(&mut self.num, other);
                // h divides g, hence b. Reduce before multiplying by d/g.
                ws.div_exact_into(other, b, h).unwrap();
                ws.mul_into(&mut self.den, other, d1);
                return negative;
            }
        }
        ws.mul_into(&mut self.den, b, d1);
        negative
    }

    fn store(&mut self, out: &mut Rational, negative: bool) {
        store_int(&mut out.num, &mut self.num, negative);
        store_int(&mut out.den, &mut self.den, false);
    }
}

fn copy_limbs(out: &mut Nat, limbs: &[u64]) {
    out.write_limbs(limbs.len(), |dest| dest.copy_from_slice(limbs));
}

// Borrow coprime factors directly. When a common factor is present, the two
// quotients occupy separate buffers, leaving the GCD available to the caller.
fn cancel<'a>(
    ws: &mut ArithmeticScratch,
    gcd: &mut Nat,
    [u, v]: &'a mut [Nat; 2],
    a: &'a Nat,
    b: &'a Nat,
) -> (&'a Nat, &'a Nat) {
    if a == b {
        copy_limbs(gcd, a.as_limbs());
        u.assign_u128(1);
        v.assign_u128(1);
        return (u, v);
    }
    ws.gcd_into(gcd, a, b);
    if gcd.is_one() {
        return (a, b);
    }
    ws.div_exact_into(u, a, gcd).unwrap();
    ws.div_exact_into(v, b, gcd).unwrap();
    (u, v)
}

// Keep the scratch allocation when the result fits inline. Otherwise hand
// its storage to the destination and recover the previous large magnitude.
fn store_int(out: &mut Int, value: &mut Nat, negative: bool) {
    if let Some(word) = value.to_u64() {
        let n = Int::from_u64(word);
        *out = if negative { -n } else { n };
    } else {
        let sign = if negative {
            Sign::Negative
        } else {
            Sign::Positive
        };
        let n = Int::from_sign_magnitude(sign, mem::take(value));
        let old = mem::replace(out, n);
        if old.limbs().len() > 1 {
            *value = old.into_magnitude();
        }
    }
}
