//! Exact Bernoulli and Euler numbers and their polynomials.

use super::{Int, Nat, Rational, Vec};
use crate::{Error, Result};

mod batches;
mod isolated;
#[cfg(feature = "poly")]
mod polynomials;

// T_k is the derivative of order 2k−1 of tan at 0. Apply the
// differential operator (1+t²)d/dt repeatedly, where t = tan(x).
pub(crate) fn tangent_numbers(n: u64) -> Vec<Nat> {
    // The four-derivative weights have a proved limb bound through 1024.
    if (64..=1024).contains(&n) {
        return batches::tangent_numbers(n as usize);
    }
    derivative_row::<2>(n)
}

// For tan, row[j] is the coefficient of t^(j−i+1) in the derivative
// of order i+j after step i (i=0 initializes the leading terms).
// For sec, take t^(j−i) in the derivative of order i+j divided by
// sec(x). The two recurrences differ by just one in the multiplier.
fn derivative_row<const OFFSET: u64>(n: u64) -> Vec<Nat> {
    let mut row = Vec::with_capacity(n as usize);
    if n == 0 {
        return row;
    }
    row.push(Nat::one());
    for k in 1..n {
        row.push(row[k as usize - 1].mul_u64(k));
    }
    for i in 1..row.len() {
        for j in i..row.len() {
            let k = (j - i) as u64;
            let (left, right) = row.split_at_mut(j);
            let prev = left[j - 1].as_limbs();
            let next = &mut right[0];
            let len = prev.len().max(next.as_limbs().len());
            // next ← (k+OFFSET) next + k prev. For k < row.len(), a
            // Vec<Nat> fits in the address space only if 2k+2 fits
            // in u64. Hence the carry is at most 2k+1.
            next.write_limbs(len + 1, |limbs| {
                let mut carry = 0;
                for (v, &u) in limbs.iter_mut().zip(prev) {
                    let sum = (*v as u128) * u128::from(k + OFFSET)
                        + u128::from(u) * u128::from(k)
                        + carry;
                    *v = sum as u64;
                    carry = sum >> 64;
                }
                for v in &mut limbs[prev.len()..len] {
                    let sum = (*v as u128) * u128::from(k + OFFSET) + carry;
                    *v = sum as u64;
                    carry = sum >> 64;
                }
                limbs[len] = carry as u64;
            });
        }
    }
    row
}

// B_{2k}/(2k) = (−1)^(k+1) T_k / (4^k (4^k−1)).
fn coefficient(k: u64, t: Nat) -> Rational {
    let d = Int::ONE.mul_2k(2 * k).sub_u64(1).mul_2k(2 * k);
    let num = Int::from(t);
    Rational::new(if k % 2 == 1 { num } else { num.neg() }, d)
}

pub(crate) fn bernoulli_coefficients(n: u64) -> impl Iterator<Item = Rational> {
    tangent_numbers(n)
        .into_iter()
        .enumerate()
        .map(|(i, t)| coefficient(i as u64 + 1, t))
}

const MAX_DEGREE: u64 = 2048;

fn degree(m: u64, bits: u32) -> Result<()> {
    if m > MAX_DEGREE || m * u64::from(bits) > 262_144 {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

// binomial(n,k) q^k for the odd k, advancing the weight by two steps
// with a single exact division by (k+1)(k+2).
fn odd_weights(n: u64, q: &Int) -> impl Iterator<Item = (u64, Int)> {
    let mut weight = q.mul_u64(n);
    let square = q.square();
    let word = square.to_u64().filter(|&s| s <= u64::MAX / (n + 1).pow(2));
    (1..=n).step_by(2).map(move |k| {
        let next = if k + 2 <= n {
            let factor = (n - k) * (n - k - 1);
            let product = match word {
                Some(s) => weight.mul_u64(factor * s),
                None => weight.mul(&square).mul_u64(factor),
            };
            product.div_exact(&Int::from_u64((k + 1) * (k + 2)))
        } else {
            Int::ZERO
        };
        (k, core::mem::replace(&mut weight, next))
    })
}

// Clear a single denominator d in −q^(m−1) B_m(a/q)/m. The powers
// of a are m, m−1, m−2, m−4, ... because all odd B_j after B_1 vanish.
// A character sum evaluates this same polynomial over many residues.
pub(crate) struct HurwitzPolynomial {
    pub(crate) denominator: Int,
    coefficients: Vec<Int>,
    degree: u64,
}

impl HurwitzPolynomial {
    pub(crate) fn new(m: u64, q: &Int) -> Self {
        debug_assert!((1..=MAX_DEGREE).contains(&m));
        debug_assert!(q.is_positive());
        let bernoulli: Vec<_> = bernoulli_coefficients(m / 2).collect();
        let mq = q.mul_u64(m);
        let d = bernoulli
            .iter()
            .fold(mq.lcm(&Int::from(2)), |d, b| d.lcm(b.denominator()));
        let mut c = Vec::with_capacity(bernoulli.len() + 2);
        c.push(-d.div_exact(&mq));
        c.push(d.div_2k_trunc(1));

        // Multiply B_k/k by binomial(m−1,k−1) q^(k−1).
        for ((_, weight), b) in odd_weights(m - 1, q).zip(bernoulli) {
            let scale = d.div_exact(b.denominator());
            c.push(-weight.mul(b.numerator()).mul(&scale));
        }
        Self {
            denominator: d,
            coefficients: c,
            degree: m,
        }
    }

    pub(crate) fn at_word(&self, a: u32) -> Int {
        let a = u64::from(a);
        let c = &self.coefficients;
        let mut v = c[0].mul_u64(a);
        v += &c[1];
        if self.degree > 1 {
            v.mul_assign_u64(a);
            v += &c[2];
            for x in &c[3..] {
                v.mul_assign_u64(a * a);
                v += x;
            }
            if self.degree % 2 == 1 {
                v.mul_assign_u64(a);
            }
        }
        v
    }

    fn at(&self, a: &Int) -> Int {
        if let Some(x) = a.to_u64().and_then(|v| u32::try_from(v).ok()) {
            return self.at_word(x);
        }
        let c = &self.coefficients;
        let mut v = c[0].mul(a).add(&c[1]);
        if self.degree > 1 {
            v = v.mul(a).add(&c[2]);
            if self.degree >= 4 {
                let square = a.square();
                for x in &c[3..] {
                    v = v.mul(&square).add(x);
                }
            }
            if self.degree % 2 == 1 {
                v = v.mul(a);
            }
        }
        v
    }
}

impl Rational {
    /// Bernoulli number Bₙ with B₁ = −1/2, for n ≤ 2048.
    /// Larger indices give [`Error::ResourceLimit`].
    ///
    /// ```
    /// use puremp::Rational;
    /// assert_eq!(Rational::bernoulli(12)?.to_string(), "-691/2730");
    /// # Ok::<(), puremp::Error>(())
    /// ```
    #[doc = include_str!("../../docs/bernoulli.md")]
    pub fn bernoulli(n: u64) -> Result<Self> {
        degree(n, 1)?;
        Ok(match n {
            0 => Self::ONE,
            1 => Self::new(-Int::ONE, Int::from(2)),
            _ if n % 2 == 1 => Self::ZERO,
            _ if n >= isolated::CROSSOVER => isolated::bernoulli(n),
            _ => {
                let t = tangent_numbers(n / 2).pop().unwrap();
                let c = coefficient(n / 2, t);
                Self::new(c.num.mul_u64(n), c.den)
            }
        })
    }

    /// All Bernoulli numbers B₀ through Bₙ inclusive. The convention
    /// and index limit are the same as [`Self::bernoulli`].
    pub fn bernoulli_numbers(n: u64) -> Result<Vec<Self>> {
        degree(n, 1)?;
        let mut values = alloc::vec![Self::ZERO;n as usize+1];
        values[0] = Self::ONE;
        if n > 0 {
            values[1] = Self::bernoulli(1)?;
        }
        for (k, c) in (2..=n).step_by(2).zip(bernoulli_coefficients(n / 2)) {
            values[k as usize] = Self::new(c.num.mul_u64(k), c.den);
        }
        Ok(values)
    }

    // Return −B_m(x)/m, with any rational x including zero and negatives.
    fn scaled_bernoulli(&self, m: u64) -> Result<Self> {
        degree(m, self.num.bit_len().max(self.den.bit_len()))?;
        if self.num.is_one() && self.den.to_u64() == Some(2) {
            // ζ(1−m,1/2) = (2^(1−m)−1) ζ(1−m).
            let factor = Self::power_of_two(1 - m as i32).sub(&Self::ONE);
            return Ok(factor.mul(&Self::riemann_zeta_at_nonpositive(m - 1)?));
        }
        let p = HurwitzPolynomial::new(m, &self.den);
        Ok(Self::new(
            p.at(&self.num),
            p.denominator.mul(&self.den.pow(m - 1)),
        ))
    }

    /// Exact Bernoulli polynomial Bₙ(x) at x = `self`, with
    /// B₁(x) = x−1/2. The degree is at most 2048 and its product with
    /// the larger input component bit length is at most 262,144.
    /// Exceeding either bound gives [`Error::ResourceLimit`].
    pub fn bernoulli_polynomial(&self, n: u64) -> Result<Self> {
        if n == 0 {
            return Ok(Self::ONE);
        }
        if self.is_zero() || (self.is_one() && n > 1) {
            return Self::bernoulli(n);
        }
        let c = self.scaled_bernoulli(n)?;
        Ok(Self::new(-c.num.mul_u64(n), c.den))
    }

    /// Exact Euler polynomial Eₙ(x), characterized by
    /// Eₙ(x+1) + Eₙ(x) = 2xⁿ. The [`Self::bernoulli_polynomial`]
    /// limits apply at degree n+1 with one extra input bit.
    pub fn euler_polynomial(&self, n: u64) -> Result<Self> {
        let m = n.checked_add(1).ok_or(Error::ResourceLimit)?;
        degree(
            m,
            self.num.bit_len().max(self.den.bit_len()).saturating_add(1),
        )?;
        if n == 0 {
            return Ok(Self::ONE);
        }
        if self.num.is_one() && self.den.to_u64() == Some(2) {
            return Ok(Self::from_binary(Int::euler_number(n)?, -(n as i64)));
        }
        if self.is_zero() || self.is_one() {
            // E_n(0) = −E_n(1) = 2 (2^m−1) ζ(1−m) for n>0.
            let z = Self::riemann_zeta_at_nonpositive(n)?;
            let factor = Int::ONE.mul_2k(m).sub_u64(1).mul_2k(1);
            let num = z.num.mul(&factor);
            return Ok(Self::new(if self.is_zero() { num } else { -num }, z.den));
        }
        // E_n(x) = 2^m (B_m((x+1)/2) − B_m(x/2)) / m.
        let q = self.den.mul_2k(1);
        let p = HurwitzPolynomial::new(m, &q);
        let numerator = p.at(&self.num).sub(&p.at(&self.num.add(&self.den)));
        Ok(Self::new(numerator.mul_2k(m), p.denominator.mul(&q.pow(n))))
    }

    /// Exact ζ(−n,x) = −B_{n+1}(x)/(n+1) for positive rational x.
    /// A nonpositive offset gives [`Error::Domain`]. The
    /// [`Self::bernoulli_polynomial`] limits apply to degree n+1.
    ///
    /// ```
    /// use puremp::Rational;
    /// let a: Rational = "1/3".parse()?;
    /// assert_eq!(a.hurwitz_zeta_at_nonpositive(1)?.to_string(), "1/36");
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn hurwitz_zeta_at_nonpositive(&self, n: u64) -> Result<Self> {
        if !self.is_positive() {
            return Err(Error::Domain);
        }
        if self == &Self::ONE {
            return Self::riemann_zeta_at_nonpositive(n);
        }
        self.scaled_bernoulli(n.checked_add(1).ok_or(Error::ResourceLimit)?)
    }

    /// Exact Riemann ζ(−n), including ζ(0) = −1/2. For n ≥ 2048
    /// returns [`Error::ResourceLimit`].
    pub fn riemann_zeta_at_nonpositive(n: u64) -> Result<Self> {
        if n == 0 {
            return Self::bernoulli(1);
        }
        let m = n.checked_add(1).ok_or(Error::ResourceLimit)?;
        degree(m, 1)?;
        if m % 2 == 1 {
            return Ok(Self::ZERO);
        }
        if m >= isolated::CROSSOVER {
            let b = isolated::bernoulli(m);
            return Ok(Self::new(-b.num, b.den.mul_u64(m)));
        }
        Ok(coefficient(m / 2, tangent_numbers(m / 2).pop().unwrap()).neg())
    }
}

impl Int {
    /// Signed Euler number Eₙ = 2ⁿ Eₙ(1/2), starting 1, 0, −1, 0, 5.
    /// The index must be less than 2048. Requires the `rational` feature.
    pub fn euler_number(n: u64) -> Result<Self> {
        if n >= MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        if n % 2 == 1 {
            return Ok(Self::ZERO);
        }
        if n >= isolated::CROSSOVER {
            return Ok(isolated::euler(n));
        }
        let v = Self::from(derivative_row::<1>(n / 2 + 1).pop().unwrap());
        Ok(if n % 4 == 0 { v } else { -v })
    }

    /// Sum 1ᵏ + 2ᵏ + … + Nᵏ for N = `self`, without iterating up to N.
    /// Negative N gives [`Error::Domain`]. The [`Rational::bernoulli_polynomial`]
    /// limits apply to degree k+1 and argument N+1. Requires `rational`.
    pub fn power_sum(&self, k: u64) -> Result<Self> {
        if self.is_negative() {
            return Err(Error::Domain);
        }
        let m = k.checked_add(1).ok_or(Error::ResourceLimit)?;
        let end = self.add_u64(1);
        degree(m, end.bit_len())?;
        let p = HurwitzPolynomial::new(m, &Self::ONE);
        Ok(p.at_word(1).sub(&p.at(&end)).div_exact(&p.denominator))
    }
}
