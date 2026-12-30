//! Exact coefficients in ascending powers of X.

use super::{
    Error, Int, Rational, Result, bernoulli_coefficients, degree, odd_weights, tangent_numbers,
};
use crate::Poly;

impl Poly<Rational> {
    /// Bernoulli polynomial Bₙ(X) with B₁(X) = X − 1/2.
    /// Returns [`Error::ResourceLimit`] for degrees above 2048.
    ///
    /// ```
    /// use puremp::{Poly, Rational};
    /// let b = Poly::<Rational>::bernoulli(2)?;
    /// assert_eq!(b.coeffs(), &["1/6".parse()?, Rational::MINUS_ONE, Rational::ONE]);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn bernoulli(n: u64) -> Result<Self> {
        degree(n, 1)?;
        if n == 0 {
            return Ok(Self::constant(Rational::ONE));
        }
        let mut c = alloc::vec![Rational::ZERO; n as usize + 1];
        c[n as usize] = Rational::ONE;
        c[n as usize - 1] = Rational::from_binary(-Int::from(n), -1);
        // binomial(n,k+1) B_{k+1} = n binomial(n-1,k) B_{k+1}/(k+1).
        for ((k, weight), b) in odd_weights(n - 1, &Int::ONE).zip(bernoulli_coefficients(n / 2)) {
            c[(n - k - 1) as usize] = Rational::new(weight.mul_u64(n).mul(&b.num), b.den);
        }
        Ok(Self::new(c))
    }

    /// Euler polynomial Eₙ(X) satisfying Eₙ(X+1) + Eₙ(X) = 2Xⁿ.
    /// Returns [`Error::ResourceLimit`] for degrees above 2047.
    ///
    /// ```
    /// use puremp::{Poly, Rational};
    /// let e = Poly::<Rational>::euler(3)?;
    /// assert_eq!(e.coeffs(), &["1/4".parse()?, Rational::ZERO, "-3/2".parse()?, Rational::ONE]);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn euler(n: u64) -> Result<Self> {
        let m = n.checked_add(1).ok_or(Error::ResourceLimit)?;
        degree(m, 1)?;
        let mut c = alloc::vec![Rational::ZERO; n as usize + 1];
        c[n as usize] = Rational::ONE;
        // E_k(0) vanishes for positive even k. For k=2j−1 it is
        // (−1)^j T_j / 2^k, so only a binary shift needs reducing.
        for ((k, weight), t) in odd_weights(n, &Int::ONE).zip(tangent_numbers(m / 2)) {
            let v = weight.mul(&Int::from(t));
            let num = if k % 4 == 1 { -v } else { v };
            c[(n - k) as usize] = Rational::from_binary(num, -(k as i64));
        }
        Ok(Self::new(c))
    }
}
