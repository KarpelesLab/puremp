//! Evaluate classical polynomial families at exact binary inputs by
//! integer recurrences. A single final rounding resolves even exact ties.
use super::*;
use crate::Rational;
use Family::*;

#[derive(Clone, Copy)]
enum Family {
    Legendre,
    Laguerre,
    Hermite,
    First,
    Second,
}

fn evaluate(family: Family, x: &Float, n: u32, p: u64, mode: RoundingMode) -> Result<Float> {
    work(p, &[], x)?;
    if n == 0 {
        return Ok(num(1, p));
    }
    if n > 4096 {
        return Err(Error::ResourceLimit);
    }
    let x = x.to_rational().ok_or(Error::Domain)?;
    let mut e = u64::from(x.denominator().bit_len() - 1);
    let mut u = x.numerator().clone();
    // For Legendre use D = 2·den(x). Every coefficient of P_n has
    // denominator dividing 2^n, so D^n P_n(u/D) is integral.
    if matches!(family, Legendre) {
        e += 1;
        u = u.mul_u64(2);
    }
    if u64::from(n) * (e.max(u64::from(u.bit_len())) + 20) > 1 << 22 {
        return Err(Error::ResourceLimit);
    }
    let d = Int::ONE.mul_2k(e);
    let mut prev = Int::ONE;
    let mut value = match family {
        Legendre | First => u.clone(),
        Laguerre => d.sub(&u),
        Hermite | Second => u.mul_u64(2),
    };
    let n = u64::from(n);
    // Store D^k times each polynomial. Laguerre gets a further k! so
    // this recurrence needs no intermediate rational arithmetic.
    for k in 1..n {
        let last = prev.mul_2k(2 * e);
        let next = match family {
            Legendre => u
                .mul(&value)
                .mul_u64(2 * k + 1)
                .sub(&last.mul_u64(k))
                .div_exact(&Int::from(k + 1)),
            Laguerre => d
                .mul_u64(2 * k + 1)
                .sub(&u)
                .mul(&value)
                .sub(&last.mul_u64(k * k)),
            Hermite => u.mul(&value).mul_u64(2).sub(&last.mul_u64(2 * k)),
            First | Second => u.mul(&value).mul_u64(2).sub(&last),
        };
        prev = value;
        value = next;
    }
    if matches!(family, Laguerre) {
        let den = Int::factorial(n).mul_2k(e * n);
        Ok(Float::from_rational(&Rational::new(value, den), p, mode))
    } else {
        Float::checked_from_int_exp(&value, -((e * n) as i64), p, mode)
    }
}

impl Float {
    /// Correctly rounded Legendre polynomial Pₙ(x), normalized by Pₙ(1)=1.
    /// The classical polynomial methods use exact integer recurrences.
    /// Degree above 4096 or a recurrence size estimate above 2²² bits
    /// gives [`Error::ResourceLimit`]. See [`crate::special`] for other limits.
    pub fn checked_legendre(&self, n: u32, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(Legendre, self, n, p, mode)
    }
    /// Ordinary Laguerre polynomial Lₙ(x), with Lₙ(0)=1.
    /// See [`Self::checked_legendre`] for rounding and limits.
    pub fn checked_laguerre(&self, n: u32, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(Laguerre, self, n, p, mode)
    }
    /// Physicists' Hermite polynomial Hₙ(x), with H₁(x)=2x.
    /// See [`Self::checked_legendre`] for rounding and limits.
    pub fn checked_hermite(&self, n: u32, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(Hermite, self, n, p, mode)
    }
    /// First-kind Chebyshev polynomial Tₙ(x), with T₁(x)=x.
    /// See [`Self::checked_legendre`] for rounding and limits.
    pub fn checked_chebyshev_t(&self, n: u32, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(First, self, n, p, mode)
    }
    /// Second-kind Chebyshev polynomial Uₙ(x), with U₁(x)=2x.
    /// See [`Self::checked_legendre`] for rounding and limits.
    pub fn checked_chebyshev_u(&self, n: u32, p: u64, mode: RoundingMode) -> Result<Float> {
        evaluate(Second, self, n, p, mode)
    }
}
