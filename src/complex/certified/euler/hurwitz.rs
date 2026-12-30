//! ζ(s,a) with exact positive real offset a and optional pole removal.
use super::{
    B, C, Error, Float, Nearest, Progressions, Result, RoundingMode, bernoulli_coefficients,
    refine, start,
};
use crate::{Int, Rational};

fn offset(a: &Float) -> Result<Rational> {
    if !a.is_finite() || a.is_zero() || a.is_sign_negative() {
        return Err(Error::Domain);
    }
    if a.precision() > 8192 || a.exponent().unwrap().unsigned_abs() > 65536 {
        return Err(Error::ResourceLimit);
    }
    a.to_rational().ok_or(Error::ResourceLimit)
}

// ζ(1−m,a) = −B_m(a)/m. The only odd coefficient of the Bernoulli
// polynomial corresponds to B_1. Use Horner steps in a² for the rest.
fn polynomial(m: u64, a: &Rational, regular: bool) -> Result<Rational> {
    let bits = u64::from(a.numerator().bit_len().max(a.denominator().bit_len()));
    if m * bits > 262144 {
        return Err(Error::ResourceLimit);
    }
    let inv = Rational::new(Int::ONE, Int::from_u64(m));
    let mut y = Rational::new(Int::ONE, Int::from(2)).sub(&a.mul(&inv));
    if m >= 2 {
        let square = a.square();
        for (j, c) in bernoulli_coefficients(m / 2).enumerate() {
            let scale = Rational::from(Int::binomial(m - 1, 2 * j as u64 + 1));
            y = y.mul(if j == 0 { a } else { &square }).sub(&c.mul(&scale));
        }
        if m % 2 == 1 {
            y = y.mul(a);
        }
    }
    Ok(if regular { y.add(&inv) } else { y })
}

fn positive(s: &C, a: &Rational, regular: bool, p: u64, mode: RoundingMode) -> Result<C> {
    let base = start(s, p)?.max(48);
    if !a.is_positive() || (!regular && s.im.is_zero() && s.re == Float::from_f64(1., 1, Nearest)) {
        return Err(Error::Domain);
    }
    if !regular && *a == Rational::ONE {
        return s.checked_riemann_zeta(p, mode);
    }
    if base > 8192
        || s.re.abs() > Float::from_f64(256., 1, Nearest)
        || s.im.abs() > Float::from_f64(1024., 1, Nearest)
        || [&s.re, &s.im]
            .iter()
            .any(|v| v.exponent().is_some_and(|e| e.unsigned_abs() > 65536))
        || a.numerator().bit_len().max(a.denominator().bit_len()) > 131072
    {
        return Err(Error::ResourceLimit);
    }
    if s.im.is_zero() && (s.re.is_zero() || s.re.is_sign_negative()) {
        let i = s.re.trunc().unwrap();
        if s.re == Float::from_int(&i, 16, Nearest) {
            let m = 1 + i.abs().to_u64().unwrap();
            let y = polynomial(m, a, regular)?;
            return Ok(C::new(
                Float::from_rational(&y, p, mode),
                s.im.round(p, mode),
            ));
        }
    }
    let mut result = refine(base, p, mode, |w| {
        let mut plan = Progressions::new(s, 1, w)?;
        let x = B::at(|r| Ok(Float::from_rational(a, w, r)))?;
        plan.hurwitz(&x, regular)
    })?;
    if s.im.is_zero() {
        result.im = s.im.round(p, mode);
    }
    Ok(result)
}

impl C {
    /// Componentwise correctly rounded Hurwitz zeta ζ(self,a), with
    /// positive real offset a. The pole at 1 gives [`Error::Domain`].
    /// For real arguments this delegates to [`Float::checked_hurwitz_zeta`].
    /// See [`Self::checked_hurwitz_zeta_rational`] for exact offsets.
    pub fn checked_hurwitz_zeta(&self, a: &Float, p: u64, mode: RoundingMode) -> Result<Self> {
        start(self, p)?;
        if self.im.is_zero() {
            return Ok(C::new(
                self.re.checked_hurwitz_zeta(a, p, mode)?,
                self.im.round(p, mode),
            ));
        }
        positive(self, &offset(a)?, false, p, mode)
    }

    /// Componentwise correctly rounded ζ(self,a) with a positive
    /// exact rational offset. Nonpositive integral exponents use exact
    /// Bernoulli polynomials. Invalid offsets, poles and nonfinite
    /// arguments give [`Error::Domain`].
    #[doc=include_str!("../../../../docs/complex_zeta.md")]
    pub fn checked_hurwitz_zeta_rational(
        &self,
        a: &Rational,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        positive(self, a, false, p, mode)
    }

    /// Componentwise correctly rounded ζ(s,a) − 1/(s−1), including
    /// the finite value −ψ(a) at s=1. Requires a positive real offset.
    /// See [`Self::checked_hurwitz_zeta_rational`] for limits.
    pub fn checked_hurwitz_zeta_regularized(
        &self,
        a: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        positive(self, &offset(a)?, true, p, mode)
    }

    /// Like [`Self::checked_hurwitz_zeta_regularized`] with a positive
    /// exact rational offset a.
    pub fn checked_hurwitz_zeta_regularized_rational(
        &self,
        a: &Rational,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        positive(self, a, true, p, mode)
    }

    /// Componentwise correctly rounded ζ(s) − 1/(s−1), equal to Euler's
    /// constant at s=1. See [`Self::checked_hurwitz_zeta_rational`] for limits.
    pub fn checked_zeta_regularized(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        positive(self, &Rational::ONE, true, p, mode)
    }
}

impl Float {
    /// Correctly rounded ζ(self,a) with a positive exact rational offset.
    /// Requires the `complex` feature. See [`Complex::checked_hurwitz_zeta_rational`](crate::Complex::checked_hurwitz_zeta_rational) for limits.
    pub fn checked_hurwitz_zeta_rational(
        &self,
        a: &Rational,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Ok(positive(&C::new(self.clone(), Float::zero(1)), a, false, p, mode)?.re)
    }

    /// Correctly rounded ζ(s,a) − 1/(s−1) for a positive offset a,
    /// with value −ψ(a) at s=1. Requires the `complex` feature.
    pub fn checked_hurwitz_zeta_regularized(
        &self,
        a: &Float,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        self.checked_hurwitz_zeta_regularized_rational(&offset(a)?, p, mode)
    }

    /// Like [`Self::checked_hurwitz_zeta_regularized`] for an exact
    /// positive rational offset a. Requires the `complex` feature.
    pub fn checked_hurwitz_zeta_regularized_rational(
        &self,
        a: &Rational,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Ok(positive(&C::new(self.clone(), Float::zero(1)), a, true, p, mode)?.re)
    }

    /// Correctly rounded ζ(s) − 1/(s−1), equal to Euler's constant
    /// at s=1. Requires the `complex` feature.
    pub fn checked_zeta_regularized(&self, p: u64, mode: RoundingMode) -> Result<Self> {
        self.checked_hurwitz_zeta_regularized_rational(&Rational::ONE, p, mode)
    }
}
