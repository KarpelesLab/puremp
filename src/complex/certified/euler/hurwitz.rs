//! ζ(s,a) with exact positive real offset a and optional pole removal.
use super::super::special::finish;
use super::{
    B, C, Error, Float, Nearest, Pair, Progressions, Result, RoundingMode, add, mul, refine, scale,
    start,
};
use crate::{Int, Rational};
use RoundingMode::TowardPositive as Up;

// Near zero the real part can differ from ±1/2 by much less than
// one working ulp. The first two coefficients after the constant
// follow from the functional equation at 0 and the Laurent series
// at 1. Adding 1/(1−s) shifts all three coefficients up by one.
pub(super) fn riemann(s: &C, regular: bool, w: u64) -> Result<Pair> {
    if w > 8192 {
        return Err(Error::ResourceLimit);
    }
    let one = B::integer(1, w);
    let radius = s.re.abs().add(&s.im.abs(), w, Up);
    if radius > one.lo.checked_ldexp(-(w.div_ceil(2) as i64) - 8)? {
        return Progressions::new(s, 1, w)?.final_hurwitz(&one, regular);
    }
    let two = B::integer(2, w);
    let pi = B::at(|r| Float::checked_pi(w, r))?;
    let log = B::at(|r| Float::checked_pi(w, r)?.checked_ldexp(1)?.checked_ln(w, r))?;
    let coefficients = Float::stieltjes_bounds(&Rational::ONE, 1, w)?;
    let gamma = &coefficients[0];
    let mut slope = log.neg().div(&two)?;
    let mut quadratic = gamma
        .mul(gamma)?
        .sub(&log.mul(&log)?)
        .div(&two)?
        .add(&coefficients[1])
        .sub(&pi.mul(&pi)?.div(&B::integer(24, w))?)
        .div(&two)?;
    if regular {
        slope = slope.add(&one);
        quadratic = quadratic.add(&one);
    }
    let z = (
        B::point(&s.re.round(w, Nearest)),
        B::point(&s.im.round(w, Nearest)),
    );
    let delta = add(&scale(&z, &slope)?, &scale(&mul(&z, &z)?, &quadratic)?);
    // On |s|=1/2, the first Euler–Maclaurin correction and remainder
    // bound |ζ(s)| by 2 + 1/2 + 1/24 + 1/8 < 3. The same bound holds
    // after removing the pole. Thus |c_n| ≤ 3·2^n. For |s| ≤ 1/4,
    // sum the tail from n=3 using |Im s^n| ≤ n |Im s| |s|^(n−1).
    let square = radius.checked_mul(&radius, w, Up)?;
    let re = square.checked_mul(&radius, w, Up)?.checked_ldexp(6)?;
    let im = square.checked_mul(&s.im.abs(), w, Up)?.checked_ldexp(8)?;
    let half = one.div(&two)?;
    let lead = if regular { half } else { half.neg() };
    Ok((
        finish(&lead, &delta.0.widen(&re))?,
        if s.im.is_zero() {
            z.1
        } else {
            delta.1.widen(&im)
        },
    ))
}

fn offset(a: &Float) -> Result<Rational> {
    if !a.is_finite() || a.is_zero() || a.is_sign_negative() {
        return Err(Error::Domain);
    }
    if a.precision() > 8192 || a.exponent().unwrap().unsigned_abs() > 65536 {
        return Err(Error::ResourceLimit);
    }
    a.to_rational().ok_or(Error::ResourceLimit)
}

fn positive(s: &C, a: &Rational, regular: bool, p: u64, mode: RoundingMode) -> Result<C> {
    evaluate(s, a, regular, false, p, mode)
}

fn evaluate(
    s: &C,
    a: &Rational,
    regular: bool,
    derivative: bool,
    p: u64,
    mode: RoundingMode,
) -> Result<C> {
    let base = start(s, p)?.max(48);
    if !a.is_positive() || (!regular && s.im.is_zero() && s.re == Float::from_f64(1., 1, Nearest)) {
        return Err(Error::Domain);
    }
    if !derivative && !regular && *a == Rational::ONE {
        return s.checked_riemann_zeta(p, mode);
    }
    if base > 8192
        || s.re.abs() > Float::from_f64(256., 1, Nearest)
        || s.im.abs() > crate::complex::certified::zeta_height_limit()
        || [&s.re, &s.im]
            .iter()
            .any(|v| v.exponent().is_some_and(|e| e.unsigned_abs() > 65536))
        || a.numerator().bit_len().max(a.denominator().bit_len()) > 131072
    {
        return Err(Error::ResourceLimit);
    }
    if !derivative && s.im.is_zero() && (s.re.is_zero() || s.re.is_sign_negative()) {
        let i = s.re.trunc().unwrap();
        if s.re == Float::from_int(&i, 16, Nearest) {
            let n = i.abs().to_u64().unwrap();
            let mut y = a.hurwitz_zeta_at_nonpositive(n)?;
            if regular {
                y = y.add(&Rational::new(Int::ONE, Int::from_u64(n + 1)));
            }
            return Ok(C::new(
                Float::from_rational(&y, p, mode),
                s.im.round(p, mode),
            ));
        }
    }
    let mut result = refine(base, p, mode, |w| {
        if !derivative && *a == Rational::ONE {
            return riemann(s, regular, w);
        }
        // At high ordinates a small denominator saves more direct
        // powers than the cost of scaling the integer progression.
        // Limit the shift to keep all but at most seven terms in
        // the factor sieve, which extends through m*q.
        if *a != Rational::ONE
            && s.im.abs() >= Float::from_f64(64., 1, Nearest)
            && let (Some(r), Some(q @ 1..=6)) = (a.numerator().to_u64(), a.denominator().to_u64())
            && r <= 8 * q
        {
            return Progressions::fraction(s, r, q, w, derivative, regular);
        }
        let mut plan = if derivative {
            Progressions::derivative(s, 1, w)?
        } else {
            Progressions::new(s, 1, w)?
        };
        let x = B::at(|r| Ok(Float::from_rational(a, w, r)))?;
        plan.final_hurwitz(&x, regular)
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

// Keep the identical real and complex derivative entry points in sync.
macro_rules! derivative {
    ($name:ident($($arg:ident : $ty:ty)?), $a:expr, $regular:expr, $doc:literal) => {
        impl C {
            #[doc = $doc]
            ///
            /// Each component is correctly rounded. See
            /// [`Self::checked_hurwitz_zeta_rational`] for limits.
            pub fn $name(&self, $($arg: &$ty,)? p:u64,mode:RoundingMode)->Result<Self>{
                evaluate(self,$a,$regular,true,p,mode)
            }
        }
        impl Float {
            #[doc = $doc]
            ///
            /// Correctly rounded. Requires the `complex` feature.
            /// See [`Complex::checked_hurwitz_zeta_rational`](crate::Complex::checked_hurwitz_zeta_rational)
            /// for limits.
            pub fn $name(&self, $($arg: &$ty,)? p:u64,mode:RoundingMode)->Result<Self>{
                Ok(C::new(self.clone(),Float::zero(1)).$name($($arg,)?p,mode)?.re)
            }
        }
    };
}

derivative!(
    checked_zeta_derivative(),
    &Rational::ONE,
    false,
    "First derivative ζ′(s) of Riemann zeta. The pole at s=1 gives [`Error::Domain`]."
);
derivative!(
    checked_zeta_regularized_derivative(),
    &Rational::ONE,
    true,
    "First derivative of ζ(s) − 1/(s−1), equal to −γ₁ at s=1."
);
derivative!(
    checked_hurwitz_zeta_derivative(a: Float),
    &offset(a)?,
    false,
    "Derivative of ζ(s,a) with respect to s, with positive real offset a."
);
derivative!(
    checked_hurwitz_zeta_derivative_rational(a: Rational),
    a,
    false,
    "Derivative of ζ(s,a) with respect to s, with positive exact rational offset a."
);
derivative!(
    checked_hurwitz_zeta_regularized_derivative(a: Float),
    &offset(a)?,
    true,
    "Derivative of ζ(s,a) − 1/(s−1) in s for a > 0, with value −γ₁(a) at s=1."
);
derivative!(
    checked_hurwitz_zeta_regularized_derivative_rational(a: Rational),
    a,
    true,
    "Derivative of ζ(s,a) − 1/(s−1) in s for exact rational a > 0, including s=1."
);

#[cfg(test)]
#[test]
#[ignore = "paired timings for high-ordinate Hurwitz zeta"]
fn hurwitz_progression_timings() {
    use std::{hint::black_box, time::Instant};
    let s = C::new(
        Float::from_f64(0.5, 53, Nearest),
        Float::from_f64(1024., 53, Nearest),
    );
    let p = 96;
    std::println!("offset derivative direct (µs) progression (µs) speedup");
    for (r, q) in [(8, 1), (1, 2), (1, 3), (4, 5), (7, 6)] {
        let a = Rational::new(Int::from(r), Int::from(q));
        for derivative in [false, true] {
            let run = |sieve| {
                if sieve {
                    evaluate(&s, &a, false, derivative, p, Nearest).unwrap()
                } else {
                    refine(start(&s, p).unwrap(), p, Nearest, |w| {
                        let mut plan = if derivative {
                            Progressions::derivative(&s, 1, w)?
                        } else {
                            Progressions::new(&s, 1, w)?
                        };
                        let x = B::at(|m| Ok(Float::from_rational(&a, w, m)))?;
                        plan.final_hurwitz(&x, false)
                    })
                    .unwrap()
                }
            };
            assert_eq!(run(false), run(true));
            let mut times = [
                std::vec::Vec::with_capacity(9),
                std::vec::Vec::with_capacity(9),
            ];
            for i in 0..9 {
                for k in [i % 2, 1 - i % 2] {
                    let start = Instant::now();
                    black_box(run(k == 1));
                    times[k].push(start.elapsed().as_micros());
                }
            }
            let [a, b] = times.map(|mut t| {
                t.sort_unstable();
                t[4] as f64
            });
            std::println!(
                "  {r}/{q}  {derivative:>9} {a:>11.0} {b:>16.0} {:>6.2}x",
                a / b
            );
        }
    }
}
