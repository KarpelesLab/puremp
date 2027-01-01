//! Simultaneous continuation and differentiation by residue class.
use super::super::{
    B, C, Error, Float, Int, Nearest, Pair, Progressions, Rational, Result, RoundingMode, add, mul,
    work, zero,
};
use super::{DirichletCharacter, PeriodicDirichletSeries, Q, divide, primes};
use crate::complex::certified::{finish, rounded};

#[derive(Copy, Clone, PartialEq)]
enum Request {
    Value,
    Slope,
    Both,
}

fn bounds(q: &Rational, w: u64) -> Result<B> {
    B::at(|mode| Ok(Float::from_rational(q, w, mode)))
}

fn weight(a: &Q, z: &Pair, w: u64) -> Result<Pair> {
    if a.im.is_zero() {
        if a.re.is_one() {
            return Ok(z.clone());
        }
        if a.re.is_minus_one() {
            return Ok((z.0.neg(), z.1.neg()));
        }
        let r = bounds(&a.re, w)?;
        return Ok((z.0.mul(&r)?, z.1.mul(&r)?));
    }
    if a.re.is_zero() {
        let i = bounds(&a.im, w)?;
        return Ok((z.1.mul(&i)?.neg(), z.0.mul(&i)?));
    }
    mul(z, &(bounds(&a.re, w)?, bounds(&a.im, w)?))
}

// A principal period needs a single zeta sum. Near one the
// correction from each deleted factor must enter before restoring
// the pole. Away from one use the ordinary product rule.
fn principal_sum(q: usize, s: &C, w: u64, slope: bool) -> Result<(Pair, Pair, bool)> {
    use super::super::{
        derivative::{log_integer, product},
        omitted_factor,
    };
    let mut plan = Progressions::periodic(s, 1, 1, w, slope)?;
    let factors = primes(q);
    if plan.near_pole() {
        // |δ|₁ ≤ 1/32 and log p < 12, so exprel is in range.
        let (v, d, _) = plan.principal_regular(&factors)?;
        return Ok((v, d.unwrap_or_else(|| zero(w)), true));
    }
    let (v, d) = plan.periodic_sum(1, false)?;
    let mut pair = (v, d.unwrap_or_else(|| zero(w)));
    for prime in factors {
        let (factor, t) = omitted_factor(s, prime, 0, 1, w)?;
        if slope {
            let log = log_integer(prime, w)?;
            pair = product(pair, (factor, (t.0.mul(&log)?, t.1.mul(&log)?)))?;
        } else {
            pair.0 = mul(&pair.0, &factor)?;
        }
    }
    Ok((pair.0, pair.1, false))
}

// Return R/(s−1) or −R/(s−1)² exactly. The rational arithmetic
// detects exact component cancellations on diagonals even if neither
// the residue nor the reciprocal is representable on its own.
fn pole(residue: &Q, s: &C, slope: bool) -> Result<Q> {
    let d = Q::new(
        s.re.to_rational()
            .ok_or(Error::ResourceLimit)?
            .sub(&Rational::ONE),
        s.im.to_rational().ok_or(Error::ResourceLimit)?,
    );
    let lead = residue.div(&d);
    Ok(if slope { lead.div(&d).neg() } else { lead })
}

fn correct_pole(
    sum: Pair,
    residue: &Q,
    s: &C,
    derivative: bool,
    regular: bool,
    w: u64,
) -> Result<Pair> {
    let mut lead = pole(residue, s, derivative)?;
    if regular {
        lead = lead.neg();
    }
    Ok((
        finish(&bounds(&lead.re, w)?, &sum.0)?,
        finish(&bounds(&lead.im, w)?, &sum.1)?,
    ))
}

impl PeriodicDirichletSeries {
    fn exact_value(&self, s: &C, regular: bool, p: u64, mode: RoundingMode) -> Result<Option<C>> {
        if !s.im.is_zero() || s.re > Float::zero(1) {
            return Ok(None);
        }
        let n = s.re.abs().trunc().unwrap();
        if s.re.abs() != Float::from_int(&n, 10, Nearest) {
            return Ok(None);
        }
        let n = n.to_u64().unwrap();
        let mut v = self.value_at_nonpositive(n)?;
        if regular {
            v = v.add(&divide(self.residue.clone(), Int::from(n + 1)));
        }
        Ok(Some(C::new(
            Float::from_rational(&v.re, p, mode),
            Float::from_rational(&v.im, p, mode),
        )))
    }

    fn evaluate(
        &self,
        s: &C,
        p: u64,
        mode: RoundingMode,
        regular: bool,
        request: Request,
    ) -> Result<(C, C)> {
        let base = work(s, p)?;
        if !regular
            && !self.residue.is_zero()
            && s.im.is_zero()
            && s.re == Float::from_f64(1., 1, Nearest)
        {
            return Err(Error::Domain);
        }
        // An unrequested component never needs summation or refinement.
        let blank = || C::new(Float::zero(p), Float::zero(p));
        if regular && self.principal && s.im.is_zero() && s.re == Float::from_f64(1., 1, Nearest) {
            let n = usize::from(request != Request::Value);
            let mut row = super::super::laurent::principal(self.period(), n, p, mode)?;
            let slope = if n == 1 {
                C::new(row.pop().unwrap(), Float::zero(p))
            } else {
                blank()
            };
            return Ok((C::new(row.pop().unwrap(), Float::zero(p)), slope));
        }
        let mut value = if request == Request::Slope || self.active.is_empty() {
            Some(blank())
        } else {
            self.exact_value(s, regular, p, mode)?
        };
        let mut slope = (request == Request::Value || self.active.is_empty()).then(blank);
        let real = s.im.is_zero() && self.is_real();
        let imaginary = s.im.is_zero()
            && self
                .active
                .iter()
                .all(|&a| self.coefficients[a - 1].re.is_zero());
        let mut known = [[None, None], [None, None]];
        for extra in [0, 64, 256, 1024, 4096] {
            if value.is_some() && slope.is_some() {
                break;
            }
            // Try exact divisor inversion only if the ordinary
            // enclosure failed to decide a component at an integer.
            if extra == 64 && s.im.is_zero() {
                let k = s.re.trunc().unwrap();
                if s.re == Float::from_int(&k, 10, Nearest) {
                    known = self.exact_zeros(k.to_i64().unwrap(), regular, p, mode);
                    for (row, target) in known.iter().zip([&mut value, &mut slope]) {
                        if target.is_none()
                            && let [Some(re), Some(im)] = row
                        {
                            *target = Some(C::new(re.clone(), im.clone()));
                        }
                    }
                    if value.is_some() && slope.is_some() {
                        break;
                    }
                }
            }
            let w = base + extra;
            let (total, derivative, near) = if self.principal {
                principal_sum(self.period(), s, w, slope.is_none())?
            } else {
                let mut plan = Progressions::periodic(
                    s,
                    self.period(),
                    self.active.len(),
                    w,
                    slope.is_none(),
                )?;
                let near = plan.near_pole();
                let mut total = zero(w);
                let mut derivative = zero(w);
                for &a in &self.active {
                    let coefficient = &self.coefficients[a - 1];
                    let (v, d) = plan.periodic_sum(a, near)?;
                    if value.is_none() {
                        total = add(&total, &weight(coefficient, &v, w)?);
                    }
                    if let Some(d) = d {
                        derivative = add(&derivative, &weight(coefficient, &d, w)?);
                    }
                }
                (total, derivative, near)
            };
            let complete = |mut sum: Pair, derivative: bool| -> Result<Option<C>> {
                // Near one every class uses its analytic part. Farther
                // away the ordinary integral avoids introducing a large
                // artificial term which the sum would have to cancel.
                if near != regular && !self.residue.is_zero() {
                    sum = correct_pole(sum, &self.residue, s, derivative, regular, w)?;
                }
                if real {
                    sum.1 = B::integer(0, w);
                }
                if imaginary {
                    sum.0 = B::integer(0, w);
                }
                let row = &known[usize::from(derivative)];
                if let Some(x) = &row[0] {
                    sum.0 = B::point(x);
                }
                if let Some(y) = &row[1] {
                    sum.1 = B::point(y);
                }
                rounded(sum, p, mode)
            };
            if value.is_none() {
                value = complete(total, false)?;
            }
            if slope.is_none() {
                slope = complete(derivative, true)?;
            }
        }
        value.zip(slope).ok_or(Error::ResourceLimit)
    }

    /// Componentwise correctly rounded F(s). The only possible pole
    /// is at 1 when the [`Self::residue`] is nonzero.
    pub fn checked_complex_value(&self, s: &C, p: u64, m: RoundingMode) -> Result<C> {
        Ok(self.evaluate(s, p, m, false, Request::Value)?.0)
    }

    /// Componentwise correctly rounded first derivative F′(s).
    pub fn checked_complex_derivative(&self, s: &C, p: u64, m: RoundingMode) -> Result<C> {
        Ok(self.evaluate(s, p, m, false, Request::Slope)?.1)
    }

    /// Evaluate F(s) and F′(s) together. Both results round independently.
    pub fn checked_complex_value_and_derivative(
        &self,
        s: &C,
        p: u64,
        m: RoundingMode,
    ) -> Result<(C, C)> {
        self.evaluate(s, p, m, false, Request::Both)
    }

    /// Componentwise correctly rounded F(s) − R/(s−1), where R is the
    /// residue. At s=1 returns the finite part.
    pub fn checked_complex_regularized(&self, s: &C, p: u64, m: RoundingMode) -> Result<C> {
        Ok(self.evaluate(s, p, m, true, Request::Value)?.0)
    }

    /// Componentwise correctly rounded derivative of F(s) − R/(s−1),
    /// including the analytic value at 1.
    pub fn checked_complex_regularized_derivative(
        &self,
        s: &C,
        p: u64,
        m: RoundingMode,
    ) -> Result<C> {
        Ok(self.evaluate(s, p, m, true, Request::Slope)?.1)
    }

    /// Evaluate the regularized value and derivative in the same pass.
    pub fn checked_complex_regularized_and_derivative(
        &self,
        s: &C,
        p: u64,
        m: RoundingMode,
    ) -> Result<(C, C)> {
        self.evaluate(s, p, m, true, Request::Both)
    }

    fn axis(&self, s: &Float) -> Result<C> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        Ok(C::new(s.clone(), Float::zero(1)))
    }

    /// Correctly rounded F(s) for real coefficients and argument.
    /// Nonreal coefficients give [`Error::Domain`].
    pub fn checked_value(&self, s: &Float, p: u64, m: RoundingMode) -> Result<Float> {
        Ok(self.checked_complex_value(&self.axis(s)?, p, m)?.re)
    }

    /// Correctly rounded F′(s) for real coefficients and argument.
    /// Nonreal coefficients give [`Error::Domain`].
    pub fn checked_derivative(&self, s: &Float, p: u64, m: RoundingMode) -> Result<Float> {
        Ok(self.checked_complex_derivative(&self.axis(s)?, p, m)?.re)
    }

    /// Correctly rounded F(s) − R/(s−1) for real coefficients and
    /// argument. Nonreal coefficients give [`Error::Domain`].
    pub fn checked_regularized(&self, s: &Float, p: u64, m: RoundingMode) -> Result<Float> {
        Ok(self.checked_complex_regularized(&self.axis(s)?, p, m)?.re)
    }

    /// Correctly rounded derivative of the regularized function for
    /// real coefficients and argument. Nonreal coefficients give [`Error::Domain`].
    pub fn checked_regularized_derivative(
        &self,
        s: &Float,
        p: u64,
        m: RoundingMode,
    ) -> Result<Float> {
        Ok(self
            .checked_complex_regularized_derivative(&self.axis(s)?, p, m)?
            .re)
    }
}

impl PeriodicDirichletSeries {
    /// Coefficients of F(1+z) − R/z in ascending powers through zⁿ.
    /// The exact [residue](Self::residue) is separate. Each component
    /// rounds independently. Orders through 256 are supported.
    pub fn checked_complex_laurent(
        &self,
        n: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<alloc::vec::Vec<C>> {
        use super::super::laurent;
        if self.principal {
            return Ok(laurent::principal(self.period(), n, p, m)?
                .into_iter()
                .map(|x| C::new(x, Float::zero(p)))
                .collect());
        }
        let real = self.is_real();
        let imaginary = self.coefficients.iter().all(|z| z.re.is_zero());
        let mut known = None;
        let mut first = true;
        laurent::batch(n, p, m, |w| {
            let weight = |a: &Q| -> Result<Pair> { Ok((bounds(&a.re, w)?, bounds(&a.im, w)?)) };
            let mut row = laurent::periodic(
                self.period(),
                n,
                w,
                weight(self.residue())?,
                self.active.iter().copied(),
                |r| weight(&self.coefficients[r - 1]),
            )?;
            // Exact zeros can defeat the rounding test. Reuse the same
            // divisor identities as the scalar regularized methods.
            if !first && known.is_none() {
                known = Some(self.exact_zeros(1, true, p, m));
            }
            first = false;
            for (j, z) in row.iter_mut().enumerate() {
                if imaginary {
                    z.0 = B::integer(0, w);
                }
                if real {
                    z.1 = B::integer(0, w);
                }
                if let Some(pair) = known.as_ref().and_then(|x| x.get(j)) {
                    if let Some(x) = &pair[0] {
                        z.0 = B::point(x);
                    }
                    if let Some(x) = &pair[1] {
                        z.1 = B::point(x);
                    }
                }
            }
            Ok(row)
        })
    }

    /// Real form of [`Self::checked_complex_laurent`].
    pub fn checked_laurent(
        &self,
        n: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<alloc::vec::Vec<Float>> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        Ok(self
            .checked_complex_laurent(n, p, m)?
            .into_iter()
            .map(|x| x.re)
            .collect())
    }
}

impl DirichletCharacter {
    fn regular_l(&self, s: &C, p: u64, m: RoundingMode, slope: bool) -> Result<C> {
        if !self.is_principal() {
            return if slope {
                self.checked_complex_l_derivative(s, p, m)
            } else {
                self.checked_complex_l(s, p, m)
            };
        }
        let base = work(s, p)?;
        if s.im.is_zero() {
            if s.re == Float::from_f64(1., 1, Nearest) {
                let n = usize::from(slope);
                let row = super::super::laurent::principal(self.modulus(), n, p, m)?;
                return Ok(C::new(row[n].clone(), Float::zero(p)));
            }
            // Exact nonpositive values and derivatives at multiple
            // zeros need exact tests at rounding boundaries.
            if s.re <= Float::zero(1)
                && s.re == Float::from_int(&s.re.trunc().unwrap(), 16, Nearest)
            {
                let series = PeriodicDirichletSeries::from_character(self)?;
                return if slope {
                    series.checked_complex_regularized_derivative(s, p, m)
                } else {
                    series.checked_complex_regularized(s, p, m)
                };
            }
        }
        let residue = Q::from_real(self.l_residue());
        crate::complex::certified::refine(base, p, m, |w| {
            let (v, d, near) = principal_sum(self.modulus(), s, w, slope)?;
            let mut result = if slope { d } else { v };
            if !near {
                result = correct_pole(result, &residue, s, slope, true, w)?;
            }
            if s.im.is_zero() {
                result.1 = B::integer(0, w);
            }
            Ok(result)
        })
    }

    /// L(s,χ) − R/(s−1) with the exact [residue](Self::l_residue)
    /// removed, including the finite value at one.
    pub fn checked_complex_l_regularized(&self, s: &C, p: u64, m: RoundingMode) -> Result<C> {
        self.regular_l(s, p, m, false)
    }

    /// Derivative of [`Self::checked_complex_l_regularized`]. The
    /// double pole cancels before evaluation near one.
    pub fn checked_complex_l_regularized_derivative(
        &self,
        s: &C,
        p: u64,
        m: RoundingMode,
    ) -> Result<C> {
        self.regular_l(s, p, m, true)
    }

    /// Regularized L-value for a real character on the real axis.
    pub fn checked_l_regularized(&self, s: &Float, p: u64, m: RoundingMode) -> Result<Float> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        Ok(self
            .regular_l(&C::new(s.clone(), Float::zero(1)), p, m, false)?
            .re)
    }

    /// Derivative of the regularized real L-function, including at one.
    pub fn checked_l_regularized_derivative(
        &self,
        s: &Float,
        p: u64,
        m: RoundingMode,
    ) -> Result<Float> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        Ok(self
            .regular_l(&C::new(s.clone(), Float::zero(1)), p, m, true)?
            .re)
    }
}
