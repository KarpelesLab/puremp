//! Unramified operations on the reciprocal roots of a local denominator.

use super::{EulerFactor, MAX_DEGREE, MAX_LIMBS, MAX_ORDER, charge, newton, product};
use crate::{Error, Int, Limits, Result};
use alloc::{vec, vec::Vec};

impl EulerFactor {
    /// Recover an integral Euler factor from `[d, s₁, …, s_d]`, where sⱼ
    /// is the j-th power sum of the d nonzero parameters. This inverts
    /// `f.power_sums(f.degree())`. Inconsistent degrees and nonintegral
    /// Newton coefficients give [`Error::Domain`].
    pub fn from_power_sums(sums: &[Int]) -> Result<Self> {
        let degree = sums.len().checked_sub(1).ok_or(Error::Domain)?;
        if degree > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        if sums[0] != Int::from(degree) {
            return Err(Error::Domain);
        }
        let mut remaining = MAX_LIMBS;
        for s in sums {
            charge(&mut remaining, s)?;
        }
        let f = Self::new(newton(sums, degree, 1, false)?)?;
        if f.degree() != degree {
            return Err(Error::Domain);
        }
        Ok(f)
    }

    /// Replace X by aX, multiplying each parameter by a.
    pub fn scale_parameters(&self, a: &Int) -> Result<Self> {
        if a.is_zero() {
            return Self::new(vec![Int::ONE]);
        }
        if self.degree() == 0 || *a == Int::ONE {
            return Ok(self.clone());
        }
        let mut c = Vec::with_capacity(self.degree() + 1);
        c.push(Int::ONE);
        let mut remaining = MAX_LIMBS - 1;
        let mut power = Int::ONE;
        let mut previous = 0;
        for (j, x) in self.polynomial.coeffs().iter().enumerate().skip(1) {
            if x.is_zero() {
                c.push(Int::ZERO);
                continue;
            }
            let limits = Limits::new(0, remaining as u64 * 64, 0);
            let gap = j - previous;
            power = if gap == 1 {
                limits.mul(&power, a)?
            } else {
                limits.mul(&power, &limits.pow(a, gap as u64)?)?
            };
            previous = j;
            let y = limits.mul(x, &power)?;
            charge(&mut remaining, &y)?;
            c.push(y);
        }
        Self::new(c)
    }

    /// Substitute X^f for X. At residue degree f, this writes a local
    /// factor in the variable for the underlying rational prime.
    /// Zero is not a valid residue degree.
    pub fn substitute_power(&self, f: usize) -> Result<Self> {
        if f == 0 {
            return Err(Error::Domain);
        }
        if self.degree() > MAX_DEGREE / f {
            return Err(Error::ResourceLimit);
        }
        let mut c = vec![Int::ZERO; self.degree() * f + 1];
        for (dst, x) in c.iter_mut().step_by(f).zip(self.polynomial.coeffs()) {
            *dst = x.clone();
        }
        Self::new(c)
    }

    /// Unramified local base change of positive residue degree f.
    /// Replace each parameter α by α^f, retaining multiplicities.
    /// Ramified primes can require additional data.
    pub fn base_change(&self, f: usize) -> Result<Self> {
        if f == 0 {
            return Err(Error::Domain);
        }
        let d = self.degree();
        if d == 0 || f == 1 {
            return Ok(self.clone());
        }
        if d == 1 {
            return self.symmetric_power(f);
        }
        if f > MAX_ORDER / d {
            return Err(Error::ResourceLimit);
        }
        let mut f = f;
        let mut square = None;
        while f.is_multiple_of(2) {
            square = Some(square.as_ref().unwrap_or(self).square_parameters()?);
            f /= 2;
        }
        if f == 1 {
            return Ok(square.unwrap());
        }
        let sums = square.as_ref().unwrap_or(self).power_sums(d * f)?;
        Self::new(newton(&sums, d, f, false)?)
    }

    fn square_parameters(&self) -> Result<Self> {
        // For P(X)=E(X²)+X O(X²), the polynomial for the squared
        // parameters satisfies Q(X²)=P(X)P(−X)=E(X²)²−X²O(X²)².
        let c = self.polynomial.coeffs();
        let even: Vec<_> = c.iter().step_by(2).cloned().collect();
        let odd: Vec<_> = c.iter().skip(1).step_by(2).cloned().collect();
        let mut out = product(&even, &even)?;
        out.resize(c.len(), Int::ZERO);
        for (z, y) in out[1..].iter_mut().zip(product(&odd, &odd)?) {
            *z -= y;
        }
        Self::new(out)
    }
}
