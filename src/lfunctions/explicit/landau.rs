//! Finite exponential sums and Landau's asymptotic coefficient recovery.
use super::{
    B, Complex, Error, Float, Int, Interval, Result, Up, Vec, ZetaZeroTable, bounds, exp_bounds,
    finish, vec, work,
};

impl ZetaZeroTable {
    fn exponential(&self, x: &B, w: u64) -> Result<(B, B)> {
        let zero = B::integer(0, w);
        let (mut c, mut s) = (zero.clone(), zero.clone());
        for t in &self.ordinates {
            let (re, im) = exp_bounds(&zero, &bounds(t, w).mul(x)?)?;
            c = c.add(&re);
            s = s.add(&im);
        }
        Ok((c, s))
    }

    /// Enclose Σ exp(iγx) over the stored ordinates γ for a real x.
    /// In particular x = 0 gives the number of entries.
    pub fn checked_exponential_sum(&self, x: &Float) -> Result<Complex<Interval>> {
        if !x.is_finite() {
            return Err(Error::Domain);
        }
        let p = self.precision;
        let w = work(p.max(x.precision()))?;
        if x.exponent().is_some_and(|e| e.unsigned_abs() > 65536)
            || x.abs() > B::integer(1 << 30, w).lo
        {
            return Err(Error::ResourceLimit);
        }
        let (c, s) = self.exponential(&B::point(x), w)?;
        Ok(Complex::new(finish(&c, p), finish(&s, p)))
    }

    fn scale(&self, height: &Float, w: u64) -> Result<B> {
        if !height.is_finite()
            || height.is_zero()
            || height.is_sign_negative()
            || self.ordinates.last().is_some_and(|t| t.upper() > height)
        {
            return Err(Error::Domain);
        }
        if height.exponent().is_some_and(|e| e.unsigned_abs() > 65536) {
            return Err(Error::ResourceLimit);
        }
        B::at(|m| Float::checked_pi(w, m)?.checked_ldexp(1))?
            .neg()
            .div(&B::point(height))
    }

    /// Enclose −(2π√m/T) Σ exp(iγ log m), m ≥ 2. The supplied height T
    /// must be positive and at least the last interval's upper endpoint.
    /// The real part estimates Λ(m) when the ordinates sample the positive
    /// zeros through T. The enclosure covers **only the finite expression**.
    /// It gives no bound on the error of the asymptotic estimate.
    pub fn checked_landau_sum(&self, m: u64, height: &Float) -> Result<Complex<Interval>> {
        if m < 2 {
            return Err(Error::Domain);
        }
        let p = self.precision;
        let w = work(p.max(height.precision()))?;
        let n = B::integer(m, w);
        let scale = self
            .scale(height, w)?
            .mul(&B::at(|r| n.lo.checked_sqrt(w, r))?)?;
        let (c, s) = self.exponential(&B::at(|r| n.lo.checked_ln(w, r))?, w)?;
        Ok(Complex::new(
            finish(&scale.mul(&c)?, p),
            finish(&scale.mul(&s)?, p),
        ))
    }

    /// Real Landau estimates at p, p², …, p^through divided by **log p**.
    /// The target is the unweighted logarithmic derivative coefficient
    /// (one at every prime power for ζ). Shares the trigonometric work
    /// across all powers. Requires a prime and through ≤ 256.
    ///
    /// As for [`Self::checked_landau_sum`], these intervals enclose
    /// finite sums. They do not certify the recovered coefficients.
    pub fn checked_landau_coefficients(
        &self,
        prime: usize,
        through: usize,
        height: &Float,
    ) -> Result<Vec<Interval>> {
        if through > 256 {
            return Err(Error::ResourceLimit);
        }
        if !Int::from(prime).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let p = self.precision;
        let w = work(p.max(height.precision()))?;
        let base = B::integer(prime as u64, w);
        let log = B::at(|r| base.lo.checked_ln(w, r))?;
        let mut factor = self.scale(height, w)?.div(&log)?;
        let root = B::at(|r| base.lo.checked_sqrt(w, r))?;
        let zero = B::integer(0, w);
        let mut sums = vec![zero.clone(); through];
        for t in &self.ordinates {
            let phase = bounds(t, w).mul(&log)?;
            let (c, s) = exp_bounds(&zero, &phase)?;
            // Use point rotations. The exact multiplier has norm one,
            // so the previous error propagates unchanged. Add the new
            // interval widths after each rotation as an l1 error bound.
            let (mut x, mut y) = (B::integer(1, w), zero.clone());
            let mut error = Float::zero(w);
            for sum in &mut sums {
                let a = x.mul(&c)?.sub(&y.mul(&s)?);
                let b = x.mul(&s)?.add(&y.mul(&c)?);
                *sum = sum.add(&a.widen(&error));
                error =
                    error
                        .add(&a.hi.sub(&a.lo, w, Up), w, Up)
                        .add(&b.hi.sub(&b.lo, w, Up), w, Up);
                x = B::point(&a.lo);
                y = B::point(&b.lo);
            }
        }
        sums.into_iter()
            .map(|v| {
                factor = factor.mul(&root)?;
                Ok(finish(&factor.mul(&v)?, p))
            })
            .collect()
    }
}
