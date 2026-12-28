//! Chebyshev primitives and short-interval integration.
use super::*;

impl ChebyshevSeries {
    // Nonconstant coefficients of the primitive in normalized coordinates.
    // The full T₀ convention gives c₀ rather than c₀/2 in the first term.
    fn primitive(&self) -> Result<Vec<Float>> {
        let w = self.domain.half.precision();
        let mut out = buffer(self.order() + 1)?;
        out.push(Float::zero(w));
        let c = &self.coefficients;
        out.push(if let Some(y) = c.get(2) {
            c[0].checked_sub(&y.checked_ldexp(-1)?, w, Nearest)?
        } else {
            c[0].clone()
        });
        for k in 2..=c.len() {
            let mut num = c[k - 1].clone();
            if let Some(y) = c.get(k + 1) {
                num.sub_assign_round(y, Nearest)?;
            }
            num.div_assign_round(&Float::from_int(&Int::from(2 * k), w, Nearest), Nearest)?;
            out.push(num);
        }
        Ok(out)
    }

    /// Antiderivative with respect to x, with prescribed value at the
    /// left endpoint. Adds one coefficient and keeps the interval and
    /// output precision. The integration constant is rounded at working
    /// precision. For a short interval use [`Self::integral_between`].
    pub fn antiderivative(&self, at_left: &Float) -> Result<Self> {
        check(at_left)?;
        let mut coefficients = self.primitive()?;
        let w = self.domain.half.precision();
        // At −1, T_k = (−1)^k. Temporarily reverse the even signs
        // to form the integration constant with one rounded sum.
        coefficients[0] = at_left.clone();
        for (i, c) in coefficients.iter_mut().enumerate().skip(1) {
            c.mul_assign_round(&self.domain.half, Nearest)?;
            if i % 2 == 0 {
                c.neg_assign();
            }
        }
        coefficients[0] = Float::checked_sum(&coefficients, w, Nearest)?;
        for c in coefficients.iter_mut().skip(2).step_by(2) {
            c.neg_assign();
        }
        Ok(Self {
            domain: self.domain.clone(),
            coefficients,
        })
    }

    /// Integrate between two points in the closed interval, reversing
    /// the sign when the limits are reversed. Uses a divided difference
    /// of the primitive and the original interval width, even if both
    /// limits round to the same normalized coordinate.
    ///
    /// ```
    /// use puremp::{ChebyshevSeries, Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 128, Nearest);
    /// let s = ChebyshevSeries::from_coefficients(&[f(2.), f(1.)], &f(-1.), &f(1.), 128)?;
    /// assert_eq!(s.integral_between(&f(0.), &f(1.))?, f(2.5));
    /// assert_eq!(s.antiderivative(&f(3.))?.eval(&f(1.))?, f(7.));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn integral_between(&self, a: &Float, b: &Float) -> Result<Float> {
        if a > b {
            return Ok(-self.integral_between(b, a)?);
        }
        if a == &self.domain.a && b == &self.domain.b {
            return self.integral();
        }
        let u = self.domain.coordinate(a)?;
        let v = self.domain.coordinate(b)?;
        if a == b {
            return Ok(Float::zero(self.precision()));
        }
        let w = self.domain.half.precision();
        let coefficients = self.primitive()?;
        // Differentiate Clenshaw's recurrence in the sense of divided
        // differences. For B_k(t)=c_k+2t B_{k+1}(t)-B_{k+2}(t),
        // D_k = 2 B_{k+1}(u) + 2v D_{k+1} - D_{k+2}.
        let (tu, tv) = (u.checked_ldexp(1)?, v.checked_ldexp(1)?);
        let [mut p, mut q, mut d, mut e] = core::array::from_fn(|_| Float::zero(w));
        for c in coefficients[1..].iter().rev() {
            let dp = p.checked_ldexp(1)?.checked_sub(&e, w, Nearest)?;
            e = tv.checked_fma(&d, &dp, w, Nearest)?;
            q = tu.checked_fma(&p, &c.checked_sub(&q, w, Nearest)?, w, Nearest)?;
            core::mem::swap(&mut p, &mut q);
            core::mem::swap(&mut d, &mut e);
        }
        let mean = v.checked_fma(&d, &p.checked_sub(&e, w, Nearest)?, w, Nearest)?;
        let width = b.checked_sub(a, w, Nearest)?;
        mean.checked_mul(&width, self.precision(), Nearest)
    }
}
