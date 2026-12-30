//! Logarithmic derivatives are additive over the primitive L-function
//! and the finite Euler factors introduced by induction.
use super::{
    C, DirichletCharacter, Error, Float, Nearest, Progressions, Result, RoundingMode,
    derivative::{log_integer, primitive_pair},
    omitted_factor, work,
};
use crate::{
    complex::certified::{LogDerivative, refine_optional},
    lfunctions::characters::primes,
};
use alloc::vec::Vec;

impl DirichletCharacter {
    /// Correctly rounded L′(s,χ)/L(s,χ) for a real character and real s.
    /// A nonreal character gives [`Error::Domain`]. See
    /// [`Self::checked_complex_l_log_derivative`] for limits.
    pub fn checked_l_log_derivative(&self, s: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        Ok(self
            .checked_complex_l_log_derivative(&C::new(s.clone(), Float::zero(1)), p, mode)?
            .re)
    }

    /// Componentwise correctly rounded L′(s,χ)/L(s,χ). A pole or a
    /// known zero gives [`Error::Domain`]. A denominator that cannot
    /// be separated from zero gives [`Error::ResourceLimit`]. See
    /// [the module](crate::lfunctions) for the complex work limits.
    pub fn checked_complex_l_log_derivative(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        if self.modulus() == 1 {
            return s.checked_zeta_log_derivative(p, mode);
        }
        let base = work(s, p)?;
        let primitive = self.primitive();
        let q = primitive.modulus();
        let real = primitive.is_real();
        let parity = primitive.parity();
        let omitted: Vec<_> = primes(self.modulus())
            .into_iter()
            .filter_map(|p| primitive.exponent(p).map(|e| (p, e)))
            .collect();
        let small = Float::from_f64(1. / 64., 1, Nearest);
        let near_zero = s.re.abs() <= small && s.im.abs() <= small;
        if s.re.is_zero() && s.im.is_zero() && omitted.iter().any(|&(_, e)| e == 0) {
            return Err(Error::Domain);
        }
        let reflect = s.re <= Float::from_f64(-0.5, 1, Nearest) || (parity == 0 && near_zero);
        let dual = (q > 1 && reflect).then(|| primitive.conjugate());
        refine_optional(base, p, mode, |w| {
            let result = if q == 1 {
                LogDerivative::riemann(s, w)?
            } else if let Some(chi) = &dual {
                LogDerivative::reflected(s, q, parity, real, w, |t| primitive_pair(chi, t, w))?
            } else {
                LogDerivative::ordinary(primitive_pair(&primitive, s, w)?)?
            };
            let Some(mut result) = result else {
                return Ok(None);
            };
            for &(prime, e) in &omitted {
                // The logarithmic derivative of 1−t, t=χ*(p)p^(−s),
                // is t ln(p)/(1−t). Near a zero at s=0, extract s
                // before dividing so the exact pole survives rounding.
                let zero = e == 0 && near_zero;
                let pair = if zero {
                    Progressions::divided_factor(s, prime, w)?
                } else {
                    let (factor, t) = omitted_factor(s, prime, e, primitive.order(), w)?;
                    let log = log_integer(prime, w)?;
                    (factor, (t.0.mul(&log)?, t.1.mul(&log)?))
                };
                if !result.include(pair, s, zero)? {
                    return Ok(None);
                }
            }
            Ok(Some(result.result(s, real)?))
        })
    }
}
