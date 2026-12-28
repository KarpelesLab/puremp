//! Real rational powers from the logarithmic derivative.

use super::{Taylor, TaylorCoefficient, finite_coefficients};
use crate::{Error, Int, Rational, Result, Ring};
use alloc::vec::Vec;

pub(super) fn rational_constant(x: &Rational, p: i32, q: u32) -> Result<Rational> {
    // A nonunit q-th power needs at least q + 1 bits. Check before
    // starting the integer root algorithm for an enormous degree.
    let root = |a: &Int| {
        if q == 0 || (a.bit_len() > 1 && q >= a.bit_len()) {
            return Err(Error::Domain);
        }
        a.nth_root_exact(q).ok_or(Error::Domain)
    };
    let r = Rational::new(root(x.numerator())?, root(x.denominator())?);
    if (-1..=1).contains(&p) {
        r.checked_pow(p)
    } else {
        // A compact exponent must not expand a small center into gigabytes.
        crate::Limits::new(0, 1 << 24, 0).pow_rational(&r, p)
    }
}

#[cfg(feature = "float")]
pub(super) fn float_constant(x: &crate::Float, p: i32, q: u32) -> Result<crate::Float> {
    use crate::{
        Float,
        RoundingMode::{Nearest, TowardNegative, TowardPositive},
    };
    let prec = x.precision();
    if p == 1 {
        return x.checked_rootn(q, prec, Nearest);
    }
    let exponent = Float::from_int(&Int::from(p), 32, Nearest);
    if q == 1 {
        return x.checked_pow(&exponent, prec, Nearest);
    }

    // On the chosen nonzero real branch, raising to an integer power is
    // monotone. The two endpoint powers need only agree after rounding.
    // A dyadic result at a rounding boundary has a dyadic q-th root
    // because p/q is reduced, so exact ties terminate as well.
    let mut guard = 40;
    loop {
        let lo = x.checked_rootn(q, prec + guard, TowardNegative)?;
        let hi = x.checked_rootn(q, prec + guard, TowardPositive)?;
        let a = lo.checked_pow(&exponent, prec, Nearest)?;
        if lo == hi || a == hi.checked_pow(&exponent, prec, Nearest)? {
            return Ok(a);
        }
        if guard == 4096 {
            return Err(Error::ResourceLimit);
        }
        guard = (guard * 2).min(4096);
    }
}

impl<T: TaylorCoefficient> Taylor<T> {
    /// Real `n`th root. The center must be nonzero for `n > 1` and
    /// positive for even `n`. Returns [`Error::Domain`] for `n = 0`,
    /// singular centers and roots outside the coefficient field.
    pub fn rootn(&self, n: u32) -> Result<Self> {
        self.pow_ratio(1, n)
    }

    /// Real cube root at a nonzero center, including negative centers.
    pub fn cbrt(&self) -> Result<Self> {
        self.rootn(3)
    }

    /// Real power with exponent `p/q`, reduced before checking the domain.
    /// Odd denominators permit negative centers. Over the rationals,
    /// both parts of the center must admit exact roots of the reduced degree.
    ///
    /// Returns [`Error::Domain`] for `q = 0`, nonfinite inputs, nonintegral
    /// powers at zero or an unrepresentable real branch. Negative integral
    /// powers at zero give [`Error::DivisionByZero`]. As with [`Self::pow`],
    /// the zeroth power is one, including at zero.
    ///
    /// Rational constant powers with reduced numerator of magnitude above
    /// one are limited to 2²⁴ bits per component. Floating-point constants
    /// respect the checked scalar root and power budgets. Exceeding these
    /// limits gives [`Error::ResourceLimit`].
    pub fn pow_ratio(&self, p: i32, q: u32) -> Result<Self> {
        if q == 0 || !finite_coefficients(self.coefficients()) {
            return Err(Error::Domain);
        }
        if p == 0 {
            return Ok(self.one());
        }
        let (mut a, mut b) = (p.unsigned_abs(), q);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        // The gcd can be 2^31 when p is i32::MIN.
        let p = (i64::from(p) / i64::from(a)) as i32;
        let q = q / a;
        if (p, q) == (1, 1) {
            return Ok(self.clone());
        }
        if self.value().is_zero() {
            if q != 1 {
                return Err(Error::Domain);
            }
            if p < 0 {
                return Err(Error::DivisionByZero);
            }
            return Ok(if (p as usize) > self.order() {
                self.zero()
            } else {
                self.pow(p as u64)
            });
        }
        if (p, q) == (1, 2) {
            return self.sqrt();
        }
        let constant = self.value().pow_ratio_constant(p, q)?;
        let mut out = Self::constant(constant, self.order());
        self.power_recurrence(&mut out, p, q);
        Ok(out)
    }

    // q x y' = p x' y gives
    // q n x₀ yₙ = sum_{k=1}^n ((p+q)k - q n) xₖ y_{n-k}.
    // Form the weights exactly before conversion. In particular, a small
    // nonzero weight must survive cancellation at low working precision.
    pub(super) fn power_recurrence(&self, out: &mut Self, p: i32, q: u32) {
        let q = i128::from(q);
        let slope = i128::from(p) + q;
        let terms: Vec<_> = self
            .coefficients
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, x)| !x.is_zero())
            .map(|(k, x)| (k, x, slope * k as i128))
            .collect();
        if terms.is_empty() {
            return;
        }
        let x0 = self.value();
        for n in 1..=self.order() {
            let qn = q * n as i128;
            let mut sum = x0.zero();
            for &(k, x, weight) in &terms {
                if k > n {
                    break;
                }
                let y = &out.coefficients[n - k];
                if weight != qn && !y.is_zero() {
                    sum = sum + x0.integer_constant(weight - qn) * x.clone() * y.clone();
                }
            }
            if !sum.is_zero() {
                out.coefficients[n] = sum / (x0.integer_constant(qn) * x0.clone());
            }
        }
    }
}
