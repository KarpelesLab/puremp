//! Circular and hyperbolic Taylor recurrences.

use super::{Taylor, TaylorCoefficient, convolution, multiple};
use crate::{Result, Ring};

impl<T: TaylorCoefficient> Taylor<T> {
    // Both systems have s' = x' c. The sign of c' = ±x' s distinguishes
    // the circular and hyperbolic functions.
    pub(super) fn coupled(&self, (s, c): (T, T), hyperbolic: bool) -> (Self, Self) {
        let mut sin = Self::constant(s, self.order());
        let mut cos = Self::constant(c, self.order());
        let one = self.value().one();
        if let Some(dx) = self.differentiate() {
            let terms = dx.active();
            for n in 1..=self.order() {
                let divisor = multiple(&one, n);
                sin.coefficients[n] = convolution(terms, &cos.coefficients[..n]) / divisor.clone();
                let dc = convolution(terms, &sin.coefficients[..n]);
                cos.coefficients[n] = if hyperbolic { dc } else { -dc } / divisor;
            }
        }
        (sin, cos)
    }

    /// Hyperbolic sine and cosine via coupled differential equations.
    /// For rational coefficients the constant term must be zero.
    pub fn sinh_cosh(&self) -> Result<(Self, Self)> {
        Ok(self.coupled(self.value().sinh_cosh_constant()?, true))
    }

    /// Hyperbolic sine with the same domain as [`Self::sinh_cosh`].
    pub fn sinh(&self) -> Result<Self> {
        self.sinh_cosh().map(|(s, _)| s)
    }

    /// Hyperbolic cosine with the same domain as [`Self::sinh_cosh`].
    pub fn cosh(&self) -> Result<Self> {
        self.sinh_cosh().map(|(_, c)| c)
    }

    // Form y' = x'/d(x) at order n-1 before integrating. No coefficient
    // of degree n is needed from d. This also covers order-zero inputs.
    fn integrate_ratio(
        &self,
        constant: T,
        denominator: impl FnOnce(&Self) -> Result<Self>,
        squared: bool,
    ) -> Result<Self> {
        let Some(dx) = self.differentiate() else {
            return Ok(Self::constant(constant, 0));
        };
        let x = Self::new(self.coefficients[..self.order()].to_vec());
        let d = denominator(&x)?;
        let mut ratio = dx.checked_div(&d)?;
        if squared {
            ratio = ratio.checked_div(&d)?;
        }
        ratio.antiderivative(constant)
    }

    // Factor first to preserve the small difference close to either
    // endpoint. A separately rounded x² can lose this information.
    fn one_minus_square(&self) -> Self {
        (self.one() - self.clone()) * (self.one() + self.clone())
    }

    /// Tangent in radians via `x'/cos²(x)`. For rational coefficients
    /// the constant term must be zero.
    pub fn tan(&self) -> Result<Self> {
        self.integrate_ratio(self.value().tan_constant()?, Self::cos, true)
    }

    /// Hyperbolic tangent. Computing the derivative as `x'/cosh²(x)`
    /// retains small slopes even when the constant rounds to 1 or −1.
    /// For rational coefficients the constant term must be zero.
    pub fn tanh(&self) -> Result<Self> {
        self.integrate_ratio(self.value().tanh_constant()?, Self::cosh, true)
    }

    /// Principal inverse sine in radians. The real expansion point must
    /// be strictly between −1 and 1, and zero over the rationals.
    pub fn asin(&self) -> Result<Self> {
        self.integrate_ratio(
            self.value().asin_constant()?,
            |x| x.one_minus_square().sqrt(),
            false,
        )
    }

    /// Principal inverse cosine in radians. Requires a real expansion
    /// point strictly between −1 and 1 and a representable constant.
    /// Rational coefficients return [`crate::Error::Domain`].
    pub fn acos(&self) -> Result<Self> {
        self.integrate_ratio(
            self.value().acos_constant()?,
            |x| Ok(-x.one_minus_square().sqrt()?),
            false,
        )
    }

    /// Principal inverse tangent in radians. For rational coefficients
    /// the constant term must be zero.
    pub fn atan(&self) -> Result<Self> {
        self.integrate_ratio(
            self.value().atan_constant()?,
            |x| Ok(x.one() + x.mul(x)),
            false,
        )
    }

    /// Inverse hyperbolic sine. For rational coefficients the constant
    /// term must be zero.
    pub fn asinh(&self) -> Result<Self> {
        self.integrate_ratio(
            self.value().asinh_constant()?,
            |x| (x.one() + x.mul(x)).sqrt(),
            false,
        )
    }

    /// Principal inverse hyperbolic cosine. Requires a real expansion
    /// point above 1 and a representable constant. Rational coefficients
    /// return [`crate::Error::Domain`].
    pub fn acosh(&self) -> Result<Self> {
        self.integrate_ratio(
            self.value().acosh_constant()?,
            |x| (-x.one_minus_square()).sqrt(),
            false,
        )
    }

    /// Inverse hyperbolic tangent. The real expansion point must be
    /// strictly between −1 and 1, and zero over the rationals.
    pub fn atanh(&self) -> Result<Self> {
        self.integrate_ratio(
            self.value().atanh_constant()?,
            |x| Ok(x.one_minus_square()),
            false,
        )
    }
}
