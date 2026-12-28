//! Implicit functions at a simple root.

use super::{Taylor, TaylorCoefficient, finite_coefficients, recurrence};
use crate::{Error, Field, Result, Ring};

impl<T: Field> Taylor<T> {
    /// Solves `F(self, y) = 0` for the branch with `y(0) = initial`.
    /// The result has the same order as the input. The callback receives
    /// truncations of `self` and `y` and returns `(F, ∂F/∂y)` at that order.
    /// Both expressions must respect truncation, as ordinary analytic
    /// functions do. The partial derivative holds the first argument fixed.
    ///
    /// Returns [`Error::Domain`] if the initial value does not give an
    /// exactly zero constant residual, the partial derivative at that
    /// point is not invertible, either callback output has the wrong
    /// order, or any input or callback coefficient is nonfinite. Callback
    /// errors propagate unchanged.
    ///
    /// Newton iteration doubles the known coefficient count. The caller
    /// supplies the initial root and the correct partial derivative.
    pub fn solve_implicit(
        &self,
        initial: T,
        mut equation: impl FnMut(&Self, &Self) -> Result<(Self, Self)>,
    ) -> Result<Self> {
        if !finite_coefficients(self.coefficients())
            || !finite_coefficients(core::slice::from_ref(&initial))
        {
            return Err(Error::Domain);
        }
        let count = self.coefficients.len();
        let mut y = Self::constant(initial, 0);
        loop {
            let known = y.coefficients.len();
            let next = known.saturating_mul(2).min(count);
            y.coefficients.resize(next, y.value().zero());
            let input;
            let x = if next == count {
                self
            } else {
                input = Self::new(self.coefficients[..next].to_vec());
                &input
            };
            let (residual, jacobian) = equation(x, &y)?;
            if residual.order() != x.order()
                || jacobian.order() != x.order()
                || !residual.value().is_zero()
                || !finite_coefficients(residual.coefficients())
                || !finite_coefficients(jacobian.coefficients())
            {
                return Err(Error::Domain);
            }
            let inverse = jacobian.value().inv().ok_or(Error::Domain)?;
            if known < next {
                // F(x, y + h) = F(x, y) + F_y(x, y) h mod t^(2*known).
                // The correction starts at degree known. Divide only
                // the new residual terms and keep earlier terms intact,
                // even when rounded arithmetic leaves a small residual.
                let correction = recurrence::quotient(
                    &residual.coefficients[known..],
                    &jacobian.active()[1..],
                    &inverse,
                )?;
                for (c, h) in y.coefficients[known..].iter_mut().zip(correction) {
                    *c = -h;
                }
            }
            if next == count {
                return Ok(y);
            }
        }
    }
}

impl<T: TaylorCoefficient> Taylor<T> {
    /// Principal real Lambert W, the branch of `w exp(w) = self` through
    /// zero. Requires an expansion point greater than −1/e, exactly zero
    /// for rational coefficients. A center whose W rounds to the singular
    /// value −1 returns [`Error::Domain`].
    pub fn lambert_w(&self) -> Result<Self> {
        self.lambert_branch(self.value().lambert_w_constant()?)
    }

    /// Lower real Lambert W, the branch with `w < -1`. Requires a center
    /// strictly between −1/e and 0 whose W is distinguishable from −1.
    /// Rational coefficients return [`Error::Domain`].
    pub fn lambert_wm1(&self) -> Result<Self> {
        self.lambert_branch(self.value().lambert_wm1_constant()?)
    }

    fn lambert_branch(&self, w0: T) -> Result<Self> {
        if !finite_coefficients(self.coefficients()) || w0 == -w0.one() {
            return Err(Error::Domain);
        }
        if self.order() == 0 {
            return Ok(Self::constant(w0, 0));
        }
        // Subtract the scalar equation and divide by exp(w₀). The shifted
        // equation w exp(w - w₀) - w₀ = (x - x₀) exp(-w₀) has exactly
        // zero constant residual even when w₀ is rounded. At nonzero x₀
        // obtain the scale from w₀/x₀, avoiding another transcendental.
        let mut rhs = self.clone();
        if !self.value().is_zero() {
            let scale = w0.clone() / self.value().clone();
            rhs.coefficients[0] = self.value().zero();
            for x in &mut rhs.coefficients[1..] {
                *x = x.clone() * scale.clone();
            }
        }
        rhs.solve_implicit(w0.clone(), |x, w| {
            let center = Self::constant(w0.clone(), w.order());
            let e = (w - &center).exp()?;
            let residual = w * &e - center - x.clone();
            let partial = (w.one() + w.clone()) * e;
            Ok((residual, partial))
        })
    }
}
