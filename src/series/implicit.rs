//! Implicit functions at a simple root.

use super::{Taylor, finite_coefficients, recurrence};
use crate::{Error, Field, Result};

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
