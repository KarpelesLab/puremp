//! Initial-value problems for linear differential equations.

use super::{Taylor, convolution, finite_coefficients, multiple, recurrence};
use crate::{Error, Field, Result};
use alloc::vec::Vec;

// Validate invertibility even for a zero numerator. Cache the inverse
// for exact fields, but divide directly in rounded fields so a factor
// such as 1/3 is only rounded after applying it to the numerator.
fn factor<T: Field>(one: &T, degree: usize) -> Result<T> {
    let d = multiple(one, degree);
    if T::EXACT {
        d.inv().ok_or(Error::Domain)
    } else if d.is_zero() {
        Err(Error::Domain)
    } else {
        Ok(d)
    }
}

fn scale<T: Field>(value: T, factor: T) -> T {
    if T::EXACT {
        value * factor
    } else {
        value / factor
    }
}

impl<T: Field> Taylor<T> {
    /// Solves `y′ = self * y + forcing` with `y(0) = initial`.
    /// Inputs through degree `n` determine the solution through degree
    /// `n + 1`. The derivative of the result has the input order.
    ///
    /// Returns [`Error::Domain`] for unequal orders, nonfinite inputs or
    /// an integer from 1 through `n + 1` without a multiplicative inverse.
    pub fn solve_linear_ode(&self, forcing: &Self, initial: T) -> Result<Self> {
        if self.order() != forcing.order()
            || !finite_coefficients(self.coefficients())
            || !finite_coefficients(forcing.coefficients())
            || !finite_coefficients(core::slice::from_ref(&initial))
        {
            return Err(Error::Domain);
        }
        let mut y = Vec::with_capacity(self.coefficients.len() + 1);
        y.push(initial);
        let one = self.value().one();
        let terms = self.active();
        if recurrence::blocked(self.coefficients.len() + 1, terms) {
            y.extend_from_slice(forcing.coefficients());
            return recurrence::ode(&y, terms).map(Self::new);
        }
        // (k + 1) y_{k+1} = b_k + sum_{i=0}^k a_i y_{k-i}.
        for b in &forcing.coefficients {
            let sum = convolution(terms, &y) + b.clone();
            y.push(scale(sum, factor(&one, y.len())?));
        }
        Ok(Self::new(y))
    }

    /// Solves `y″ = self * y′ + b * y + forcing` with the specified value
    /// and first derivative at zero. Three series of order `n` determine
    /// the solution through order `n + 2`.
    ///
    /// Returns [`Error::Domain`] for unequal orders, nonfinite inputs or
    /// an integer from 1 through `n + 2` without a multiplicative inverse.
    pub fn solve_second_order_ode(
        &self,
        b: &Self,
        forcing: &Self,
        initial: T,
        slope: T,
    ) -> Result<Self> {
        if self.order() != b.order()
            || self.order() != forcing.order()
            || !finite_coefficients(self.coefficients())
            || !finite_coefficients(b.coefficients())
            || !finite_coefficients(forcing.coefficients())
            || !finite_coefficients(core::slice::from_ref(&initial))
            || !finite_coefficients(core::slice::from_ref(&slope))
        {
            return Err(Error::Domain);
        }
        let a = self.active();
        let b = b.active();
        let one = self.value().one();
        let mut y = Vec::with_capacity(self.coefficients.len() + 2);
        y.push(initial);
        y.push(slope.clone());
        let mut dy = Vec::with_capacity(self.coefficients.len() + 1);
        dy.push(slope);
        let mut degree = one.clone();
        // Integrate the system v′ = a v + b y + f, y′ = v. At step k,
        // only y₀,...,yₖ contribute to (b y)ₖ although y_{k+1} is known.
        for (k, f) in forcing.coefficients.iter().enumerate() {
            let sum = if T::EXACT {
                convolution(a, &dy) + convolution(b, &y[..=k])
            } else {
                // Combine the two contributions at a common degree
                // before adding them to the running sum. Opposing terms
                // can cancel exactly even when the sum is much smaller.
                let mut sum = one.zero();
                for i in 0..=k {
                    sum =
                        sum + (a[i].clone() * dy[k - i].clone() + b[i].clone() * y[k - i].clone());
                }
                sum
            } + f.clone();
            let next = scale(sum, degree);
            degree = factor(&one, k + 2)?;
            y.push(scale(next.clone(), degree.clone()));
            dy.push(next);
        }
        Ok(Self::new(y))
    }
}
