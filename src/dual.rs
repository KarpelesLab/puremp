//! Forward-mode automatic differentiation over an arbitrary [`Ring`].
//! With `alloc`, use `reverse_gradient` for a scalar function with many
//! inputs or `ReverseTape` for weighted sums of several outputs.
//!
//! Seed a variable with derivative one and constants with derivative zero.
//! The arithmetic operators propagate derivatives by the chain rule.
//!
//! ```
//! # #[cfg(feature = "rational")] {
//! use puremp::{Dual, Rational};
//! let x = Dual::variable(Rational::from(3));
//! let f = x.pow(3) - x;
//! assert_eq!(f.value, Rational::from(24));
//! assert_eq!(f.derivative, Rational::from(26));
//! # }
//! ```

use crate::{Field, Ring};
use core::ops::{Add, Div, Mul, Neg, Sub};

/// The dual number `value + derivative · ε` where `ε² = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dual<T> {
    /// Value of the function.
    pub value: T,
    /// Derivative in the direction selected by the seed.
    pub derivative: T,
}

impl<T> Dual<T> {
    /// Sets both components, allowing arbitrary directional seeds.
    pub const fn new(value: T, derivative: T) -> Self {
        Self { value, derivative }
    }
}

impl<T: Ring> Dual<T> {
    /// Seeds an independent variable with derivative one.
    pub fn variable(value: T) -> Self {
        let derivative = value.one();
        Self::new(value, derivative)
    }

    /// Seeds a constant with derivative zero.
    pub fn constant(value: T) -> Self {
        let derivative = value.zero();
        Self::new(value, derivative)
    }

    /// Nonnegative integer power by repeated squaring, including `x^0 = 1`.
    pub fn pow(&self, mut n: u64) -> Self {
        let mut result = self.one();
        let mut x = self.clone();
        while n != 0 {
            if n & 1 == 1 {
                result = result * x.clone();
            }
            n >>= 1;
            if n != 0 {
                x = x.clone() * x;
            }
        }
        result
    }
}

impl<T: Ring> Ring for Dual<T> {
    const REASSOCIATIVE: bool = T::REASSOCIATIVE;
    const EXACT: bool = T::EXACT;
    fn zero(&self) -> Self {
        Self::constant(self.value.zero())
    }
    fn one(&self) -> Self {
        Self::constant(self.value.one())
    }
    fn is_zero(&self) -> bool {
        self.value.is_zero() && self.derivative.is_zero()
    }
}

impl<T: Ring> Add for Dual<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.value + rhs.value, self.derivative + rhs.derivative)
    }
}

impl<T: Ring> Sub for Dual<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.value - rhs.value, self.derivative - rhs.derivative)
    }
}

impl<T: Ring> Neg for Dual<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.value, -self.derivative)
    }
}

impl<T: Ring> Mul for Dual<T> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)] // product rule
    fn mul(self, rhs: Self) -> Self {
        let d = self.derivative * rhs.value.clone() + self.value.clone() * rhs.derivative;
        Self::new(self.value * rhs.value, d)
    }
}

impl<T: Field> Div for Dual<T> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value.clone();
        let d = (self.derivative - value.clone() * rhs.derivative) / rhs.value;
        Self::new(value, d)
    }
}

#[cfg(feature = "float")]
mod elementary {
    use super::{Dual, Ring};
    use crate::{Float, Int, RoundingMode::Nearest};

    // Keep a single inherent definition for each function, so calls such
    // as Dual::sin(&x) still infer the order from the argument.
    pub trait Elementary: Sized {
        fn dual_exp(&self) -> Self;
        fn dual_ln(&self) -> Self;
        fn dual_sqrt(&self) -> Self;
        fn dual_sin(&self) -> Self;
        fn dual_cos(&self) -> Self;
        fn dual_tan(&self) -> Self;
    }

    /// Elementary functions use nearest-even arithmetic at the component
    /// precision. Nest duals once for mixed second derivatives. Singular
    /// derivatives follow floating-point NaN and infinity rules.
    impl<T> Dual<T>
    where
        Self: Elementary,
    {
        /// Exponential and its derivative.
        pub fn exp(&self) -> Self {
            self.dual_exp()
        }
        /// Natural logarithm and its derivative on the positive reals.
        pub fn ln(&self) -> Self {
            self.dual_ln()
        }
        /// Principal square root and its derivative.
        pub fn sqrt(&self) -> Self {
            self.dual_sqrt()
        }
        /// Sine and its derivative, with the argument in radians.
        pub fn sin(&self) -> Self {
            self.dual_sin()
        }
        /// Cosine and its derivative, with the argument in radians.
        pub fn cos(&self) -> Self {
            self.dual_cos()
        }
        /// Tangent and its derivative, with the argument in radians.
        pub fn tan(&self) -> Self {
            self.dual_tan()
        }
    }

    impl Dual<Float> {
        fn bits(&self) -> u64 {
            self.value.precision().max(self.derivative.precision())
        }
    }
    impl Elementary for Dual<Float> {
        fn dual_exp(&self) -> Self {
            let p = self.bits();
            let y = self.value.exp(p, Nearest);
            let d = self.derivative.mul(&y, p, Nearest);
            Self::new(y, d)
        }

        fn dual_ln(&self) -> Self {
            let p = self.bits();
            let y = self.value.ln(p, Nearest);
            let d = if y.is_nan() {
                Float::nan(p)
            } else {
                self.derivative.div(&self.value, p, Nearest)
            };
            Self::new(y, d)
        }

        fn dual_sqrt(&self) -> Self {
            let p = self.bits();
            let y = self.value.sqrt(p, Nearest);
            let d = self.derivative.div(&y.add(&y, p, Nearest), p, Nearest);
            Self::new(y, d)
        }

        fn dual_sin(&self) -> Self {
            let p = self.bits();
            Self::new(
                self.value.sin(p, Nearest),
                self.derivative.mul(&self.value.cos(p, Nearest), p, Nearest),
            )
        }

        fn dual_cos(&self) -> Self {
            let p = self.bits();
            Self::new(
                self.value.cos(p, Nearest),
                self.derivative
                    .mul(&self.value.sin(p, Nearest), p, Nearest)
                    .neg(),
            )
        }

        fn dual_tan(&self) -> Self {
            let p = self.bits();
            let y = self.value.tan(p, Nearest);
            let one = Float::from_int(&Int::ONE, p, Nearest);
            let slope = one.add(&y.mul(&y, p, Nearest), p, Nearest);
            Self::new(y, self.derivative.mul(&slope, p, Nearest))
        }
    }
    impl Elementary for Dual<Dual<Float>> {
        fn dual_exp(&self) -> Self {
            let y = self.value.exp();
            Self::new(y.clone(), self.derivative.clone() * y)
        }

        fn dual_ln(&self) -> Self {
            let y = self.value.ln();
            let d = if y.value.is_nan() {
                y.clone()
            } else {
                self.derivative.clone() / self.value.clone()
            };
            Self::new(y, d)
        }

        fn dual_sqrt(&self) -> Self {
            let y = self.value.sqrt();
            Self::new(y.clone(), self.derivative.clone() / (y.clone() + y))
        }

        fn dual_sin(&self) -> Self {
            Self::new(self.value.sin(), self.derivative.clone() * self.value.cos())
        }

        fn dual_cos(&self) -> Self {
            Self::new(
                self.value.cos(),
                -self.derivative.clone() * self.value.sin(),
            )
        }

        fn dual_tan(&self) -> Self {
            let y = self.value.tan();
            Self::new(y.clone(), self.derivative.clone() * (y.one() + y.pow(2)))
        }
    }
}

// The inner dual is invertible whenever its value is. Dual numbers have
// zero divisors, so they do not implement Field.
impl<T: Field> Div for Dual<Dual<T>> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value.clone();
        let d = (self.derivative - value.clone() * rhs.derivative) / rhs.value;
        Self::new(value, d)
    }
}

#[cfg(feature = "alloc")]
mod differentiate;
#[cfg(feature = "series")]
pub use differentiate::directional_derivatives;
#[cfg(feature = "matrix")]
pub use differentiate::{Hessian, hessian, jacobian};
#[cfg(feature = "alloc")]
pub use differentiate::{gradient, hessian_vector_product};

#[cfg(feature = "alloc")]
mod reverse;
#[cfg(feature = "alloc")]
pub use reverse::{Reverse, ReverseTape, reverse_gradient};

#[cfg(feature = "parallel")]
pub use differentiate::{gradient_parallel, hessian_vector_product_parallel};
#[cfg(all(feature = "parallel", feature = "matrix"))]
pub use differentiate::{hessian_parallel, jacobian_parallel};
