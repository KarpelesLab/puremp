//! Truncated Taylor series for higher-order forward differentiation.
//!
//! A [`Taylor<T>`] of order `n` stores the coefficients of
//! `f(x + t) = a₀ + a₁t + ... + aₙtⁿ + O(tⁿ⁺¹)`. Its `k`-th derivative
//! at the expansion point is `k! aₖ`. Seed inputs with [`Taylor::variable`]
//! and use the same order for constants. Ordinary arithmetic requires
//! equal orders and truncates every product modulo `tⁿ⁺¹`.
//!
//! ```
//! use puremp::{Rational, series::Taylor};
//! let x = Taylor::variable(Rational::from(2), 4);
//! let f = x.pow(4) - x;
//! assert_eq!(f.derivatives(), [14, 31, 48, 48, 24].map(Rational::from));
//! ```
//!
//! Elementary functions over [`Rational`] are exact where the required
//! constant is representable. With the `float` feature, `Taylor<Float>`
//! supports expansion around arbitrary points in the real analytic domain.
//! Floating-point evaluation uses nearest-even arithmetic at the component
//! precision. Elementary functions propagate [`Error::Overflow`] or
//! [`Error::ResourceLimit`] if the constant term cannot be represented or
//! certified within the checked scalar function's budget. Intermediate
//! exponents in the recurrences must fit in `i64`. For high derivatives,
//! allow extra precision for cancellation.

#![doc = include_str!("../docs/series.md")]

use alloc::{vec, vec::Vec};

use crate::{Error, Field, Rational, Result, Ring};

mod composition;
mod functions;
mod pade;

pub use pade::Pade;

// A field element is annihilated by zero. Float NaNs and infinities
// violate this identity, including when wrapped in a complex coefficient.
fn finite_coefficients<T: Ring>(xs: &[T]) -> bool {
    T::EXACT || xs.iter().all(|x| (x.clone() * x.zero()).is_zero())
}

/// A nonempty vector of Taylor coefficients, ordered by increasing degree.
/// Trailing zeros are significant because they specify the truncation order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Taylor<T> {
    coefficients: Vec<T>,
}

impl<T> Taylor<T> {
    /// Constructs a series from coefficients starting with its constant
    /// term. Panics on an empty vector.
    pub fn new(coefficients: Vec<T>) -> Self {
        Self::try_new(coefficients).expect("Taylor: empty coefficient vector")
    }

    /// Like [`Self::new`], returning `None` if the vector is empty.
    pub fn try_new(coefficients: Vec<T>) -> Option<Self> {
        (!coefficients.is_empty()).then_some(Self { coefficients })
    }

    /// Largest degree retained, including trailing zeros.
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// All coefficients from degree zero through [`Self::order`].
    pub fn coefficients(&self) -> &[T] {
        &self.coefficients
    }

    /// Constant term, the function value at the expansion point.
    pub fn value(&self) -> &T {
        &self.coefficients[0]
    }

    /// Coefficient of degree `k`, or `None` if beyond the stored order.
    pub fn coefficient(&self, k: usize) -> Option<&T> {
        self.coefficients.get(k)
    }

    fn check_order(&self, rhs: &Self) {
        assert_eq!(self.order(), rhs.order(), "Taylor: order mismatch");
    }
}

// Natural multiples by doubling. Works in positive characteristic too.
fn multiple<T: Ring>(value: &T, mut n: usize) -> T {
    if T::EXACT && (n == 1 || value.is_zero()) {
        return value.clone();
    }
    let mut sum = value.zero();
    let mut term = value.clone();
    while n > 0 {
        if n & 1 != 0 {
            sum = sum + term.clone();
        }
        n >>= 1;
        if n > 0 {
            term = term.clone() + term;
        }
    }
    sum
}

impl<T: Ring> Taylor<T> {
    // Ignore trailing zeros in exact recurrences. Even a zero term can
    // affect precision or the sign of a zero in a rounded calculation.
    fn active(&self) -> &[T] {
        if T::EXACT {
            let last = self
                .coefficients
                .iter()
                .rposition(|x| !x.is_zero())
                .unwrap_or(0);
            &self.coefficients[..=last]
        } else {
            &self.coefficients
        }
    }

    /// Seeds `value + t`, or just `value` for order zero.
    pub fn variable(value: T, order: usize) -> Self {
        let mut out = Self::constant(value, order);
        if order > 0 {
            out.coefficients[1] = out.value().one();
        }
        out
    }

    /// A constant with zero derivatives up through `order`.
    pub fn constant(value: T, order: usize) -> Self {
        let mut c = vec![value.zero(); order.checked_add(1).expect("Taylor: order too large")];
        c[0] = value;
        Self::new(c)
    }

    /// The derivative of order `k` at the expansion point, i.e. `k!` times
    /// coefficient `k`. Returns `None` for unknown higher derivatives.
    pub fn derivative(&self, k: usize) -> Option<T> {
        let mut result = self.coefficient(k)?.clone();
        for i in 2..=k {
            result = multiple(&result, i);
        }
        Some(result)
    }

    /// Value followed by all known derivatives at the expansion point.
    pub fn derivatives(&self) -> Vec<T> {
        let mut factorial = self.value().one();
        self.coefficients
            .iter()
            .enumerate()
            .map(|(k, c)| {
                if k > 1 {
                    factorial = multiple(&factorial, k);
                }
                c.clone() * factorial.clone()
            })
            .collect()
    }

    /// Formal derivative as a series of one lower order. Returns `None`
    /// if the input is only known through order zero.
    pub fn differentiate(&self) -> Option<Self> {
        Self::try_new(
            self.coefficients
                .iter()
                .enumerate()
                .skip(1)
                .map(|(k, c)| multiple(c, k))
                .collect(),
        )
    }

    /// Evaluates the truncated polynomial at an offset `t` by Horner's rule.
    pub fn eval(&self, t: &T) -> T {
        self.coefficients
            .iter()
            .rev()
            .fold(t.zero(), |acc, c| acc * t.clone() + c.clone())
    }

    /// Coefficientwise sum. Panics on an order mismatch.
    pub fn add(&self, rhs: &Self) -> Self {
        self.check_order(rhs);
        Self::new(
            self.coefficients
                .iter()
                .zip(&rhs.coefficients)
                .map(|(a, b)| a.clone() + b.clone())
                .collect(),
        )
    }

    /// Coefficientwise difference. Panics on an order mismatch.
    pub fn sub(&self, rhs: &Self) -> Self {
        self.check_order(rhs);
        Self::new(
            self.coefficients
                .iter()
                .zip(&rhs.coefficients)
                .map(|(a, b)| a.clone() - b.clone())
                .collect(),
        )
    }

    /// Truncated Cauchy product. Panics on an order mismatch.
    /// Dense exact products can use the coefficient ring's polynomial
    /// multiplication algorithm when available.
    pub fn mul(&self, rhs: &Self) -> Self {
        self.check_order(rhs);
        Self::new(composition::product(
            &self.coefficients,
            &rhs.coefficients,
            self.coefficients.len(),
            &self.value().zero(),
        ))
    }

    /// Nonnegative power by repeated squaring, with `x⁰ = 1`.
    pub fn pow(&self, mut n: u64) -> Self {
        let mut y = self.one();
        let mut x = self.clone();
        while n > 0 {
            if n & 1 != 0 {
                y = y.mul(&x);
            }
            n >>= 1;
            if n > 0 {
                x = x.mul(&x);
            }
        }
        y
    }
}

impl<T: Field> Taylor<T> {
    /// Truncated quotient. Returns [`Error::DivisionByZero`] for a divisor
    /// with zero constant term and [`Error::Domain`] for different orders
    /// or a noninvertible nonzero constant.
    pub fn checked_div(&self, rhs: &Self) -> Result<Self> {
        if self.order() != rhs.order() {
            return Err(Error::Domain);
        }
        if rhs.value().is_zero() {
            return Err(Error::DivisionByZero);
        }
        let inv = rhs.value().inv().ok_or(Error::Domain)?;
        let mut out: Vec<T> = Vec::with_capacity(self.coefficients.len());
        let tail = &rhs.active()[1..];
        for a in &self.coefficients {
            let mut v = a.clone();
            for (b, q) in tail.iter().zip(out.iter().rev()) {
                if !T::EXACT || (!b.is_zero() && !q.is_zero()) {
                    v = v - b.clone() * q.clone();
                }
            }
            out.push(v * inv.clone());
        }
        Ok(Self::new(out))
    }

    /// Reciprocal of a series with invertible constant term.
    pub fn checked_recip(&self) -> Result<Self> {
        self.one().checked_div(self)
    }

    /// Formal integral with the given constant term. The order increases
    /// by one. Returns [`Error::Domain`] when an integer divisor is not
    /// invertible, for example in a field of small positive characteristic.
    pub fn antiderivative(&self, constant: T) -> Result<Self> {
        let mut out = Vec::with_capacity(self.coefficients.len() + 1);
        out.push(constant);
        let one = self.value().one();
        for (k, c) in self.coefficients.iter().enumerate() {
            let inv = multiple(&one, k + 1).inv().ok_or(Error::Domain)?;
            out.push(c.clone() * inv);
        }
        Ok(Self::new(out))
    }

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
        // (k + 1) y_{k+1} = b_k + sum_{i=0}^k a_i y_{k-i}.
        for b in &forcing.coefficients {
            let sum = convolution(terms, &y) + b.clone();
            let divisor = multiple(&one, y.len());
            let next = if T::EXACT {
                sum * divisor.inv().ok_or(Error::Domain)?
            } else {
                if divisor.is_zero() {
                    return Err(Error::Domain);
                }
                // Round the quotient once, including for a non-dyadic 1/n.
                sum / divisor
            };
            y.push(next);
        }
        Ok(Self::new(y))
    }
}

impl<T: Ring> Ring for Taylor<T> {
    const EXACT: bool = T::EXACT;
    fn zero(&self) -> Self {
        Self::constant(self.value().zero(), self.order())
    }
    fn one(&self) -> Self {
        Self::constant(self.value().one(), self.order())
    }
    fn is_zero(&self) -> bool {
        self.coefficients.iter().all(T::is_zero)
    }
}

impl<T: Ring> core::ops::Neg for Taylor<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(self.coefficients.into_iter().map(|c| -c).collect())
    }
}

macro_rules! binop {
    ($bound:ident,$trait:ident,$method:ident) => {
        impl<T: $bound> core::ops::$trait for Taylor<T> {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                Taylor::$method(&self, &rhs)
            }
        }
        impl<T: $bound> core::ops::$trait for &Taylor<T> {
            type Output = Taylor<T>;
            fn $method(self, rhs: Self) -> Taylor<T> {
                Taylor::$method(self, rhs)
            }
        }
    };
}

binop!(Ring, Add, add);
binop!(Ring, Sub, sub);
binop!(Ring, Mul, mul);
binop!(Field, Div, div);

impl<T: Field> Taylor<T> {
    /// Truncated quotient. Panics for unequal orders or a noninvertible
    /// constant term. Use [`Self::checked_div`] for a fallible operation.
    pub fn div(&self, rhs: &Self) -> Self {
        self.checked_div(rhs).expect("Taylor: invalid division")
    }
}

/// A characteristic-zero field supporting the constants needed by
/// elementary Taylor recurrences. Implementations return [`Error::Domain`]
/// when a required value is outside the field or a function is singular.
pub trait TaylorCoefficient: Field {
    /// Exponential at the expansion point.
    fn exp_constant(&self) -> Result<Self>;
    /// Natural logarithm at the expansion point.
    fn ln_constant(&self) -> Result<Self>;
    /// Positive, nonzero square root at the expansion point.
    fn sqrt_constant(&self) -> Result<Self>;
    /// Sine and cosine at the expansion point, in radians.
    fn sin_cos_constant(&self) -> Result<(Self, Self)>;

    /// Tangent at the expansion point, in radians.
    fn tan_constant(&self) -> Result<Self> {
        let (s, c) = self.sin_cos_constant()?;
        Ok(s * c.inv().ok_or(Error::Domain)?)
    }

    /// Hyperbolic sine and cosine at the expansion point.
    fn sinh_cosh_constant(&self) -> Result<(Self, Self)> {
        let p = self.exp_constant()?;
        let q = (-self.clone()).exp_constant()?;
        let half = (self.one() + self.one()).inv().ok_or(Error::Domain)?;
        Ok(((p.clone() - q.clone()) * half.clone(), (p + q) * half))
    }

    /// Hyperbolic tangent at the expansion point.
    fn tanh_constant(&self) -> Result<Self> {
        let (s, c) = self.sinh_cosh_constant()?;
        Ok(s * c.inv().ok_or(Error::Domain)?)
    }

    /// Inverse sine in radians. The default supports the origin.
    fn asin_constant(&self) -> Result<Self> {
        self.is_zero().then(|| self.zero()).ok_or(Error::Domain)
    }

    /// Inverse cosine in radians. Requires an implementation with
    /// representable values at nonsingular expansion points.
    fn acos_constant(&self) -> Result<Self> {
        Err(Error::Domain)
    }

    /// Inverse tangent in radians. The default supports the origin.
    fn atan_constant(&self) -> Result<Self> {
        self.is_zero().then(|| self.zero()).ok_or(Error::Domain)
    }

    /// Inverse hyperbolic sine. The default supports the origin.
    fn asinh_constant(&self) -> Result<Self> {
        self.is_zero().then(|| self.zero()).ok_or(Error::Domain)
    }

    /// Inverse hyperbolic cosine at a nonsingular expansion point.
    fn acosh_constant(&self) -> Result<Self> {
        Err(Error::Domain)
    }

    /// Inverse hyperbolic tangent. The default supports the origin.
    fn atanh_constant(&self) -> Result<Self> {
        self.is_zero().then(|| self.zero()).ok_or(Error::Domain)
    }
}

impl TaylorCoefficient for Rational {
    fn exp_constant(&self) -> Result<Self> {
        self.is_zero().then_some(Self::ONE).ok_or(Error::Domain)
    }
    fn ln_constant(&self) -> Result<Self> {
        self.is_one().then_some(Self::ZERO).ok_or(Error::Domain)
    }
    fn sqrt_constant(&self) -> Result<Self> {
        if !self.is_positive() {
            return Err(Error::Domain);
        }
        Ok(Self::new(
            self.numerator().sqrt_exact().ok_or(Error::Domain)?,
            self.denominator().sqrt_exact().ok_or(Error::Domain)?,
        ))
    }
    fn sin_cos_constant(&self) -> Result<(Self, Self)> {
        self.is_zero()
            .then_some((Self::ZERO, Self::ONE))
            .ok_or(Error::Domain)
    }
}

#[cfg(feature = "float")]
impl TaylorCoefficient for crate::Float {
    fn exp_constant(&self) -> Result<Self> {
        self.checked_exp(self.precision(), crate::RoundingMode::Nearest)
    }
    fn ln_constant(&self) -> Result<Self> {
        self.checked_ln(self.precision(), crate::RoundingMode::Nearest)
    }
    fn sqrt_constant(&self) -> Result<Self> {
        if self.is_zero() {
            return Err(Error::Domain);
        }
        self.checked_sqrt(self.precision(), crate::RoundingMode::Nearest)
    }
    fn sin_cos_constant(&self) -> Result<(Self, Self)> {
        use crate::RoundingMode::Nearest;
        self.checked_sin_cos(self.precision(), Nearest)
    }
    fn tan_constant(&self) -> Result<Self> {
        self.checked_tan(self.precision(), crate::RoundingMode::Nearest)
    }
    fn sinh_cosh_constant(&self) -> Result<(Self, Self)> {
        use crate::RoundingMode::Nearest;
        Ok((
            self.checked_sinh(self.precision(), Nearest)?,
            self.checked_cosh(self.precision(), Nearest)?,
        ))
    }
    fn tanh_constant(&self) -> Result<Self> {
        self.checked_tanh(self.precision(), crate::RoundingMode::Nearest)
    }
    fn asin_constant(&self) -> Result<Self> {
        if self.abs() == self.one() {
            return Err(Error::Domain);
        }
        self.checked_asin(self.precision(), crate::RoundingMode::Nearest)
    }
    fn acos_constant(&self) -> Result<Self> {
        if self.abs() == self.one() {
            return Err(Error::Domain);
        }
        self.checked_acos(self.precision(), crate::RoundingMode::Nearest)
    }
    fn atan_constant(&self) -> Result<Self> {
        self.checked_atan(self.precision(), crate::RoundingMode::Nearest)
    }
    fn asinh_constant(&self) -> Result<Self> {
        self.checked_asinh(self.precision(), crate::RoundingMode::Nearest)
    }
    fn acosh_constant(&self) -> Result<Self> {
        if self == &self.one() {
            return Err(Error::Domain);
        }
        self.checked_acosh(self.precision(), crate::RoundingMode::Nearest)
    }
    fn atanh_constant(&self) -> Result<Self> {
        self.checked_atanh(self.precision(), crate::RoundingMode::Nearest)
    }
}

impl<T: TaylorCoefficient> Taylor<T> {
    /// Exponential via `y' = x' y`. For rational coefficients the constant
    /// term must be zero. Otherwise returns [`Error::Domain`].
    pub fn exp(&self) -> Result<Self> {
        let mut out = Self::constant(self.value().exp_constant()?, self.order());
        let one = self.value().one();
        if let Some(dx) = self.differentiate() {
            let terms = dx.active();
            for n in 1..=self.order() {
                let sum = convolution(terms, &out.coefficients[..n]);
                out.coefficients[n] = sum / multiple(&one, n);
            }
        }
        Ok(out)
    }

    /// Natural logarithm via `y' = x'/x`. Requires a positive constant
    /// term, exactly one over the rationals. Otherwise returns [`Error::Domain`].
    pub fn ln(&self) -> Result<Self> {
        let constant = self.value().ln_constant()?;
        let Some(dx) = self.differentiate() else {
            return Ok(Self::constant(constant, 0));
        };
        let truncated = Self::new(self.coefficients[..self.order()].to_vec());
        dx.checked_div(&truncated)?.antiderivative(constant)
    }

    /// Principal square root satisfying `y² = x`. Requires
    /// a strictly positive constant term with a square root in the field.
    /// Returns [`Error::Domain`] at zero even when a formal square root exists.
    pub fn sqrt(&self) -> Result<Self> {
        let root = self.value().sqrt_constant()?;
        let mut out = Self::constant(root, self.order());
        if T::EXACT
            && self.coefficients[1..]
                .iter()
                .filter(|x| !x.is_zero())
                .count()
                <= self.order() / 8
        {
            self.sparse_sqrt(&mut out);
            return Ok(out);
        }
        let divisor = out.value().clone() + out.value().clone();
        for n in 1..=self.order() {
            let mut v = self.coefficients[n].clone();
            if T::EXACT {
                // Off-diagonal terms occur in equal pairs.
                if n > 2 {
                    let sum =
                        convolution(&out.coefficients[1..n.div_ceil(2)], &out.coefficients[..n]);
                    v = v - (sum.clone() + sum);
                }
                if n.is_multiple_of(2) {
                    let middle = &out.coefficients[n / 2];
                    v = v - middle.clone() * middle.clone();
                }
            } else {
                for k in 1..n {
                    v = v - out.coefficients[k].clone() * out.coefficients[n - k].clone();
                }
            }
            out.coefficients[n] = v / divisor.clone();
        }
        Ok(out)
    }

    // When x is sparse, use 2x y' = x' y instead of squaring the
    // generally dense y. For each k > 0 the contribution to 2n x₀ yₙ
    // is (3k - 2n) xₖ y_{n-k}. Only exact characteristic-zero fields
    // use this recurrence, which can involve substantial cancellation.
    fn sparse_sqrt(&self, out: &mut Self) {
        let one = self.value().one();
        let two = one.clone() + one;
        let three = two.clone() + self.value().one();
        let terms: Vec<_> = self
            .coefficients
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, x)| !x.is_zero())
            .map(|(k, x)| (k, x, multiple(&three, k)))
            .collect();
        if terms.is_empty() {
            return;
        }
        let mut twice_n = self.value().zero();
        for n in 1..=self.order() {
            twice_n = twice_n + two.clone();
            let mut sum = self.value().zero();
            for &(k, x, ref triple_k) in &terms {
                if k > n {
                    break;
                }
                let y = &out.coefficients[n - k];
                if !y.is_zero() {
                    sum = sum + (triple_k.clone() - twice_n.clone()) * x.clone() * y.clone();
                }
            }
            if !sum.is_zero() {
                out.coefficients[n] = sum / (twice_n.clone() * self.value().clone());
            }
        }
    }

    /// Sine and cosine in radians via their coupled differential equations.
    /// For rational coefficients the constant term must be zero.
    pub fn sin_cos(&self) -> Result<(Self, Self)> {
        Ok(self.coupled(self.value().sin_cos_constant()?, false))
    }

    /// Sine in radians, with the same domain as [`Self::sin_cos`].
    pub fn sin(&self) -> Result<Self> {
        self.sin_cos().map(|(s, _)| s)
    }

    /// Cosine in radians, with the same domain as [`Self::sin_cos`].
    pub fn cos(&self) -> Result<Self> {
        self.sin_cos().map(|(_, c)| c)
    }
}

fn convolution<T: Ring>(left: &[T], right: &[T]) -> T {
    let mut sum = left[0].zero();
    for (a, b) in left.iter().zip(right.iter().rev()) {
        if !T::EXACT || (!a.is_zero() && !b.is_zero()) {
            sum = sum + a.clone() * b.clone();
        }
    }
    sum
}
