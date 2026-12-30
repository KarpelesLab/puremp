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
//! certified within the checked scalar function's budget. Power and root
//! recurrences track intermediate scales separately. Other recurrences
//! require intermediate exponents to fit in `i64`. For high derivatives,
//! allow extra precision for cancellation.

#![doc = include_str!("../docs/series.md")]

use alloc::{vec, vec::Vec};

use crate::{Error, Field, Rational, Result, Ring};

mod composition;
mod functions;
mod implicit;
mod ode;
mod pade;
mod power;
mod recurrence;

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
fn multiple<T: Ring>(value: &T, n: usize) -> T {
    unsigned_multiple(value, n as u128)
}

fn unsigned_multiple<T: Ring>(value: &T, mut n: u128) -> T {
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
        recurrence::quotient(self.coefficients(), &rhs.active()[1..], &inv).map(Self::new)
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

    /// Integer in the coefficient field at the working precision.
    /// Recurrence weights may be large even at low Taylor orders.
    fn integer_constant(&self, n: i128) -> Self {
        let y = unsigned_multiple(&self.one(), n.unsigned_abs());
        if n < 0 { -y } else { y }
    }

    /// Real power at a nonzero expansion point for a reduced exponent
    /// `p/q`, with `q > 0`. The default supports the center one.
    fn pow_ratio_constant(&self, _p: i32, _q: u32) -> Result<Self> {
        (*self == self.one())
            .then(|| self.one())
            .ok_or(Error::Domain)
    }

    /// One step of a power recurrence. Compute
    /// `(start + sum(w * x * y)) / (scale * self)` in the supplied order.
    /// Implementations with bounded exponents can carry a wider scale.
    fn power_coefficient<'a>(
        &self,
        start: Self,
        terms: impl Iterator<Item = (i128, &'a Self, &'a Self)>,
        scale: i128,
    ) -> Result<Self>
    where
        Self: 'a,
    {
        if self.is_zero() || scale == 0 {
            return Err(Error::DivisionByZero);
        }
        let sum = terms.fold(start, |v, (w, x, y)| {
            v + self.integer_constant(w) * x.clone() * y.clone()
        });
        Ok(if sum.is_zero() {
            sum
        } else {
            sum / (self.integer_constant(scale) * self.clone())
        })
    }

    /// Principal real Lambert W at the expansion point.
    /// The default supports zero.
    fn lambert_w_constant(&self) -> Result<Self> {
        self.is_zero().then(|| self.zero()).ok_or(Error::Domain)
    }

    /// Lower real Lambert W at the expansion point.
    fn lambert_wm1_constant(&self) -> Result<Self> {
        Err(Error::Domain)
    }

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
    fn integer_constant(&self, n: i128) -> Self {
        Self::from(crate::Int::from(n))
    }
    fn pow_ratio_constant(&self, p: i32, q: u32) -> Result<Self> {
        power::rational_constant(self, p, q)
    }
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
    fn integer_constant(&self, n: i128) -> Self {
        Self::from_int(
            &crate::Int::from(n),
            self.precision(),
            crate::RoundingMode::Nearest,
        )
    }
    fn pow_ratio_constant(&self, p: i32, q: u32) -> Result<Self> {
        power::float_constant(self, p, q)
    }
    fn power_coefficient<'a>(
        &self,
        start: Self,
        terms: impl Iterator<Item = (i128, &'a Self, &'a Self)>,
        scale: i128,
    ) -> Result<Self>
    where
        Self: 'a,
    {
        power::float_coefficient(self, start, terms, scale)
    }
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
    fn lambert_w_constant(&self) -> Result<Self> {
        self.checked_lambert_w(self.precision(), crate::RoundingMode::Nearest)
    }
    fn lambert_wm1_constant(&self) -> Result<Self> {
        self.checked_lambert_wm1(self.precision(), crate::RoundingMode::Nearest)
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
            if recurrence::blocked(out.coefficients.len(), terms) {
                return recurrence::ode(&out.coefficients, terms).map(Self::new);
            }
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
            self.power_recurrence(&mut out, 1, 2)?;
            return Ok(out);
        }
        if !T::EXACT {
            for n in 1..=self.order() {
                let terms = (1..n).map(|k| (-1, &out.coefficients[k], &out.coefficients[n - k]));
                out.coefficients[n] =
                    out.value()
                        .power_coefficient(self.coefficients[n].clone(), terms, 2)?;
            }
            return Ok(out);
        }
        let divisor = out.value().clone() + out.value().clone();
        for n in 1..=self.order() {
            let mut v = self.coefficients[n].clone();
            // Off-diagonal terms occur in equal pairs.
            if n > 2 {
                let sum = convolution(&out.coefficients[1..n.div_ceil(2)], &out.coefficients[..n]);
                v = v - (sum.clone() + sum);
            }
            if n.is_multiple_of(2) {
                let middle = &out.coefficients[n / 2];
                v = v - middle.clone() * middle.clone();
            }
            out.coefficients[n] = v / divisor.clone();
        }
        Ok(out)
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
