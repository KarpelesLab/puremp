//! Generic complex numbers `re + im·i`.
//!
//! [`Complex`] is parameterized over the component type, so it composes with any
//! of the crate's numeric types that expose the relevant operators:
//! `Complex<Int>` (Gaussian integers), `Complex<Rational>`, `Complex<Dyadic>`,
//! `Complex<Decimal>`, and `Complex<Float>` / `Complex<FixedFloat>` for inexact
//! complex. `Complex<Float>` additionally carries a full analytic suite —
//! `abs`/`arg`, `exp`, `ln`, `sqrt`, `pow`, the trigonometric and hyperbolic
//! functions and their inverses.
//!
//! Addition, subtraction, multiplication, negation, and conjugation need only
//! `+ - *` on the component type; complex division additionally needs `/`, so it
//! is available for field-like components (`Rational`, `Decimal`, `FixedFloat`)
//! but not for `Int`.

//!
//! With `float`, `checked_mul`, `checked_div` and `checked_fma` round
//! each component once. The same applies to vector sums, dot products
//! and Hermitian inner products. The latter conjugate the first vector.
//!
//! With `float`, checked elementary functions on `Complex<Float>` use
//! certified enclosures. Components are rounded independently in the
//! requested direction. Signed zeros select the side of a branch cut.
//! For example, `sqrt(-4 - 0i)` gives `0 - 2i`.
//!
//! Nonfinite inputs, poles and zero precision give [`crate::Error::Domain`].
//! [`crate::Error::ResourceLimit`] covers stored input exponent magnitudes
//! above `2^56`, or a rounding decision unresolved within 4128 bits beyond
//! the larger of the input and requested precisions (capped at `2^24`
//! working bits). Real primitives can use additional internal guard bits.
//! [`crate::Error::Overflow`] covers unrepresentable intermediate exponents.
//!
//! Checked special functions include erf, erfc, erfi, Dawson's integral
//! and integer-order Bessel J and I. These methods bound the leading
//! exponents of nonzero input components by ±65536. They also reserve
//! argument-dependent precision for cancellation before refinement.
//! For inputs off the axes, the sum of absolute components is at most
//! 32 for the error functions and Dawson, and 4096 for the Bessel pair.
//!
//! Gamma, log gamma, Riemann zeta and principal Lambert W use up to
//! 8192 working bits in their complex algorithms. Log gamma follows
//! the branch real on the positive axis, with an unwrapped phase.
//! An imaginary −0 selects the lower lip of the cuts of log gamma
//! and Lambert W. See each method for argument limits.
//!
//! ```
//! # #[cfg(feature = "float")] {
//! use puremp::{Complex, Float, RoundingMode::Nearest};
//! let z = Complex::new(Float::from_f64(-4., 80, Nearest), Float::neg_zero(80));
//! let root = z.checked_sqrt(120, Nearest).unwrap();
//! assert!(root.re.is_zero());
//! assert_eq!(root.im.to_f64(), -2.);
//! # }
//! ```
#[cfg(feature = "float")]
pub(crate) mod certified;
#[cfg(feature = "float")]
mod division;

use core::fmt;
use core::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number with components of type `T`: `re + im·i`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Complex<T> {
    /// The real part.
    pub re: T,
    /// The imaginary part.
    pub im: T,
}

impl<T> Complex<T> {
    /// Builds `re + im·i`.
    #[inline]
    pub const fn new(re: T, im: T) -> Complex<T> {
        Complex { re, im }
    }
}

impl<T: Default> Complex<T> {
    /// Builds a real value `re + 0·i`.
    #[inline]
    pub fn from_real(re: T) -> Complex<T> {
        Complex {
            re,
            im: T::default(),
        }
    }

    /// The imaginary unit `i` (requires a `One`-like value); built from `one`.
    #[inline]
    pub fn imaginary(one: T) -> Complex<T> {
        Complex {
            re: T::default(),
            im: one,
        }
    }
}

impl<T: Default + PartialEq> Complex<T> {
    /// Returns `true` if both components are zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.re == T::default() && self.im == T::default()
    }

    /// Returns `true` if the imaginary part is zero (a real value).
    #[inline]
    pub fn is_real(&self) -> bool {
        self.im == T::default()
    }
}

impl<T> Complex<T>
where
    T: Clone + Neg<Output = T>,
{
    /// Returns the complex conjugate `re − im·i`.
    #[inline]
    pub fn conj(&self) -> Complex<T> {
        Complex {
            re: self.re.clone(),
            im: -self.im.clone(),
        }
    }
}

impl<T> Complex<T>
where
    T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    /// Returns `self + rhs`.
    pub fn add(&self, rhs: &Complex<T>) -> Complex<T> {
        Complex {
            re: self.re.clone() + rhs.re.clone(),
            im: self.im.clone() + rhs.im.clone(),
        }
    }

    /// Returns `self - rhs`.
    pub fn sub(&self, rhs: &Complex<T>) -> Complex<T> {
        Complex {
            re: self.re.clone() - rhs.re.clone(),
            im: self.im.clone() - rhs.im.clone(),
        }
    }

    /// Returns `self · rhs`.
    pub fn mul(&self, rhs: &Complex<T>) -> Complex<T> {
        let ac = self.re.clone() * rhs.re.clone();
        let bd = self.im.clone() * rhs.im.clone();
        let ad = self.re.clone() * rhs.im.clone();
        let bc = self.im.clone() * rhs.re.clone();
        Complex {
            re: ac - bd,
            im: ad + bc,
        }
    }

    /// Returns the squared magnitude `re² + im²` (the field norm; for
    /// `Complex<Int>` this is the Gaussian-integer norm).
    pub fn norm_sqr(&self) -> T {
        self.re.clone() * self.re.clone() + self.im.clone() * self.im.clone()
    }
}

impl<T> Complex<T>
where
    T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Neg<Output = T>,
{
    /// Returns `-self`.
    #[inline]
    pub fn neg(&self) -> Complex<T> {
        Complex {
            re: -self.re.clone(),
            im: -self.im.clone(),
        }
    }
}

impl<T> Complex<T>
where
    T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    /// Returns `self / rhs = self · conj(rhs) / |rhs|²`. Requires a divisible
    /// component type (not available for `Complex<Int>`). This generic
    /// formula rounds each scalar operation separately. For `Complex<Float>`,
    /// use `checked_div` or `div_rounded` to round each component once.
    pub fn div(&self, rhs: &Complex<T>) -> Complex<T> {
        let denom = rhs.re.clone() * rhs.re.clone() + rhs.im.clone() * rhs.im.clone();
        let re =
            (self.re.clone() * rhs.re.clone() + self.im.clone() * rhs.im.clone()) / denom.clone();
        let im = (self.im.clone() * rhs.re.clone() - self.re.clone() * rhs.im.clone()) / denom;
        Complex { re, im }
    }
}

impl<T> fmt::Display for Complex<T>
where
    T: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} + {}i", self.re, self.im)
    }
}

macro_rules! complex_binop {
    ($tr:ident, $m:ident, $bound:path, $atr:ident, $am:ident) => {
        // All four owned/borrowed operand combinations, so `a op b`, `a op &b`,
        // `&a op b`, and `&a op &b` all work.
        impl<T> core::ops::$tr<Complex<T>> for Complex<T>
        where
            T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + $bound,
        {
            type Output = Complex<T>;
            #[inline]
            fn $m(self, rhs: Complex<T>) -> Complex<T> {
                Complex::$m(&self, &rhs)
            }
        }
        impl<T> core::ops::$tr<&Complex<T>> for Complex<T>
        where
            T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + $bound,
        {
            type Output = Complex<T>;
            #[inline]
            fn $m(self, rhs: &Complex<T>) -> Complex<T> {
                Complex::$m(&self, rhs)
            }
        }
        impl<T> core::ops::$tr<Complex<T>> for &Complex<T>
        where
            T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + $bound,
        {
            type Output = Complex<T>;
            #[inline]
            fn $m(self, rhs: Complex<T>) -> Complex<T> {
                Complex::$m(self, &rhs)
            }
        }
        impl<T> core::ops::$tr<&Complex<T>> for &Complex<T>
        where
            T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + $bound,
        {
            type Output = Complex<T>;
            #[inline]
            fn $m(self, rhs: &Complex<T>) -> Complex<T> {
                Complex::$m(self, rhs)
            }
        }
        impl<T> core::ops::$atr<Complex<T>> for Complex<T>
        where
            T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + $bound,
        {
            #[inline]
            fn $am(&mut self, rhs: Complex<T>) {
                *self = Complex::$m(self, &rhs);
            }
        }
        impl<T> core::ops::$atr<&Complex<T>> for Complex<T>
        where
            T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + $bound,
        {
            #[inline]
            fn $am(&mut self, rhs: &Complex<T>) {
                *self = Complex::$m(self, rhs);
            }
        }
    };
}

// Add/Sub/Mul only need the ring operators (bound satisfied by the base three).
complex_binop!(Add, add, Mul<Output = T>, AddAssign, add_assign);
complex_binop!(Sub, sub, Mul<Output = T>, SubAssign, sub_assign);
complex_binop!(Mul, mul, Mul<Output = T>, MulAssign, mul_assign);
// Div additionally needs component division.
complex_binop!(Div, div, Div<Output = T>, DivAssign, div_assign);

impl<T> core::ops::Neg for Complex<T>
where
    T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Neg<Output = T>,
{
    type Output = Complex<T>;
    #[inline]
    fn neg(self) -> Complex<T> {
        Complex::neg(&self)
    }
}
impl<T> core::ops::Neg for &Complex<T>
where
    T: Clone + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Neg<Output = T>,
{
    type Output = Complex<T>;
    #[inline]
    fn neg(self) -> Complex<T> {
        Complex::neg(self)
    }
}

/// Inexact complex analysis on `Complex<Float>`. Every result uses the working
/// precision `max(re.precision(), im.precision())`, rounded to nearest, so no
/// precision argument is needed at the call site.
#[cfg(feature = "float")]
impl Complex<crate::float::Float> {
    fn working_precision(&self) -> u64 {
        self.re.precision().max(self.im.precision())
    }

    /// Magnitude rounded once, with no intermediate exponent overflow
    /// from squaring either component.
    pub fn abs(&self) -> crate::float::Float {
        self.re.hypot(
            &self.im,
            self.working_precision(),
            crate::float::RoundingMode::Nearest,
        )
    }

    /// Argument (phase) `arg(z) = atan2(im, re)`, in `[−π, π]`.
    /// A negative real with imaginary part `−0` has argument `−π`.
    pub fn arg(&self) -> crate::float::Float {
        self.im.atan2(
            &self.re,
            self.working_precision(),
            crate::float::RoundingMode::Nearest,
        )
    }

    /// `e^z = e^{re}·(cos(im) + i·sin(im))`.
    pub fn exp(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        let p = self.working_precision();
        // On either axis one factor is exactly one. Else keep guard
        // bits through the two products before returning to p bits.
        let w = if self.im.is_zero() || self.re.is_zero() {
            p
        } else {
            p + 24
        };
        let (sin, cos) = self.im.sin_cos(w, Nearest);
        let er = self.re.exp(w, Nearest);
        Complex {
            re: Float::mul(&er, &cos, p, Nearest),
            im: Float::mul(&er, &sin, p, Nearest),
        }
    }

    /// Principal logarithm `ln(z) = ln|z| + i·arg(z)`.
    pub fn ln(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        let p = self.working_precision();
        let (mut x, mut y) = (self.re.abs(), self.im.abs());
        if x < y {
            core::mem::swap(&mut x, &mut y);
        }
        let half = Float::from_f64(0.5, 1, Nearest);
        let re = if y.is_zero() {
            x.ln(p, Nearest)
        } else if x >= half && x <= Float::from_f64(1.5, 2, Nearest) {
            // Near the unit circle |z| can round to one even when ln|z|
            // is nonzero. Here x²−1 fits exactly in 2p+2 bits. Fuse the
            // second square into that difference before rounding.
            let d = x.fma(&x, &Float::from_f64(-1., 1, Nearest), 2 * p + 2, Nearest);
            let delta = y
                .checked_fma(&y, &d, p + 16, Nearest)
                .unwrap_or_else(|_| y.fma(&y, &d, p, Nearest));
            Float::mul(&delta.log1p(p, Nearest), &half, p, Nearest)
        } else {
            x.checked_hypot(&y, p + 16, Nearest)
                .unwrap_or_else(|_| self.abs())
                .ln(p, Nearest)
        };
        Self::new(re, self.arg())
    }

    /// Principal square root. The imaginary part inherits the sign of
    /// the input imaginary part, including signed zero on the branch cut.
    pub fn sqrt(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        let p = self.working_precision();
        let signed = |x: Float| {
            if self.im.is_sign_negative() {
                x.neg()
            } else {
                x
            }
        };
        if self.im.is_infinite() {
            return Self::new(Float::infinity(p), signed(Float::infinity(p)));
        }
        if self.re.is_infinite() {
            let small = if self.im.is_nan() {
                Float::nan(p)
            } else {
                Float::zero(p)
            };
            return if self.re.is_sign_negative() {
                Self::new(small, signed(Float::infinity(p)))
            } else {
                Self::new(Float::infinity(p), signed(small))
            };
        }
        if self.re.is_nan() || self.im.is_nan() {
            return Self::new(Float::nan(p), Float::nan(p));
        }
        let (big, small) = if self.im.is_zero() {
            (self.re.abs().sqrt(p, Nearest), Float::zero(p))
        } else {
            // For sqrt(x+iy) = u+iv, the larger absolute component is
            // sqrt((|z|+|x|)/2). Derive the other from 2uv=y to avoid
            // losing it in a subtraction of nearly equal magnitudes.
            let w = p + 16;
            let norm = self.re.hypot(&self.im, w, Nearest);
            let half = Float::from_f64(0.5, 1, Nearest);
            let sum = Float::add(&norm, &self.re.abs(), w, Nearest);
            let big = Float::mul(&sum, &half, w, Nearest).sqrt(w, Nearest);
            let small = Float::div(
                &self.im.abs(),
                &Float::add(&big, &big, w, Nearest),
                p,
                Nearest,
            );
            (big.round(p, Nearest), small)
        };
        if self.re.is_sign_negative() {
            Self::new(small, signed(big))
        } else {
            Self::new(big, signed(small))
        }
    }

    /// `z^w = exp(w·ln z)` (principal branch).
    pub fn pow(&self, w: &Complex<crate::float::Float>) -> Complex<crate::float::Float> {
        w.mul(&self.ln()).exp()
    }

    /// `sin(a+bi) = sin a·cosh b + i·cos a·sinh b`.
    pub fn sin(&self) -> Self {
        self.sin_cos().0
    }

    /// `cos(a+bi) = cos a·cosh b − i·sin a·sinh b`.
    pub fn cos(&self) -> Self {
        self.sin_cos().1
    }

    /// Sine and cosine sharing trigonometric argument reduction and
    /// one real exponential evaluation. The component products use guard
    /// bits. As with the other complex transcendentals, the final rounding
    /// is approximate.
    pub fn sin_cos(&self) -> (Self, Self) {
        Self::circular(&self.re, &self.im, self.working_precision())
    }

    fn circular(x: &crate::Float, y: &crate::Float, p: u64) -> (Self, Self) {
        use crate::{Float, RoundingMode::Nearest};
        let w = p + 24;
        let (s, c) = x.sin_cos(if y.is_zero() { p } else { w }, Nearest);
        let (sh, ch) = if x.is_zero() || y.is_zero() || !y.is_finite() {
            (y.sinh(p, Nearest), y.cosh(p, Nearest))
        } else {
            // u = exp(|y|)-1. Form sinh from two terms of the same
            // sign, retaining all significant bits even for tiny y.
            let u = y.abs().expm1(w, Nearest);
            let e = Float::add(&u, &Float::from_f64(1., 1, Nearest), w, Nearest);
            let a = Float::add(&u, &Float::div(&u, &e, w, Nearest), w, Nearest);
            let sh = Float::mul(&a, &Float::from_f64(0.5, 1, Nearest), w, Nearest);
            let ch = Float::sub(&e, &sh, w, Nearest);
            (if y.is_sign_negative() { sh.neg() } else { sh }, ch)
        };
        (
            Self::new(
                Float::mul(&s, &ch, p, Nearest),
                Float::mul(&c, &sh, p, Nearest),
            ),
            Self::new(
                Float::mul(&c, &ch, p, Nearest),
                Float::mul(&s, &sh, p, Nearest).neg(),
            ),
        )
    }

    /// Complex product `a·b`, components rounded to `p` bits.
    fn cmul(a: &Complex<crate::float::Float>, b: &Complex<crate::float::Float>, p: u64) -> Self {
        use crate::float::{Float, RoundingMode::Nearest};
        let ac = Float::mul(&a.re, &b.re, p, Nearest);
        let bd = Float::mul(&a.im, &b.im, p, Nearest);
        let ad = Float::mul(&a.re, &b.im, p, Nearest);
        let bc = Float::mul(&a.im, &b.re, p, Nearest);
        Complex {
            re: Float::sub(&ac, &bd, p, Nearest),
            im: Float::add(&ad, &bc, p, Nearest),
        }
    }

    /// Complex sum `a+b`, components rounded to `p` bits.
    fn cadd(a: &Complex<crate::float::Float>, b: &Complex<crate::float::Float>, p: u64) -> Self {
        use crate::float::{Float, RoundingMode::Nearest};
        Complex {
            re: Float::add(&a.re, &b.re, p, Nearest),
            im: Float::add(&a.im, &b.im, p, Nearest),
        }
    }

    /// Complex quotient `a/b = a·conj(b)/|b|²`, components rounded to `p` bits.
    fn cdiv(a: &Complex<crate::float::Float>, b: &Complex<crate::float::Float>, p: u64) -> Self {
        a.div_rounded(b, p, crate::float::RoundingMode::Nearest)
    }

    /// Multiply by the imaginary unit: `i·z = −z.im + z.re·i` (exact — a swap
    /// and a negation, no rounding).
    fn mul_i(z: &Complex<crate::float::Float>) -> Self {
        Complex {
            re: crate::float::Float::neg(&z.im),
            im: z.re.clone(),
        }
    }

    /// Multiply by `−i`: `−i·z = z.im − z.re·i` (exact).
    fn mul_neg_i(z: &Complex<crate::float::Float>) -> Self {
        Complex {
            re: z.im.clone(),
            im: crate::float::Float::neg(&z.re),
        }
    }

    /// Round both components to `p` bits (used to bring a guard-precision
    /// intermediate back to the working precision).
    fn round_to(z: &Complex<crate::float::Float>, p: u64) -> Self {
        use crate::float::RoundingMode::Nearest;
        Complex {
            re: z.re.round(p, Nearest),
            im: z.im.round(p, Nearest),
        }
    }

    /// Tangent. The scaled formula preserves the small real component
    /// even when `sinh(im)` and `cosh(im)` round to the same value.
    pub fn tan(&self) -> Self {
        Self::tangent(&self.re, &self.im, self.working_precision(), false)
    }

    /// Cotangent. Poles at `z = kπ`.
    pub fn cot(&self) -> Self {
        Self::tangent(&self.re, &self.im, self.working_precision(), true)
    }

    fn tangent(x: &crate::Float, y: &crate::Float, p: u64, cot: bool) -> Self {
        use crate::{Float, RoundingMode::Nearest};
        let w = p + 24;
        if !cot && y.is_zero() {
            return Self::new(x.tan(p, Nearest), y.round(p, Nearest));
        }
        if !cot && x.is_zero() {
            return Self::new(x.round(p, Nearest), y.tanh(p, Nearest));
        }
        let one = Float::from_f64(1., 1, Nearest);
        let ay = y.abs();
        if ay < one {
            // Near a pole the denominator can be arbitrarily small.
            // Keep its products exact through the complex division.
            let (s, c) = Self::circular(x, y, w);
            return if cot {
                Self::cdiv(&c, &s, p)
            } else {
                Self::cdiv(&s, &c, p)
            };
        }
        // Divide numerator and denominator by exp(2|y|)/4.
        // t = exp(-2|y|) <= exp(-2), so neither 1-t nor 1-t²
        // suffers cancellation. The real numerator is 4t sin x cos x.
        let (s, c) = x.sin_cos(w, Nearest);
        let twice = Float::add(&ay, &ay, w, Nearest);
        let t = twice.neg().exp(w, Nearest);
        let four_t = Float::mul(&t, &Float::from_f64(4., 1, Nearest), w, Nearest);
        let u = Float::sub(&one, &t, w, Nearest);
        let trig = if cot { &s } else { &c };
        let square = Float::mul(trig, trig, w, Nearest);
        let d = four_t.fma(&square, &Float::mul(&u, &u, w, Nearest), w, Nearest);
        let real = Float::mul(&four_t, &Float::mul(&s, &c, w, Nearest), w, Nearest);
        let imag = Float::neg(&t).fma(&t, &one, w, Nearest);
        let im = Float::div(&imag, &d, p, Nearest);
        Self::new(
            Float::div(&real, &d, p, Nearest),
            if y.is_sign_negative() ^ cot {
                im.neg()
            } else {
                im
            },
        )
    }

    /// Hyperbolic sine of a complex argument.
    pub fn sinh(&self) -> Self {
        self.sinh_cosh().0
    }

    /// Hyperbolic cosine of a complex argument.
    pub fn cosh(&self) -> Self {
        self.sinh_cosh().1
    }

    /// Hyperbolic sine and cosine with common intermediate values.
    pub fn sinh_cosh(&self) -> (Self, Self) {
        let (s, c) = Self::circular(&self.im, &self.re, self.working_precision());
        (Self::new(s.im, s.re), Self::new(c.re, c.im.neg()))
    }

    /// Hyperbolic tangent using the scaled tangent of `im + i·re`.
    pub fn tanh(&self) -> Self {
        let t = Self::tangent(&self.im, &self.re, self.working_precision(), false);
        Self::new(t.im, t.re)
    }

    // Avoid cancellation in the logarithm for large negative real inputs
    // and in π/2 − asin(x) close to x = 1. On the cuts use the same
    // principal values as the formula with √(1−x²) on the positive i axis.
    fn real_asin_acos(&self, cosine: bool) -> Self {
        use crate::float::{Float, RoundingMode::Nearest};
        let p = self.working_precision();
        let one = Float::from_f64(1., 1, Nearest);
        let x = self.re.abs();
        if x <= one {
            return if cosine {
                Self::new(self.re.acos(p, Nearest), self.im.round(p, Nearest).neg())
            } else {
                Self::new(self.re.asin(p, Nearest), self.im.round(p, Nearest))
            };
        }
        let negative = self.re.is_sign_negative();
        let edge = if negative { one.neg() } else { one };
        let re = if cosine {
            edge.acos(p, Nearest)
        } else {
            edge.asin(p, Nearest)
        };
        let im = x.acosh(p, Nearest);
        Self::new(re, if negative == cosine { im.neg() } else { im })
    }

    /// Principal inverse sine `asin z = −i·ln(iz + √(1−z²))`.
    ///
    /// Range: `Re ∈ [−π/2, π/2]`. Branch cuts along the real axis outside
    /// `[−1, 1]`, i.e. `(−∞, −1)` and `(1, ∞)` (DLMF §4.23), inherited from the
    /// principal `√` and `ln`.
    pub fn asin(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        if self.im.is_zero() && !self.re.is_nan() {
            return self.real_asin_acos(false);
        }
        let p = self.working_precision();
        let g = p + 16;
        let one = Float::from_f64(1.0, g, Nearest);
        let z2 = Self::cmul(self, self, g); // z²
        let one_minus = Complex {
            // 1 − z²
            re: Float::sub(&one, &z2.re, g, Nearest),
            // The imaginary component of 1 is +0. Subtract explicitly
            // so an exact zero takes the upper lip of the square-root cut.
            im: Float::sub(&Float::zero(g), &z2.im, g, Nearest),
        };
        let root = one_minus.sqrt(); // √(1−z²)
        let inner = Self::cadd(&Self::mul_i(self), &root, g); // iz + √(1−z²)
        Self::round_to(&Self::mul_neg_i(&inner.ln()), p)
    }

    /// Principal inverse cosine `acos z = π/2 − asin z`.
    ///
    /// Range: `Re ∈ [0, π]`. Branch cuts along the real axis outside `[−1, 1]`
    /// (DLMF §4.23).
    pub fn acos(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        if self.im.is_zero() && !self.re.is_nan() {
            return self.real_asin_acos(true);
        }
        let p = self.working_precision();
        let g = p + 16;
        let a = self.asin();
        let two = Float::from_f64(2.0, g, Nearest);
        let half_pi = Float::div(&Float::pi(g, Nearest), &two, g, Nearest);
        Self::round_to(
            &Complex {
                re: Float::sub(&half_pi, &a.re, g, Nearest),
                im: Float::neg(&a.im),
            },
            p,
        )
    }

    /// Principal inverse tangent `atan z = (i/2)·ln((i+z)/(i−z))`
    /// (equivalently `(1/2i)·ln((1+iz)/(1−iz))`).
    ///
    /// Range: `Re ∈ [−π/2, π/2]`. Branch cuts along the imaginary axis outside
    /// `[−i, i]`, i.e. `(−i∞, −i)` and `(i, i∞)` (DLMF §4.23).
    pub fn atan(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        let p = self.working_precision();
        let g = p + 16;
        let one = Float::from_f64(1.0, g, Nearest);
        let num = Complex {
            // i + z
            re: self.re.clone(),
            im: Float::add(&self.im, &one, g, Nearest),
        };
        let den = Complex {
            // i − z
            re: Float::neg(&self.re),
            im: Float::sub(&one, &self.im, g, Nearest),
        };
        let l = Self::cdiv(&num, &den, g).ln();
        // (i/2)·(l.re + i·l.im) = −l.im/2 + i·l.re/2
        let two = Float::from_f64(2.0, g, Nearest);
        Self::round_to(
            &Complex {
                re: Float::div(&Float::neg(&l.im), &two, g, Nearest),
                im: Float::div(&l.re, &two, g, Nearest),
            },
            p,
        )
    }

    /// Principal inverse hyperbolic sine `asinh z = ln(z + √(z²+1))`.
    ///
    /// Branch cuts along the imaginary axis outside `[−i, i]`, i.e. `(−i∞, −i)`
    /// and `(i, i∞)` (DLMF §4.37).
    pub fn asinh(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        let p = self.working_precision();
        let g = p + 16;
        let one = Float::from_f64(1.0, g, Nearest);
        let z2 = Self::cmul(self, self, g); // z²
        let z2p1 = Complex {
            // z² + 1
            re: Float::add(&z2.re, &one, g, Nearest),
            im: z2.im.clone(),
        };
        let inner = Self::cadd(self, &z2p1.sqrt(), g); // z + √(z²+1)
        Self::round_to(&inner.ln(), p)
    }

    /// Principal inverse hyperbolic cosine `acosh z = ln(z + √(z−1)·√(z+1))`.
    ///
    /// Range: `Im ∈ [−π, π]`, `Re ≥ 0`. Branch cut along the real axis on
    /// `(−∞, 1)` (DLMF §4.37). The two-factor `√(z−1)·√(z+1)` form selects the
    /// principal branch (unlike `√(z²−1)`).
    pub fn acosh(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        let p = self.working_precision();
        let g = p + 16;
        let one = Float::from_f64(1.0, g, Nearest);
        let zm1 = Complex {
            // z − 1
            re: Float::sub(&self.re, &one, g, Nearest),
            im: self.im.clone(),
        };
        let zp1 = Complex {
            // z + 1
            re: Float::add(&self.re, &one, g, Nearest),
            im: self.im.clone(),
        };
        let root = Self::cmul(&zm1.sqrt(), &zp1.sqrt(), g); // √(z−1)·√(z+1)
        let inner = Self::cadd(self, &root, g); // z + √(z−1)·√(z+1)
        Self::round_to(&inner.ln(), p)
    }

    /// Principal inverse hyperbolic tangent `atanh z = ½·ln((1+z)/(1−z))`.
    ///
    /// Branch cuts along the real axis outside `[−1, 1]`, i.e. `(−∞, −1)` and
    /// `(1, ∞)` (DLMF §4.37).
    pub fn atanh(&self) -> Complex<crate::float::Float> {
        use crate::float::{Float, RoundingMode::Nearest};
        let p = self.working_precision();
        let g = p + 16;
        let one = Float::from_f64(1.0, g, Nearest);
        let num = Complex {
            // 1 + z
            re: Float::add(&one, &self.re, g, Nearest),
            im: self.im.clone(),
        };
        let den = Complex {
            // 1 − z
            re: Float::sub(&one, &self.re, g, Nearest),
            im: Float::neg(&self.im),
        };
        let l = Self::cdiv(&num, &den, g).ln();
        let half = Float::from_f64(0.5, g, Nearest);
        Self::round_to(
            &Complex {
                re: Float::mul(&l.re, &half, g, Nearest),
                im: Float::mul(&l.im, &half, g, Nearest),
            },
            p,
        )
    }
}
