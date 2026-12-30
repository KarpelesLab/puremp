//! Interval arithmetic with outward rounding (verified computing).
//!
//! An [`Interval`] `[lo, hi]` encloses a set of reals. Every operation rounds
//! the lower endpoint toward −∞ and the upper endpoint toward +∞, so the result
//! provably contains the true result of the operation applied to any members of
//! the operands — the fundamental theorem of interval arithmetic. This gives
//! rigorous error bounds on floating-point computations.
//!
//! Elementary functions use directed endpoint rounding and include
//! any interior extrema. Checked methods report an error when a pole
//! occurs anywhere in the interval or certification exceeds its budget.
//!
//! ```
//! use puremp::{Error, Float, Interval, RoundingMode::Nearest};
//! let a = Float::from_f64(1.0, 80, Nearest);
//! let b = Float::from_f64(2.0, 80, Nearest);
//! let x = Interval::new(a.clone(), b, 80);
//! assert_eq!(x.sin().upper(), &a); // π/2 is in the interval
//! assert!(matches!(x.checked_tan(), Err(Error::Domain)));
//! ```

mod certified;
mod elementary;
mod refine;
mod special;
pub use refine::CertifiedZero;

use core::fmt;

use crate::float::{Float, RoundingMode};
use crate::int::Sign;

const DOWN: RoundingMode = RoundingMode::TowardNegative;
const UP: RoundingMode = RoundingMode::TowardPositive;

/// A closed real interval `[lo, hi]` with [`Float`] endpoints.
#[derive(Clone)]
pub struct Interval {
    lo: Float,
    hi: Float,
    precision: u64,
}

fn fmin(a: Float, b: Float) -> Float {
    if a <= b { a } else { b }
}
fn fmax(a: Float, b: Float) -> Float {
    if a >= b { a } else { b }
}

// Infinite endpoints describe limits of real values, so the endpoint of a
// product by an exact zero is still zero.
fn mul_endpoint(a: &Float, b: &Float, p: u64, mode: RoundingMode) -> Float {
    if (a.is_zero() && b.is_infinite()) || (a.is_infinite() && b.is_zero()) {
        Float::zero(p)
    } else {
        a.mul(b, p, mode)
    }
}

enum IntervalSign {
    Nonnegative,
    Nonpositive,
    Mixed,
}

impl Interval {
    /// Builds `[lo, hi]` at the given working precision. The endpoints are used
    /// as given (assumed already correctly rounded outward).
    pub fn new(lo: Float, hi: Float, precision: u64) -> Interval {
        Interval { lo, hi, precision }
    }

    /// Builds the degenerate interval `[x, x]`.
    pub fn point(x: Float) -> Interval {
        let precision = x.precision();
        Interval {
            lo: x.clone(),
            hi: x,
            precision,
        }
    }

    /// Builds the tightest interval enclosing a rational at `precision` bits.
    pub fn from_rational(r: &crate::rational::Rational, precision: u64) -> Interval {
        Interval {
            lo: Float::from_rational(r, precision, DOWN),
            hi: Float::from_rational(r, precision, UP),
            precision,
        }
    }

    /// Returns the lower endpoint.
    #[inline]
    pub fn lower(&self) -> &Float {
        &self.lo
    }

    /// Returns the upper endpoint.
    #[inline]
    pub fn upper(&self) -> &Float {
        &self.hi
    }

    /// Returns the working precision.
    #[inline]
    pub fn precision(&self) -> u64 {
        self.precision
    }

    /// Returns `true` if `x` lies between the endpoints, including either endpoint.
    pub fn contains(&self, x: &Float) -> bool {
        &self.lo <= x && x <= &self.hi
    }

    /// Returns `true` if the interval contains zero.
    pub fn contains_zero(&self) -> bool {
        self.contains(&Float::zero(self.precision))
    }

    /// Returns an upper bound on the width `hi − lo`.
    pub fn width(&self) -> Float {
        self.hi.sub(&self.lo, self.precision, UP)
    }

    /// Returns the midpoint (rounded to nearest).
    pub fn midpoint(&self) -> Float {
        self.midpoint_at(self.precision)
    }

    pub(crate) fn midpoint_at(&self, precision: u64) -> Float {
        if !self.lo.is_finite() || !self.hi.is_finite() {
            return self.lo.add(&self.hi, precision, RoundingMode::Nearest);
        }
        self.lo
            .checked_midpoint(&self.hi, precision, RoundingMode::Nearest)
            .expect("Float exponent out of range")
    }

    fn prec(&self, rhs: &Interval) -> u64 {
        self.precision.max(rhs.precision)
    }

    fn sign(&self) -> IntervalSign {
        if self.lo.sign() != Sign::Negative {
            IntervalSign::Nonnegative
        } else if self.hi.sign() != Sign::Positive {
            IntervalSign::Nonpositive
        } else {
            IntervalSign::Mixed
        }
    }

    /// Returns `self + rhs`.
    pub fn add(&self, rhs: &Interval) -> Interval {
        let p = self.prec(rhs);
        Interval {
            lo: self.lo.add(&rhs.lo, p, DOWN),
            hi: self.hi.add(&rhs.hi, p, UP),
            precision: p,
        }
    }

    /// Returns `self - rhs`.
    pub fn sub(&self, rhs: &Interval) -> Interval {
        let p = self.prec(rhs);
        Interval {
            lo: self.lo.sub(&rhs.hi, p, DOWN),
            hi: self.hi.sub(&rhs.lo, p, UP),
            precision: p,
        }
    }

    /// Returns `-self`.
    pub fn neg(&self) -> Interval {
        Interval {
            lo: self.hi.neg(),
            hi: self.lo.neg(),
            precision: self.precision,
        }
    }

    /// Returns `self · rhs`.
    pub fn mul(&self, rhs: &Interval) -> Interval {
        use IntervalSign::{Mixed, Nonnegative, Nonpositive};

        let p = self.prec(rhs);
        let (a, b, c, d) = (&self.lo, &self.hi, &rhs.lo, &rhs.hi);
        if [a, b, c, d].iter().any(|v| v.is_nan()) {
            return Interval::point(Float::nan(p));
        }
        let ((l1, l2), (h1, h2)) = match (self.sign(), rhs.sign()) {
            (Nonnegative, Nonnegative) => ((a, c), (b, d)),
            (Nonnegative, Nonpositive) => ((b, c), (a, d)),
            (Nonnegative, Mixed) => ((b, c), (b, d)),
            (Nonpositive, Nonnegative) => ((a, d), (b, c)),
            (Nonpositive, Nonpositive) => ((b, d), (a, c)),
            (Nonpositive, Mixed) => ((a, d), (a, c)),
            (Mixed, Nonnegative) => ((a, d), (b, d)),
            (Mixed, Nonpositive) => ((b, c), (a, c)),
            (Mixed, Mixed) => {
                let lo = fmin(mul_endpoint(a, d, p, DOWN), mul_endpoint(b, c, p, DOWN));
                let hi = fmax(mul_endpoint(a, c, p, UP), mul_endpoint(b, d, p, UP));
                return Interval::new(lo, hi, p);
            }
        };
        let lo = mul_endpoint(l1, l2, p, DOWN);
        let hi = mul_endpoint(h1, h2, p, UP);
        Interval::new(lo, hi, p)
    }

    /// Returns `self / rhs`. Panics if `rhs` contains zero.
    pub fn div(&self, rhs: &Interval) -> Interval {
        self.checked_div(rhs)
            .expect("Interval::div: divisor interval contains zero")
    }

    /// Returns `self / rhs`, or `None` when `rhs` contains zero.
    pub fn checked_div(&self, rhs: &Interval) -> Option<Interval> {
        if rhs.contains_zero() {
            return None;
        }
        let p = self.prec(rhs);
        if [&self.lo, &self.hi, &rhs.lo, &rhs.hi]
            .iter()
            .any(|v| v.is_nan())
        {
            return Some(Interval::point(Float::nan(p)));
        }
        let (lo, hi, near, far) = if rhs.lo.sign() == Sign::Positive {
            (&self.lo, &self.hi, &rhs.lo, &rhs.hi)
        } else {
            (&self.hi, &self.lo, &rhs.hi, &rhs.lo)
        };
        let sign = near.sign();
        let lo_den = if lo.sign() == -sign { near } else { far };
        let hi_den = if hi.sign() == sign { near } else { far };
        Some(Interval::new(
            lo.div(lo_den, p, DOWN),
            hi.div(hi_den, p, UP),
            p,
        ))
    }

    /// Encloses the square roots of the nonnegative members of `self`.
    /// An interval strictly below zero yields NaN endpoints.
    pub fn sqrt(&self) -> Interval {
        let lo = if self.lo.sign() == Sign::Negative && self.hi >= Float::zero(self.precision) {
            Float::zero(self.precision)
        } else {
            self.lo.sqrt(self.precision, DOWN)
        };
        Interval {
            lo,
            hi: self.hi.sqrt(self.precision, UP),
            precision: self.precision,
        }
    }

    /// Returns the intersection, or `None` if the intervals are disjoint.
    pub fn intersect(&self, rhs: &Interval) -> Option<Interval> {
        let p = self.prec(rhs);
        let lo = fmax(self.lo.clone(), rhs.lo.clone());
        let hi = fmin(self.hi.clone(), rhs.hi.clone());
        if lo <= hi {
            Some(Interval {
                lo,
                hi,
                precision: p,
            })
        } else {
            None
        }
    }

    /// Returns the convex hull (smallest interval containing both).
    pub fn hull(&self, rhs: &Interval) -> Interval {
        Interval {
            lo: fmin(self.lo.clone(), rhs.lo.clone()),
            hi: fmax(self.hi.clone(), rhs.hi.clone()),
            precision: self.prec(rhs),
        }
    }
}

impl fmt::Display for Interval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {}]", self.lo, self.hi)
    }
}

impl fmt::Debug for Interval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Interval[{:?}, {:?}]", self.lo, self.hi)
    }
}

macro_rules! iv_binop {
    ($tr:ident, $m:ident, $atr:ident, $am:ident) => {
        impl core::ops::$tr for Interval {
            type Output = Interval;
            #[inline]
            fn $m(self, rhs: Interval) -> Interval {
                Interval::$m(&self, &rhs)
            }
        }
        impl core::ops::$tr<&Interval> for &Interval {
            type Output = Interval;
            #[inline]
            fn $m(self, rhs: &Interval) -> Interval {
                Interval::$m(self, rhs)
            }
        }
        impl core::ops::$atr for Interval {
            #[inline]
            fn $am(&mut self, rhs: Interval) {
                *self = Interval::$m(self, &rhs);
            }
        }
    };
}

iv_binop!(Add, add, AddAssign, add_assign);
iv_binop!(Sub, sub, SubAssign, sub_assign);
iv_binop!(Mul, mul, MulAssign, mul_assign);
iv_binop!(Div, div, DivAssign, div_assign);

impl core::ops::Neg for Interval {
    type Output = Interval;
    #[inline]
    fn neg(self) -> Interval {
        Interval::neg(&self)
    }
}
