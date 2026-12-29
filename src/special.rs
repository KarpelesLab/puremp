//! Certified special functions, probability tails and inverse error functions.
//!
//! Methods on [`Float`] take a positive output precision in bits. Checked
//! methods certify rounding for Airy functions, integer-order Bessel functions,
//! inverse error functions, incomplete gamma and beta functions and their
//! regularized inverses. They also cover both real branches of Lambert W,
//! exponential, trigonometric, hyperbolic and Fresnel integrals, Legendre
//! elliptic integrals, Jacobi elliptic functions, Dawson’s integral, ₀F₁, ₁F₁, ₂F₁ and
//! generalized hypergeometric series, spherical Bessel functions,
//! Struve functions and classical orthogonal polynomials.
//! The shorter inverse error functions round to nearest. The shorter
//! incomplete gamma and beta functions use numerical approximations.
//! Use complementary methods for small upper tails.
//!
//! Inputs must be finite. Shape parameters must be positive. Invalid
//! arguments return [`Error::Domain`]. Leading binary exponents outside
//! ±65536 or working precisions above 2²⁴ bits return [`Error::ResourceLimit`].
//! Iterations are bounded. They can return [`Error::NoConvergence`] for
//! difficult inputs. Exponent overflow and checked elementary errors propagate.
//!
//! ```
//! use puremp::{Float, RoundingMode::Nearest};
//! let f = |x| Float::from_f64(x, 96, Nearest);
//! let a = f(1.);
//! assert_eq!(a.gamma_q(&f(100.), 96)?, f(-100.).exp(96, Nearest));
//! assert_eq!(a.regularized_beta(&f(2.), &f(0.5), 96)?, f(0.75));
//! # Ok::<(), puremp::Error>(())
//! ```
#![doc = include_str!("../docs/special.md")]

mod airy;
mod asymptotic;
pub(crate) mod bounds;
mod cylindrical;
mod dawson;
mod elliptic;
pub(crate) mod hyper;
mod integrals;
mod invert;
mod lambert;
mod orthogonal;
mod spherical;
mod tails;
mod trig_integrals;
#[cfg(feature = "stats")]
pub(crate) use tails::upper_series;

use crate::{
    Error, Float, Int, Result,
    RoundingMode::{self, Nearest, TowardNegative, TowardPositive},
};

fn num(i: u64, p: u64) -> Float {
    Float::from_int(&Int::from(i), p, Nearest)
}

fn work(p: u64, shapes: &[&Float], x: &Float) -> Result<u64> {
    if p == 0 || shapes.iter().any(|a| a.is_zero() || a.is_sign_negative()) {
        return Err(Error::Domain);
    }
    let mut w = p;
    let mut extra = 0;
    for (i, y) in shapes.iter().copied().chain([x]).enumerate() {
        if !y.is_finite() {
            return Err(Error::Domain);
        }
        w = w.max(y.precision());
        if let Some(e) = y.exponent() {
            let top = i128::from(e) + i128::from(y.precision()) - 1;
            if top.abs() > 65536 {
                return Err(Error::ResourceLimit);
            }
            if i < shapes.len() || top > 0 {
                extra = extra.max(top.unsigned_abs() as u64);
            }
        }
    }
    // A tiny shape can make a complementary probability very small.
    // Large shapes cost leading bits when subtracting log-gamma values.
    let w = w.saturating_add(extra + 48);
    if w > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Ok(w)
}

// Convergents for 1/(b0 + a1/(b1 + a2/(b2 + ...))). Forward recurrence
// avoids a made-up tiny denominator when a partial denominator vanishes.
fn fraction(b0: Float, mut terms: impl FnMut(u64) -> (Float, Float)) -> Result<Float> {
    let w = b0.precision();
    let (mut h0, mut h1) = (Float::zero(w), num(1, w));
    let (mut k0, mut k1) = (num(1, w), b0);
    let mut prev = None;
    let mut stable = 0;
    let tol = Float::from_int_exp(&Int::ONE, 12 - w as i64, w, Nearest);
    for i in 1..=64 * w + 256 {
        let (a, b) = terms(i);
        if a.is_zero() {
            return h1.checked_div(&k1, w, Nearest);
        }
        (h0, h1) = (h1.clone(), &b * &h1 + &a * h0);
        (k0, k1) = (k1.clone(), &b * &k1 + &a * k0);
        if k1.is_zero() {
            prev = None;
            stable = 0;
            continue;
        }
        let x = &h1 / &k1;
        if prev
            .as_ref()
            .is_some_and(|last: &Float| (&x - last).abs() <= &tol * x.abs())
        {
            stable += 1;
            if stable >= 2 {
                return Ok(x);
            }
        } else {
            stable = 0;
        }
        prev = Some(x);
    }
    Err(Error::NoConvergence)
}

fn gamma(a: &Float, x: &Float, p: u64, upper: bool, regular: bool) -> Result<Float> {
    let w = work(p, &[a], x)?;
    if x.is_sign_negative() && !x.is_zero() {
        return Err(Error::Domain);
    }
    let (a, x) = (a.round(w, Nearest), x.round(w, Nearest));
    let total = || {
        if regular {
            Ok(num(1, w))
        } else {
            a.checked_gamma(w, Nearest)
        }
    };
    if x.is_zero() {
        return if upper {
            Ok(total()?.round(p, Nearest))
        } else {
            Ok(Float::zero(p))
        };
    }
    let one = num(1, w);
    let direct_upper = x >= &a + &one;
    let mut power = &a * x.checked_ln(w, Nearest)? - &x;
    if regular {
        power = power - a.checked_ln_gamma(w, Nearest)?;
    }
    // DLMF 8.7.1 and 8.9.2. The series terms decrease on this side
    // of the switch, and the continued fraction gives the opposite tail.
    let factor = if direct_upper {
        let b0 = &x + &one - &a;
        fraction(b0.clone(), |i| {
            let n = num(i, w);
            (&n * (&a - &n), &b0 + num(2 * i, w))
        })?
    } else {
        let mut term = &one / &a;
        let mut sum = term.clone();
        let mut done = false;
        for i in 1..=64 * w + 256 {
            term = (&term * &x) / (&a + num(i, w));
            let next = &sum + &term;
            if next == sum {
                done = true;
                break;
            }
            sum = next;
        }
        if !done {
            return Err(Error::NoConvergence);
        }
        sum
    };
    let direct = power
        .checked_exp(w, Nearest)?
        .checked_mul(&factor, w, Nearest)?;
    let result = if upper == direct_upper {
        direct
    } else {
        total()? - direct
    };
    Ok(result.round(p, Nearest))
}

fn beta(a: &Float, b: &Float, x: &Float, p: u64, upper: bool, regular: bool) -> Result<Float> {
    let w = work(p, &[a, b], x)?;
    let one = num(1, w);
    if (x.is_sign_negative() && !x.is_zero()) || x > &one {
        return Err(Error::Domain);
    }
    let (mut a, mut b, mut x) = (
        a.round(w, Nearest),
        b.round(w, Nearest),
        x.round(w, Nearest),
    );
    let log_beta = |a: &Float, b: &Float| -> Result<Float> {
        Ok(
            a.checked_ln_gamma(w, Nearest)? + b.checked_ln_gamma(w, Nearest)?
                - (a + b).checked_ln_gamma(w, Nearest)?,
        )
    };
    let total = |a: &Float, b: &Float| {
        if regular {
            Ok(num(1, w))
        } else {
            log_beta(a, b)?.checked_exp(w, Nearest)
        }
    };
    if x.is_zero() || x == one {
        return if upper == x.is_zero() {
            Ok(total(&a, &b)?.round(p, Nearest))
        } else {
            Ok(Float::zero(p))
        };
    }
    let direct_upper = &x * (&a + &b + num(2, w)) > &a + &one;
    if direct_upper {
        core::mem::swap(&mut a, &mut b);
        x = &one - x;
    }
    let mut power = &a * x.checked_ln(w, Nearest)? + &b * x.neg().checked_log1p(w, Nearest)?;
    if regular {
        power = power - log_beta(&a, &b)?;
    }
    // DLMF 8.17.22. The symmetry switch keeps x away from the slow endpoint.
    let cf = fraction(one.clone(), |i| {
        let m = num(i / 2, w);
        let t = &a + num(i, w);
        let n = if i.is_multiple_of(2) {
            &m * (&b - &m)
        } else {
            -(&a + &m) * (&a + &b + &m)
        };
        (n * &x / (&t * (&t - &one)), one.clone())
    })?;
    let direct = power
        .checked_exp(w, Nearest)?
        .checked_mul(&cf, w, Nearest)?
        .checked_div(&a, w, Nearest)?;
    let result = if upper == direct_upper {
        direct
    } else {
        total(&a, &b)? - direct
    };
    Ok(result.round(p, Nearest))
}

fn inverse(x: &Float, p: u64, mode: RoundingMode, complement: bool) -> Result<Float> {
    let w = work(p, &[], x)?;
    let one = num(1, w);
    let half = Float::from_f64(0.5, w, Nearest);
    let x = x.round(w, Nearest);
    let (negative, tail, target) = if complement {
        if (x.is_sign_negative() && !x.is_zero()) || x > num(2, w) {
            return Err(Error::Domain);
        }
        let neg = x > one;
        let t = if neg { num(2, w) - x } else { x };
        if t <= half {
            (neg, true, t)
        } else {
            (neg, false, &one - t)
        }
    } else {
        if x.abs() > one {
            return Err(Error::Domain);
        }
        let t = x.abs();
        if t <= half {
            (x.is_sign_negative(), false, t)
        } else {
            (x.is_sign_negative(), true, &one - t)
        }
    };
    let sign = |y: Float| if negative { -y } else { y };
    if target.is_zero() {
        return Ok(sign(if tail {
            Float::infinity(p)
        } else {
            Float::zero(p)
        }));
    }
    // Sterbenz subtraction above leaves an exact dyadic target at w bits.
    // Thus a correctly rounded lower bound can only coincide with the
    // target when the true value is at least the target. Test the upper
    // bound in that one case to distinguish strict inequality from equality.
    let left = |y: &Float| -> Result<core::cmp::Ordering> {
        let at = |dir| {
            if tail {
                y.checked_erfc(w, dir)
            } else {
                y.checked_erf(w, dir)
            }
        };
        let mut order = at(TowardNegative)?.partial_cmp(&target).unwrap();
        if order.is_eq() {
            order = at(TowardPositive)?.partial_cmp(&target).unwrap();
        }
        Ok(if tail { order.reverse() } else { order })
    };
    // erf is concave on [0,1], so erf(2t) ≥ 2t·erf(1) > t for 0<t≤½.
    let mut lo = Float::zero(w);
    let mut hi = if tail { one } else { &target + &target };
    while tail && left(&hi)?.is_lt() {
        lo = hi;
        hi = &lo + &lo;
    }
    let rounded = |x: &Float| sign(x.clone()).round(p, mode);
    for i in 0..=w + 2 {
        if i >= p.saturating_sub(1) {
            let y = rounded(&lo);
            if y == rounded(&hi) {
                return Ok(y);
            }
        }
        let mid = (&lo + &hi) * &half;
        if mid == lo || mid == hi {
            break;
        }
        match left(&mid)? {
            core::cmp::Ordering::Less => lo = mid,
            core::cmp::Ordering::Greater => hi = mid,
            core::cmp::Ordering::Equal => return Ok(rounded(&mid)),
        }
    }
    Err(Error::ResourceLimit)
}

impl Float {
    /// Lower regularized incomplete gamma P(self,x) for self > 0 and x ≥ 0.
    pub fn gamma_p(&self, x: &Float, p: u64) -> Result<Float> {
        gamma(self, x, p, false, true)
    }
    /// Upper regularized incomplete gamma Q(self,x) for self > 0 and x ≥ 0.
    pub fn gamma_q(&self, x: &Float, p: u64) -> Result<Float> {
        gamma(self, x, p, true, true)
    }
    /// Lower incomplete gamma γ(self,x) for self > 0 and x ≥ 0.
    pub fn lower_incomplete_gamma(&self, x: &Float, p: u64) -> Result<Float> {
        gamma(self, x, p, false, false)
    }
    /// Upper incomplete gamma Γ(self,x) for self > 0 and x ≥ 0.
    pub fn upper_incomplete_gamma(&self, x: &Float, p: u64) -> Result<Float> {
        gamma(self, x, p, true, false)
    }
    /// Incomplete beta Bₓ(self,b) for positive shapes and 0 ≤ x ≤ 1.
    pub fn incomplete_beta(&self, b: &Float, x: &Float, p: u64) -> Result<Float> {
        beta(self, b, x, p, false, false)
    }
    /// Regularized incomplete beta Iₓ(self,b) for positive shapes and 0 ≤ x ≤ 1.
    pub fn regularized_beta(&self, b: &Float, x: &Float, p: u64) -> Result<Float> {
        beta(self, b, x, p, false, true)
    }
    /// Complement 1 − Iₓ(self,b), evaluating small right tails directly.
    pub fn regularized_beta_complement(&self, b: &Float, x: &Float, p: u64) -> Result<Float> {
        beta(self, b, x, p, true, true)
    }
    /// Inverse error function for −1 ≤ self ≤ 1, including infinite endpoints.
    pub fn erf_inv(&self, p: u64) -> Result<Float> {
        self.checked_erf_inv(p, Nearest)
    }
    /// Inverse complementary error function on `[0, 2]`, including infinite endpoints.
    pub fn erfc_inv(&self, p: u64) -> Result<Float> {
        self.checked_erfc_inv(p, Nearest)
    }
    /// Correctly rounded inverse error function on `[-1, 1]`, preserving
    /// signed zero. Returns signed infinity at the endpoints, [`Error::Domain`]
    /// outside the interval and [`Error::ResourceLimit`] on an unresolved round.
    pub fn checked_erf_inv(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        inverse(self, p, mode, false)
    }

    /// Correctly rounded inverse complementary error function on `[0, 2]`.
    /// Returns +∞ at 0 and −∞ at 2, [`Error::Domain`] outside this interval
    /// and [`Error::ResourceLimit`] if the root cannot be certified.
    pub fn checked_erfc_inv(&self, p: u64, mode: RoundingMode) -> Result<Float> {
        inverse(self, p, mode, true)
    }
}
