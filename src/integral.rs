//! Certified integration of real functions supplied as interval extensions.
//!
//! For every interval `X` passed to a callback, its result must contain
//! **all** values on `X`, including rounding error. Use outward-rounded
//! [`Interval`] arithmetic or exact bounds. Evaluating only at the endpoints
//! can miss interior extrema. Both direct intervals and [`Result<Interval>`]
//! are accepted, so errors from checked functions can propagate.
//!
//! [`integrate_certified`] uses only range enclosures and requires an
//! integrable function. It can converge slowly. For smooth functions,
//! [`integrate_simpson_certified`] also takes an enclosure of the fourth
//! derivative and can achieve much tighter bounds per evaluation.
//!
//! ```
//! use puremp::{Float, Interval, RoundingMode::Nearest, integral::integrate_simpson_certified};
//! let a = Float::zero(80);
//! let b = Float::from_f64(1., 80, Nearest);
//! let tol = Float::from_f64(1e-18, 80, Nearest);
//! let result = integrate_simpson_certified(
//!     |x| x.mul(x), |x| Interval::point(Float::zero(x.precision())),
//!     &a, &b, 80, &tol, 4,
//! )?;
//! assert!(result.error <= tol);
//! assert_eq!(result.value.to_decimal_string(16), "0.3333333333333333");
//! # Ok::<(), puremp::Error>(())
//! ```

use alloc::collections::BinaryHeap;
use core::cmp::Ordering;

use crate::{
    Error, Float, Int, Interval, Result,
    RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up},
};

/// A certified integral enclosure and an approximation with an absolute bound.
/// The guarantees depend on the callback contracts in the module documentation.
#[derive(Clone, Debug)]
pub struct CertifiedIntegral {
    /// The midpoint of the working enclosure rounded to the requested precision.
    pub value: Float,
    /// Upper bound on the absolute error of [`Self::value`], including rounding.
    pub error: Float,
    /// The integral enclosed by outward-rounded endpoints.
    pub enclosure: Interval,
    /// Total number of function and derivative callback invocations.
    pub evaluations: usize,
}

/// Callback return types for validated integration.
pub trait Enclosure {
    /// Returns the interval, propagating any evaluation error.
    fn into_interval(self) -> Result<Interval>;
}

impl Enclosure for Interval {
    fn into_interval(self) -> Result<Interval> {
        Ok(self)
    }
}

impl Enclosure for Result<Interval> {
    fn into_interval(self) -> Result<Interval> {
        self
    }
}

fn check(x: &Float) -> Result<()> {
    if !x.is_finite() {
        return Err(Error::Domain);
    }
    if x.exponent()
        .is_some_and(|e| (i128::from(e) + i128::from(x.precision()) - 1).abs() >= 1 << 58)
    {
        return Err(Error::Overflow);
    }
    Ok(())
}

fn outward(x: &Interval, p: u64) -> Interval {
    Interval::new(x.lower().round(p, Down), x.upper().round(p, Up), p)
}

fn evaluate<T: Enclosure>(output: T, w: u64) -> Result<Interval> {
    let x = output.into_interval()?;
    check(x.lower())?;
    check(x.upper())?;
    if x.lower() > x.upper() {
        return Err(Error::Domain);
    }
    Ok(outward(&x, w))
}

// The width must itself enclose the exact difference. Rounding it to
// nearest would invalidate a bound even for a constant integrand.
fn width(panel: &Interval) -> Interval {
    Interval::point(panel.upper().clone()).sub(&Interval::point(panel.lower().clone()))
}

struct Panel {
    x: Interval,
    contribution: Interval,
    uncertainty: Float,
}

impl Panel {
    fn new(x: Interval, contribution: Interval) -> Self {
        let uncertainty = contribution.width();
        Self {
            x,
            contribution,
            uncertainty,
        }
    }
}

impl Ord for Panel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.uncertainty
            .partial_cmp(&other.uncertainty)
            .expect("finite bounds")
    }
}
impl PartialOrd for Panel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Panel {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Panel {}

fn adaptive(
    mut contribution: impl FnMut(&Interval) -> Result<Interval>,
    cost: usize,
    a: &Float,
    b: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<CertifiedIntegral> {
    if precision == 0
        || !tolerance.is_finite()
        || tolerance.is_sign_negative()
        || tolerance.is_zero()
    {
        return Err(Error::Domain);
    }
    check(a)?;
    check(b)?;
    let guards = 32 + u64::from(usize::BITS - max_evaluations.leading_zeros());
    let w = precision
        .max(a.precision())
        .max(b.precision())
        .checked_add(guards)
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    if a == b {
        let value = Float::zero(precision);
        return Ok(CertifiedIntegral {
            enclosure: Interval::point(value.clone()),
            error: value.clone(),
            value,
            evaluations: 0,
        });
    }
    if max_evaluations < cost {
        return Err(Error::ResourceLimit);
    }
    let reverse = a > b;
    let (a, b) = if reverse { (b, a) } else { (a, b) };
    let x = Interval::new(a.round(w, Nearest), b.round(w, Nearest), w);
    let mut total = contribution(&x)?;
    let mut heap = BinaryHeap::new();
    heap.push(Panel::new(x, total.clone()));
    let mut evaluations = cost;
    loop {
        let center = total.midpoint().round(precision, Nearest);
        let lo = center.sub(total.lower(), precision, Up);
        let hi = total.upper().sub(&center, precision, Up);
        let error = if lo > hi { lo } else { hi };
        if &error <= tolerance {
            let enclosure = outward(&total, precision);
            return Ok(CertifiedIntegral {
                value: if reverse { -center } else { center },
                error,
                enclosure: if reverse { enclosure.neg() } else { enclosure },
                evaluations,
            });
        }
        let worst = heap.pop().expect("at least one panel");
        let mid = worst.x.midpoint();
        if worst.uncertainty.is_zero() || &mid <= worst.x.lower() || &mid >= worst.x.upper() {
            return Err(Error::NoConvergence);
        }
        if max_evaluations - evaluations < 2 * cost {
            return Err(Error::ResourceLimit);
        }
        let left = Interval::new(worst.x.lower().clone(), mid.clone(), w);
        let right = Interval::new(mid, worst.x.upper().clone(), w);
        let l = contribution(&left)?;
        let r = contribution(&right)?;
        evaluations += 2 * cost;
        // Remove exactly the two stored endpoints from their separate
        // directed sums. Subtracting an independent *interval* would retain
        // the old panel uncertainty on every refinement.
        total = Interval::new(
            total.lower().sub(worst.contribution.lower(), w, Down),
            total.upper().sub(worst.contribution.upper(), w, Up),
            w,
        )
        .add(&l)
        .add(&r);
        heap.push(Panel::new(left, l));
        heap.push(Panel::new(right, r));
    }
}

/// Encloses the integral from `a` to `b` by enclosing each panel's
/// integrand range, multiplying it by the panel length and adding outward.
/// Bisects the panel contributing the most uncertainty. A reversed interval
/// negates the result. Equal endpoints return zero without evaluations.
///
/// Returns [`Error::Domain`] for zero precision, nonpositive tolerance,
/// nonfinite arguments or invalid callback intervals. Returns
/// [`Error::ResourceLimit`] on budget exhaustion or if working precision,
/// including input and guard bits, reaches `2^30` bits. [`Error::Overflow`]
/// indicates precision overflow or an input or sample whose leading binary
/// exponent has magnitude at least `2^58`. [`Error::NoConvergence`] indicates
/// that the current precision precludes further subdivision or an exact
/// result cannot be rounded within tolerance. Callback errors propagate.
pub fn integrate_certified<T: Enclosure>(
    mut f: impl FnMut(&Interval) -> T,
    a: &Float,
    b: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<CertifiedIntegral> {
    adaptive(
        |x| Ok(width(x).mul(&evaluate(f(x), x.precision())?)),
        1,
        a,
        b,
        precision,
        tolerance,
        max_evaluations,
    )
}

/// Certified adaptive Simpson quadrature. Requires a four times continuously
/// differentiable function and an interval extension `fourth` enclosing its
/// fourth derivative throughout each panel. The fourth derivative must be
/// that of the same function as `f`.
///
/// For a panel of length `h`, Simpson's formula has additive remainder
/// `−h⁵ f⁽⁴⁾(ξ)/2880` for some point `ξ` in the panel. Interval evaluation
/// encloses both the quadrature and this signed remainder. Each panel costs
/// three calls to `f` and one to `fourth`, all counted against
/// `max_evaluations`. Error modes are as for [`integrate_certified`].
pub fn integrate_simpson_certified<T: Enclosure, D: Enclosure>(
    mut f: impl FnMut(&Interval) -> T,
    mut fourth: impl FnMut(&Interval) -> D,
    a: &Float,
    b: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<CertifiedIntegral> {
    adaptive(
        |x| {
            let w = x.precision();
            let num = |n: i64| Interval::point(Float::from_int(&Int::from(n), w, Nearest));
            let a = Interval::point(x.lower().clone());
            let b = Interval::point(x.upper().clone());
            // Enclose the mathematical midpoint, even if it is not dyadic at w.
            let mid = a.add(&b).mul(&Interval::point(Float::from_int_exp(
                &Int::ONE,
                -1,
                w,
                Nearest,
            )));
            let sum = evaluate(f(&a), w)?
                .add(&evaluate(f(&mid), w)?.mul(&num(4)))
                .add(&evaluate(f(&b), w)?);
            let h = b.sub(&a);
            let sq = h.mul(&h);
            let fifth = sq.mul(&sq).mul(&h);
            let remainder = fifth.mul(&evaluate(fourth(x), w)?).div(&num(2880));
            Ok(h.mul(&sum).div(&num(6)).sub(&remainder))
        },
        4,
        a,
        b,
        precision,
        tolerance,
        max_evaluations,
    )
}

/// Certified three-point Gauss–Legendre quadrature. The function must be
/// six times continuously differentiable. Supply an enclosure of its sixth
/// derivative over each panel. Each panel uses three calls to `f` and one
/// to `sixth`. Both the irrational nodes and the signed remainder are
/// enclosed at working precision. Error modes match [`integrate_certified`].
///
/// On a panel of length h the remainder is h⁷ f⁽⁶⁾(ξ) / 2,016,000. For a
/// polynomial of degree at most five the sixth derivative is zero.
///
/// ```
/// use puremp::{Float,Interval, RoundingMode::Nearest, integrate_gauss3_certified};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let r = integrate_gauss3_certified(
///     |x| x.checked_powi(5), |x| Interval::point(Float::zero(x.precision())),
///     &f(0.), &f(1.), 96, &f(1e-25), 4)?;
/// assert_eq!(r.value, f(1.).div(&f(6.), 96, Nearest));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn integrate_gauss3_certified<T: Enclosure, D: Enclosure>(
    mut f: impl FnMut(&Interval) -> T,
    mut sixth: impl FnMut(&Interval) -> D,
    a: &Float,
    b: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<CertifiedIntegral> {
    let mut node = None;
    adaptive(
        |x| {
            let w = x.precision();
            let num = |n: i64| Interval::point(Float::from_int(&Int::from(n), w, Nearest));
            let t = node.get_or_insert_with(|| num(3).div(&num(5)).sqrt());
            let h = width(x);
            let half = h.div(&num(2));
            let mid = Interval::point(x.lower().clone()).add(&half);
            let dx = half.mul(t);
            // Intersect with the panel in case outward rounding of a
            // very narrow panel crosses a callback's domain boundary.
            let mut at =
                |point: Interval| evaluate(f(&point.intersect(x).ok_or(Error::NoConvergence)?), w);
            let outside = at(mid.sub(&dx))?.add(&at(mid.add(&dx))?);
            let rule = outside
                .mul(&num(5))
                .add(&at(mid)?.mul(&num(8)))
                .mul(&h)
                .div(&num(18));
            let h2 = h.mul(&h);
            let h3 = h2.mul(&h);
            let error = h3
                .mul(&h3)
                .mul(&h)
                .mul(&evaluate(sixth(x), w)?)
                .div(&num(2_016_000));
            Ok(rule.add(&error))
        },
        4,
        a,
        b,
        precision,
        tolerance,
        max_evaluations,
    )
}
