//! Arbitrary-precision interpolation, quadrature, initial-value problems and local optimization.
//!
//! [`CubicSpline`] interpolates an irregular grid, with derivatives and
//! definite integrals. [`BarycentricInterpolator`] fits a polynomial or
//! a rational function. [`FiniteDifference`] prepares a stencil for repeated
//! differentiation. [`crate::tridiagonal_lu`] solves three-band systems.
//!
//! [`minimize_bfgs`] and [`minimize_lbfgs`] solve smooth unconstrained
//! minimization problems, and [`minimize_bounded`] enforces box constraints.
//! [`minimize_constrained`] accepts smooth equalities and inequalities.
//! With `linalg`, `solve_nonlinear` applies damped Newton iteration and
//! `minimize_trust_region` uses a Hessian. Fit nonlinear residuals using
//! `levenberg_marquardt` or `constrained_least_squares`. All check the rounded result.
//!
//! [`GaussRule`] reuses fixed-order quadrature nodes and weights.
//! [`integrate_piecewise`] handles breakpoints and infinite limits.
//! With `fft,matrix`, `Dirichlet2Plan` solves the discrete Poisson
//! and heat equations on rectangular grids.
//! With `fft`, `ChebyshevSeries` fits a polynomial on a fixed or adaptive
//! grid and `ChebyshevPlan` reuses nodes and transform phases.
//! [`integrate`] and [`solve_ivp`] extrapolate in the squared mesh size.
//! [`ode_dopri5`] and [`ode_dopri5_system`] adapt the step size locally.
//! [`ode_dopri5_dense`] supports interpolation and locating event crossings.
//! With `linalg`, `ode_sdirk2` and `ode_bdf2` handle stiff equations.
//! Their `_system` variants accept vector states and Jacobians.
//!
//! The requested precision is the **output** precision in bits. The callback
//! receives [`Float`] arguments at a higher working precision, so use
//! `x.precision()` when computing its result. Error estimates are heuristic.
//! In particular, rapid oscillation, discontinuities, narrow peaks and
//! rounding in the callback can make successive estimates agree prematurely.
//!
//! ```
//! use puremp::{Float, RoundingMode::Nearest};
//! use puremp::numerics::integrate;
//! let a = Float::zero(100);
//! let b = Float::from_f64(1.0, 100, Nearest);
//! let tol = Float::from_f64(1e-25, 100, Nearest);
//! let result = integrate(|x| x.mul(x, x.precision(), Nearest), &a, &b, 100, &tol, 500).unwrap();
//! assert_eq!(result.value.to_decimal_string(20), "0.33333333333333333333");
//! ```
#![cfg_attr(
    all(feature = "linalg", feature = "complex", feature = "sparse"),
    doc = include_str!("../docs/numerics.md")
)]

use alloc::{vec, vec::Vec};
use core::fmt;

use crate::{Float, Int, RoundingMode::Nearest};

/// A numerical approximation and convergence diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate<T> {
    /// Value rounded to the requested precision, ties to even.
    pub value: T,
    /// Absolute error estimate including output rounding. For a vector
    /// this uses the maximum absolute coordinate difference. This is an
    /// empirical estimate and does not certify an enclosure.
    pub error: Float,
    /// Number of callback invocations, counting a vector evaluation as one.
    pub evaluations: usize,
}

/// An invalid argument or failure to converge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NumericalError {
    /// The precision was zero or left no room for guard bits.
    InvalidPrecision,
    /// The absolute tolerance must be finite and strictly positive.
    InvalidTolerance,
    /// A time, coordinate, sample or computed estimate was NaN or infinite.
    NonFinite,
    /// The state is empty or the derivative count differs from its length.
    DimensionMismatch,
    /// Refining the grid would exceed the specified evaluation budget.
    EvaluationLimit,
    /// Rounding to the requested output precision exceeded the tolerance.
    InsufficientPrecision,
}

impl fmt::Display for NumericalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidPrecision => "invalid numerical precision",
            Self::InvalidTolerance => "tolerance must be finite and positive",
            Self::NonFinite => "non-finite input or callback result",
            Self::DimensionMismatch => "invalid state or derivative dimension",
            Self::EvaluationLimit => "evaluation budget exhausted",
            Self::InsufficientPrecision => "insufficient output precision for the tolerance",
        })
    }
}

impl core::error::Error for NumericalError {}

/// Allows `?` in functions returning [`crate::Result`]. Retain the original
/// [`NumericalError`] when the caller needs a specific input diagnostic.
impl From<NumericalError> for crate::Error {
    fn from(error: NumericalError) -> Self {
        match error {
            NumericalError::EvaluationLimit => Self::ResourceLimit,
            NumericalError::InsufficientPrecision => Self::NoConvergence,
            NumericalError::InvalidPrecision
            | NumericalError::InvalidTolerance
            | NumericalError::NonFinite
            | NumericalError::DimensionMismatch => Self::Domain,
        }
    }
}

fn working_precision(
    a: &Float,
    b: &Float,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    budget: usize,
) -> Result<u64, NumericalError> {
    if precision == 0 {
        return Err(NumericalError::InvalidPrecision);
    }
    if !a.is_finite() || !b.is_finite() || initial.iter().any(|x| !x.is_finite()) {
        return Err(NumericalError::NonFinite);
    }
    if !tolerance.is_finite() || tolerance.is_zero() || tolerance.is_sign_negative() {
        return Err(NumericalError::InvalidTolerance);
    }
    // Preserve the initial state and endpoints, allowing guards for summation and
    // for distinguishing grid points on very short intervals.
    let guards = 16 + u64::from(usize::BITS - budget.leading_zeros());
    precision
        .max(a.precision())
        .max(b.precision())
        .max(initial.iter().map(Float::precision).max().unwrap_or(0))
        .checked_add(guards)
        .ok_or(NumericalError::InvalidPrecision)
}

fn distance(a: &[Float], b: &[Float], w: u64) -> Float {
    let mut max = Float::zero(w);
    for (x, y) in a.iter().zip(b) {
        let diff = x.sub(y, w, Nearest).abs();
        if diff > max {
            max = diff;
        }
    }
    max
}

// Interleaved grids 2,3,4,6,8,12,... (twice these counts for the ODE).
// Each grid refines the grid two levels back. This gives more extrapolation
// orders per evaluation than repeated doubling, and a second family of
// nodes to help detect functions that alias on a dyadic grid.
fn next_grid(panels: usize) -> Result<usize, NumericalError> {
    match panels {
        1 => Some(2),
        n if n.is_power_of_two() => (n / 2).checked_mul(3),
        n => (n / 3).checked_mul(4),
    }
    .ok_or(NumericalError::EvaluationLimit)
}

// Richardson extrapolation at h² = 0. Keep only the previous row of the
// triangular table and the squared panel counts from the preceding levels.
#[derive(Default)]
struct Extrapolation {
    squares: Vec<u128>,
    row: Vec<Vec<Float>>,
    previous_change: Option<Float>,
}

impl Extrapolation {
    fn refine(
        &mut self,
        mut current: Vec<Float>,
        panels: usize,
        w: u64,
        precision: u64,
        tolerance: &Float,
        evaluations: usize,
    ) -> Result<Option<Estimate<Vec<Float>>>, NumericalError> {
        let square = (panels as u128).pow(2);
        let previous = self.row.last().cloned();
        for (old, &m) in self.row.iter_mut().zip(self.squares.iter().rev()) {
            // Extrapolate two entries of equal order. For grid doubling
            // the successive factors are 1/3, 1/15, 1/63, ...
            let factor = Float::from_int(&Int::from_u128(m), w, Nearest).div(
                &Float::from_int(&Int::from_u128(square - m), w, Nearest),
                w,
                Nearest,
            );
            for (x, y) in current.iter_mut().zip(old) {
                let correction = x.sub(y, w, Nearest).mul(&factor, w, Nearest);
                *y = x.clone();
                *x = x.add(&correction, w, Nearest);
            }
        }
        if current.iter().any(|x| !x.is_finite()) {
            return Err(NumericalError::NonFinite);
        }
        if let Some(prev) = previous {
            let change = distance(&current, &prev, w);
            // Require two consecutive agreements. This avoids reporting a
            // solution on a single coincidental equality of extrapolants.
            if let Some(last) = self.previous_change.replace(change.clone())
                && panels >= 4
                && &last <= tolerance
                && &change <= tolerance
            {
                let value: Vec<_> = current
                    .iter()
                    .map(|x| x.round(precision, Nearest))
                    .collect();
                let rounding = distance(&current, &value, w);
                let error = rounding.add(if last > change { &last } else { &change }, w, Nearest);
                if &error <= tolerance {
                    return Ok(Some(Estimate {
                        value,
                        error,
                        evaluations,
                    }));
                }
                if rounding > tolerance.add(&change, w, Nearest) {
                    return Err(NumericalError::InsufficientPrecision);
                }
            }
        }
        self.squares.push(square);
        self.row.push(current);
        Ok(None)
    }
}

/// Integrates a smooth function from `a` to `b` by Romberg quadrature on
/// interleaved grids of 1, 2, 3, 4, 6, 8, 12, … panels.
/// Reversing the endpoints negates the integral. Equal endpoints give zero
/// without evaluating `f`. Both endpoints are sampled on a nonempty interval.
///
/// The absolute tolerance is applied to successive extrapolated estimates
/// and the final rounding error. Each refinement evaluates only the points
/// added to its parent grid. Returns [`NumericalError::EvaluationLimit`] if
/// the next grid would exceed `max_evaluations`. Split the interval at known
/// irregularities.
pub fn integrate(
    mut f: impl FnMut(&Float) -> Float,
    a: &Float,
    b: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Float>, NumericalError> {
    let w = working_precision(a, b, &[], precision, tolerance, max_evaluations)?;
    if a == b {
        return Ok(Estimate {
            value: Float::zero(precision),
            error: Float::zero(w),
            evaluations: 0,
        });
    }
    if max_evaluations < 2 {
        return Err(NumericalError::EvaluationLimit);
    }
    let mut sample = |x: &Float| {
        let y = f(x);
        if y.is_finite() {
            Ok(y)
        } else {
            Err(NumericalError::NonFinite)
        }
    };
    let a = a.round(w, Nearest);
    let b = b.round(w, Nearest);
    let half = Float::from_f64(0.5, w, Nearest);
    let span = b.sub(&a, w, Nearest);
    let ends = sample(&a)?.add(&sample(&b)?, w, Nearest);
    let mut trapezoid = span.mul(&ends, w, Nearest).mul(&half, w, Nearest);
    let mut parent = trapezoid.clone();
    let mut evaluations = 2;
    let mut panels = 1usize;
    let mut table = Extrapolation::default();
    loop {
        if let Some(result) = table.refine(
            vec![trapezoid.clone()],
            panels,
            w,
            precision,
            tolerance,
            evaluations,
        )? {
            return Ok(Estimate {
                value: result.value.into_iter().next().unwrap(),
                error: result.error,
                evaluations: result.evaluations,
            });
        }
        panels = next_grid(panels)?;
        // The initial 3-panel grid splits the original interval into thirds.
        // Subsequent refinements bisect the panels in each family.
        let ratio = if panels == 3 { 3 } else { 2 };
        let new_points = panels - panels / ratio;
        if new_points > max_evaluations - evaluations {
            return Err(NumericalError::EvaluationLimit);
        }
        evaluations += new_points;
        let h = span.div(&Float::from_int(&Int::from(panels), w, Nearest), w, Nearest);
        let mut sum = Float::zero(w);
        for i in (1..panels).filter(|i| i % ratio != 0) {
            let offset = h.mul(&Float::from_int(&Int::from(i), w, Nearest), w, Nearest);
            let x = a.add(&offset, w, Nearest);
            sum = sum.add(&sample(&x)?, w, Nearest);
        }
        let old = parent.div(&Float::from_int(&Int::from(ratio), w, Nearest), w, Nearest);
        parent = trapezoid;
        trapezoid = old.add(&h.mul(&sum, w, Nearest), w, Nearest);
    }
}

/// Solves `y' = f(t,y)` from time `a` to `b` with `y(a) = initial`.
/// Returns an approximation to the state at `b`. Backward integration is
/// supported. For a scalar problem pass a single-element slice and return a
/// single-element vector from the derivative callback.
///
/// Uses the smoothed modified midpoint method with extrapolation on even
/// grids. The entire interval is refined at once. Use short intervals and
/// smooth, nonstiff systems. The absolute tolerance applies to the largest
/// component change and output rounding. Each call to `f` must return one
/// finite derivative per state component.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest};
/// use puremp::numerics::solve_ivp;
/// let a = Float::zero(100);
/// let b = Float::from_f64(1.0, 100, Nearest);
/// let tol = Float::from_f64(1e-20, 100, Nearest);
/// // y' = y, y(0) = 1
/// let result = solve_ivp(|_,y| y.to_vec(), &a, &b, &[b.clone()], 100, &tol, 10000).unwrap();
/// assert_eq!(result.value[0].to_decimal_string(15), "2.718281828459045");
/// ```
pub fn solve_ivp(
    mut f: impl FnMut(&Float, &[Float]) -> Vec<Float>,
    a: &Float,
    b: &Float,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Vec<Float>>, NumericalError> {
    let w = working_precision(a, b, initial, precision, tolerance, max_evaluations)?;
    if initial.is_empty() {
        return Err(NumericalError::DimensionMismatch);
    }
    if a == b {
        let value: Vec<_> = initial
            .iter()
            .map(|x| x.round(precision, Nearest))
            .collect();
        let error = distance(initial, &value, w);
        if &error > tolerance {
            return Err(NumericalError::InsufficientPrecision);
        }
        return Ok(Estimate {
            value,
            error,
            evaluations: 0,
        });
    }
    if max_evaluations == 0 {
        return Err(NumericalError::EvaluationLimit);
    }
    let mut derivative = |t: &Float, y: &[Float]| {
        let d = f(t, y);
        if d.len() != y.len() {
            return Err(NumericalError::DimensionMismatch);
        }
        if d.iter().any(|v| !v.is_finite()) {
            return Err(NumericalError::NonFinite);
        }
        Ok(d)
    };
    let a = a.round(w, Nearest);
    let b = b.round(w, Nearest);
    let span = b.sub(&a, w, Nearest);
    let y0: Vec<_> = initial.iter().map(|x| x.round(w, Nearest)).collect();
    let slope = derivative(&a, &y0)?;
    let mut evaluations = 1;
    let half = Float::from_f64(0.5, w, Nearest);
    let mut table = Extrapolation::default();
    let mut panels = 2usize;
    loop {
        if panels > max_evaluations - evaluations {
            return Err(NumericalError::EvaluationLimit);
        }
        let h = span.div(&Float::from_int(&Int::from(panels), w, Nearest), w, Nearest);
        let two_h = h.add(&h, w, Nearest);
        // One Euler starter, then leapfrog updates on the two interleaved grids.
        let mut previous = y0.clone();
        let mut current: Vec<_> = y0
            .iter()
            .zip(&slope)
            .map(|(y, d)| y.add(&h.mul(d, w, Nearest), w, Nearest))
            .collect();
        for i in 1..panels {
            let t = a.add(
                &h.mul(&Float::from_int(&Int::from(i), w, Nearest), w, Nearest),
                w,
                Nearest,
            );
            let d = derivative(&t, &current)?;
            for (v, s) in previous.iter_mut().zip(d) {
                *v = v.add(&two_h.mul(&s, w, Nearest), w, Nearest);
            }
            core::mem::swap(&mut current, &mut previous);
        }
        // Smooth the endpoint, preserving an expansion in even powers of h.
        let end = derivative(&b, &current)?;
        for ((v, u), d) in current.iter_mut().zip(previous).zip(end) {
            *v = v
                .add(&u, w, Nearest)
                .add(&h.mul(&d, w, Nearest), w, Nearest)
                .mul(&half, w, Nearest);
        }
        evaluations += panels;
        if let Some(result) = table.refine(current, panels, w, precision, tolerance, evaluations)? {
            return Ok(result);
        }
        panels = if panels == 2 { 4 } else { next_grid(panels)? };
    }
}

mod dopri;
pub use dopri::{ode_dopri5, ode_dopri5_system};

mod optimize;
pub use optimize::{
    Evaluation, OptimizationResult, minimize_bfgs, minimize_bounded, minimize_lbfgs,
};
#[cfg(feature = "linalg")]
pub use optimize::{NonlinearSolution, levenberg_marquardt, solve_nonlinear};

mod trajectory;
pub use trajectory::{EventDirection, OdeEvent, OdeTrajectory, ode_dopri5_dense};

#[cfg(feature = "linalg")]
mod stiff;
#[cfg(feature = "linalg")]
pub use stiff::{ode_bdf2, ode_bdf2_system, ode_sdirk2, ode_sdirk2_system};

mod constrained;
pub use constrained::{ConstrainedResult, Constraint, minimize_constrained};

#[cfg(feature = "linalg")]
mod trust;
#[cfg(feature = "linalg")]
pub use trust::{constrained_least_squares, minimize_trust_region};

mod brent;
pub use brent::{brent_root, minimize_brent};

#[cfg(feature = "fft")]
mod chebyshev;
#[cfg(feature = "fft")]
pub use chebyshev::{ChebyshevPlan, ChebyshevSeries};
#[cfg(all(feature = "fft", feature = "matrix"))]
mod dirichlet;
#[cfg(all(feature = "fft", feature = "matrix"))]
pub use dirichlet::{Dirichlet2Plan, poisson2};
mod gaussian;
pub use gaussian::GaussRule;

mod barycentric;
pub use barycentric::BarycentricInterpolator;

mod difference;
pub use difference::{FiniteDifference, finite_difference_weights_exact};

mod spline;
pub use spline::CubicSpline;

mod quadrature;
pub use quadrature::{integrate_gauss_kronrod, integrate_piecewise, integrate_tanh_sinh};
#[cfg(feature = "parallel")]
pub use quadrature::{
    integrate_gauss_kronrod_parallel, integrate_piecewise_parallel, integrate_tanh_sinh_parallel,
};

#[cfg(feature = "linalg")]
mod jacobian;
#[cfg(feature = "linalg")]
pub use jacobian::{automatic_jacobian, finite_difference_jacobian};
#[cfg(all(feature = "linalg", feature = "parallel"))]
pub use jacobian::{automatic_jacobian_parallel, finite_difference_jacobian_parallel};
