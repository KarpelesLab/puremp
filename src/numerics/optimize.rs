//! Gradient minimization and damped Newton iteration.

use crate::{Error, Float, Int, Result, RoundingMode::Nearest};
#[cfg(feature = "linalg")]
use crate::{Matrix, linalg::lu};
use alloc::vec::Vec;

/// A numerical callback may return its output directly or use
/// [`crate::Result`] to propagate an evaluation error.
pub trait Evaluation<T> {
    /// Extracts the numerical output or propagates the original error.
    fn evaluate(self) -> Result<T>;
}
impl<T> Evaluation<T> for T {
    fn evaluate(self) -> Result<T> {
        Ok(self)
    }
}
impl<T> Evaluation<T> for Result<T> {
    fn evaluate(self) -> Result<T> {
        self
    }
}

/// Result of an unconstrained BFGS minimization.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizationResult {
    /// Final coordinates, rounded to the requested precision.
    pub point: Vec<Float>,
    /// Objective at the returned point, rounded to the requested precision.
    pub value: Float,
    /// Largest absolute gradient coordinate evaluated at the returned point.
    pub gradient_norm: Float,
    /// Number of objective and gradient evaluations, including rejected steps.
    pub evaluations: usize,
}

#[cfg(feature = "linalg")]
/// Solution of a square nonlinear system.
#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearSolution {
    /// Final coordinates, rounded to the requested precision.
    pub solution: Vec<Float>,
    /// Largest absolute residual coordinate at the returned solution.
    pub residual: Float,
    /// Number of function and Jacobian evaluations, including rejected steps.
    pub evaluations: usize,
}

fn check(x: &Float) -> Result<()> {
    if !x.is_finite() {
        return Err(Error::Domain);
    }
    if x.exponent().is_some_and(|e| e.unsigned_abs() >= 1 << 56) {
        return Err(Error::Overflow);
    }
    Ok(())
}

fn start(x: &[Float], precision: u64, tol: &Float) -> Result<(Vec<Float>, u64)> {
    if precision == 0 || x.is_empty() || tol.is_zero() || tol.is_sign_negative() {
        return Err(Error::Domain);
    }
    check(tol)?;
    let mut p = precision;
    for v in x {
        check(v)?;
        p = p.max(v.precision());
    }
    // A quadratic objective near its minimum can change by the square
    // of a coordinate increment. Resolve those changes in the line search.
    let w = p
        .checked_mul(2)
        .and_then(|p| p.checked_add(32 + u64::from(usize::BITS - x.len().leading_zeros())))
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok((round(x, w), w))
}

fn round(x: &[Float], p: u64) -> Vec<Float> {
    x.iter().map(|v| v.round(p, Nearest)).collect()
}

fn vector(v: Vec<Float>, n: usize, w: u64) -> Result<Vec<Float>> {
    if v.len() != n {
        return Err(Error::Domain);
    }
    v.iter().try_for_each(check)?;
    Ok(round(&v, w))
}

fn norm(v: &[Float]) -> Float {
    v.iter()
        .map(Float::abs)
        .max_by(|x, y| x.partial_cmp(y).unwrap())
        .unwrap()
}

fn dot(x: &[Float], y: &[Float], w: u64) -> Result<Float> {
    x.iter()
        .zip(y)
        .try_fold(Float::zero(w), |s, (a, b)| a.checked_fma(b, &s, w, Nearest))
}

fn difference(x: &[Float], y: &[Float]) -> Vec<Float> {
    x.iter().zip(y).map(|(a, b)| a - b).collect()
}

fn trial(x: &[Float], d: &[Float], step: &Float, w: u64) -> Result<Vec<Float>> {
    let y = x
        .iter()
        .zip(d)
        .map(|(a, b)| {
            let v = step.checked_fma(b, a, w, Nearest)?;
            check(&v)?;
            Ok(v)
        })
        .collect::<Result<Vec<_>>>()?;
    if y == x {
        return Err(Error::NoConvergence);
    }
    Ok(y)
}

fn identity(n: usize, w: u64) -> Result<Vec<Float>> {
    let len = n.checked_mul(n).ok_or(Error::Overflow)?;
    let mut m = Vec::new();
    m.try_reserve_exact(len).map_err(|_| Error::ResourceLimit)?;
    m.resize(len, Float::zero(w));
    for i in 0..n {
        m[i * n + i] = Float::from_int(&Int::ONE, w, Nearest);
    }
    Ok(m)
}

fn matvec(h: &[Float], x: &[Float], w: u64) -> Result<Vec<Float>> {
    h.chunks_exact(x.len()).map(|row| dot(row, x, w)).collect()
}

// Inverse BFGS in symmetric rank-two form. Avoid forming dense products:
// v = H y / (sᵀ y), H += ((1 + yᵀ v)/(sᵀ y)) s sᵀ - v sᵀ - s vᵀ.
fn update(h: &mut [Float], s: &[Float], y: &[Float], w: u64) -> Result<()> {
    let sy = dot(s, y, w)?;
    if sy.is_zero() || sy.is_sign_negative() {
        return Ok(());
    }
    let mut v = matvec(h, y, w)?;
    for a in &mut v {
        *a = a.checked_div(&sy, w, Nearest)?;
    }
    let c =
        (Float::from_int(&Int::ONE, w, Nearest) + dot(y, &v, w)?).checked_div(&sy, w, Nearest)?;
    let n = s.len();
    for i in 0..n {
        let a = c.checked_fma(&s[i], &v[i].neg(), w, Nearest)?;
        let b = s[i].neg();
        for j in 0..=i {
            let val = a.checked_fma(&s[j], &h[i * n + j], w, Nearest)?;
            let val = b.checked_fma(&v[j], &val, w, Nearest)?;
            check(&val)?;
            h[i * n + j] = val.clone();
            h[j * n + i] = val;
        }
    }
    Ok(())
}

/// Minimizes a smooth unconstrained real objective by inverse BFGS with
/// Armijo backtracking. The callback returns `(value, gradient)` or a
/// [`crate::Result`] containing that pair. Use the precision of the input
/// coordinates in the callback. Each invocation counts once against the
/// budget. Memory and arithmetic per accepted step are quadratic in dimension.
///
/// Success means the maximum absolute gradient component of the rounded
/// point is at most `tolerance`. A stationary point may also be a saddle or
/// maximum. This is a local numerical method, without a global guarantee.
///
/// Returns [`Error::Domain`] for nonfinite data, empty input, dimension
/// mismatch, zero precision or nonpositive tolerance. [`Error::ResourceLimit`]
/// indicates an exhausted evaluation budget or a working precision at or
/// above `2^30` bits. [`Error::NoConvergence`] covers stalled steps or
/// insufficient output precision. Stored input and callback exponents of
/// magnitude at least `2^56` yield [`Error::Overflow`]. Callback errors propagate.
///
/// ```
/// use puremp::{Float,RoundingMode::Nearest,numerics::minimize_bfgs};
/// let f=|n| Float::from_f64(n,96,Nearest);
/// let result=minimize_bfgs(|x| {
///     let v=&x[0]*&x[0] + &x[1]*&x[1];
///     (v,vec![&x[0]+&x[0],&x[1]+&x[1]])
/// },&[f(3.),f(-4.)],96,&f(1e-22),10)?;
/// assert_eq!(result.point,[f(0.),f(0.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn minimize_bfgs<T: Evaluation<(Float, Vec<Float>)>>(
    mut f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<OptimizationResult> {
    let (mut x, w) = start(initial, precision, tolerance)?;
    let mut count = 0;
    let mut eval = |x: &[Float]| {
        if count == max_evaluations {
            return Err(Error::ResourceLimit);
        }
        count += 1;
        let (v, g) = f(x).evaluate()?;
        check(&v)?;
        Ok((v.round(w, Nearest), vector(g, x.len(), w)?))
    };
    let (mut value, mut g) = eval(&x)?;
    let one = Float::from_int(&Int::ONE, w, Nearest);
    let half = Float::from_int_exp(&Int::ONE, -1, w, Nearest);
    let armijo = Float::from_int_exp(&Int::ONE, -12, w, Nearest);
    let mut h = Vec::new();
    loop {
        if norm(&g) <= *tolerance {
            let point = round(&x, precision);
            if point != x {
                (value, g) = eval(&round(&point, w))?;
            }
            let gradient_norm = norm(&g);
            if gradient_norm > *tolerance {
                return Err(Error::NoConvergence);
            }
            return Ok(OptimizationResult {
                point,
                value: value.round(precision, Nearest),
                gradient_norm,
                evaluations: count,
            });
        }
        if h.is_empty() {
            h = identity(x.len(), w)?;
        }
        let mut d = matvec(&h, &g, w)?
            .iter()
            .map(Float::neg)
            .collect::<Vec<_>>();
        let mut slope = dot(&d, &g, w)?;
        if !slope.is_sign_negative() || slope.is_zero() {
            h = identity(x.len(), w)?;
            d = g.iter().map(Float::neg).collect();
            slope = dot(&d, &g, w)?;
        }
        let descent = armijo.checked_mul(&slope, w, Nearest)?;
        let mut step = one.clone();
        loop {
            let next = trial(&x, &d, &step, w)?;
            let (v, gradient) = eval(&next)?;
            if v <= step.checked_fma(&descent, &value, w, Nearest)? {
                update(
                    &mut h,
                    &difference(&next, &x),
                    &difference(&gradient, &g),
                    w,
                )?;
                (x, value, g) = (next, v, gradient);
                break;
            }
            step = step.checked_mul(&half, w, Nearest)?;
        }
    }
}

#[cfg(feature = "linalg")]
/// Solves `F(x) = 0` using damped Newton steps with partial-pivoted LU.
/// The callback returns `(F(x), Jacobian)` or a [`crate::Result`] containing
/// that pair. The Jacobian entry at row `i`, column `j` is `∂F_i/∂x_j`.
/// A full Newton step is tried first, then halved until the infinity norm
/// decreases. Requires the `numerics` and `linalg` features.
///
/// Stops when the infinity norm of the residual at the rounded solution
/// is at most `tolerance`. The test is numerical. Near a singular Jacobian,
/// a small residual can coexist with substantial coordinate error.
/// A singular computed Jacobian before convergence gives
/// [`Error::NoConvergence`]. Other errors are as for [`minimize_bfgs`].
pub fn solve_nonlinear<T: Evaluation<(Vec<Float>, Matrix<Float>)>>(
    mut f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<NonlinearSolution> {
    let (mut x, w) = start(initial, precision, tolerance)?;
    let mut count = 0;
    let mut eval = |x: &[Float]| {
        if count == max_evaluations {
            return Err(Error::ResourceLimit);
        }
        count += 1;
        let (v, j) = f(x).evaluate()?;
        if !j.is_square() || j.rows() != x.len() {
            return Err(Error::Domain);
        }
        j.as_slice().iter().try_for_each(check)?;
        Ok((vector(v, x.len(), w)?, j))
    };
    let (mut v, mut jac) = eval(&x)?;
    let half = Float::from_int_exp(&Int::ONE, -1, w, Nearest);
    loop {
        let mut residual = norm(&v);
        if residual <= *tolerance {
            let solution = round(&x, precision);
            if solution != x {
                residual = norm(&eval(&round(&solution, w))?.0);
            }
            if residual > *tolerance {
                return Err(Error::NoConvergence);
            }
            return Ok(NonlinearSolution {
                solution,
                residual,
                evaluations: count,
            });
        }
        let factors = lu(&jac, w).map_err(|e| {
            if e == Error::Domain {
                Error::NoConvergence
            } else {
                e
            }
        })?;
        let rhs = v.iter().map(Float::neg).collect::<Vec<_>>();
        let d = factors.solve(&rhs, w)?;
        let mut step = Float::from_int(&Int::ONE, w, Nearest);
        loop {
            let next = trial(&x, &d, &step, w)?;
            let (new, j) = eval(&next)?;
            if norm(&new) < residual {
                (x, v, jac) = (next, new, j);
                break;
            }
            step = step.checked_mul(&half, w, Nearest)?;
        }
    }
}
