//! Gradient minimization and damped Newton iteration.

use crate::{Error, Float, Int, Result, RoundingMode::Nearest};
#[cfg(feature = "linalg")]
use crate::{Matrix, linalg::lu};
use alloc::{collections::VecDeque, vec::Vec};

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

/// Result of local minimization.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizationResult {
    /// Final coordinates, rounded to the requested precision.
    pub point: Vec<Float>,
    /// Objective at the returned point, rounded to the requested precision.
    pub value: Float,
    /// Largest absolute gradient coordinate at the returned point. For box
    /// constraints this uses the feasible projected gradient.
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

pub(super) fn check(x: &Float) -> Result<()> {
    if !x.is_finite() {
        return Err(Error::Domain);
    }
    if x.exponent().is_some_and(|e| e.unsigned_abs() >= 1 << 56) {
        return Err(Error::Overflow);
    }
    Ok(())
}

pub(super) fn start(x: &[Float], precision: u64, tol: &Float) -> Result<(Vec<Float>, u64)> {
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

pub(super) fn round(x: &[Float], p: u64) -> Vec<Float> {
    x.iter().map(|v| v.round(p, Nearest)).collect()
}

pub(super) fn vector(v: Vec<Float>, n: usize, w: u64) -> Result<Vec<Float>> {
    if v.len() != n {
        return Err(Error::Domain);
    }
    v.iter().try_for_each(check)?;
    Ok(round(&v, w))
}

pub(super) fn norm(v: &[Float]) -> Float {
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

pub(super) fn trial(x: &[Float], d: &[Float], step: &Float, w: u64) -> Result<Vec<Float>> {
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

struct Pair {
    step: Vec<Float>,
    change: Vec<Float>,
    curvature: Float,
}

enum Inverse {
    Dense(Vec<Float>),
    Limited {
        capacity: usize,
        pairs: VecDeque<Pair>,
    },
}

impl Inverse {
    fn reset(&mut self, n: usize, w: u64) -> Result<()> {
        match self {
            Self::Dense(h) => *h = identity(n, w)?,
            Self::Limited { pairs, .. } => pairs.clear(),
        }
        Ok(())
    }

    fn observe(&mut self, step: Vec<Float>, change: Vec<Float>, w: u64) -> Result<()> {
        match self {
            Self::Dense(h) => update(h, &step, &change, w),
            Self::Limited { capacity, pairs } => {
                let curvature = dot(&step, &change, w)?;
                if !curvature.is_zero() && !curvature.is_sign_negative() {
                    if pairs.len() == *capacity {
                        pairs.pop_front();
                    }
                    pairs.push_back(Pair {
                        step,
                        change,
                        curvature,
                    });
                } else {
                    // Backtracking enforces sufficient decrease only. Restart
                    // after a curvature failure to avoid retaining a stale
                    // scale through a long nonconvex section.
                    pairs.clear();
                }
                Ok(())
            }
        }
    }

    fn apply(&mut self, g: &[Float], w: u64) -> Result<Vec<Float>> {
        match self {
            Self::Dense(h) => {
                if h.is_empty() {
                    *h = identity(g.len(), w)?;
                }
                matvec(h, g, w)
            }
            Self::Limited { pairs, .. } => {
                // L-BFGS two-loop recursion, starting the inverse with
                // (sᵀy / yᵀy) I from the most recent accepted pair.
                let mut q = g.to_vec();
                let mut alpha = Vec::with_capacity(pairs.len());
                for pair in pairs.iter().rev() {
                    let a = dot(&pair.step, &q, w)?.checked_div(&pair.curvature, w, Nearest)?;
                    let neg = a.neg();
                    for (v, y) in q.iter_mut().zip(&pair.change) {
                        *v = neg.checked_fma(y, v, w, Nearest)?;
                    }
                    alpha.push(a);
                }
                if let Some(last) = pairs.back() {
                    let scale = last.curvature.checked_div(
                        &dot(&last.change, &last.change, w)?,
                        w,
                        Nearest,
                    )?;
                    for v in &mut q {
                        *v = v.checked_mul(&scale, w, Nearest)?;
                    }
                }
                for (pair, a) in pairs.iter().zip(alpha.into_iter().rev()) {
                    let b = dot(&pair.change, &q, w)?.checked_div(&pair.curvature, w, Nearest)?;
                    let coeff = a - b;
                    for (v, s) in q.iter_mut().zip(&pair.step) {
                        *v = coeff.checked_fma(s, v, w, Nearest)?;
                    }
                }
                Ok(q)
            }
        }
    }
}

type Bounds<'a> = Option<&'a [(Float, Float)]>;

// Remove gradient components whose negative points outside the box.
fn projected(x: &[Float], g: &[Float], bounds: Bounds<'_>) -> Vec<Float> {
    let mut out = g.to_vec();
    if let Some(boxes) = bounds {
        for ((v, t), (lo, hi)) in out.iter_mut().zip(x).zip(boxes) {
            if (t == lo && !v.is_sign_negative()) || (t == hi && v.is_sign_negative()) {
                *v = Float::zero(v.precision());
            }
        }
    }
    out
}

fn project_point(x: &mut [Float], bounds: Bounds<'_>, w: u64) {
    if let Some(boxes) = bounds {
        for (t, (lo, hi)) in x.iter_mut().zip(boxes) {
            if *t < *lo {
                *t = lo.round(w, Nearest);
            }
            if *t > *hi {
                *t = hi.round(w, Nearest);
            }
        }
    }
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
    f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<OptimizationResult> {
    minimize(
        f,
        initial,
        None,
        precision,
        tolerance,
        max_evaluations,
        Inverse::Dense(Vec::new()),
    )
}

/// Minimizes a smooth objective using the last `memory` positive-curvature
/// secant pairs. Each iteration uses `O(memory × dimension)` storage and
/// arithmetic in addition to callback costs. Zero memory returns
/// [`Error::Domain`]. The stopping test and errors are as in [`minimize_bfgs`].
pub fn minimize_lbfgs<T: Evaluation<(Float, Vec<Float>)>>(
    f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
    memory: usize,
) -> Result<OptimizationResult> {
    if memory == 0 {
        return Err(Error::Domain);
    }
    minimize(
        f,
        initial,
        None,
        precision,
        tolerance,
        max_evaluations,
        Inverse::Limited {
            capacity: memory,
            pairs: VecDeque::new(),
        },
    )
}

/// Locally minimizes a smooth objective on a closed box by projected
/// limited-memory BFGS with up to eight secant pairs and Armijo backtracking.
/// Each coordinate has a finite inclusive `(lower, upper)` pair. Fixed
/// coordinates are allowed. The initial point must be feasible and each
/// endpoint exactly representable at the requested precision. Invalid boxes
/// return [`Error::Domain`]. All callback points stay in the box.
///
/// At a lower bound a nonnegative gradient component counts as zero.
/// At an upper bound a nonpositive component counts as zero. The maximum
/// remaining absolute component must be at most `tolerance` at the rounded
/// output. Other errors and restrictions are as in [`minimize_bfgs`].
pub fn minimize_bounded<T: Evaluation<(Float, Vec<Float>)>>(
    f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    bounds: &[(Float, Float)],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<OptimizationResult> {
    minimize(
        f,
        initial,
        Some(bounds),
        precision,
        tolerance,
        max_evaluations,
        Inverse::Limited {
            capacity: 8,
            pairs: VecDeque::new(),
        },
    )
}

fn minimize<T: Evaluation<(Float, Vec<Float>)>>(
    mut f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    bounds: Bounds<'_>,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
    mut inverse: Inverse,
) -> Result<OptimizationResult> {
    let (mut x, w) = start(initial, precision, tolerance)?;
    if let Some(boxes) = bounds {
        if boxes.len() != x.len() {
            return Err(Error::Domain);
        }
        for ((lo, hi), t) in boxes.iter().zip(&x) {
            check(lo)?;
            check(hi)?;
            if t < lo
                || t > hi
                || lo.round(precision, Nearest) != *lo
                || hi.round(precision, Nearest) != *hi
            {
                return Err(Error::Domain);
            }
        }
    }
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
    loop {
        let pg = bounds.map(|_| projected(&x, &g, bounds));
        let pg = pg.as_deref().unwrap_or(&g);
        if norm(pg) <= *tolerance {
            let point = round(&x, precision);
            if point != x {
                (value, g) = eval(&round(&point, w))?;
            }
            let gradient_norm = norm(&projected(&point, &g, bounds));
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
        let mut direction = inverse.apply(pg, w)?;
        // A projected full step defines a feasible segment. If clipping or
        // roundoff destroyed descent, restart with the projected gradient.
        let mut fallback = false;
        let (d, slope) = loop {
            let mut d: Vec<_> = direction.iter().map(Float::neg).collect();
            if bounds.is_some() {
                let mut endpoint = x.iter().zip(&d).map(|(t, s)| t + s).collect::<Vec<_>>();
                project_point(&mut endpoint, bounds, w);
                d = difference(&endpoint, &x);
            }
            let slope = dot(&d, &g, w)?;
            if slope.is_sign_negative() && !slope.is_zero() {
                break (d, slope);
            }
            if fallback {
                return Err(Error::NoConvergence);
            }
            inverse.reset(x.len(), w)?;
            direction = pg.to_vec();
            fallback = true;
        };
        let descent = armijo.checked_mul(&slope, w, Nearest)?;
        let mut step = one.clone();
        loop {
            let mut next = trial(&x, &d, &step, w)?;
            project_point(&mut next, bounds, w);
            if next == x {
                return Err(Error::NoConvergence);
            }
            let (v, gradient) = eval(&next)?;
            if v <= step.checked_fma(&descent, &value, w, Nearest)? {
                inverse.observe(difference(&next, &x), difference(&gradient, &g), w)?;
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

// Objective and Jᵀr shared by the constrained and damped solvers.
// Round each dot product once, including nearly cancelling columns.
#[cfg(feature = "linalg")]
pub(super) fn least_squares_model(
    r: &[Float],
    j: &Matrix<Float>,
    n: usize,
    w: u64,
) -> Result<(Float, Vec<Float>)> {
    if r.is_empty() || j.rows() != r.len() || j.cols() != n {
        return Err(Error::Domain);
    }
    r.iter().chain(j.as_slice()).try_for_each(check)?;
    let value = Float::checked_dot(r, r, w, Nearest)?.checked_ldexp(-1)?;
    let terms: Vec<_> = r.iter().collect();
    let mut column = Vec::with_capacity(r.len());
    let mut gradient = Vec::with_capacity(n);
    for k in 0..n {
        column.clear();
        column.extend(j.as_slice().chunks_exact(n).map(|row| &row[k]));
        gradient.push(Float::reduce(&column, Some(&terms), w, Nearest, true)?.0);
    }
    Ok((value, gradient))
}

#[cfg(feature = "linalg")]
struct Residuals {
    residual: Vec<Float>,
    jacobian: Matrix<Float>,
    value: Float,
    gradient_norm: Float,
}

#[cfg(feature = "linalg")]
impl Residuals {
    fn new(residual: Vec<Float>, jacobian: Matrix<Float>, n: usize, w: u64) -> Result<Self> {
        let (value, gradient) = least_squares_model(&residual, &jacobian, n, w)?;
        Ok(Self {
            residual: round(&residual, w),
            jacobian,
            value,
            gradient_norm: norm(&gradient),
        })
    }

    // Solve [ J ; μ I ] d ≈ [ −r ; 0 ] by thin QR, avoiding the squared
    // condition number of explicit normal equations. μ² is the damping.
    fn step(&self, mu: &Float, w: u64) -> Result<Vec<Float>> {
        let j = &self.jacobian;
        let n = j.cols();
        let rows = j.rows().checked_add(n).ok_or(Error::Overflow)?;
        let len = rows.checked_mul(n).ok_or(Error::Overflow)?;
        let mut a = Vec::new();
        a.try_reserve_exact(len).map_err(|_| Error::ResourceLimit)?;
        a.extend_from_slice(j.as_slice());
        a.resize(len, Float::zero(w));
        for i in 0..n {
            a[(i + j.rows()) * n + i] = mu.clone();
        }
        let qr = crate::linalg::qr(&Matrix::new(rows, n, a), w)?;
        let mut d = alloc::vec![Float::zero(w);n];
        for i in (0..n).rev() {
            let mut sum = Float::zero(w);
            for (k, r) in self.residual.iter().enumerate() {
                sum = r.checked_fma(qr.q.get(k, i), &sum, w, Nearest)?;
            }
            for (k, v) in d.iter().enumerate().skip(i + 1) {
                sum = v.checked_fma(qr.r.get(i, k), &sum, w, Nearest)?;
            }
            let diag = qr.r.get(i, i);
            if diag.is_zero() {
                return Err(Error::NoConvergence);
            }
            d[i] = sum.neg().checked_div(diag, w, Nearest)?;
        }
        Ok(d)
    }
}

/// Minimizes `½ ‖r(x)‖₂²` by Levenberg–Marquardt iteration with a damped
/// least-squares step computed by QR. The callback returns a nonempty vector
/// of residuals and its Jacobian, one row per residual, optionally wrapped
/// in [`crate::Result`]. Both dimensions must stay fixed. A rejected step
/// quadruples the damping and an accepted step quarters it.
///
/// The infinity norm of `Jᵀr` at the rounded point must be at most
/// `tolerance`. Stationarity may occur with nonzero residuals. Errors,
/// callback precision and evaluation limits follow [`minimize_bfgs`].
/// Requires `numerics` and `linalg`.
#[cfg(feature = "linalg")]
pub fn levenberg_marquardt<T: Evaluation<(Vec<Float>, Matrix<Float>)>>(
    mut f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<OptimizationResult> {
    let (mut x, w) = start(initial, precision, tolerance)?;
    let mut count = 0;
    let mut rows = None;
    let mut eval = |x: &[Float]| {
        if count == max_evaluations {
            return Err(Error::ResourceLimit);
        }
        count += 1;
        let (r, j) = f(x).evaluate()?;
        if *rows.get_or_insert(r.len()) != r.len() {
            return Err(Error::Domain);
        }
        Residuals::new(r, j, x.len(), w)
    };
    let mut state = eval(&x)?;
    let mut mu = norm(state.jacobian.as_slice()) * Float::from_int_exp(&Int::ONE, -5, w, Nearest);
    let one = Float::from_int(&Int::ONE, w, Nearest);
    while state.gradient_norm > *tolerance {
        check(&mu)?;
        let next = trial(&x, &state.step(&mu, w)?, &one, w)?;
        let candidate = eval(&next)?;
        if candidate.value < state.value {
            state = candidate;
            x = next;
            mu = mu * Float::from_int_exp(&Int::ONE, -1, w, Nearest);
        } else {
            mu = &mu + &mu;
        }
    }
    let point = round(&x, precision);
    if point != x {
        state = eval(&round(&point, w))?;
    }
    if state.gradient_norm > *tolerance {
        return Err(Error::NoConvergence);
    }
    Ok(OptimizationResult {
        point,
        value: state.value.round(precision, Nearest),
        gradient_norm: state.gradient_norm,
        evaluations: count,
    })
}
