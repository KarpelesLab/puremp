//! Nonlinear equality and inequality constraints by multiplier updates.
use super::optimize::{Evaluation, check, minimize_bfgs, norm, round, start, vector};
use crate::{Error, Float, Int, Result, RoundingMode::Nearest};
use alloc::vec::Vec;

/// One smooth scalar constraint evaluated at the current point.
/// The second field is the gradient in input coordinate order.
#[derive(Clone, Debug, PartialEq)]
pub enum Constraint {
    /// An equality `h(x) = 0`.
    Equal(Float, Vec<Float>),
    /// An inequality `g(x) ≤ 0`. Negate both fields for a lower bound.
    LessEqual(Float, Vec<Float>),
}

/// A candidate stationary point and its numerical first-order diagnostics.
/// All residuals are recomputed at the rounded point and multipliers.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstrainedResult {
    /// Final coordinates at the requested precision.
    pub point: Vec<Float>,
    /// Objective at the returned point, rounded to the requested precision.
    pub value: Float,
    /// Lagrange multipliers in callback order. Inequality multipliers
    /// are nonnegative for the convention `g(x) ≤ 0`.
    pub multipliers: Vec<Float>,
    /// Largest absolute equality residual or positive inequality violation.
    pub violation: Float,
    /// Infinity norm of the gradient of the Lagrangian.
    pub stationarity: Float,
    /// Maximum absolute product of an inequality and its multiplier.
    pub complementarity: Float,
    /// Total number of callback evaluations, including line searches.
    pub evaluations: usize,
}

struct Row {
    inequality: bool,
    value: Float,
    gradient: Vec<Float>,
}

struct Sample {
    value: Float,
    gradient: Vec<Float>,
    rows: Vec<Row>,
}

fn add_scaled(g: &mut [Float], lambda: &Float, row: &Row, w: u64) -> Result<()> {
    for (x, d) in g.iter_mut().zip(&row.gradient) {
        *x = lambda.checked_fma(d, x, w, Nearest)?;
    }
    Ok(())
}

fn increase(bound: &mut Float, v: Float) {
    if *bound < v {
        *bound = v;
    }
}

impl Sample {
    fn new(
        data: (Float, Vec<Float>, Vec<Constraint>),
        n: usize,
        w: u64,
        expected: &mut Option<Vec<bool>>,
    ) -> Result<Self> {
        let (value, g, constraints) = data;
        check(&value)?;
        let gradient = vector(g, n, w)?;
        let mut rows = Vec::with_capacity(constraints.len());
        for c in constraints {
            let (inequality, v, d) = match c {
                Constraint::Equal(v, d) => (false, v, d),
                Constraint::LessEqual(v, d) => (true, v, d),
            };
            check(&v)?;
            rows.push(Row {
                inequality,
                value: v.round(w, Nearest),
                gradient: vector(d, n, w)?,
            });
        }
        let kinds = rows.iter().map(|r| r.inequality);
        if let Some(previous) = expected {
            if kinds.ne(previous.iter().copied()) {
                return Err(Error::Domain);
            }
        } else {
            *expected = Some(kinds.collect());
        }
        Ok(Self {
            value: value.round(w, Nearest),
            gradient,
            rows,
        })
    }

    fn update(row: &Row, lambda: &Float, mu: &Float, w: u64) -> Result<Float> {
        let next = mu.checked_fma(&row.value, lambda, w, Nearest)?;
        if row.inequality && next.is_sign_negative() {
            Ok(Float::zero(w))
        } else {
            Ok(next)
        }
    }

    // Differentiate the continuous piecewise-quadratic penalty. In the
    // inactive branch keep the constant term for line-search comparisons
    // with trial points on the other side of the switching surface.
    fn augmented(self, multipliers: &[Float], mu: &Float, w: u64) -> Result<(Float, Vec<Float>)> {
        let mut f = self.value;
        let mut g = self.gradient;
        let half = Float::from_int_exp(&Int::ONE, -1, w, Nearest);
        for (r, lambda) in self.rows.iter().zip(multipliers) {
            let next = Self::update(r, lambda, mu, w)?;
            if r.inequality && next.is_zero() {
                let constant = lambda
                    .checked_mul(lambda, w, Nearest)?
                    .checked_div(mu, w, Nearest)?;
                f = constant.checked_fma(&half.neg(), &f, w, Nearest)?;
            } else {
                // λ c + μ c² / 2 = (λ + λ_next) c / 2
                let factor = lambda
                    .checked_add(&next, w, Nearest)?
                    .checked_mul(&half, w, Nearest)?;
                f = factor.checked_fma(&r.value, &f, w, Nearest)?;
                add_scaled(&mut g, &next, r, w)?;
            }
        }
        Ok((f, g))
    }

    fn diagnostics(
        self,
        point: Vec<Float>,
        multipliers: Vec<Float>,
        precision: u64,
        w: u64,
    ) -> Result<ConstrainedResult> {
        let mut gradient = self.gradient;
        let mut violation = Float::zero(w);
        let mut complementarity = Float::zero(w);
        for (r, lambda) in self.rows.iter().zip(&multipliers) {
            add_scaled(&mut gradient, lambda, r, w)?;
            if r.inequality {
                increase(&mut violation, r.value.clone());
                increase(
                    &mut complementarity,
                    lambda.checked_mul(&r.value, w, Nearest)?.abs(),
                );
            } else {
                increase(&mut violation, r.value.abs());
            }
        }
        Ok(ConstrainedResult {
            point,
            multipliers,
            value: self.value.checked_round(precision, Nearest)?,
            violation,
            stationarity: norm(&gradient),
            complementarity,
            evaluations: 0,
        })
    }
}

/// Locally minimizes a smooth objective under equalities and inequalities
/// using an augmented Lagrangian and BFGS inner solves. Requires `numerics`.
/// The callback returns the objective, gradient and ordered constraints,
/// directly or via [`crate::Result`]. Constraint count and kinds must stay
/// fixed. Trial points may violate constraints. Use [`super::minimize_bounded`]
/// when every evaluation must stay inside a box.
///
/// The stopping test requires all three [`ConstrainedResult`] residuals
/// to be at most `tolerance`. A small first-order residual does not certify
/// a minimum. Use comparable scales for the objective and constraints.
/// Infeasible or degenerate problems can exhaust the callback budget
/// ([`Error::ResourceLimit`]) or stall ([`Error::NoConvergence`]). See
/// [`minimize_bfgs`] for input checks and precision limits.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, numerics::{Constraint,minimize_constrained}};
/// let f = |x|Float::from_f64(x,96,Nearest);
/// // Minimize x² subject to 1 − x ≤ 0.
/// let r=minimize_constrained(|x|{
///     let t=&x[0];
///     (t*t, vec![t+t], vec![Constraint::LessEqual(f(1.)-t, vec![f(-1.)])])
/// }, &[f(0.)], 96,&f(1e-12),500)?;
/// assert!((r.point[0].clone()-f(1.)).abs()<f(1e-12));
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn minimize_constrained<T: Evaluation<(Float, Vec<Float>, Vec<Constraint>)>>(
    mut f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<ConstrainedResult> {
    let (mut x, w) = start(initial, precision, tolerance)?;
    let mut evaluations = 0;
    let mut kinds = None;
    let mut eval = |x: &[Float]| {
        if evaluations == max_evaluations {
            return Err(Error::ResourceLimit);
        }
        evaluations += 1;
        let data = f(x).evaluate()?;
        Sample::new(data, x.len(), x[0].precision(), &mut kinds)
    };
    let mut mu = Float::from_int_exp(&Int::ONE, 3, w, Nearest);
    let four = Float::from_int_exp(&Int::ONE, 2, w, Nearest);
    let inner_tol = tolerance.checked_div(&four, w, Nearest)?;
    let mut multipliers = Vec::new();
    let mut previous = None;
    let mut iteration = 0usize;
    loop {
        let point = round(&x, precision);
        let sample = eval(&round(&point, w))?;
        if iteration == 0 {
            multipliers.resize(sample.rows.len(), Float::zero(w));
        }
        let mut out = sample.diagnostics(point, round(&multipliers, precision), precision, w)?;
        let mut measure = out.violation.clone();
        increase(&mut measure, out.complementarity.clone());
        if measure <= *tolerance && out.stationarity <= *tolerance {
            out.evaluations = evaluations;
            return Ok(out);
        }
        if iteration > 0 && multipliers.is_empty() {
            return Err(Error::NoConvergence);
        }
        // Increase the penalty when feasibility stagnates. Occasional
        // increases on long runs accelerate convergence at high precision.
        if let Some(last) = previous
            && (iteration.is_multiple_of(4) || &measure * &four > last)
        {
            mu = mu.checked_mul(&four, w, Nearest)?;
            if mu.exponent().unwrap() + w as i64 > w as i64 / 2 {
                return Err(Error::NoConvergence);
            }
        }
        previous = Some(measure);
        let sub = minimize_bfgs(
            |y| eval(y)?.augmented(&multipliers, &mu, y[0].precision()),
            &x,
            w,
            &inner_tol,
            max_evaluations,
        )?;
        x = sub.point;
        let sample = eval(&x)?;
        for (r, lambda) in sample.rows.iter().zip(&mut multipliers) {
            *lambda = Sample::update(r, lambda, &mu, w)?;
        }
        iteration += 1;
    }
}
