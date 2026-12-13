//! Implicit SDIRK2 and variable-step BDF2 integration.
use super::{Estimate, NumericalError as E, distance, dopri::check_range, working_precision};
use crate::{Float, Int, Matrix, RoundingMode::Nearest, linalg::lu};
use alloc::{vec, vec::Vec};

struct Problem<F> {
    f: F,
    budget: usize,
    calls: usize,
    w: u64,
    gamma: Float,
    one: Float,
}

struct Stage {
    y: Vec<Float>,
    derivative: Vec<Float>,
}

impl<F: FnMut(&Float, &[Float]) -> (Vec<Float>, Matrix<Float>)> Problem<F> {
    // Newton iteration for Y = base + h γ f(t,Y). A singular Newton
    // matrix or a failed stage requests a shorter step. All evaluations
    // count toward the same budget, including failed attempts.
    fn stage(
        &mut self,
        t: &Float,
        base: &[Float],
        diagonal: &Float,
        target: &Float,
    ) -> Result<Option<Stage>, E> {
        let n = base.len();
        let mut y = base.to_vec();
        let w = self.w;
        for _ in 0..12 {
            if self.calls == self.budget {
                return Err(E::EvaluationLimit);
            }
            self.calls += 1;
            let (dy, mut j) = (self.f)(t, &y);
            if dy.len() != n || j.rows() != n || j.cols() != n {
                return Err(E::DimensionMismatch);
            }
            for z in dy.iter().chain(j.as_slice()) {
                check_range(z)?;
            }
            let r: Vec<_> = dy
                .iter()
                .zip(base)
                .zip(&y)
                .map(|((d, b), x)| diagonal.fma(d, &(b - x), w, Nearest))
                .collect();
            if r.iter().all(|v| v.abs() <= *target) {
                return Ok(Some(Stage { y, derivative: dy }));
            }
            let neg = -diagonal;
            let zero = Float::zero(w);
            for row in 0..n {
                for col in 0..n {
                    let id = if row == col { &self.one } else { &zero };
                    let v = neg.fma(j.get(row, col), id, w, Nearest);
                    j.set(row, col, v);
                }
            }
            let correction = match lu(&j, w).and_then(|f| f.solve(&r, w)) {
                Ok(d) => d,
                Err(crate::Error::Domain | crate::Error::NoConvergence) => return Ok(None),
                Err(_) => return Err(E::InvalidPrecision),
            };
            let mut changed = false;
            for (x, d) in y.iter_mut().zip(correction) {
                let next = x.add(&d, w, Nearest);
                check_range(&next)?;
                changed |= *x != next;
                *x = next;
            }
            if !changed {
                return Ok(None);
            }
        }
        Ok(None)
    }

    fn step(
        &mut self,
        start: &Float,
        end: &Float,
        y: &[Float],
        target: &Float,
    ) -> Result<Option<Vec<Float>>, E> {
        let h = end - start;
        let diagonal = &h * &self.gamma;
        let stage_time = start + &diagonal;
        let Some(first) = self.stage(&stage_time, y, &diagonal, target)? else {
            return Ok(None);
        };
        let scale = h - &diagonal;
        let base = y
            .iter()
            .zip(first.derivative)
            .map(|(v, d)| scale.fma(&d, v, self.w, Nearest))
            .collect::<Vec<_>>();
        for z in &base {
            check_range(z)?;
        }
        Ok(self.stage(end, &base, &diagonal, target)?.map(|s| s.y))
    }

    // Differentiate the quadratic through the two previous states and
    // the unknown endpoint. For r = h / previous_h, the result is
    // y_new = y + r²/(1+2r)(y - y_old) + h(1+r)/(1+2r) f(t_new,y_new).
    fn bdf_step(
        &mut self,
        old: (&Float, &[Float]),
        start: (&Float, &[Float]),
        end: &Float,
        target: &Float,
    ) -> Result<Option<Vec<Float>>, E> {
        let h = end - start.0;
        let ratio = &h / (start.0 - old.0);
        let denom = &self.one + (&ratio + &ratio);
        let diagonal = h * ((&self.one + &ratio) / &denom);
        let factor = (&ratio * &ratio) / denom;
        let base = start
            .1
            .iter()
            .zip(old.1)
            .map(|(now, prev)| {
                let value = factor.fma(&(now - prev), now, self.w, Nearest);
                check_range(&value)?;
                Ok(value)
            })
            .collect::<Result<Vec<_>, E>>()?;
        Ok(self.stage(end, &base, &diagonal, target)?.map(|s| s.y))
    }

    // The second-order local error depends on the ratio of adjacent
    // step lengths. Use the full discrepancy to guide the controller.
    fn bdf_attempt(
        &mut self,
        old: (&Float, &[Float]),
        start: (&Float, &[Float]),
        mid: &Float,
        end: &Float,
        target: &Float,
    ) -> Result<Option<(Vec<Float>, Float)>, E> {
        let Some(coarse) = self.bdf_step(old, start, end, target)? else {
            return Ok(None);
        };
        let Some(first) = self.bdf_step(old, start, mid, target)? else {
            return Ok(None);
        };
        let Some(fine) = self.bdf_step(start, (mid, &first), end, target)? else {
            return Ok(None);
        };
        let error = distance(&coarse, &fine, self.w);
        Ok(Some((fine, error)))
    }

    fn attempt(
        &mut self,
        start: &Float,
        mid: &Float,
        end: &Float,
        state: &[Float],
        target: &Float,
    ) -> Result<Option<(Vec<Float>, Float)>, E> {
        let Some(coarse) = self.step(start, end, state, target)? else {
            return Ok(None);
        };
        let Some(first) = self.step(start, mid, state, target)? else {
            return Ok(None);
        };
        let Some(fine) = self.step(mid, end, &first, target)? else {
            return Ok(None);
        };
        let three = Float::from_int(&Int::from(3), self.w, Nearest);
        let error = distance(&coarse, &fine, self.w) / three;
        Ok(Some((fine, error)))
    }
}

/// Integrates a stiff scalar ODE with the implicit [`ode_sdirk2_system`]
/// method. The callback returns `(f(t,y), ∂f/∂y)` at one point.
///
/// ```
/// use puremp::{Float,RoundingMode::Nearest,numerics::ode_sdirk2};
/// let f=|v| Float::from_f64(v,96,Nearest);
/// // Relaxation toward y = t with rate 10^6.
/// let result=ode_sdirk2(|t,y| {
///     let k=f(-1e6);
///     (&k*(y-t)+f(1.), k)
/// }, &f(0.), &f(1.), &f(0.), 96,&f(1e-16),100)?;
/// assert_eq!(result.value,f(1.));
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn ode_sdirk2(
    mut f: impl FnMut(&Float, &Float) -> (Float, Float),
    a: &Float,
    b: &Float,
    initial: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Float>, E> {
    let out = ode_sdirk2_system(
        |t, y| {
            let (dy, j) = f(t, &y[0]);
            (vec![dy], Matrix::new(1, 1, vec![j]))
        },
        a,
        b,
        core::slice::from_ref(initial),
        precision,
        tolerance,
        max_evaluations,
    )?;
    Ok(Estimate {
        value: out.value.into_iter().next().unwrap(),
        error: out.error,
        evaluations: out.evaluations,
    })
}

/// Solves a stiff system `y' = f(t,y)` with a two-stage, second-order
/// L-stable SDIRK method. Requires `numerics` and `linalg`. The callback
/// supplies the derivative and its square Jacobian with respect to the
/// state. One call counts as one evaluation including during rejected
/// steps. The right-hand side should be deterministic.
///
/// Uses the diagonal coefficient `1 − 1/√2`, stiffly accurate weights
/// `(1 − γ, γ)` and up to twelve Newton evaluations per stage. Each step
/// compares one full step with two half steps, keeping the latter.
/// A stage failure or excess local error halves the step. Each accepted
/// step receives an absolute tolerance proportional to its span. The
/// estimated error sums the step differences divided by three plus final
/// rounding. This estimate can miss rapid transients or error growth.
///
/// Returns [`super::NumericalError::EvaluationLimit`] on budget exhaustion.
/// A zero-length interval needs no derivative evaluation. Dimension and
/// input checks follow [`super::ode_dopri5_system`]. A missing midpoint
/// or excessive rounding gives [`super::NumericalError::InsufficientPrecision`].
pub fn ode_sdirk2_system(
    f: impl FnMut(&Float, &[Float]) -> (Vec<Float>, Matrix<Float>),
    a: &Float,
    b: &Float,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Vec<Float>>, E> {
    integrate::<false>(f, a, b, initial, precision, tolerance, max_evaluations)
}

/// Adaptive second-order backward differentiation for a stiff scalar
/// equation. The callback returns the derivative and its derivative with
/// respect to the state. See [`ode_bdf2_system`] for controls and limits.
pub fn ode_bdf2(
    mut f: impl FnMut(&Float, &Float) -> (Float, Float),
    a: &Float,
    b: &Float,
    initial: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Float>, E> {
    let out = ode_bdf2_system(
        |t, y| {
            let (dy, j) = f(t, &y[0]);
            (vec![dy], Matrix::new(1, 1, vec![j]))
        },
        a,
        b,
        core::slice::from_ref(initial),
        precision,
        tolerance,
        max_evaluations,
    )?;
    Ok(Estimate {
        value: out.value.into_iter().next().unwrap(),
        error: out.error,
        evaluations: out.evaluations,
    })
}

/// Solves a stiff initial-value problem by variable-step BDF2. Requires
/// `linalg` and `numerics`. The callback returns `f(t,y)` and its Jacobian
/// with respect to y. The first step uses [`ode_sdirk2_system`] over at
/// most half the interval. Subsequent steps use a quadratic interpolant
/// through the two most recent accepted values and the unknown endpoint.
///
/// Each trial compares one step with two half steps, keeping the refined
/// value. Step growth is limited to a factor of two. Rejected trials
/// retain the history and count against the same callback budget. Newton
/// solves, precision checks and evaluation limits follow [`ode_sdirk2_system`].
/// The error estimate sums the startup estimate, subsequent step discrepancies
/// and final rounding. It can miss transients or growth of earlier errors.
/// Restart the method at discontinuities in the right-hand side.
pub fn ode_bdf2_system(
    f: impl FnMut(&Float, &[Float]) -> (Vec<Float>, Matrix<Float>),
    a: &Float,
    b: &Float,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Vec<Float>>, E> {
    integrate::<true>(f, a, b, initial, precision, tolerance, max_evaluations)
}

fn integrate<const BDF: bool>(
    f: impl FnMut(&Float, &[Float]) -> (Vec<Float>, Matrix<Float>),
    a: &Float,
    b: &Float,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Vec<Float>>, E> {
    let w = working_precision(a, b, initial, precision, tolerance, max_evaluations)?;
    if w >= (1 << 30) - 128 {
        return Err(E::InvalidPrecision);
    }
    let w = w + 32;
    if initial.is_empty() {
        return Err(E::DimensionMismatch);
    }
    for v in initial.iter().chain([a, b, tolerance]) {
        check_range(v)?;
    }
    let mut state = initial
        .iter()
        .map(|v| v.round(w, Nearest))
        .collect::<Vec<_>>();
    let mut t = a.round(w, Nearest);
    let b = b.round(w, Nearest);
    let span = &b - &t;
    let mut previous: Option<(Float, Vec<Float>)> = None;
    let power = |e| Float::from_int_exp(&Int::ONE, e, w, Nearest);
    let one = power(0);
    let half = power(-1);
    let mut h = if BDF { &span * &half } else { span.clone() };
    let gamma = &one - half.sqrt(w, Nearest);
    let mut problem = Problem {
        f,
        budget: max_evaluations,
        calls: 0,
        w,
        gamma,
        one,
    };
    let mut total = Float::zero(w);
    while t != b {
        let remaining = &b - &t;
        let end = if h.abs() >= remaining.abs() {
            b.clone()
        } else {
            &t + &h
        };
        let mid = (&t + &end) * &half;
        if mid == t || mid == end {
            return Err(E::InsufficientPrecision);
        }
        h = &end - &t;
        let allowance = (&h / &span) * tolerance * &half;
        let target = &allowance * power(-6);
        let attempt = if let Some((old_t, old_state)) = &previous {
            problem.bdf_attempt((old_t, old_state), (&t, &state), &mid, &end, &target)?
        } else {
            problem.attempt(&t, &mid, &end, &state, &target)?
        };
        if let Some((fine, error)) = attempt
            && error <= allowance
        {
            if BDF {
                previous = Some((t, state));
            }
            state = fine;
            t = end;
            total = total + &error;
            if error * power(3) <= allowance {
                h = &h + &h;
            }
        } else {
            h = &mid - &t;
            if &t + &h == end {
                return Err(E::InsufficientPrecision);
            }
        }
    }
    let value = state
        .iter()
        .map(|v| v.round(precision, Nearest))
        .collect::<Vec<_>>();
    let error = total + distance(&state, &value, w);
    if &error > tolerance {
        return Err(E::InsufficientPrecision);
    }
    Ok(Estimate {
        value,
        error,
        evaluations: problem.calls,
    })
}
