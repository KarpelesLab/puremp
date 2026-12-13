//! Adaptive Dormand–Prince 5(4) for smooth, nonstiff systems.
use super::{Estimate, NumericalError as E, distance, working_precision};
use crate::{Float, Int, RoundingMode::Nearest};
use alloc::{vec, vec::Vec};

type Ratio = (i32, i32);

// The six stages following the initial derivative. The final row also
// gives the order-five solution, so the last derivative starts the next
// accepted step. Keep coefficients rational until working precision is known.
const STAGES: [(Ratio, &[Ratio]); 6] = [
    ((1, 5), &[(1, 5)]),
    ((3, 10), &[(3, 40), (9, 40)]),
    ((4, 5), &[(44, 45), (-56, 15), (32, 9)]),
    (
        (8, 9),
        &[(19372, 6561), (-25360, 2187), (64448, 6561), (-212, 729)],
    ),
    (
        (1, 1),
        &[
            (9017, 3168),
            (-355, 33),
            (46732, 5247),
            (49, 176),
            (-5103, 18656),
        ],
    ),
    (
        (1, 1),
        &[
            (35, 384),
            (0, 1),
            (500, 1113),
            (125, 192),
            (-2187, 6784),
            (11, 84),
        ],
    ),
];

// Fifth minus fourth order weights. Direct application keeps small errors
// visible even when a large component of the solution barely changes.
const DIFFERENCE: [Ratio; 7] = [
    (71, 57600),
    (0, 1),
    (-71, 16695),
    (71, 1920),
    (-17253, 339200),
    (22, 525),
    (-1, 40),
];

pub(super) fn check_range(v: &Float) -> Result<(), E> {
    if !v.is_finite() {
        return Err(E::NonFinite);
    }
    // Bound both the shifted exponent and the precision before rounding
    // an external input or derivative to working precision.
    if v.precision() >= 1 << 30 || v.exponent().is_some_and(|e| e.unsigned_abs() >= 1 << 56) {
        return Err(E::InvalidPrecision);
    }
    Ok(())
}

fn combination(slopes: &[Vec<Float>], weights: &[Float], i: usize, w: u64) -> Float {
    debug_assert_eq!(slopes.len(), weights.len());
    let mut z = Float::zero(w);
    for (k, weight) in slopes.iter().zip(weights) {
        if !weight.is_zero() {
            z = k[i].fma(weight, &z, w, Nearest);
        }
    }
    z
}

/// Solves the scalar initial-value problem `y' = f(t,y)` using an adaptive
/// fifth-order Runge–Kutta method. See [`ode_dopri5_system`] for the error
/// estimate, step control and limits.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, numerics::ode_dopri5};
/// let one = Float::from_f64(1.0, 96, Nearest);
/// let tol = Float::from_f64(1e-8, 96, Nearest);
/// let out = ode_dopri5(|_, y| -y, &Float::zero(96), &one, &one, 96, &tol, 1000)?;
/// assert!((out.value.to_f64() - 0.36787944117144233).abs() < 1e-8);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn ode_dopri5(
    mut f: impl FnMut(&Float, &Float) -> Float,
    a: &Float,
    b: &Float,
    initial: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Float>, E> {
    let result = ode_dopri5_system(
        |t, y| vec![f(t, &y[0])],
        a,
        b,
        core::slice::from_ref(initial),
        precision,
        tolerance,
        max_evaluations,
    )?;
    Ok(Estimate {
        value: result.value.into_iter().next().unwrap(),
        error: result.error,
        evaluations: result.evaluations,
    })
}

/// Advances `y' = f(t,y)` from `a` to `b` by adaptive Dormand–Prince 5(4).
/// Supports either direction of integration. The derivative must supply one
/// finite value per component. Except on a zero-length interval, the first
/// derivative costs one evaluation and each attempted step costs six,
/// including rejected attempts. Use a deterministic callback because end
/// derivatives are reused.
///
/// Each step receives a fraction of the absolute tolerance proportional to
/// its length. The maximum component difference between the embedded orders
/// controls step rejection and growth. [`Estimate::error`] sums the accepted
/// differences and includes final rounding. It is heuristic and does not
/// bound error amplification. For stiff systems or stringent tolerances
/// compare with [`super::solve_ivp`] on shorter intervals.
///
/// If no representable time increment remains or output rounding costs too
/// much, returns [`super::NumericalError::InsufficientPrecision`].
/// Working precisions at or above 2³⁰ bits or stored input and callback
/// exponents with magnitude at least 2⁵⁶ give
/// [`super::NumericalError::InvalidPrecision`].
pub fn ode_dopri5_system(
    f: impl FnMut(&Float, &[Float]) -> Vec<Float>,
    a: &Float,
    b: &Float,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<Estimate<Vec<Float>>, E> {
    integrate(
        f,
        (a, b),
        initial,
        precision,
        tolerance,
        max_evaluations,
        |_, _, _| {},
    )
}

// The observer runs at the initial point and each accepted endpoint.
// A zero-length interval has no derivative evaluation.
pub(super) fn integrate(
    mut f: impl FnMut(&Float, &[Float]) -> Vec<Float>,
    (a, b): (&Float, &Float),
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
    mut observe: impl FnMut(&Float, &[Float], &[Float]),
) -> Result<Estimate<Vec<Float>>, E> {
    let w = working_precision(a, b, initial, precision, tolerance, max_evaluations)?;
    if initial.is_empty() {
        return Err(E::DimensionMismatch);
    }
    if w >= 1 << 30 {
        return Err(E::InvalidPrecision);
    }
    for v in initial.iter().chain([a, b, tolerance]) {
        check_range(v)?;
    }
    let mut state: Vec<_> = initial.iter().map(|v| v.round(w, Nearest)).collect();
    let mut error = Float::zero(w);
    let mut evaluations = 0;
    let finish = |state: &[Float], error: &Float, evaluations| {
        let value: Vec<_> = state.iter().map(|v| v.round(precision, Nearest)).collect();
        let error = error.add(&distance(state, &value, w), w, Nearest);
        if &error > tolerance {
            return Err(E::InsufficientPrecision);
        }
        Ok(Estimate {
            value,
            error,
            evaluations,
        })
    };
    if a == b {
        observe(&a.round(w, Nearest), &state, &[]);
        return finish(&state, &error, 0);
    }
    if max_evaluations < 7 {
        return Err(E::EvaluationLimit);
    }
    let mut derivative = |t: &Float, y: &[Float]| {
        let d = f(t, y);
        if d.len() != initial.len() {
            return Err(E::DimensionMismatch);
        }
        for v in &d {
            check_range(v)?;
        }
        Ok(d)
    };
    let int = |i| Float::from_int(&Int::from(i), w, Nearest);
    let ratio = |(a, b): Ratio| int(a) / int(b);
    let weights = |row: &[Ratio]| row.iter().copied().map(ratio).collect::<Vec<_>>();
    let stages = STAGES.map(|(c, row)| (ratio(c), weights(row)));
    let diff = weights(&DIFFERENCE);
    let mut t = a.round(w, Nearest);
    let b = b.round(w, Nearest);
    let span = &b - &t;
    let mut h = span.clone();
    let half = ratio((1, 2));
    let growth = int(32);
    let mut slopes = Vec::with_capacity(7);
    slopes.push(derivative(&t, &state)?);
    observe(&t, &state, &slopes[0]);
    evaluations += 1;
    let mut candidate = vec![Float::zero(w); state.len()];
    while t != b {
        if max_evaluations - evaluations < 6 {
            return Err(E::EvaluationLimit);
        }
        let remaining = &b - &t;
        let end = if h.abs() >= remaining.abs() {
            b.clone()
        } else {
            &t + &h
        };
        if end == t {
            return Err(E::InsufficientPrecision);
        }
        // Use the actual representable span of the step.
        h = &end - &t;
        for (stage, (c, row)) in stages.iter().enumerate() {
            let time = if stage >= 4 {
                end.clone()
            } else {
                h.fma(c, &t, w, Nearest)
            };
            for (i, y) in candidate.iter_mut().enumerate() {
                *y = h.fma(&combination(&slopes, row, i, w), &state[i], w, Nearest);
                check_range(y)?;
            }
            slopes.push(derivative(&time, &candidate)?);
        }
        evaluations += 6;
        let mut local = Float::zero(w);
        for i in 0..state.len() {
            let difference = combination(&slopes, &diff, i, w).abs();
            if difference > local {
                local = difference;
            }
        }
        local = local * h.abs();
        let allowance = (&h / &span) * tolerance * &half;
        if local <= allowance {
            core::mem::swap(&mut state, &mut candidate);
            t = end;
            error = error + &local;
            slopes.swap(0, 6);
            observe(&t, &state, &slopes[0]);
            // Halving changes the local error by about 32 and the
            // allowance by 2. A factor of 32 leaves room for growth.
            if local * &growth <= allowance {
                h = &h + &h;
            }
        } else {
            h = h * &half;
            if &t + &h == end {
                return Err(E::InsufficientPrecision);
            }
        }
        slopes.truncate(1);
    }
    finish(&state, &error, evaluations)
}
