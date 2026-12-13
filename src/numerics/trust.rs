//! Newton trust regions and smooth constrained residual models.
use super::{
    ConstrainedResult, Constraint, minimize_constrained,
    optimize::{
        Evaluation, OptimizationResult, check, least_squares_model, norm, round, start, trial,
        vector,
    },
};
use crate::{Error, Float, Int, Matrix, Result, RoundingMode::Nearest};
use alloc::{vec, vec::Vec};

fn dot(x: &[Float], y: &[Float], w: u64) -> Result<Float> {
    Float::checked_dot(x, y, w, Nearest)
}

fn apply(h: &Matrix<Float>, v: &[Float], w: u64) -> Result<Vec<Float>> {
    h.as_slice()
        .chunks_exact(v.len())
        .map(|row| dot(row, v, w))
        .collect()
}

// Find the forward intersection of step + t*d with the trust sphere.
// Choose the form that avoids subtracting nearly equal square roots.
fn boundary(step: &[Float], d: &[Float], radius2: &Float, w: u64) -> Result<Vec<Float>> {
    let gap = radius2 - dot(step, step, w)?;
    let sd = dot(step, d, w)?;
    let dd = dot(d, d, w)?;
    let root = dd
        .checked_fma(&gap, &sd.checked_mul(&sd, w, Nearest)?, w, Nearest)?
        .checked_sqrt(w, Nearest)?;
    let t = if sd.is_sign_negative() {
        (root - sd).checked_div(&dd, w, Nearest)?
    } else {
        gap.checked_div(&(root + sd), w, Nearest)?
    };
    trial(step, d, &t, w)
}

// Steihaug truncated conjugate gradients for the local quadratic model.
// Residual r = g + H*step. Stop on the sphere, at nonpositive curvature
// or when additional conjugate directions would be dominated by noise.
fn subproblem(
    g: &[Float],
    h: &Matrix<Float>,
    radius: &Float,
    w: u64,
) -> Result<(Vec<Float>, bool)> {
    let radius2 = radius.checked_mul(radius, w, Nearest)?;
    let mut step = vec![Float::zero(w); g.len()];
    let mut r = g.to_vec();
    let mut d: Vec<_> = g.iter().map(Float::neg).collect();
    let mut rr = dot(&r, &r, w)?;
    let stop = rr.checked_ldexp(-i128::from(w))?;
    for i in 0..g.len() {
        let hd = apply(h, &d, w)?;
        let curvature = dot(&d, &hd, w)?;
        if curvature.is_zero() || curvature.is_sign_negative() {
            return Ok((boundary(&step, &d, &radius2, w)?, true));
        }
        let alpha = rr.checked_div(&curvature, w, Nearest)?;
        let candidate = trial(&step, &d, &alpha, w)?;
        if dot(&candidate, &candidate, w)? >= radius2 {
            return Ok((boundary(&step, &d, &radius2, w)?, true));
        }
        step = candidate;
        if i + 1 == g.len() {
            break;
        }
        for (ri, hdi) in r.iter_mut().zip(hd) {
            *ri = alpha.checked_fma(&hdi, ri, w, Nearest)?;
        }
        let next = dot(&r, &r, w)?;
        if next <= stop {
            break;
        }
        let beta = next.checked_div(&rr, w, Nearest)?;
        for (di, ri) in d.iter_mut().zip(&r) {
            *di = beta.checked_fma(di, &ri.neg(), w, Nearest)?;
        }
        rr = next;
    }
    Ok((step, false))
}

/// Minimizes a smooth objective by trust-region Newton iteration. The
/// callback returns `(value, gradient, Hessian)`, optionally wrapped in
/// [`crate::Result`]. The Hessian must be square and exactly symmetric.
/// `initial_radius` is a positive finite Euclidean step bound, adapted
/// after trial evaluations using actual versus predicted decrease.
///
/// Each step approximately minimizes a quadratic model with truncated
/// conjugate gradients. Nonpositive curvature takes the search to the
/// trust-region boundary. The infinity norm of the gradient at the rounded
/// result must be at most `tolerance`. Stationary points can include saddles
/// and maxima. The method does not test second-order optimality.
///
/// The evaluation limit includes rejected steps and any extra check after
/// rounding. Invalid dimensions, asymmetry or nonfinite data give
/// [`Error::Domain`]. Budget exhaustion gives [`Error::ResourceLimit`].
/// A stalled step, lack of predicted decrease or failed rounding check
/// gives [`Error::NoConvergence`]. Requires `numerics` and `linalg`.
pub fn minimize_trust_region<T: Evaluation<(Float, Vec<Float>, Matrix<Float>)>>(
    mut f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    initial_radius: &Float,
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<OptimizationResult> {
    let (mut x, w) = start(initial, precision, tolerance)?;
    check(initial_radius)?;
    if initial_radius.is_zero() || initial_radius.is_sign_negative() {
        return Err(Error::Domain);
    }
    let mut radius = initial_radius.round(w, Nearest);
    let mut count = 0;
    let mut eval = |x: &[Float]| {
        if count == max_evaluations {
            return Err(Error::ResourceLimit);
        }
        count += 1;
        let (value, gradient, h) = f(x).evaluate()?;
        check(&value)?;
        if !h.is_square() || h.rows() != x.len() {
            return Err(Error::Domain);
        }
        h.as_slice().iter().try_for_each(check)?;
        for i in 0..h.rows() {
            for j in 0..i {
                if h.get(i, j) != h.get(j, i) {
                    return Err(Error::Domain);
                }
            }
        }
        Ok((value.round(w, Nearest), vector(gradient, x.len(), w)?, h))
    };
    let one = Float::from_int(&Int::ONE, w, Nearest);
    let accept = one.checked_ldexp(-3)?;
    let shrink = one.checked_ldexp(-2)?;
    let grow = &one - &shrink;
    let (mut value, mut g, mut h) = eval(&x)?;
    while norm(&g) > *tolerance {
        let (s, at_boundary) = subproblem(&g, &h, &radius, w)?;
        let linear = dot(&g, &s, w)?;
        let quadratic = dot(&s, &apply(&h, &s, w)?, w)?.checked_ldexp(-1)?;
        let predicted = linear.checked_add(&quadratic, w, Nearest)?.neg();
        if predicted.is_zero() || predicted.is_sign_negative() {
            return Err(Error::NoConvergence);
        }
        let next = trial(&x, &s, &one, w)?;
        let candidate = eval(&next)?;
        let ratio = (&value - &candidate.0).checked_div(&predicted, w, Nearest)?;
        if ratio < shrink {
            radius = radius.checked_ldexp(-2)?;
        } else if at_boundary && ratio > grow {
            radius = radius.checked_ldexp(1)?;
        }
        if ratio >= accept {
            x = next;
            (value, g, h) = candidate;
        }
    }
    let point = round(&x, precision);
    if point != x {
        (value, g, _) = eval(&round(&point, w))?;
    }
    let gradient_norm = norm(&g);
    if gradient_norm > *tolerance {
        return Err(Error::NoConvergence);
    }
    Ok(OptimizationResult {
        point,
        value: value.round(precision, Nearest),
        gradient_norm,
        evaluations: count,
    })
}

/// Fits nonlinear least squares under smooth equality and inequality
/// constraints. The callback returns `(residuals, Jacobian, constraints)`,
/// optionally wrapped in [`crate::Result`]. Supply a nonempty residual
/// vector of fixed length and one Jacobian row per residual.
///
/// Computes `½ ‖r‖₂²` and its gradient `Jᵀr` using dot products with one
/// final rounding. Delegates to [`minimize_constrained`] for the augmented
/// Lagrangian iteration and all stopping checks. Trial points may be
/// infeasible. The returned diagnostics describe first-order stationarity
/// at the rounded point, with no guarantee of zero residual or global
/// optimality. Requires `numerics` and `linalg`.
pub fn constrained_least_squares<T: Evaluation<(Vec<Float>, Matrix<Float>, Vec<Constraint>)>>(
    mut f: impl FnMut(&[Float]) -> T,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<ConstrainedResult> {
    let mut rows = None;
    minimize_constrained(
        |x| {
            let (residual, jacobian, constraints) = f(x).evaluate()?;
            if *rows.get_or_insert(residual.len()) != residual.len() {
                return Err(Error::Domain);
            }
            let (value, gradient) =
                least_squares_model(&residual, &jacobian, x.len(), x[0].precision())?;
            Ok((value, gradient, constraints))
        },
        initial,
        precision,
        tolerance,
        max_evaluations,
    )
}
