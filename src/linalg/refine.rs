//! Iterative refinement with a posteriori error bounds for dyadic systems.

use super::{
    Error, Float, Matrix, Nearest, Result, Vec, extreme_exponent, lu, one, working_precision,
};
use crate::{
    FloatScratch,
    RoundingMode::{self, AwayFromZero, TowardNegative as Down, TowardPositive as Up},
};
use core::mem::swap;

type M = Matrix<Float>;

/// Refined solution of `A x = b` and rigorous infinity-norm bounds.
/// Bounds apply to the returned rounded vector and the exact binary inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct RefinedSolution {
    /// Approximation at the requested precision.
    pub solution: Vec<Float>,
    /// Upper bound on `‖b − A solution‖∞`.
    pub residual_bound: Float,
    /// Upper bound on `‖solution − A⁻¹ b‖∞`.
    pub error_bound: Float,
    /// Number of residual corrections attempted after the initial solve.
    pub iterations: usize,
}

fn max(x: Float, y: Float) -> Float {
    if x > y { x } else { y }
}

fn magnitude(mut x: Float) -> Float {
    if x.is_sign_negative() {
        x.neg_assign();
    }
    x
}

// Accumulate b_i and all negated products in the same bins. This
// retains small residuals even after large cancellation.
fn residual(a: &M, b: &[Float], x: &[Float], w: u64, m: RoundingMode) -> Result<Vec<Float>> {
    let mut scratch = FloatScratch::new();
    let mut result = Vec::with_capacity(x.len());
    for (i, bi) in b.iter().enumerate() {
        let row = &a.as_slice()[i * x.len()..(i + 1) * x.len()];
        let mut r = Float::zero(w);
        scratch.residual_into(&mut r, row, x, bi, m)?;
        result.push(r);
    }
    Ok(result)
}

// Prove ‖I − Y A‖∞ < 1 with directed rounding and return a positive
// lower bound on 1 − ‖I − Y A‖∞. A successful check proves A invertible.
fn margin(a: &M, y: &M, w: u64) -> Result<Float> {
    let n = a.rows();
    let unit = one(w);
    let mut sums = alloc::vec![Float::zero(w); n];
    let mut scratch = FloatScratch::new();
    let mut col = Vec::with_capacity(n);
    let mut term = Float::zero(w);
    let mut next = Float::zero(w);
    // Gather each column once. Row sums still accumulate left to right.
    for j in 0..n {
        col.clear();
        col.extend(a.as_slice()[j..].iter().step_by(n));
        for (i, sum) in sums.iter_mut().enumerate() {
            let row = &y.as_slice()[i * n..(i + 1) * n];
            if i == j {
                scratch.dot_column_into(&mut term, row, &col, Down)?;
                let lo = term.checked_sub(&unit, w, Down)?;
                scratch.dot_column_into(&mut term, row, &col, Up)?;
                let hi = term.checked_sub(&unit, w, Up)?;
                term = max(magnitude(lo), magnitude(hi));
            } else {
                // Here the identity entry is zero. Rounding away from
                // zero picks the larger absolute endpoint in one pass.
                scratch.dot_column_into(&mut term, row, &col, AwayFromZero)?;
                term = magnitude(term);
            }
            if !term.is_zero() {
                if sum.is_zero() {
                    swap(sum, &mut term);
                } else {
                    scratch.add_into(&mut next, sum, &term, Up)?;
                    swap(sum, &mut next);
                }
            }
        }
    }
    let rho = sums.into_iter().fold(Float::zero(w), max);
    if rho >= unit {
        return Err(Error::NoConvergence);
    }
    unit.checked_sub(&rho, w, Down)
}

fn bounds(
    a: &M,
    b: &[Float],
    x: Vec<Float>,
    y: &M,
    margin: &Float,
    p: u64,
    w: u64,
) -> Result<RefinedSolution> {
    let lower = residual(a, b, &x, w, Down)?;
    let upper = residual(a, b, &x, w, Up)?;
    // Bound Y r directly, avoiding a loose ‖Y‖∞ ‖r‖∞ bound when the
    // equations are on very different scales.
    let mut z = Float::zero(w);
    let mut next = Float::zero(w);
    let mut scratch = FloatScratch::new();
    for i in 0..x.len() {
        let mut lo = Float::zero(w);
        let mut hi = Float::zero(w);
        for j in 0..x.len() {
            let v = y.get(i, j);
            let (l, h) = if v.is_sign_negative() {
                (&upper[j], &lower[j])
            } else {
                (&lower[j], &upper[j])
            };
            scratch.fma_into(&mut next, v, l, &lo, Down)?;
            swap(&mut lo, &mut next);
            scratch.fma_into(&mut next, v, h, &hi, Up)?;
            swap(&mut hi, &mut next);
        }
        z = max(z, max(magnitude(lo), magnitude(hi)));
    }
    let r = lower
        .into_iter()
        .chain(upper)
        .map(magnitude)
        .fold(Float::zero(w), max);
    Ok(RefinedSolution {
        solution: x,
        residual_bound: r.checked_round(p, Up)?,
        error_bound: z.checked_div(margin, p, Up)?,
        iterations: 0,
    })
}

/// Solves a real square system with iterative refinement and verifies an
/// absolute forward error bound. All entries of `a` and `b` are treated as
/// exact binary values. The bound excludes input uncertainty.
///
/// The method reuses pivoted LU factors for corrections and forms an
/// approximate inverse `Y` for verification. If `ρ = ‖I − Y A‖∞ < 1`, then
/// `‖x − A⁻¹ b‖∞ ≤ ‖Y (b − Ax)‖∞ / (1 − ρ)`. Directed rounding encloses
/// both numerator and denominator. Verification costs cubic time and
/// quadratic storage. Each refinement step costs quadratic time.
///
/// A zero iteration budget verifies the initial solve. Otherwise the
/// routine attempts up to `max_iterations` corrections, stopping on an
/// exact solution or stagnation and returning the candidate with the
/// smallest verified forward error bound. This can still be a large
/// bound for an ill-conditioned system.
///
/// Returns [`Error::Domain`] on incompatible dimensions, invalid inputs
/// or a detected singularity. Returns [`Error::NoConvergence`] if the
/// contraction cannot be proved. Try a higher precision in that case.
/// As in [`lu`], the exact fallback has a resource limit. Guarded working
/// precision must fit below half the module's precision limit.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::solve_refined};
/// let f = |v| Float::from_f64(v, 96, Nearest);
/// let a = Matrix::new(2, 2, [3., 1., 1., 4.].map(f).to_vec());
/// let result = solve_refined(&a, &[f(1.), f(1.)], 96, 3)?;
/// assert!(result.error_bound < f(1e-27));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn solve_refined(
    a: &M,
    b: &[Float],
    precision: u64,
    max_iterations: usize,
) -> Result<RefinedSolution> {
    if !a.is_square() || a.rows() != b.len() || precision == 0 || b.iter().any(|x| !x.is_finite()) {
        return Err(Error::Domain);
    }
    if b.iter().any(extreme_exponent) {
        return Err(Error::Overflow);
    }
    let p = a
        .as_slice()
        .iter()
        .chain(b)
        .map(Float::precision)
        .fold(precision, u64::max);
    let w = working_precision(a, p)?;
    let high = 2 * w;
    if high >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    let factor = lu(a, w)?;
    let n = b.len();
    let mut y = M::filled(Float::zero(w), n, n);
    let mut col = alloc::vec![Float::zero(w); n];
    for j in 0..n {
        col[j] = one(w);
        for (i, v) in factor.solve(&col, w)?.into_iter().enumerate() {
            y.set(i, j, v);
        }
        col[j] = Float::zero(w);
    }
    let gap = margin(a, &y, high)?;
    let mut x = factor.solve(b, w)?;
    let round = |x: &[Float]| {
        x.iter()
            .map(|z| z.checked_round(precision, Nearest))
            .collect::<Result<Vec<_>>>()
    };
    let mut best = bounds(a, b, round(&x)?, &y, &gap, precision, high)?;
    let mut previous = None;
    for i in 1..=max_iterations {
        if best.error_bound.is_zero() {
            break;
        }
        let r = residual(a, b, &x, high, Nearest)?;
        let norm = r.iter().map(Float::abs).fold(Float::zero(high), max);
        if norm.is_zero() || previous.is_some_and(|last| norm >= last) {
            break;
        }
        previous = Some(norm);
        let correction = factor.solve(&r, high)?;
        for (v, d) in x.iter_mut().zip(correction) {
            *v = v.checked_add(&d, high, Nearest)?;
        }
        let candidate = round(&x)?;
        if candidate != best.solution {
            let next = bounds(a, b, candidate, &y, &gap, precision, high)?;
            if next.error_bound < best.error_bound {
                best = next;
            }
        }
        best.iterations = i;
    }
    Ok(best)
}
