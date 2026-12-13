//! Dense output over the accepted steps of Dormand–Prince integration.
use super::{
    Estimate, NumericalError as E,
    dopri::{check_range, integrate},
};
use crate::{Float, Int, RoundingMode::Nearest};
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq)]
struct Node {
    t: Float,
    y: Vec<Float>,
    dy: Vec<Float>,
}

/// Crossing direction in integration order. On a backward solve a rising
/// event goes from negative to positive as physical time decreases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventDirection {
    /// A zero endpoint or a sign change in either direction.
    Any,
    /// A negative value followed by a nonnegative value.
    Rising,
    /// A positive value followed by a nonpositive value.
    Falling,
}

/// An event located on an interpolated trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct OdeEvent {
    /// Approximate zero time retained at integration working precision.
    pub time: Float,
    /// Interpolated state rounded to the requested solution precision.
    pub state: Vec<Float>,
    /// Final bracket width, zero if a sampled event value equals zero.
    /// Integration and interpolation errors are excluded.
    pub bracket_width: Float,
    /// Number of event callback invocations.
    pub evaluations: usize,
}

/// Accepted states and endpoint derivatives for cubic Hermite interpolation.
/// Storage grows with the product of the state dimension and accepted step
/// count. The error estimate applies only to the integration endpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct OdeTrajectory {
    nodes: Vec<Node>,
    precision: u64,
    /// The same final estimate as [`super::ode_dopri5_system`].
    pub estimate: Estimate<Vec<Float>>,
}

/// Integrates a vector initial-value problem and stores its accepted
/// endpoints for dense output and event detection. Uses the same budget
/// and step controller as [`super::ode_dopri5_system`]. Interpolation
/// between endpoints is cubic, with local interpolation error of order
/// four for smooth exact data. The integration tolerance controls the
/// endpoint estimate and does not certify intermediate values or events.
///
/// ```
/// use puremp::{Float, RoundingMode::Nearest, numerics::{EventDirection,ode_dopri5_dense}};
/// let f=|v| Float::from_f64(v,96,Nearest);
/// let path=ode_dopri5_dense(|_,y| vec![y[1].clone(), f(-2.)],
///     &f(0.),&f(2.),&[f(1.),f(0.)],96,&f(1e-15),64)?;
/// let hit=path.first_event(|_,y|y[0].clone(),EventDirection::Falling,&f(1e-12),64)?;
/// assert!((hit.unwrap().time-f(1.)).abs() < f(1e-12));
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn ode_dopri5_dense(
    f: impl FnMut(&Float, &[Float]) -> Vec<Float>,
    a: &Float,
    b: &Float,
    initial: &[Float],
    precision: u64,
    tolerance: &Float,
    max_evaluations: usize,
) -> Result<OdeTrajectory, E> {
    let mut nodes = Vec::new();
    let estimate = integrate(
        f,
        (a, b),
        initial,
        precision,
        tolerance,
        max_evaluations,
        |t, y, dy| {
            nodes.push(Node {
                t: t.clone(),
                y: y.to_vec(),
                dy: dy.to_vec(),
            });
        },
    )?;
    Ok(OdeTrajectory {
        nodes,
        precision,
        estimate,
    })
}

fn interpolate(a: &Node, b: &Node, t: &Float) -> Vec<Float> {
    let w = a.t.precision();
    let h = &b.t - &a.t;
    let s = (t - &a.t) / &h;
    let u = Float::from_int(&Int::ONE, w, Nearest) - &s;
    let weight = &s * &u;
    a.y.iter()
        .zip(&b.y)
        .zip(a.dy.iter().zip(&b.dy))
        .map(|((x, y), (dx, dy))| {
            let delta = y - x;
            let left = h.fma(dx, &delta.neg(), w, Nearest);
            let right = h.neg().fma(dy, &delta, w, Nearest);
            let offset = s.fma(&right, &(&u * &left), w, Nearest);
            weight.fma(&offset, &s.fma(&delta, x, w, Nearest), w, Nearest)
        })
        .collect()
}

impl OdeTrajectory {
    /// Accepted times at working precision, including both endpoints.
    pub fn times(&self) -> impl ExactSizeIterator<Item = &Float> {
        self.nodes.iter().map(|node| &node.t)
    }

    fn rounded(&self, y: &[Float]) -> Vec<Float> {
        y.iter().map(|z| z.round(self.precision, Nearest)).collect()
    }

    /// Evaluates the state at a point on the integration interval in
    /// logarithmic search time. Returns `Ok(None)` outside that interval.
    pub fn at(&self, t: &Float) -> Result<Option<Vec<Float>>, E> {
        check_range(t)?;
        let ascending = self.nodes[0].t <= self.nodes.last().unwrap().t;
        let i = self
            .nodes
            .partition_point(|a| if ascending { a.t < *t } else { a.t > *t });
        let Some(b) = self.nodes.get(i) else {
            return Ok(None);
        };
        if b.t == *t {
            return Ok(Some(self.rounded(&b.y)));
        }
        if i == 0 {
            return Ok(None);
        }
        let t = t.round(b.t.precision(), Nearest);
        Ok(Some(self.rounded(&interpolate(&self.nodes[i - 1], b, &t))))
    }

    /// Locates the first endpoint zero or sign change matching `direction`,
    /// in integration order. Bisects the interpolated trajectory until the
    /// bracket is at most `time_tolerance` wide. The event callback receives
    /// the working-precision time and state. It must be continuous and
    /// deterministic. The evaluation budget is independent of the ODE budget.
    ///
    /// A zero at the initial time matches only [`EventDirection::Any`].
    /// Crossings within a step with like-signed endpoints and tangential
    /// zeros can be missed. Split the integration at known changes.
    pub fn first_event(
        &self,
        mut event: impl FnMut(&Float, &[Float]) -> Float,
        direction: EventDirection,
        time_tolerance: &Float,
        max_evaluations: usize,
    ) -> Result<Option<OdeEvent>, E> {
        if !time_tolerance.is_finite()
            || time_tolerance.is_zero()
            || time_tolerance.is_sign_negative()
        {
            return Err(E::InvalidTolerance);
        }
        check_range(time_tolerance)?;
        let mut count = 0;
        let mut eval = |t: &Float, y: &[Float]| {
            if count == max_evaluations {
                return Err(E::EvaluationLimit);
            }
            count += 1;
            let value = event(t, y);
            check_range(&value)?;
            Ok(value)
        };
        let first = &self.nodes[0];
        let w = first.t.precision();
        let exact = |node: &Node, evaluations| {
            Ok(Some(OdeEvent {
                time: node.t.clone(),
                state: self.rounded(&node.y),
                bracket_width: Float::zero(w),
                evaluations,
            }))
        };
        let mut prev = eval(&first.t, &first.y)?;
        if direction == EventDirection::Any && prev.is_zero() {
            return exact(first, count);
        }
        for pair in self.nodes.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let next = eval(&b.t, &b.y)?;
            let rising = prev.is_sign_negative();
            let matches = match direction {
                EventDirection::Any => true,
                EventDirection::Rising => rising,
                EventDirection::Falling => !rising,
            };
            if !prev.is_zero() && matches && (next.is_zero() || next.is_sign_negative() != rising) {
                if next.is_zero() {
                    return exact(b, count);
                }
                let (mut left, mut right) = (a.t.clone(), b.t.clone());
                let half = Float::from_int_exp(&Int::ONE, -1, w, Nearest);
                loop {
                    let mid = (&left + &right) * &half;
                    let state = interpolate(a, b, &mid);
                    let width = right.sub(&left, w, crate::RoundingMode::AwayFromZero).abs();
                    let done = |bracket_width, evaluations| {
                        Ok(Some(OdeEvent {
                            time: mid.clone(),
                            state: self.rounded(&state),
                            bracket_width,
                            evaluations,
                        }))
                    };
                    if width <= *time_tolerance {
                        return done(width, count);
                    }
                    if mid == left || mid == right {
                        return Err(E::InsufficientPrecision);
                    }
                    let value = eval(&mid, &state)?;
                    if value.is_zero() {
                        return done(Float::zero(w), count);
                    }
                    if value.is_sign_negative() == rising {
                        left = mid;
                    } else {
                        right = mid;
                    }
                }
            }
            prev = next;
        }
        Ok(None)
    }
}
