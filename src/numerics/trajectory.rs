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
        event: impl FnMut(&Float, &[Float]) -> Float,
        direction: EventDirection,
        time_tolerance: &Float,
        max_evaluations: usize,
    ) -> Result<Option<OdeEvent>, E> {
        Ok(self
            .scan(event, direction, 0, time_tolerance, max_evaluations, true)?
            .pop())
    }

    /// Locates matching sign changes and sampled zeros in integration
    /// order. Checks `interior_samples` equally spaced interior points of
    /// each step in addition to its endpoints. Zero gives the node grid.
    /// A run of sampled zeros contributes only its first point. Each
    /// event records the cumulative evaluation count at discovery.
    ///
    /// The budget covers scanning and all bisections. Exhaustion returns
    /// [`super::NumericalError::EvaluationLimit`] even after earlier hits.
    /// Subdivision can reveal multiple crossings within a step. As with
    /// [`Self::first_event`], unsampled tangencies or an even number of
    /// crossings between samples can still go undetected. For one state
    /// component, enable `roots` to isolate all zeros of the interpolant
    /// with `component_roots`.
    pub fn events(
        &self,
        event: impl FnMut(&Float, &[Float]) -> Float,
        direction: EventDirection,
        interior_samples: usize,
        time_tolerance: &Float,
        max_evaluations: usize,
    ) -> Result<Vec<OdeEvent>, E> {
        self.scan(
            event,
            direction,
            interior_samples,
            time_tolerance,
            max_evaluations,
            false,
        )
    }

    fn scan(
        &self,
        mut event: impl FnMut(&Float, &[Float]) -> Float,
        direction: EventDirection,
        interior_samples: usize,
        time_tolerance: &Float,
        max_evaluations: usize,
        first_only: bool,
    ) -> Result<Vec<OdeEvent>, E> {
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
            Ok((value, count))
        };
        let first = &self.nodes[0];
        let w = first.t.precision();
        let mut hits = Vec::new();
        let sample = |t: &Float, y: &[Float], evaluations| OdeEvent {
            time: t.clone(),
            state: self.rounded(y),
            bracket_width: Float::zero(w),
            evaluations,
        };
        let (mut prev, calls) = eval(&first.t, &first.y)?;
        if direction == EventDirection::Any && prev.is_zero() {
            hits.push(sample(&first.t, &first.y, calls));
            if first_only {
                return Ok(hits);
            }
        }
        let pieces = interior_samples.checked_add(1).ok_or(E::EvaluationLimit)?;
        let num = |i: usize| Float::from_int(&Int::from(i as u64), w, Nearest);
        let denom = num(pieces);
        let half = Float::from_int_exp(&Int::ONE, -1, w, Nearest);
        for pair in self.nodes.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let mut last = a.t.clone();
            for i in 1..=pieces {
                let t = if i == pieces {
                    b.t.clone()
                } else {
                    let time = (&b.t - &a.t).fma(&(num(i) / &denom), &a.t, w, Nearest);
                    if time == b.t
                        || time == last
                        || (time > last) != (b.t > a.t)
                        || (time < b.t) != (b.t > a.t)
                    {
                        return Err(E::InsufficientPrecision);
                    }
                    time
                };
                let interpolated;
                let y = if i == pieces {
                    &b.y
                } else {
                    interpolated = interpolate(a, b, &t);
                    &interpolated
                };
                let (next, mut evaluations) = eval(&t, y)?;
                let rising = prev.is_sign_negative();
                let matches = match direction {
                    EventDirection::Any => true,
                    EventDirection::Rising => rising,
                    EventDirection::Falling => !rising,
                };
                if !prev.is_zero()
                    && matches
                    && (next.is_zero() || next.is_sign_negative() != rising)
                {
                    if next.is_zero() {
                        hits.push(sample(&t, y, evaluations));
                    } else {
                        let (mut left, mut right) = (last, t.clone());
                        loop {
                            let mid = (&left + &right) * &half;
                            let state = interpolate(a, b, &mid);
                            let width =
                                right.sub(&left, w, crate::RoundingMode::AwayFromZero).abs();
                            if width <= *time_tolerance {
                                hits.push(OdeEvent {
                                    time: mid,
                                    state: self.rounded(&state),
                                    bracket_width: width,
                                    evaluations,
                                });
                                break;
                            }
                            if mid == left || mid == right {
                                return Err(E::InsufficientPrecision);
                            }
                            let (value, calls) = eval(&mid, &state)?;
                            evaluations = calls;
                            if value.is_zero() {
                                hits.push(sample(&mid, &state, evaluations));
                                break;
                            }
                            if value.is_sign_negative() == rising {
                                left = mid;
                            } else {
                                right = mid;
                            }
                        }
                    }
                    if first_only {
                        return Ok(hits);
                    }
                }
                last = t;
                prev = next;
            }
        }
        Ok(hits)
    }

    /// Isolates all times at which the stored Hermite interpolant for
    /// `component` equals `level`, including tangencies. Returns rational
    /// brackets in integration order with time radii at most 2^(-bits).
    /// Each certificate is exact for the cubic built from the binary
    /// endpoints and slopes. It excludes ODE and interpolation errors.
    /// At a shared node the preceding step determines multiplicity.
    ///
    /// Requires `roots`. Each cubic receives the given bisection budget.
    /// A Bernstein coefficient sign test rules out many empty steps
    /// without bisection. Other steps use exact polynomial isolation.
    /// A component fixed at the requested level for an entire step, a
    /// zero-length trajectory, an invalid index or zero bits gives
    /// [`crate::Error::Domain`]. Stored exponents outside ±2²⁰ give
    /// [`crate::Error::ResourceLimit`] before rational conversion.
    #[cfg(feature = "roots")]
    pub fn component_roots(
        &self,
        component: usize,
        level: &Float,
        bits: u64,
        max_bisections: usize,
    ) -> crate::Result<Vec<crate::CertifiedRoot>> {
        use crate::{CertifiedRoot, Error, Poly, Rational as R, isolate_real_roots};
        let rat = |x: &Float| {
            if x.exponent().is_some_and(|e| e.unsigned_abs() > 1 << 20) {
                return Err(Error::ResourceLimit);
            }
            x.to_rational().ok_or(Error::Domain)
        };
        if component >= self.nodes[0].y.len() || self.nodes.len() < 2 || bits == 0 {
            return Err(Error::Domain);
        }
        if bits >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        let level = rat(level)?;
        let node = |n: &Node| -> crate::Result<_> {
            Ok((
                rat(&n.t)?,
                &rat(&n.y[component])? - &level,
                rat(&n.dy[component])?,
            ))
        };
        let three = R::from(3);
        let mut out = Vec::new();
        let mut current = node(&self.nodes[0])?;
        for (k, next) in self.nodes[1..].iter().enumerate() {
            let (start, x, dx) = current;
            current = node(next)?;
            let (end, y, dy) = &current;
            let span = end - &start;
            let left = &dx * &span;
            let right = dy * &span;
            // In the Bernstein basis the cubic has coefficients
            // x, x + left/3, y - right/3, y. All basis functions are
            // positive inside the step. Like signs exclude interior
            // roots and endpoint zero runs give their multiplicities.
            let signs = [
                x.signum(),
                x.mul(&three).add(&left).signum(),
                y.mul(&three).sub(&right).signum(),
                y.signum(),
            ];
            if !signs.contains(&1) || !signs.contains(&-1) {
                let first = signs.iter().position(|&s| s != 0).ok_or(Error::Domain)?;
                let last = signs.iter().rev().position(|&s| s != 0).unwrap();
                for (time, multiplicity) in [(&start, if k == 0 { first } else { 0 }), (end, last)]
                {
                    if multiplicity != 0 {
                        out.push(CertifiedRoot {
                            lower: time.clone(),
                            upper: time.clone(),
                            midpoint: time.clone(),
                            error: R::ZERO,
                            multiplicity,
                        });
                    }
                }
                continue;
            }
            // Coefficients in normalized time s=(t-start)/span.
            let delta = y - &x;
            let cubic = (&left + &right) - (&delta + &delta);
            let quadratic = &(&delta - &left) - &cubic;
            let poly = Poly::new(alloc::vec![x, left, quadratic, cubic]);
            let extra = span
                .numerator()
                .bit_len()
                .saturating_sub(span.denominator().bit_len())
                + 1;
            let depth = bits
                .checked_add(u64::from(extra))
                .ok_or(Error::ResourceLimit)?;
            for r in isolate_real_roots(&poly, depth, max_bisections)? {
                // The unit endpoints lie on the dyadic subdivision grid.
                // Exact endpoint roots are singletons. Drop a repeated
                // starting node when the previous step already recorded it.
                if (r.upper <= R::ZERO && (k > 0 || r.lower < R::ZERO))
                    || (r.lower >= R::ONE && r.upper > R::ONE)
                {
                    continue;
                }
                let center = &start + &(&span * &r.midpoint);
                let error = span.abs() * r.error;
                out.push(CertifiedRoot {
                    lower: &center - &error,
                    upper: &center + &error,
                    midpoint: center,
                    error,
                    multiplicity: r.multiplicity,
                });
            }
        }
        Ok(out)
    }
}
