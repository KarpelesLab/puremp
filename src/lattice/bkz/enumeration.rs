//! Inclusive sphere enumeration using integral Gram determinants.
use super::*;
use crate::int::Bareiss;
use core::ops::ControlFlow;

/// Optional limits for a single sphere, closest-vector or shortest-vector search.
///
/// Limits apply to enumeration. Basis preparation and target projection are
/// not charged as nodes. The callback can read an atomic flag or a deadline.
/// A closed-form solution, for example a closest point on an orthogonal
/// basis, can be certified with zero visits.
///
/// ```
/// use puremp::{Int, lattice::{CvpPlan, EnumerationLimits, EnumerationStatus}};
/// use core::sync::atomic::{AtomicBool, Ordering};
/// let stop = AtomicBool::new(false);
/// let cancelled = || stop.load(Ordering::Relaxed);
/// let limits = EnumerationLimits::new()
///     .with_max_nodes(5000)
///     .with_cancellation(&cancelled);
/// let plan = CvpPlan::new(&[vec![Int::from(3)]]);
/// let answer = plan.closest_vector_with_limits(&[Int::from(8)], &limits);
/// assert_eq!(answer.status, EnumerationStatus::Complete);
/// assert_eq!(answer.vector, [Int::from(9)]);
/// ```
#[derive(Clone, Copy, Default)]
pub struct EnumerationLimits<'a> {
    nodes: Option<u64>,
    vectors: Option<usize>,
    cancelled: Option<&'a dyn Fn() -> bool>,
}

impl<'a> EnumerationLimits<'a> {
    /// No limits. The number of points can grow exponentially with rank.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stop before testing more than `n` candidate coefficients across all levels.
    pub fn with_max_nodes(mut self, n: u64) -> Self {
        self.nodes = Some(n);
        self
    }

    /// Stop as soon as `n` vectors have been emitted. For minimization
    /// searches this counts strict improvements over the initial candidate.
    pub fn with_max_vectors(mut self, n: usize) -> Self {
        self.vectors = Some(n);
        self
    }

    /// Stop when `cancelled()` returns true. Polled before each node.
    pub fn with_cancellation(mut self, cancelled: &'a dyn Fn() -> bool) -> Self {
        self.cancelled = Some(cancelled);
        self
    }

    fn stop(&self, visited_nodes: u64, found: usize) -> Option<EnumerationStatus> {
        if self.vectors == Some(found) {
            Some(EnumerationStatus::VectorLimit)
        } else if self.nodes == Some(visited_nodes) {
            Some(EnumerationStatus::NodeLimit)
        } else if self.cancelled.is_some_and(|f| f()) {
            Some(EnumerationStatus::Cancelled)
        } else {
            None
        }
    }
}

/// Why a bounded search ended. Only [`Self::Complete`] certifies completeness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnumerationStatus {
    /// Exhausted the search space.
    Complete,
    /// Reached the node budget.
    NodeLimit,
    /// Collected the requested number of points.
    VectorLimit,
    /// The cancellation callback requested a stop.
    Cancelled,
    /// The visitor returned [`ControlFlow::Break`].
    VisitorStopped,
}

/// Work performed by [`CvpPlan::visit_vectors_within`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EnumerationSummary {
    /// Number of trial coefficients tested, including rejected branches.
    pub visited_nodes: u64,
    /// Number of visitor calls, including one that requested a stop.
    pub found_vectors: usize,
    /// Reason for stopping.
    pub status: EnumerationStatus,
}

/// The points found so far and the work done in a bounded search.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EnumerationResult {
    /// Distinct lattice points in traversal order, including boundary points.
    pub vectors: Vec<Vec<Int>>,
    /// Number of trial coefficients tested, including rejected branches.
    pub visited_nodes: u64,
    /// Whether all points have been found.
    pub status: EnumerationStatus,
}

/// All lattice points `v` with `‖v − target‖² ≤ radius_squared`.
///
/// Includes the zero vector when in range. Handles dependent rows and targets
/// outside the span. Traversal order need not be sorted by distance. Output
/// can be very large. Use [`vectors_within_with`] to bound time and memory
/// or [`CvpPlan::visit_vectors_within`] to stream the points.
///
/// Panics on a negative squared radius or inconsistent dimensions.
///
/// ```
/// use puremp::{Int, lattice::vectors_within};
/// let points = vectors_within(&[vec![Int::from(2)]], &[Int::ONE], &Int::ONE);
/// assert_eq!(points.len(), 2); // 0 and 2
/// ```
pub fn vectors_within(basis: &[Vec<Int>], target: &[Int], radius_squared: &Int) -> Vec<Vec<Int>> {
    vectors_within_with(basis, target, radius_squared, &EnumerationLimits::new()).vectors
}

/// Like [`vectors_within`] with explicit budgets and cooperative cancellation.
/// A stopped search returns the deterministic prefix it has already found.
///
/// ```
/// use puremp::{Int, lattice::{EnumerationLimits, EnumerationStatus, vectors_within_with}};
/// let limits = EnumerationLimits::new().with_max_nodes(1000).with_max_vectors(3);
/// let r = vectors_within_with(&[vec![Int::ONE]], &[Int::ZERO], &Int::from(100), &limits);
/// assert_eq!(r.status, EnumerationStatus::VectorLimit);
/// assert_eq!(r.vectors.len(), 3);
/// ```
pub fn vectors_within_with(
    basis: &[Vec<Int>],
    target: &[Int],
    radius_squared: &Int,
    limits: &EnumerationLimits<'_>,
) -> EnumerationResult {
    CvpPlan::for_enumeration(basis).vectors_within_with(target, radius_squared, limits)
}

/// Best known candidate for a bounded shortest- or closest-vector search.
/// Only [`EnumerationStatus::Complete`] certifies optimality.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct VectorSearchResult {
    /// A lattice vector, nonzero for a shortest-vector search.
    pub vector: Vec<Int>,
    /// Number of trial coefficients tested, including rejected branches.
    pub visited_nodes: u64,
    /// Reason for stopping.
    pub status: EnumerationStatus,
}

impl VectorSearchResult {
    fn seed(vector: Vec<Int>) -> Self {
        Self {
            vector,
            visited_nodes: 0,
            status: EnumerationStatus::Complete,
        }
    }
}

/// Like [`closest_vector`] with an explicit enumeration budget. Returns
/// Babai's candidate or an improvement if stopped early. Uses serial
/// integral distances throughout. Ties may differ from [`closest_vector`].
pub fn closest_vector_with_limits(
    basis: &[Vec<Int>],
    target: &[Int],
    limits: &EnumerationLimits<'_>,
) -> VectorSearchResult {
    CvpPlan::for_enumeration(basis).closest_vector_with_limits(target, limits)
}

/// Find a shortest nonzero vector under explicit enumeration limits.
/// Returns `None` for a zero lattice. The shortest LLL-reduced row supplies
/// a candidate even at a zero node budget. The search uses serial integral
/// distances and skips the unrestricted BKZ preprocessing of [`shortest_vector`].
pub fn shortest_vector_with_limits(
    basis: &[Vec<Int>],
    limits: &EnumerationLimits<'_>,
) -> Option<VectorSearchResult> {
    CvpPlan::for_enumeration(basis).shortest_vector_with_limits(limits)
}

impl CvpPlan {
    /// Like [`vectors_within`] using the plan's precomputed projection.
    pub fn vectors_within(&self, target: &[Int], radius_squared: &Int) -> Vec<Vec<Int>> {
        self.vectors_within_with(target, radius_squared, &EnumerationLimits::new())
            .vectors
    }

    /// Like [`vectors_within_with`] using the plan's precomputed projection.
    pub fn vectors_within_with(
        &self,
        target: &[Int],
        radius_squared: &Int,
        limits: &EnumerationLimits<'_>,
    ) -> EnumerationResult {
        let mut vectors = Vec::new();
        let summary = self.visit_vectors_within(target, radius_squared, limits, |v, _| {
            vectors.push(v.to_vec());
            ControlFlow::Continue(())
        });
        EnumerationResult {
            vectors,
            visited_nodes: summary.visited_nodes,
            status: summary.status,
        }
    }

    /// Visit each lattice point in the inclusive ball and its exact squared
    /// distance to `target`, in the same order as [`Self::vectors_within`].
    ///
    /// The visitor borrows a reusable point buffer. Clone the points you need
    /// to keep. Returning [`ControlFlow::Break`] stops immediately with
    /// [`EnumerationStatus::VisitorStopped`], even if a limit would also
    /// prevent another visit.
    ///
    /// # Panics
    ///
    /// If `radius_squared` is negative or dimensions differ.
    ///
    /// ```
    /// use core::ops::ControlFlow;
    /// use puremp::{Int, lattice::{CvpPlan, EnumerationLimits, EnumerationStatus}};
    /// let plan = CvpPlan::new(&[vec![Int::from(2)]]);
    /// let mut boundary = 0;
    /// let summary = plan.visit_vectors_within(
    ///     &[Int::ONE], &Int::ONE, &EnumerationLimits::new(), |_, distance| {
    ///         if distance.is_one() {
    ///             boundary += 1;
    ///         }
    ///         ControlFlow::Continue(())
    ///     },
    /// );
    /// assert_eq!(summary.status, EnumerationStatus::Complete);
    /// assert_eq!(boundary, 2);
    /// ```
    pub fn visit_vectors_within(
        &self,
        target: &[Int],
        radius_squared: &Int,
        limits: &EnumerationLimits<'_>,
        mut visit: impl FnMut(&[Int], &Int) -> ControlFlow<()>,
    ) -> EnumerationSummary {
        assert!(!radius_squared.is_negative(), "negative squared radius");
        let lt = self.project(target);
        let mut point = vec![Int::ZERO; target.len()];
        let Some(g) = self.state() else {
            let mut summary = EnumerationSummary {
                visited_nodes: 0,
                found_vectors: 0,
                status: EnumerationStatus::Complete,
            };
            if let Some(reason) = limits.stop(0, 0) {
                summary.status = reason;
                return summary;
            }
            summary.visited_nodes = 1;
            let distance = sq_norm(target);
            if &distance <= radius_squared {
                summary.found_vectors = 1;
                if visit(&point, &distance).is_break() {
                    summary.status = EnumerationStatus::VisitorStopped;
                }
            }
            return summary;
        };
        let mut previous = vec![Int::ZERO; g.n()];
        g.enumerate_ball(
            (g.n() < target.len()).then(|| sq_norm(target)),
            &lt,
            radius_squared,
            limits,
            Goal::All,
            |x, distance| {
                // Neighboring leaves typically differ in just a few low rows.
                for ((old, new), row) in previous.iter_mut().zip(x).zip(&g.b) {
                    if old != new {
                        let delta = new.sub(old);
                        for (v, b) in point.iter_mut().zip(row) {
                            if !b.is_zero() {
                                v.addmul(&delta, b);
                            }
                        }
                        *old = new.clone();
                    }
                }
                visit(&point, distance)
            },
        )
    }

    /// Like [`closest_vector_with_limits`] using this plan's cached projections.
    pub fn closest_vector_with_limits(
        &self,
        target: &[Int],
        limits: &EnumerationLimits<'_>,
    ) -> VectorSearchResult {
        let mut lt = self.project(target);
        let Some(g) = self.state() else {
            return VectorSearchResult::seed(vec![Int::ZERO; target.len()]);
        };
        // Translate the target by Babai's lattice vector. This leaves small
        // residual coordinates even when the original target was very large.
        let mut result = VectorSearchResult::seed(g.babai(&mut lt));
        if self.orthogonal() || lt.iter().all(Int::is_zero) {
            return result;
        }
        let mut distance = Int::ZERO;
        for (x, y) in target.iter().zip(&result.vector) {
            let diff = x.sub(y);
            distance.addmul(&diff, &diff);
        }
        let mut best = Vec::new();
        let radius = distance.sub_u64(1);
        let summary = g.enumerate_ball(
            (g.n() < target.len()).then_some(distance),
            &lt,
            &radius,
            limits,
            Goal::Closest,
            |x, _| {
                best.clear();
                best.extend_from_slice(x);
                ControlFlow::Continue(())
            },
        );
        if !best.is_empty() {
            for (v, correction) in result.vector.iter_mut().zip(g.combine(0, &best)) {
                *v = v.add(&correction);
            }
        }
        result.visited_nodes = summary.visited_nodes;
        result.status = summary.status;
        result
    }

    /// Like [`shortest_vector_with_limits`] using this plan's reduced basis.
    pub fn shortest_vector_with_limits(
        &self,
        limits: &EnumerationLimits<'_>,
    ) -> Option<VectorSearchResult> {
        let g = self.state()?;
        let (distance, row) =
            g.b.iter()
                .map(|row| (sq_norm(row), row))
                .min_by(|a, b| a.0.cmp(&b.0))?;
        let mut result = VectorSearchResult::seed(row.clone());
        if !self.orthogonal() && !distance.is_one() {
            let summary = g.enumerate_ball(
                None,
                &[],
                &distance.sub(&Int::ONE),
                limits,
                Goal::Shortest,
                |x, _| {
                    result.vector = g.combine(0, x);
                    ControlFlow::Continue(())
                },
            );
            result.visited_nodes = summary.visited_nodes;
            result.status = summary.status;
        }
        Some(result)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Goal {
    All,
    Closest,
    Shortest,
}

impl Gso {
    fn enumerate_ball(
        &self,
        target_norm: Option<Int>,
        lt: &[Int],
        radius_squared: &Int,
        limits: &EnumerationLimits<'_>,
        goal: Goal,
        mut visit: impl FnMut(&[Int], &Int) -> ControlFlow<()>,
    ) -> EnumerationSummary {
        let (mut visited, mut found) = (0u64, 0usize);
        let summary = |visited_nodes, found_vectors, status| EnumerationSummary {
            visited_nodes,
            found_vectors,
            status,
        };
        let n = self.n();
        let (d, lam) = self.exact(n);
        let mut work = Bareiss::default();
        // partial[i] = d[i] times the squared distance remaining after
        // projecting away the first i basis rows. This is a bordered Gram
        // determinant, integral even for a target outside the span.
        let mut partial = vec![Int::ZERO; n + 1];
        if let Some(mut off) = target_norm {
            for i in 0..n {
                work.step(&mut off, &d[i + 1], &lt[i], &lt[i], &d[i]);
            }
            if off > radius_squared.mul(&d[n]) {
                return summary(visited, found, EnumerationStatus::Complete);
            }
            partial[n] = off;
        }
        let mut bound: Vec<_> = d[..n].iter().map(|di| radius_squared.mul(di)).collect();
        let mut x = vec![Int::ZERO; n];
        let mut positive = vec![Int::ZERO; n];
        let mut negative = vec![Int::ZERO; n];
        let mut steps = vec![Int::ZERO; n];
        // Skip zero terms when forming a center. A zero suffix in SVP
        // also means that only nonnegative coefficients are needed here.
        let mut next = vec![n; n];
        let mut i = n - 1;
        let mut descend = true;
        loop {
            if let Some(reason) = limits.stop(visited, found) {
                return summary(visited, found, reason);
            }
            visited = visited.saturating_add(1);
            let scale = &d[i + 1];
            let symmetric = goal == Goal::Shortest && next[i] == n;
            if descend {
                let mut center = if goal == Goal::Shortest {
                    Int::ZERO
                } else {
                    lt[i].clone()
                };
                let mut j = next[i];
                while j < n {
                    let coefficient = &lam[j][i];
                    if x[j].is_one() {
                        center -= coefficient;
                    } else if x[j].is_minus_one() {
                        center += coefficient;
                    } else {
                        center.submul(&x[j], coefficient);
                    }
                    j = next[j];
                }
                let (value, offset, step) = exact::nearest(center, scale);
                x[i] = value;
                let mut distance = partial[i + 1].clone();
                work.step(&mut distance, &d[i], &offset.neg(), &offset, scale);
                partial[i] = distance;
                // With sibling offset e' = e + step · scale, the distance
                // changes by (e'² - e²) / scale = step · (e' + e). The
                // zigzag makes e' + e constant for each direction. Cache
                // both so siblings need no squaring or exact division.
                if !symmetric && partial[i] <= bound[i] {
                    let twice = offset.add(&offset);
                    if step.is_positive() {
                        positive[i] = twice.add(scale);
                        negative[i] = twice;
                    } else {
                        negative[i] = twice.sub(scale);
                        positive[i] = twice;
                    }
                }
                steps[i] = step;
            } else {
                x[i] += &steps[i];
                if symmetric {
                    // The zero SVP suffix takes only nonnegative steps.
                    partial[i].addmul(&x[i].add(&x[i]).sub_u64(1), scale);
                } else {
                    let sum = if steps[i].is_positive() {
                        &positive[i]
                    } else {
                        &negative[i]
                    };
                    if steps[i].is_one() {
                        partial[i] += sum;
                    } else if steps[i].is_minus_one() {
                        partial[i] -= sum;
                    } else {
                        partial[i].addmul(&steps[i], sum);
                    }
                    steps[i] = exact::next_step(&steps[i]);
                }
            }
            if partial[i] <= bound[i] {
                if i > 0 {
                    next[i - 1] = if x[i].is_zero() { next[i] } else { i };
                    i -= 1;
                    descend = true;
                    continue;
                }
                if goal != Goal::Shortest || !partial[0].is_zero() {
                    found = found.saturating_add(1);
                    if visit(&x, &partial[0]).is_break() {
                        return summary(visited, found, EnumerationStatus::VisitorStopped);
                    }
                    if goal != Goal::All {
                        // Squared distances are integral. Only strict improvements
                        // remain relevant, even when several points tie.
                        if partial[0].is_zero() || (goal == Goal::Shortest && partial[0].is_one()) {
                            return summary(visited, found, EnumerationStatus::Complete);
                        }
                        let smaller = partial[0].sub(&Int::ONE);
                        for (b, di) in bound.iter_mut().zip(d) {
                            *b = smaller.mul(di);
                        }
                    }
                }
            } else {
                // Siblings are visited in order of increasing distance.
                i += 1;
                if i == n {
                    return summary(visited, found, EnumerationStatus::Complete);
                }
            }
            descend = false;
        }
    }
}
