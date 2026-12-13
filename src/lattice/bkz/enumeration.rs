//! Inclusive sphere enumeration using integral Gram determinants.
use super::*;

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

    /// Stop as soon as `n` vectors have been collected. For minimization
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
/// can be very large. Use [`vectors_within_with`] to bound time and memory.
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
        assert!(!radius_squared.is_negative(), "negative squared radius");
        let lt = self.project(target);
        let mut vectors = Vec::new();
        let (visited_nodes, status) = if let Some(g) = self.state() {
            g.enumerate_ball(target, &lt, radius_squared, limits, Goal::All, |v| {
                vectors.push(v)
            })
        } else if let Some(reason) = limits.stop(0, 0) {
            (0, reason)
        } else {
            if &sq_norm(target) <= radius_squared {
                vectors.push(vec![Int::ZERO; target.len()]);
            }
            (1, EnumerationStatus::Complete)
        };
        EnumerationResult {
            vectors,
            visited_nodes,
            status,
        }
    }

    /// Like [`closest_vector_with_limits`] using this plan's cached projections.
    pub fn closest_vector_with_limits(
        &self,
        target: &[Int],
        limits: &EnumerationLimits<'_>,
    ) -> VectorSearchResult {
        let lt = self.project(target);
        let Some(g) = self.state() else {
            return VectorSearchResult::seed(vec![Int::ZERO; target.len()]);
        };
        let mut result = VectorSearchResult::seed(g.babai(&mut lt.clone()));
        if !self.orthogonal() {
            let mut distance = Int::ZERO;
            for (x, y) in target.iter().zip(&result.vector) {
                let diff = x.sub(y);
                distance.addmul(&diff, &diff);
            }
            if !distance.is_zero() {
                (result.visited_nodes, result.status) = g.enumerate_ball(
                    target,
                    &lt,
                    &distance.sub(&Int::ONE),
                    limits,
                    Goal::Closest,
                    |v| result.vector = v,
                );
            }
        }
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
            (result.visited_nodes, result.status) = g.enumerate_ball(
                &[],
                &[],
                &distance.sub(&Int::ONE),
                limits,
                Goal::Shortest,
                |v| result.vector = v,
            );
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
        target: &[Int],
        lt: &[Int],
        radius_squared: &Int,
        limits: &EnumerationLimits<'_>,
        goal: Goal,
        mut visit: impl FnMut(Vec<Int>),
    ) -> (u64, EnumerationStatus) {
        let (mut visited, mut found) = (0u64, 0usize);
        let n = self.n();
        let (d, lam) = self.exact(n);
        // partial[i] = d[i] times the squared distance remaining after
        // projecting away the first i basis rows. This is a bordered Gram
        // determinant, integral even for a target outside the span.
        let mut partial = vec![Int::ZERO; n + 1];
        if goal != Goal::Shortest && n < target.len() {
            let mut off = sq_norm(target);
            for i in 0..n {
                off = off.mul(&d[i + 1]).sub(&lt[i].square()).div_exact(&d[i]);
            }
            if off > radius_squared.mul(&d[n]) {
                return (visited, EnumerationStatus::Complete);
            }
            partial[n] = off;
        }
        let mut bound: Vec<_> = d[..n].iter().map(|di| radius_squared.mul(di)).collect();
        let mut x = vec![Int::ZERO; n];
        let mut offsets = vec![Int::ZERO; n];
        let mut steps = vec![Int::ZERO; n];
        // Skip zero terms when forming a center. A zero suffix in SVP
        // also means that only nonnegative coefficients are needed here.
        let mut next = vec![n; n];
        let mut i = n - 1;
        let mut descend = true;
        loop {
            if let Some(reason) = limits.stop(visited, found) {
                return (visited, reason);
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
                    center.submul(&x[j], &lam[j][i]);
                    j = next[j];
                }
                (x[i], offsets[i], steps[i]) = exact::nearest(&center, scale);
            } else {
                x[i] = x[i].add(&steps[i]);
                offsets[i].addmul(&steps[i], scale);
                if !symmetric {
                    steps[i] = exact::next_step(&steps[i]);
                }
            }
            partial[i] = partial[i + 1]
                .mul(&d[i])
                .add(&offsets[i].square())
                .div_exact(scale);
            if partial[i] <= bound[i] {
                if i > 0 {
                    next[i - 1] = if x[i].is_zero() { next[i] } else { i };
                    i -= 1;
                    descend = true;
                    continue;
                }
                if goal != Goal::Shortest || !partial[0].is_zero() {
                    visit(self.combine(0, &x));
                    found = found.saturating_add(1);
                    if goal != Goal::All {
                        // Squared distances are integral. Only strict improvements
                        // remain relevant, even when several points tie.
                        if partial[0].is_zero() || (goal == Goal::Shortest && partial[0].is_one()) {
                            return (visited, EnumerationStatus::Complete);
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
                    return (visited, EnumerationStatus::Complete);
                }
            }
            descend = false;
        }
    }
}
