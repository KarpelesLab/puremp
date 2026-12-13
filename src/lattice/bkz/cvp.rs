//! Reuse one reduced basis for many closest-vector queries.
use super::*;

/// Babai's nearest-plane approximation to [`closest_vector`].
///
/// Reduces the input and rounds Gram–Schmidt coordinates from last to first
/// using exact integers, with half-integers rounded toward positive infinity.
/// This skips the exponential enumeration step. The result is always a
/// lattice vector and is closest for an orthogonal reduced basis.
/// Empty and all-zero inputs yield the zero vector. Dependent rows are allowed.
///
/// # Panics
///
/// If the rows and `target` do not all have the same length.
///
/// ```
/// use puremp::{Int, lattice::babai_nearest_plane};
/// let row = |x, y| vec![Int::from(x), Int::from(y)];
/// let basis = [row(3_i32, 0_i32), row(0, 5)];
/// assert_eq!(babai_nearest_plane(&basis, &row(7, -4)), row(6, -5));
/// ```
pub fn babai_nearest_plane(basis: &[Vec<Int>], target: &[Int]) -> Vec<Int> {
    check_dimensions(basis, target);
    let Some(g) = reduced_basis(basis, false) else {
        return vec![Int::ZERO; target.len()];
    };
    let mut lt = Vec::new();
    g.project_into(target, &Projection::Direct, &mut lt);
    g.babai(&mut lt)
}

/// Whether `target` is an integer combination of the given rows.
///
/// Accepts dependent generators. The empty lattice contains only zero.
/// For repeated tests on the same lattice, see [`CvpPlan::contains`].
///
/// # Panics
///
/// If the rows and `target` do not all have the same length.
pub fn lattice_contains(basis: &[Vec<Int>], target: &[Int]) -> bool {
    check_dimensions(basis, target);
    if target.iter().all(Int::is_zero) {
        return true;
    }
    Gso::new(independent_basis(basis)).is_some_and(|g| g.direct_coordinates(target).is_some())
}

/// Integer coefficients `x` such that `target = Σ x[i] · basis[i]`, or
/// `None` when `target` is outside the lattice.
///
/// Returns one coefficient per **input** row. If the rows are dependent the
/// solution need not be unique, in which case any one solution is returned.
/// Empty input yields an empty solution exactly when the target is zero.
///
/// # Panics
///
/// If the rows and `target` do not all have the same length.
///
/// ```
/// use puremp::{Int, lattice::{lattice_contains, lattice_coordinates}};
/// let row = |x, y| vec![Int::from(x), Int::from(y)];
/// let basis = [row(3_i32, 1_i32), row(0, 5)];
/// assert_eq!(lattice_coordinates(&basis, &row(6, -3)), Some(row(2, -1)));
/// assert!(!lattice_contains(&basis, &row(6, -2)));
/// ```
pub fn lattice_coordinates(basis: &[Vec<Int>], target: &[Int]) -> Option<Vec<Int>> {
    check_dimensions(basis, target);
    if target.iter().all(Int::is_zero) {
        return Some(vec![Int::ZERO; basis.len()]);
    }
    if basis.iter().flatten().all(Int::is_zero) {
        return None;
    }
    // Independent input needs no change of basis.
    if basis.len() <= target.len()
        && let Some(g) = Gso::new(basis.to_vec())
    {
        return g.direct_coordinates(target);
    }
    let (reduced, transform) = crate::lattice::lll_reduce_fp_transform(basis);
    let x = Gso::new(reduced)?.direct_coordinates(target)?;
    // The last r rows of the unimodular transform generate the reduced basis.
    let mut out = vec![Int::ZERO; basis.len()];
    for (c, row) in x.iter().zip(&transform[basis.len() - x.len()..]) {
        for (v, u) in out.iter_mut().zip(row) {
            v.addmul(c, u);
        }
    }
    Some(out)
}

fn check_dimensions(basis: &[Vec<Int>], target: &[Int]) {
    assert!(
        basis.iter().all(|row| row.len() == target.len()),
        "lattice: basis vectors and target must share the same dimension"
    );
}

pub(super) fn closest_once(basis: &[Vec<Int>], target: &[Int], parallel: bool) -> Vec<Int> {
    CvpPlan::prepare(basis, parallel, Prepare::Single).query(
        target,
        &mut Query::default(),
        parallel,
    )
}

/// A reduced lattice and its Gram–Schmidt data for repeated closest-vector queries.
///
/// Construction stores the reduced basis and caches an exact triangular
/// projection matrix for nonorthogonal bases. For a single target,
/// [`closest_vector`] skips the cache setup. All queries borrow the plan
/// immutably and can run concurrently. Each target must have the same
/// dimension as the input rows. An empty basis accepts targets of any dimension.
///
/// ```
/// use puremp::{Int, lattice::CvpPlan};
/// let row = |x, y| vec![Int::from(x), Int::from(y)];
/// let plan = CvpPlan::new(&[row(3_i32, 0_i32), row(0, 5)]);
/// let targets = [row(4, 8), row(-8, 1)];
/// assert_eq!(plan.closest_vectors(&targets), [row(3, 10), row(-9, 0)]);
/// ```
pub struct CvpPlan {
    dimension: Option<usize>,
    state: Option<(Gso, Profile)>,
}

struct Profile {
    projection: Projection,
    mu: Vec<Vec<f64>>,
    bn: Vec<f64>,
}

enum Prepare {
    Single,
    Repeated,
    Integral,
}

enum Projection {
    Direct,
    Orthogonal,
    Cached(Vec<Vec<Int>>),
}

#[derive(Default)]
struct Query {
    lt: Vec<Int>,
    t: Vec<f64>,
    search: Scratch,
}

impl CvpPlan {
    /// Reduces the generating rows once. Zero and dependent rows are allowed.
    ///
    /// # Panics
    ///
    /// Panics if the rows differ in length.
    pub fn new(basis: &[Vec<Int>]) -> Self {
        Self::prepare(basis, false, Prepare::Repeated)
    }

    /// Like [`Self::new`] with parallel preprocessing under the current
    /// [thread budget](crate::parallel). Each query selects its own execution mode.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(basis: &[Vec<Int>]) -> Self {
        Self::prepare(basis, true, Prepare::Repeated)
    }

    // One bounded search uses neither the projection matrix nor the
    // floating-point profile, so avoid building either of them.
    pub(super) fn for_enumeration(basis: &[Vec<Int>]) -> Self {
        Self::prepare(basis, false, Prepare::Integral)
    }

    fn prepare(basis: &[Vec<Int>], parallel: bool, mode: Prepare) -> Self {
        let cache = matches!(mode, Prepare::Repeated);
        let state = reduced_basis(basis, parallel).map(|mut g| {
            // No more row updates. Discard the LLL workspace.
            g.gram = Vec::new();
            g.pending = Vec::new();
            if cache {
                for (i, row) in g.lam.iter_mut().enumerate() {
                    row.truncate(i);
                    row.shrink_to_fit();
                }
            }
            let orthogonal = g
                .lam
                .iter()
                .enumerate()
                .all(|(i, row)| row[..i].iter().all(Int::is_zero));
            let (mu, bn, _) = if orthogonal || matches!(mode, Prepare::Integral) {
                Default::default()
            } else {
                g.block_data::<f64>(0, g.n(), None).unwrap_or_default()
            };
            let projection = if orthogonal {
                Projection::Orthogonal
            } else if cache {
                Projection::Cached(g.projection_rows())
            } else {
                Projection::Direct
            };
            (g, Profile { projection, mu, bn })
        });
        Self {
            dimension: basis.first().map(Vec::len),
            state,
        }
    }

    /// Independent LLL-reduced rows used for all queries on this plan.
    /// The slice length is the lattice rank.
    pub fn reduced_basis(&self) -> &[Vec<Int>] {
        self.state().map_or(&[], |g| &g.b)
    }

    /// Finds a nearby vector as in [`babai_nearest_plane`] using the plan's
    /// reduced basis. Panics on a dimension mismatch.
    pub fn babai_nearest_plane(&self, target: &[Int]) -> Vec<Int> {
        let mut lt = self.project(target);
        self.state()
            .map_or_else(|| vec![Int::ZERO; target.len()], |g| g.babai(&mut lt))
    }

    /// Whether `target` belongs to this lattice, determined exactly without
    /// enumeration. Panics on a dimension mismatch.
    pub fn contains(&self, target: &[Int]) -> bool {
        self.reduced_coordinates(target).is_some()
    }

    /// Integer coordinates in [`Self::reduced_basis`], or `None` if `target` is
    /// outside the lattice. Panics on a dimension mismatch.
    ///
    /// Use [`lattice_coordinates`] for coefficients in the original input rows.
    pub fn reduced_coordinates(&self, target: &[Int]) -> Option<Vec<Int>> {
        let lt = self.project(target);
        match self.state() {
            Some(g) => g.coordinates(target, lt),
            None => target.iter().all(Int::is_zero).then(Vec::new),
        }
    }

    /// Returns a closest vector to `target` with the same contract as
    /// [`closest_vector`]. Panics on a dimension mismatch.
    pub fn closest_vector(&self, target: &[Int]) -> Vec<Int> {
        self.query(target, &mut Query::default(), false)
    }

    /// Parallel version of [`Self::closest_vector`]. Small searches may run
    /// entirely on the caller.
    #[cfg(feature = "parallel")]
    pub fn closest_vector_parallel(&self, target: &[Int]) -> Vec<Int> {
        self.query(target, &mut Query::default(), true)
    }

    /// Solves each query in input order, reusing search buffers across targets.
    /// Panics on a dimension mismatch.
    pub fn closest_vectors(&self, targets: &[Vec<Int>]) -> Vec<Vec<Int>> {
        let mut q = Query::default();
        targets
            .iter()
            .map(|t| self.query(t, &mut q, false))
            .collect()
    }

    /// Like [`Self::closest_vectors`], distributing targets among workers under
    /// the current [thread budget](crate::parallel). Results stay in input order.
    #[cfg(feature = "parallel")]
    pub fn closest_vectors_parallel(&self, targets: &[Vec<Int>]) -> Vec<Vec<Int>> {
        if let [target] = targets {
            return vec![self.closest_vector_parallel(target)];
        }
        crate::parallel::map_init(targets, 1, Query::default, |q, t| self.query(t, q, false))
    }

    pub(super) fn state(&self) -> Option<&Gso> {
        self.state.as_ref().map(|(g, _)| g)
    }

    pub(super) fn orthogonal(&self) -> bool {
        self.state
            .as_ref()
            .is_none_or(|(_, p)| matches!(p.projection, Projection::Orthogonal))
    }

    pub(super) fn check_target(&self, target: &[Int]) {
        assert!(
            self.dimension.is_none_or(|d| d == target.len()),
            "closest_vector: basis vectors and target must share the same dimension"
        );
    }

    pub(super) fn project(&self, target: &[Int]) -> Vec<Int> {
        self.check_target(target);
        let mut lt = Vec::new();
        if let Some((g, profile)) = &self.state {
            g.project_into(target, &profile.projection, &mut lt);
        }
        lt
    }

    fn query(&self, target: &[Int], q: &mut Query, parallel: bool) -> Vec<Int> {
        self.check_target(target);
        let Some((g, profile)) = &self.state else {
            return vec![Int::ZERO; target.len()];
        };
        g.cvp(target, profile, q, parallel)
    }
}

impl Gso {
    // Express d[j]·b*_j as a combination of b_0, …, b_j. Its coefficients
    // are integers by Cramer's rule on the preceding j×j Gram matrix.
    // The component along b*_i vanishes for i < j, giving a triangular solve.
    fn projection_rows(&self) -> Vec<Vec<Int>> {
        let (d, lam) = self.exact(self.n());
        let row = |j: usize| {
            let mut x = vec![Int::ZERO; j + 1];
            x[j] = d[j].clone();
            if j > 0 {
                x[j - 1] = lam[j][j - 1].neg();
            }
            for i in (0..j.saturating_sub(1)).rev() {
                let mut sum = Int::ZERO;
                for k in i + 1..=j {
                    sum.submul(&x[k], &lam[k][i]);
                }
                x[i] = sum.div_exact(&d[i + 1]);
            }
            x
        };
        #[cfg(feature = "parallel")]
        if self.parallel {
            return crate::parallel::map_indices(self.n(), 6, row);
        }
        (0..self.n()).map(row).collect()
    }

    // λ_t[j] = d[j+1]·μ_{t,j} = d[j]·⟨t,b*_j⟩. Cached plans apply the
    // triangular map in place, avoiding a Bareiss division per pair of rows.
    fn project_into(&self, target: &[Int], projection: &Projection, lt: &mut Vec<Int>) {
        let (d, lam) = self.exact(self.n());
        lt.clear();
        lt.extend(self.b.iter().map(|row| dot(target, row)));
        match projection {
            Projection::Direct => {
                for j in 1..lt.len() {
                    let prod = core::mem::take(&mut lt[j]);
                    lt[j] = bareiss(prod, d, &lt[..j], &lam[j][..j]);
                }
            }
            Projection::Orthogonal => {
                for j in 1..lt.len() {
                    lt[j] = lt[j].mul(&d[j]);
                }
            }
            Projection::Cached(rows) => {
                for j in (1..lt.len()).rev() {
                    lt[j] = dot(&lt[..=j], &rows[j]);
                }
            }
        }
    }

    fn direct_coordinates(&self, target: &[Int]) -> Option<Vec<Int>> {
        let mut lt = Vec::new();
        self.project_into(target, &Projection::Direct, &mut lt);
        self.coordinates(target, lt)
    }

    fn coordinates(&self, target: &[Int], mut lt: Vec<Int>) -> Option<Vec<Int>> {
        let (d, lam) = self.exact(self.n());
        for i in (0..self.n()).rev() {
            let (q, rem) = lt[i].div_rem_trunc(&d[i + 1]);
            if !rem.is_zero() {
                return None;
            }
            for (v, c) in lt[..i].iter_mut().zip(&lam[i]) {
                v.submul(&q, c);
            }
            lt[i] = q;
        }
        // A projection can have integral coordinates even for an off-span target.
        if self.n() < target.len() && self.combine(0, &lt) != target {
            return None;
        }
        Some(lt)
    }

    // Babai's nearest plane. Afterwards |μ_{t',i}| ≤ 1/2 for t' = t − v.
    pub(super) fn babai(&self, lt: &mut [Int]) -> Vec<Int> {
        let n = self.n();
        let (d, lam) = self.exact(n);
        let mut babai = vec![Int::ZERO; self.b[0].len()];
        for i in (0..n).rev() {
            let di1 = &d[i + 1];
            // Reuse the remainder for the residual, rounding ties toward +∞.
            let (mut q, mut r) = lt[i].div_rem_floor(di1);
            if r.add(&r) >= *di1 {
                q = q.add(&Int::ONE);
                r = r.sub(di1);
            }
            lt[i] = r;
            if q.is_zero() {
                continue;
            }
            for (v, b) in babai.iter_mut().zip(&self.b[i]) {
                v.addmul(&q, b);
            }
            for j in 0..i {
                lt[j].submul(&q, &lam[i][j]);
            }
        }
        babai
    }

    /// Exact CVP over the whole (LLL-reduced) basis.
    fn cvp(&self, target: &[Int], profile: &Profile, q: &mut Query, parallel: bool) -> Vec<Int> {
        let n = self.n();
        let (d, _) = self.exact(n);
        let lt = &mut q.lt;
        self.project_into(target, &profile.projection, lt);
        let mut babai = self.babai(lt);
        // On an orthogonal basis the coordinate-wise minimizers are
        // jointly optimal, including ties. Avoid enumerating 2^n corners.
        if matches!(profile.projection, Projection::Orthogonal) || lt.iter().all(Int::is_zero) {
            return babai;
        }
        let shifted: Vec<Int> = target.iter().zip(&babai).map(|(t, v)| t.sub(v)).collect();
        let best_dist = sq_norm(&shifted);
        let Profile { mu, bn, .. } = profile;
        let exact = || {
            let (mu, bn, t) = self.block_data::<Rational>(0, n, Some(lt)).unwrap();
            let bound = babai_partial(&bn, &t);
            exact::enumerate(&mu, &bn, Some(&t), bound)
        };
        let best = if bn.is_empty() {
            exact()
        } else {
            q.t.clear();
            q.t.extend(lt.iter().zip(&d[1..]).map(|(v, di)| ratio_f64(v, di)));
            let bound = babai_partial(bn, &q.t);
            let search = Search {
                mu,
                bn,
                target: Some(&q.t),
            };
            search
                .run(bound, &mut q.search, parallel, |x| {
                    if x.iter().all(|&v| v == 0) {
                        return None;
                    }
                    let w = self.combine(0, x);
                    let mut dist = Int::ZERO;
                    for (a, b) in shifted.iter().zip(&w) {
                        let d = a.sub(b);
                        dist.addmul(&d, &d);
                    }
                    (dist < best_dist).then_some(dist)
                })
                .unwrap_or_else(|_| exact())
        };
        if let Some(x) = best {
            for (v, w) in babai.iter_mut().zip(self.combine(0, &x)) {
                *v = v.add(&w);
            }
        }
        babai
    }
}

/// The enumeration distance of the zero coefficient vector, `Σ tᵢ²·Bᵢ`.
fn babai_partial<T: Scalar>(bn: &[T], t: &[T]) -> T {
    bn.iter()
        .zip(t)
        .fold(T::zero(), |acc, (b, c)| acc.add(&c.mul(c).mul(b)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(x: i64, y: i64) -> Vec<Int> {
        vec![Int::from_i64(x), Int::from_i64(y)]
    }

    #[test]
    fn cached_projection_matches_bareiss() {
        for n in 2..=12 {
            let basis: Vec<Vec<_>> = (0..n)
                .map(|i| {
                    (0..n + 3)
                        .map(|j| {
                            let value = if i == j {
                                100
                            } else {
                                (i * 5 + j * 2) % 13 - 6
                            };
                            Int::from(value)
                        })
                        .collect()
                })
                .collect();
            let plan = CvpPlan::new(&basis);
            let g = plan.state().unwrap();
            let mut expected = Vec::new();
            for t in &basis {
                g.project_into(t, &Projection::Direct, &mut expected);
                assert_eq!(plan.project(t), expected);
            }
        }
    }

    #[test]
    fn orthogonal_midpoints_need_no_tree_search() {
        let n = 48;
        let mut basis = vec![vec![Int::ZERO; n]; n];
        for (i, row) in basis.iter_mut().enumerate() {
            row[i] = Int::from(2);
        }
        let plan = CvpPlan::new(&basis);
        assert_eq!(
            plan.closest_vector(&vec![Int::ONE; n]),
            vec![Int::from(2); n]
        );
    }

    #[test]
    fn repeated_targets_share_one_reduction() {
        let basis = [row(6, 0), row(9, 0), row(0, 7), row(0, 0)];
        let plan = CvpPlan::new(&basis);
        let targets = [row(17, -4), row(0, 0), row(-5, 5), row(17, -4)];
        let expected = [row(18, -7), row(0, 0), row(-6, 7), row(18, -7)];
        assert_eq!(plan.closest_vectors(&targets), expected);
        assert_eq!(plan.closest_vector(&targets[0]), expected[0]);
        assert!(plan.closest_vectors(&[]).is_empty());
        assert_eq!(
            CvpPlan::new(&[]).closest_vectors(&[row(2, 7), vec![]]),
            [row(0, 0), vec![]]
        );
        #[cfg(feature = "parallel")]
        {
            let p = CvpPlan::new_parallel(&basis);
            assert_eq!(p.closest_vectors_parallel(&targets), expected);
            assert!(p.closest_vectors_parallel(&[]).is_empty());
            assert_eq!(p.closest_vector_parallel(&targets[2]), expected[2]);
            assert_eq!(closest_vector_parallel(&basis, &targets[2]), expected[2]);
            assert_eq!(shortest_vector_parallel(&basis), shortest_vector(&basis));
        }
    }

    #[test]
    #[should_panic(expected = "same dimension")]
    fn zero_lattice_remembers_dimension() {
        CvpPlan::new(&[row(0, 0)]).closest_vectors(&[row(1, 2), vec![]]);
    }
}
