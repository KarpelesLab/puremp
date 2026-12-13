//! Reuse one reduced basis for many closest-vector queries.
use super::*;

/// A reduced lattice and its Gram–Schmidt data for repeated closest-vector queries.
///
/// Construction owns a copy of the reduced basis. All queries borrow the plan
/// immutably and can run concurrently. Each target must have the same dimension
/// as the input rows. An empty basis accepts targets of any dimension.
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
    orthogonal: bool,
    mu: Vec<Vec<f64>>,
    bn: Vec<f64>,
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
        Self::prepare(basis, false)
    }

    /// Like [`Self::new`] with parallel preprocessing under the current
    /// [thread budget](crate::parallel). Each query selects its own execution mode.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(basis: &[Vec<Int>]) -> Self {
        Self::prepare(basis, true)
    }

    fn prepare(basis: &[Vec<Int>], parallel: bool) -> Self {
        let state = reduced_basis(basis, parallel).map(|mut g| {
            // No more row updates. Discard the LLL workspace.
            g.gram = Vec::new();
            g.pending = Vec::new();
            let orthogonal = g
                .lam
                .iter()
                .enumerate()
                .all(|(i, row)| row[..i].iter().all(Int::is_zero));
            let (mu, bn, _) = if orthogonal {
                Default::default()
            } else {
                g.block_data::<f64>(0, g.n(), None).unwrap_or_default()
            };
            (g, Profile { orthogonal, mu, bn })
        });
        Self {
            dimension: basis.first().map(Vec::len),
            state,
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

    fn query(&self, target: &[Int], q: &mut Query, parallel: bool) -> Vec<Int> {
        assert!(
            self.dimension.is_none_or(|d| d == target.len()),
            "closest_vector: basis vectors and target must share the same dimension"
        );
        let Some((g, profile)) = &self.state else {
            return vec![Int::ZERO; target.len()];
        };
        g.cvp(target, profile, q, parallel)
    }
}

impl Gso {
    /// Exact CVP over the whole (LLL-reduced) basis.
    fn cvp(&self, target: &[Int], profile: &Profile, q: &mut Query, parallel: bool) -> Vec<Int> {
        let n = self.n();
        let (d, lam) = self.exact(n);
        // Integral coordinates of the target: λ_t[j] = d_{j+1}·μ_{t,j}.
        let lt = &mut q.lt;
        lt.resize(n, Int::ZERO);
        for j in 0..n {
            lt[j] = bareiss(dot(target, &self.b[j]), d, &lt[..j], &lam[j][..j]);
        }
        // Babai's nearest plane: afterwards |μ_{t',i}| ≤ 1/2 for t' = t − v.
        let mut babai = vec![Int::ZERO; target.len()];
        let two = Int::from_i64(2);
        for i in (0..n).rev() {
            let di1 = &d[i + 1];
            let q = lt[i].mul(&two).add(di1).div_floor(&di1.mul(&two));
            if q.is_zero() {
                continue;
            }
            for (v, b) in babai.iter_mut().zip(&self.b[i]) {
                v.addmul(&q, b);
            }
            for j in 0..i {
                lt[j].submul(&q, &lam[i][j]);
            }
            lt[i].submul(&q, di1);
        }
        // On an orthogonal basis the coordinate-wise minimizers are
        // jointly optimal, including ties. Avoid enumerating 2^n corners.
        if profile.orthogonal || lt.iter().all(Int::is_zero) {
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
