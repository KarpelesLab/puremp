//! Schnorr–Euchner search on a normalized profile. Each job fixes a
//! suffix of the coefficient vector, leaving an independent subtree.
use super::*;

/// Escalate to exact enumeration before using an unreliable distance.
#[derive(Debug)]
pub(super) struct Retry;

pub(super) struct Search<'a> {
    pub mu: &'a [Vec<f64>],
    pub bn: &'a [f64],
    pub target: Option<&'a [f64]>,
}

#[derive(Default)]
pub(super) struct Scratch {
    pub(super) visited_nodes: u64,
    x: Vec<i64>,
    c: Vec<f64>,
    l: Vec<f64>,
    dx: Vec<i64>,
    ddx: Vec<i64>,
    // Next nonzero coefficient above each index, or the rank.
    next: Vec<usize>,
}

// Account for early returns, including retries, without updating a second
// counter inside the search loop.
struct Budget<'a> {
    initial: usize,
    left: usize,
    total: &'a mut u64,
}

impl Drop for Budget<'_> {
    fn drop(&mut self) {
        *self.total = self.total.saturating_add((self.initial - self.left) as u64);
    }
}

#[derive(Default)]
struct Job {
    suffix: Vec<i64>,
    partial: f64,
}

struct Hit {
    score: Int,
    job: usize,
    x: Vec<i64>,
}

struct Best {
    radius: f64,
    // Maximum error so far, including any prefix shared with worker jobs.
    risk: f64,
    hit: Option<Hit>,
}

impl Best {
    fn consider(&mut self, x: &[i64], dist: f64, score: Option<Int>, job: usize) {
        if let Some(score) = score
            && self
                .hit
                .as_ref()
                .is_none_or(|h| (&score, job) < (&h.score, h.job))
        {
            self.radius = self.radius.min(dist * (1.0 + F64_MARGIN));
            self.hit = Some(Hit {
                score,
                job,
                x: x.to_vec(),
            });
        }
    }
}

/// Round halves up. Adding 0.5 before truncation could round the double
/// immediately below a half-integer across the boundary.
pub(super) fn nearest(c: f64) -> i64 {
    let n = c as i64;
    let f = c - n as f64;
    n + i64::from(f >= 0.5) - i64::from(f < -0.5)
}

impl Search<'_> {
    /// `score` checks strict improvement over the seed with exact arithmetic.
    /// Use a short serial prefix to settle the radius and finish easy searches
    /// without paying the cost of a split.
    pub(super) fn run(
        &self,
        bound: f64,
        scratch: &mut Scratch,
        parallel: bool,
        score: impl Fn(&[i64]) -> Option<Int> + Sync,
    ) -> Result<Option<Vec<Int>>, Retry> {
        scratch.visited_nodes = 0;
        let m = self.bn.len();
        // A large residual in a long direction can leave an inflated
        // floating radius spanning billions of steps along a short one.
        if m == 0
            || m > 1_000_000
            || !(1e-150..=1e150).contains(&bound)
            || self.bn.iter().any(|&b| b * 1_048_576.0 < bound)
        {
            return Err(Retry);
        }
        let mut best = Best {
            radius: bound * (1.0 + F64_MARGIN),
            risk: 0.0,
            hit: None,
        };
        #[cfg(feature = "parallel")]
        let workers = if parallel && m >= if self.target.is_some() { 14 } else { 26 } {
            crate::parallel::threads().min(32)
        } else {
            1
        };
        #[cfg(not(feature = "parallel"))]
        let _ = parallel;
        let mut visit = |b: &mut Best, x: &[i64], l| {
            b.consider(x, l, score(x), 0);
            true
        };
        #[cfg(feature = "parallel")]
        if workers > 1 {
            let budget = if crate::parallel::pooled() {
                2048
            } else {
                8192
            };
            if !self.walk(scratch, &Job::default(), 0, &mut best, budget, &mut visit)? {
                self.split(scratch, workers, &mut best, &score)?;
            }
            return Ok(best.coefficients());
        }
        self.walk(
            scratch,
            &Job::default(),
            0,
            &mut best,
            usize::MAX,
            &mut visit,
        )?;
        Ok(best.coefficients())
    }

    /// Generate a bounded frontier in serial traversal order. Jobs claim
    /// increasing indices dynamically, so an expensive branch cannot stall
    /// an entire static range. Merge ties by traversal order, including the
    /// incumbent from the initial serial prefix.
    #[cfg(feature = "parallel")]
    fn split(
        &self,
        scratch: &mut Scratch,
        workers: usize,
        best: &mut Best,
        score: &(impl Fn(&[i64]) -> Option<Int> + Sync),
    ) -> Result<(), Retry> {
        use core::sync::atomic::{AtomicUsize, Ordering};
        let m = self.bn.len();
        let mut jobs = Vec::new();
        let limit = workers * 16;
        for depth in 1..=m / 2 {
            let stop = m - depth;
            let mut next = Vec::new();
            let complete = self.walk(
                scratch,
                &Job::default(),
                stop,
                best,
                8192,
                |_, x, partial| {
                    next.push(Job {
                        suffix: x[stop..].to_vec(),
                        partial,
                    });
                    next.len() <= limit
                },
            )?;
            if !complete {
                break;
            }
            jobs = next;
            if jobs.len() >= 4 * workers {
                break;
            }
        }
        if jobs.len() < 2 {
            self.walk(scratch, &Job::default(), 0, best, usize::MAX, |b, x, l| {
                b.consider(x, l, score(x), 0);
                true
            })?;
            return Ok(());
        }
        let index = AtomicUsize::new(0);
        let results = crate::parallel::scope::run(workers.min(jobs.len()), |_| {
            let mut scratch = Scratch::default();
            let mut local = Best {
                radius: best.radius,
                risk: best.risk,
                hit: None,
            };
            loop {
                let i = index.fetch_add(1, Ordering::Relaxed);
                let Some(job) = jobs.get(i) else { break };
                if job.partial >= local.radius {
                    continue;
                }
                if self
                    .walk(&mut scratch, job, 0, &mut local, usize::MAX, |b, x, l| {
                        b.consider(x, l, score(x), i + 1);
                        true
                    })
                    .is_err()
                {
                    return (Err(Retry), scratch.visited_nodes);
                }
            }
            (Ok(local.hit), scratch.visited_nodes)
        });
        for (_, visits) in &results {
            scratch.visited_nodes = scratch.visited_nodes.saturating_add(*visits);
        }
        for (result, _) in results {
            if let Some(hit) = result?
                && best
                    .hit
                    .as_ref()
                    .is_none_or(|h| (&hit.score, hit.job) < (&h.score, h.job))
            {
                best.hit = Some(hit);
            }
        }
        Ok(())
    }

    /// Enumerate down to `stop`, returning false for a caller-imposed stop.
    /// For SVP only the topmost nonzero coefficient must be positive.
    /// A zero suffix is valid at a cut, but a full zero vector is excluded.
    fn walk(
        &self,
        scratch: &mut Scratch,
        job: &Job,
        stop: usize,
        best: &mut Best,
        budget: usize,
        mut visit: impl FnMut(&mut Best, &[i64], f64) -> bool,
    ) -> Result<bool, Retry> {
        let m = self.bn.len();
        let top = m - job.suffix.len();
        let svp = self.target.is_none();
        let Scratch {
            x,
            c,
            l,
            dx,
            ddx,
            next,
            visited_nodes,
        } = scratch;
        let mut budget = Budget {
            initial: budget,
            left: budget,
            total: visited_nodes,
        };
        x.resize(m, 0);
        x[top..].copy_from_slice(&job.suffix);
        c.resize(m, 0.0);
        l.resize(m + 1, 0.0);
        l[top] = job.partial;
        dx.resize(m, 0);
        ddx.resize(m, 0);
        next.resize(m, m);
        next[m - 1] = m;
        for j in (top..m).rev() {
            next[j - 1] = if x[j] == 0 { next[j] } else { j };
        }

        // The center is a sum of at most m rounded products. Bound its
        // absolute error using their absolute sum, including conversion
        // of the exact input ratios. Keep the norm of all such errors
        // under 1e-8 times the radius, well inside the 1e-6 squared margin.
        let eps = 4.0 * (m + 3) as f64 * f64::EPSILON;
        let factor = eps * eps * m as f64 * 1e16;
        let mut risk = best.risk;
        let mut i = top - 1;
        let mut descend = true;
        loop {
            if budget.left == 0 {
                best.risk = risk;
                return Ok(false);
            }
            budget.left -= 1;
            if descend {
                let mut ci = self.target.map_or(0.0, |t| t[i]);
                let mut magnitude = ci.abs();
                // Skip runs of zero coefficients without scanning them at
                // every level. The chain is built in the order of descent.
                let mut j = next[i];
                while j < m {
                    let term = x[j] as f64 * self.mu[j][i];
                    ci -= term;
                    magnitude += term.abs();
                    j = next[j];
                }
                risk = risk.max(magnitude * magnitude * self.bn[i] * factor);
                if risk > best.radius || !(-F64_COORD_MAX..=F64_COORD_MAX).contains(&ci) {
                    return Err(Retry);
                }
                c[i] = ci;
                x[i] = nearest(ci);
                dx[i] = 0;
                ddx[i] = if ci < x[i] as f64 { 1 } else { -1 };
            }
            let diff = x[i] as f64 - c[i];
            let li = l[i + 1] + diff * diff * self.bn[i];
            if li < best.radius {
                if i > stop {
                    l[i] = li;
                    next[i - 1] = if x[i] == 0 { next[i] } else { i };
                    i -= 1;
                    descend = true;
                    continue;
                }
                if !(svp && stop == 0 && next[0] == m && x[0] == 0) {
                    if !visit(best, x, li) {
                        return Ok(false);
                    }
                    if risk > best.radius {
                        return Err(Retry);
                    }
                }
            } else {
                i += 1;
                if i == top {
                    best.risk = risk;
                    return Ok(true);
                }
            }
            descend = false;
            // Starts are bounded by 2^40. Reject the first step outside
            // that range, before either zigzag increment could overflow.
            if svp && next[i] == m {
                x[i] += 1;
            } else {
                ddx[i] = -ddx[i];
                dx[i] = ddx[i] - dx[i];
                x[i] += dx[i];
            }
            if x[i].unsigned_abs() > 1 << 40 {
                return Err(Retry);
            }
        }
    }
}

impl Best {
    fn coefficients(self) -> Option<Vec<Int>> {
        self.hit
            .map(|h| h.x.into_iter().map(Int::from_i64).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsuitable_centers_retry_before_cast_or_pruning() {
        let mu = [vec![], vec![0.0]];
        let run = |bn: &[f64], t: &[f64], bound| {
            Search {
                mu: &mu,
                bn,
                target: Some(t),
            }
            .run(bound, &mut Scratch::default(), false, |_| None)
        };
        assert!(run(&[1.0; 2], &[1e30, 0.0], 1.0).is_err());
        assert!(run(&[1.0, 1e60], &[0.0, 0.4], 1.6e59).is_err());
        assert!(run(&[1.0; 2], &[0.0, 0.0], 0.0).is_err());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn split_matches_exact_minima_including_ties_and_zero_suffix() {
        // Force the frontier even on small trees that finish in the serial prefix.
        let m = 6;
        let bn = [1.0; 6];
        let quarter = |v| Rational::new(Int::from_i64(v), Int::from_i64(4));
        for seed in 0..8 {
            let mu: Vec<Vec<f64>> = (0..m)
                .map(|j| {
                    (0..j)
                        .map(|i| ((i * 3 + j * 7 + seed) % 5) as f64 * 0.25 - 0.5)
                        .collect()
                })
                .collect();
            let emu: Vec<Vec<_>> = mu
                .iter()
                .map(|row| row.iter().map(|v| quarter((v * 4.0) as i64)).collect())
                .collect();
            for target in [None, Some([0.5; 6]), Some([-0.25; 6])] {
                let t = target.as_ref().map(|v| v.as_slice());
                let et = t.map(|a| {
                    a.iter()
                        .map(|v| quarter((v * 4.0) as i64))
                        .collect::<Vec<_>>()
                });
                let expected = exact::enumerate(
                    &emu,
                    &vec![Rational::ONE; m],
                    et.as_deref(),
                    Rational::from(3i64),
                );
                let search = Search {
                    mu: &mu,
                    bn: &bn,
                    target: t,
                };
                let score = |x: &[i64]| {
                    let mut score = 0i64;
                    for i in 0..m {
                        let mut residual = 4 * x[i] - t.map_or(0, |v| (v[i] * 4.0) as i64);
                        for j in i + 1..m {
                            residual += x[j] * (4.0 * mu[j][i]) as i64;
                        }
                        score += residual * residual;
                    }
                    (score < 48).then(|| Int::from_i64(score))
                };
                let mut scratch = Scratch::default();
                assert_eq!(
                    search.run(3.0, &mut scratch, false, score).unwrap(),
                    expected
                );
                for workers in [2, 4] {
                    let mut best = Best {
                        radius: 3.0 * (1.0 + F64_MARGIN),
                        risk: 0.0,
                        hit: None,
                    };
                    search
                        .split(&mut scratch, workers, &mut best, &score)
                        .unwrap();
                    assert_eq!(best.coefficients(), expected);
                }
            }
        }
    }
}
