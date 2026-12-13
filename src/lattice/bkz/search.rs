//! Schnorr–Euchner search on a normalized profile. Each job fixes a
//! suffix of the coefficient vector, leaving an independent subtree.
use super::*;
#[cfg(feature = "parallel")]
use std::sync::{Arc, Mutex};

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

impl Budget<'_> {
    fn record(&mut self) {
        *self.total = self.total.saturating_add((self.initial - self.left) as u64);
        self.left = self.initial;
    }
}

impl Drop for Budget<'_> {
    fn drop(&mut self) {
        self.record();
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
    #[cfg(feature = "parallel")]
    shared: Option<Arc<Mutex<f64>>>,
}

impl Best {
    fn new(radius: f64) -> Self {
        Self {
            radius,
            risk: 0.0,
            hit: None,
            #[cfg(feature = "parallel")]
            shared: None,
        }
    }

    // A stale (larger) radius only costs work. Before pruning with a new
    // radius, check it against all rounding risk accumulated by this worker.
    #[cfg(feature = "parallel")]
    fn refresh(&mut self) -> Result<(), Retry> {
        if let Some(shared) = &self.shared {
            self.radius = self.radius.min(*shared.lock().unwrap());
            if self.risk > self.radius {
                return Err(Retry);
            }
        }
        Ok(())
    }

    fn consider(&mut self, x: &[i64], dist: f64, score: Option<Int>, job: usize) {
        if let Some(score) = score
            && self
                .hit
                .as_ref()
                .is_none_or(|h| (&score, job) < (&h.score, h.job))
        {
            let candidate = dist * (1.0 + F64_MARGIN);
            if candidate < self.radius {
                self.radius = candidate;
                // Only an exact improvement can publish a tighter bound.
                #[cfg(feature = "parallel")]
                if let Some(shared) = &self.shared {
                    let mut radius = shared.lock().unwrap();
                    *radius = radius.min(candidate);
                }
            }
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
        let mut best = Best::new(bound * (1.0 + F64_MARGIN));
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

    /// Generate a bounded frontier in serial traversal order. Subtrees with
    /// little radius left tend to be small. Leave those intact and split the
    /// promising branches further until there are enough for all workers.
    #[cfg(feature = "parallel")]
    fn frontier(
        &self,
        scratch: &mut Scratch,
        workers: usize,
        best: &mut Best,
    ) -> Result<Vec<Job>, Retry> {
        let m = self.bn.len();
        let mut jobs = vec![Job::default()];
        // A long suffix can have dozens of cheap alternatives before the
        // first useful split, even with just two workers. Bound both the
        // number of queued jobs and the serial work spent discovering them.
        let limit = (workers * 16).max(128);
        let cutoff = scratch.visited_nodes.saturating_add(8192);
        for _ in 1..m {
            let min = jobs.iter().map(|j| j.partial).fold(best.radius, f64::min);
            // Count a job as promising if it retains at least 3/4 of the
            // largest available squared radius. This affects scheduling only.
            let threshold = min + (best.radius - min) * 0.25;
            if scratch.visited_nodes >= cutoff
                || jobs.len() >= limit
                || jobs.iter().filter(|j| j.partial <= threshold).count() >= 4 * workers
            {
                break;
            }
            let mut next = Vec::with_capacity(jobs.len() * 2);
            let mut remaining = jobs.into_iter();
            let mut changed = false;
            while let Some(job) = remaining.next() {
                let stop = m - 1 - job.suffix.len();
                let available = limit - remaining.len();
                if stop == 0 || job.partial > threshold || next.len() + 1 >= available {
                    next.push(job);
                    continue;
                }
                let first = next.len();
                let complete =
                    self.walk(scratch, &job, stop, best, usize::MAX, |_, x, partial| {
                        next.push(Job {
                            suffix: x[stop..].to_vec(),
                            partial,
                        });
                        next.len() <= available
                    })?;
                if complete {
                    changed = true;
                } else {
                    // The whole subtree must be retained if it did not fit.
                    next.truncate(first);
                    next.push(job);
                }
            }
            jobs = next;
            if !changed {
                break;
            }
        }
        Ok(jobs)
    }

    /// Schedule larger subtrees first. Job indices keep the original
    /// traversal order for ties, after the incumbent from the serial prefix.
    #[cfg(feature = "parallel")]
    fn split(
        &self,
        scratch: &mut Scratch,
        workers: usize,
        best: &mut Best,
        score: &(impl Fn(&[i64]) -> Option<Int> + Sync),
    ) -> Result<(), Retry> {
        use core::sync::atomic::{AtomicUsize, Ordering};
        let jobs = self.frontier(scratch, workers, best)?;
        if jobs.is_empty() {
            return Ok(());
        }
        if let [job] = jobs.as_slice() {
            self.walk(scratch, job, 0, best, usize::MAX, |b, x, l| {
                b.consider(x, l, score(x), 0);
                true
            })?;
            return Ok(());
        }
        let mut order: Vec<_> = (0..jobs.len()).collect();
        order
            .sort_unstable_by(|&i, &j| jobs[i].partial.total_cmp(&jobs[j].partial).then(i.cmp(&j)));
        let radius = Arc::new(Mutex::new(best.radius));
        let index = AtomicUsize::new(0);
        let results = crate::parallel::scope::run(workers.min(jobs.len()), |_| {
            let mut scratch = Scratch::default();
            let mut local = Best {
                radius: best.radius,
                risk: best.risk,
                hit: None,
                shared: Some(Arc::clone(&radius)),
            };
            loop {
                let slot = index.fetch_add(1, Ordering::Relaxed);
                let Some(&i) = order.get(slot) else { break };
                let job = &jobs[i];
                if local.refresh().is_err() {
                    return (Err(Retry), scratch.visited_nodes);
                }
                if job.partial >= local.radius {
                    break;
                }
                if self
                    .walk(&mut scratch, job, 0, &mut local, 2048, |b, x, l| {
                        b.consider(x, l, score(x), i + 1);
                        true
                    })
                    .is_err()
                {
                    return (Err(Retry), scratch.visited_nodes);
                }
            }
            (Ok(local), scratch.visited_nodes)
        });
        for (_, visits) in &results {
            scratch.visited_nodes = scratch.visited_nodes.saturating_add(*visits);
        }
        best.radius = *radius.lock().unwrap();
        for (result, _) in results {
            let local = result?;
            best.risk = best.risk.max(local.risk);
            if best.risk > best.radius {
                return Err(Retry);
            }
            if let Some(hit) = local.hit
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
                // Reuse the budget check to poll even inside long jobs.
                #[cfg(feature = "parallel")]
                if best.shared.is_some() {
                    best.refresh()?;
                    budget.record();
                    continue;
                }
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
                        best.risk = risk;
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
    fn workers_share_only_verified_improvements_and_recheck_risk() {
        let mut worker = Best::new(4.0);
        let radius = Arc::new(Mutex::new(worker.radius));
        worker.shared = Some(Arc::clone(&radius));
        worker.consider(&[1], 0.1, None, 2);
        assert_eq!(*radius.lock().unwrap(), 4.0);
        worker.consider(&[1], 1.0, Some(Int::ONE), 2);
        assert_eq!(*radius.lock().unwrap(), 1.0 + F64_MARGIN);
        let mut other = Best::new(4.0);
        other.shared = Some(radius);
        other.risk = 2.0;
        assert!(other.refresh().is_err());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn skewed_tree_splits_the_heavy_suffix() {
        // Most nonzero trailing choices leave hardly any radius for the
        // first 21 coordinates. The zero suffix should span several jobs.
        let m = 36;
        let mu: Vec<_> = (0..m).map(|i| vec![0.0; i]).collect();
        let mut bn = vec![1.0; m];
        bn[21..].fill(3.0);
        let mut target = vec![0.0; m];
        target[..21].fill(7.0 / 16.0);
        let search = Search {
            mu: &mu,
            bn: &bn,
            target: Some(&target),
        };
        let jobs = search
            .frontier(&mut Scratch::default(), 4, &mut Best::new(4.1))
            .unwrap();
        assert!(jobs.iter().any(|j| j.suffix.len() < m - 21));
        assert!(jobs.iter().filter(|j| j.suffix.len() > m - 21).count() >= 4);
        assert!(jobs.len() <= 128);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn too_many_suffixes_keeps_the_complete_subtree() {
        let search = Search {
            mu: &[vec![], vec![0.0]],
            bn: &[1.0, 0.0001],
            target: Some(&[0.0; 2]),
        };
        let jobs = search
            .frontier(&mut Scratch::default(), 2, &mut Best::new(1.0))
            .unwrap();
        assert_eq!(jobs.len(), 1);
        assert!(jobs[0].suffix.is_empty());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn refreshing_inside_a_job_preserves_node_counts() {
        let search = Search {
            mu: &[vec![], vec![0.0]],
            bn: &[1.0, 1.0],
            target: Some(&[0.0, 0.0]),
        };
        let mut scratch = Scratch::default();
        search.run(8.0, &mut scratch, false, |_| None).unwrap();
        let expected = scratch.visited_nodes;
        let mut local = Best::new(8.0 * (1.0 + F64_MARGIN));
        local.shared = Some(Arc::new(Mutex::new(local.radius)));
        scratch.visited_nodes = 0;
        assert!(
            search
                .walk(
                    &mut scratch,
                    &Job::default(),
                    0,
                    &mut local,
                    3,
                    |_, _, _| true
                )
                .unwrap()
        );
        assert_eq!(scratch.visited_nodes, expected);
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
                    let mut best = Best::new(3.0 * (1.0 + F64_MARGIN));
                    search
                        .split(&mut scratch, workers, &mut best, &score)
                        .unwrap();
                    assert_eq!(best.coefficients(), expected);
                }
            }
        }
    }
}
