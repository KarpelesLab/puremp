//! Select the branches needed by the finite Dirichlet polynomial.
use super::{Int, primes_up_to};
use alloc::vec::Vec;

// A node j has parent j divided by its smallest prime factor. For
// sparse inputs, walking up to the root from each active index recovers
// every nonempty branch without sieving all the way through N.
pub(super) struct Tree {
    pub(super) primes: Vec<u64>,
    // Empty for an unrestricted tree.
    nodes: Vec<usize>,
}

impl Tree {
    fn full(n: usize) -> Self {
        Self {
            primes: primes_up_to(n as u64),
            nodes: Vec::new(),
        }
    }

    pub(super) fn new(a: &[Int]) -> Self {
        let n = a.len();
        if n < 256 {
            return Self::full(n);
        }
        // Stop collecting indices early on dense inputs. Each retained
        // path has at most 20 factors counted with multiplicity.
        let limit = (n / 64).min(4096);
        let mut nodes = Vec::new();
        for (i, c) in a.iter().enumerate().skip(1) {
            if !c.is_zero() {
                if nodes.len() == limit {
                    return Self::full(n);
                }
                nodes.push(i + 1);
            }
        }
        let small = primes_up_to(n.isqrt() as u64);
        let mut primes = Vec::new();
        // Append ancestors after the original list. Removing factors
        // in ascending order reverses the tree's descending edge order.
        let active = nodes.len();
        for i in 0..active {
            let mut j = nodes[i];
            for &p in &small {
                if p * p > j as u64 {
                    break;
                }
                while j.is_multiple_of(p as usize) {
                    primes.push(p);
                    j /= p as usize;
                    nodes.push(j);
                }
            }
            if j > 1 {
                primes.push(j as u64);
            }
        }
        // Preserve the same edge and summation order as the full tree.
        primes.sort_unstable();
        primes.dedup();
        nodes.sort_unstable();
        nodes.dedup();
        Self { primes, nodes }
    }

    pub(super) fn includes(&self, j: usize) -> bool {
        self.nodes.is_empty() || self.nodes.binary_search(&j).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{C, Evaluation, Float, Nearest, Pair, Result};
    use super::*;
    use alloc::vec;

    fn compare(left: &Pair, right: &Pair) {
        for (a, b) in [(&left.0, &right.0), (&left.1, &right.1)] {
            assert_eq!(a.lo, b.lo);
            assert_eq!(a.hi, b.hi);
            assert_eq!(a.lo.is_sign_negative(), b.lo.is_sign_negative());
            assert_eq!(a.hi.is_sign_negative(), b.hi.is_sign_negative());
        }
    }

    fn points() -> [C; 3] {
        let f = |x| Float::from_f64(x, 53, Nearest);
        [
            C::new(f(0.375), f(-0.)),
            C::new(f(0.5), f(3.)),
            C::new(f(0.), Float::from_int_exp(&Int::ONE, -6000, 1, Nearest)),
        ]
    }

    #[test]
    fn sparse_and_full_have_identical_endpoints() -> Result<()> {
        let mut a = vec![Int::ZERO; 4096];
        // Shared paths, zero-valued parents, large primes and powers.
        for j in [
            1, 2, 12, 17, 24, 80, 2310, 2316, 2550, 3384, 3968, 4093, 4096,
        ] {
            a[j - 1] = Int::from(j as i32 * 7 % 29 - 11);
        }
        a[2315] = Int::ONE.mul_2k(240).add_u64(13);
        let tree = Tree::new(&a);
        assert!(!tree.nodes.is_empty());
        assert!(tree.includes(385));
        assert!(!tree.includes(2047));
        let f = |x| Float::from_f64(x, 53, Nearest);
        let limits = [C::new(f(-256.), f(1024.)), C::new(f(0.), f(0.))];
        for s in points().iter().chain(&limits) {
            let full = || Tree::full(a.len());
            compare(
                &Evaluation::evaluate::<false>(&a, s, 160)?,
                &Evaluation::with_tree::<false>(&a, s, 160, full())?,
            );
            compare(
                &Evaluation::evaluate::<true>(&a, s, 160)?,
                &Evaluation::with_tree::<true>(&a, s, 160, full())?,
            );
        }
        Ok(())
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore = "paired release timings for sparse finite Dirichlet polynomials"]
    fn sparse_dirichlet_timings() -> Result<()> {
        use std::{hint::black_box, time::Instant};
        for (n, k) in [(65_536, 8), (65_536, 1024), (1_048_576, 8)] {
            let mut a = vec![Int::ZERO; n];
            for j in 0..k {
                let i = if j == 0 {
                    n - 1
                } else {
                    (j * 5711 + 897) % (n - 1)
                };
                a[i] = Int::from(2 * j as i64 - 9);
            }
            for (kind, s) in ["real", "complex", "tiny"].into_iter().zip(points()) {
                for derivative in [false, true] {
                    let eval = |sparse: bool| {
                        let tree = if sparse {
                            Tree::new(&a)
                        } else {
                            Tree::full(a.len())
                        };
                        if derivative {
                            Evaluation::with_tree::<true>(&a, &s, 160, tree)
                        } else {
                            Evaluation::with_tree::<false>(&a, &s, 160, tree)
                        }
                    };
                    compare(&eval(false)?, &eval(true)?);
                    let mut times = [Vec::new(), Vec::new()];
                    for trial in 0..5 {
                        for j in [trial % 2, 1 - trial % 2] {
                            let now = Instant::now();
                            black_box(eval(j == 1)?);
                            times[j].push(now.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    for v in &mut times {
                        v.sort_by(f64::total_cmp);
                    }
                    std::eprintln!(
                        "N={n} K={k} {kind} derivative={derivative} full {:.3} ms sparse {:.3} ms",
                        times[0][2],
                        times[1][2]
                    );
                }
            }
        }
        Ok(())
    }
}
