//! Floating-point LLL (`lll_reduce_fp`, L²) versus the exact integral LLL
//! (`lll_reduce_delta`) at the same Lovász parameter δ = 0.99.
//!
//! `cargo run --release --example lattice_bench [max_exact_secs]`
//!
//! Two families: knapsack lattices `[ I | a ]` with random `bits`-bit weights
//! (the classic large-entry workload) and square random bases with `bits`-bit
//! entries. Exact runs whose predecessor in a row took longer than
//! `max_exact_secs` (default 20) are skipped and shown as `-`.
//!
//! A last table times `lll_reduce_fp_transform` (change of basis tracked)
//! and generating sets (`2n` random combinations of `n` random vectors, i.e.
//! linearly dependent input) against plain `lll_reduce_fp` on a basis.
//!
//! For worker scaling, enable `parallel` and pass `--parallel`. With
//! `parallel-pool`, pass `--pool` to reuse workers between calls.
//! Pass `--progressive` to compare restarting and resuming BKZ tours.

#[cfg(feature = "parallel")]
#[path = "lattice_bench/workers.rs"]
mod workers;

use std::time::Instant;

use puremp::lattice::{
    lll_reduce_delta, lll_reduce_fp, lll_reduce_fp_transform, lll_reduce_fp_with,
};
use puremp::{Int, Rational, Sign};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn big(&mut self, bits: u32) -> Int {
        let limbs: Vec<u64> = (0..bits.div_ceil(64)).map(|_| self.next()).collect();
        let x = Int::from_limbs(Sign::Positive, &limbs).mod_2k(u64::from(bits));
        if self.next() & 1 == 1 { x.neg() } else { x }
    }
}

fn knapsack(rng: &mut Rng, n: usize, bits: u32) -> Vec<Vec<Int>> {
    (0..n)
        .map(|i| {
            let mut row = vec![Int::ZERO; n + 1];
            row[i] = Int::ONE;
            row[n] = rng.big(bits);
            row
        })
        .collect()
}

fn square(rng: &mut Rng, n: usize, bits: u32) -> Vec<Vec<Int>> {
    (0..n)
        .map(|_| (0..n).map(|_| rng.big(bits)).collect())
        .collect()
}

fn time<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64())
}

/// Time one tour each at increasing block sizes. Reinitializing can select
/// another valid basis, so report agreement separately from elapsed time.
fn progressive() {
    use puremp::lattice::{BkzParams, BkzState, bkz_reduce_with};
    let mut rng = puremp::SeedRng::new(0x5eed);
    println!("Median ms for block sizes 4, 8, 12 (one tour each)");
    println!("    Basis   Bits    Restart     Resume   Same rows");
    for (n, bits) in [(16, 32), (24, 64), (32, 128)] {
        let b: Vec<Vec<_>> = (0..n)
            .map(|_| (0..n).map(|_| Int::random_bits(bits, &mut rng)).collect())
            .collect();
        let restart = || {
            let mut rows = bkz_reduce_with(&b, &BkzParams::new(4).with_max_tours(1));
            for beta in [8, 12] {
                rows = bkz_reduce_with(&rows, &BkzParams::new(beta).with_max_tours(1));
            }
            rows
        };
        let resume = || {
            let mut state = BkzState::new(&b, &BkzParams::new(4));
            for beta in [4, 8, 12] {
                state.set_block_size(beta);
                state.advance().unwrap();
            }
            state.finish().0
        };
        let mut samples = [[0.0; 9]; 2];
        let mut same = true;
        for round in 0..9 {
            let ((a, t), (b, u)) = if round % 2 == 0 {
                (time(restart), time(resume))
            } else {
                let second = time(resume);
                (time(restart), second)
            };
            samples[0][round] = t * 1000.;
            samples[1][round] = u * 1000.;
            same &= a == b;
        }
        let [t, u] = samples.map(|mut values| {
            values.sort_unstable_by(f64::total_cmp);
            values[4]
        });
        println!("    {n}x{n} {bits:6} {t:10.3} {u:10.3} {same:>11}");
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("--progressive") => return progressive(),
        #[cfg(feature = "parallel")]
        Some("--parallel") => return workers::run(),
        #[cfg(feature = "parallel-pool")]
        Some("--pool") => {
            return puremp::parallel::ThreadPool::new(8)
                .unwrap()
                .install(workers::run);
        }
        #[cfg(not(feature = "parallel"))]
        Some("--parallel") => panic!("--parallel requires --features parallel"),
        #[cfg(not(feature = "parallel-pool"))]
        Some("--pool") => panic!("--pool requires --features parallel-pool"),
        _ => {}
    }
    let max_exact: f64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20.0);
    let delta = 0.99;
    let delta_q = Rational::new(Int::from_i64(99), Int::from_i64(100));
    let dims = [10usize, 20, 40, 60, 80];
    let bit_sizes = [10u32, 100, 500, 2000];
    type Gen = fn(&mut Rng, usize, u32) -> Vec<Vec<Int>>;
    let families: [(&str, Gen); 2] = [("knapsack", knapsack), ("square", square)];
    for (name, gen_basis) in families {
        println!("\n== {name} (δ = 0.99; fp also η = 0.51) ==");
        println!(
            "{:>4} {:>6} {:>12} {:>12} {:>9}",
            "dim", "bits", "fp (ms)", "exact (ms)", "speedup"
        );
        for &bits in &bit_sizes {
            let mut skip_exact = false;
            for &n in &dims {
                let mut rng = Rng(0x5eed ^ (n as u64) << 20 ^ u64::from(bits));
                let b = gen_basis(&mut rng, n, bits);
                let (_, tf) = time(|| lll_reduce_fp_with(&b, delta, 0.51));
                let te = if skip_exact {
                    None
                } else {
                    let (_, te) = time(|| lll_reduce_delta(&b, &delta_q));
                    skip_exact = te > max_exact;
                    Some(te)
                };
                match te {
                    Some(te) => println!(
                        "{n:>4} {bits:>6} {:>12.2} {:>12.2} {:>8.1}x",
                        tf * 1e3,
                        te * 1e3,
                        te / tf
                    ),
                    None => println!("{n:>4} {bits:>6} {:>12.2} {:>12} {:>9}", tf * 1e3, "-", "-"),
                }
            }
        }
    }

    println!("\n== transform tracking and generating sets (fp, δ = 0.99) ==");
    println!(
        "{:>4} {:>6} {:>12} {:>12} {:>14}",
        "dim", "bits", "basis (ms)", "+U (ms)", "2n gens (ms)"
    );
    for &bits in &[10u32, 100, 500] {
        for &n in &[10usize, 20, 40] {
            let mut rng = Rng(0xfeed ^ (n as u64) << 20 ^ u64::from(bits));
            let gens = square(&mut rng, n, bits);
            let (_, tb) = time(|| lll_reduce_fp(&gens));
            let (_, tu) = time(|| lll_reduce_fp_transform(&gens));
            // 2n small combinations of the n generators: rank n, dependent.
            let dep: Vec<Vec<Int>> = (0..2 * n)
                .map(|_| {
                    let mut v = vec![Int::ZERO; n];
                    for g in &gens {
                        let c = Int::from_i64((rng.next() % 7) as i64 - 3);
                        for (x, y) in v.iter_mut().zip(g) {
                            *x = x.add(&c.mul(y));
                        }
                    }
                    v
                })
                .collect();
            let (out, td) = time(|| lll_reduce_fp(&dep));
            assert!(out.len() <= n);
            println!(
                "{n:>4} {bits:>6} {:>12.2} {:>12.2} {:>14.2}",
                tb * 1e3,
                tu * 1e3,
                td * 1e3
            );
        }
    }
}
