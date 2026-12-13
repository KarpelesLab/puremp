//! BKZ / SVP / CVP: check outputs against an independent Gram–Schmidt, a
//! unimodularity test, brute force, and LLL on classic hard instances.
#![cfg(all(feature = "lattice", feature = "matrix"))]
#![allow(clippy::needless_range_loop)] // explicit indices track parallel vectors/matrices

use puremp::lattice::{
    BkzParams, bkz_reduce, bkz_reduce_with, closest_vector, lll_reduce_delta, shortest_vector,
};
use puremp::{Int, Matrix, Rational};

fn iv(v: &[i64]) -> Vec<Int> {
    v.iter().map(|&x| Int::from_i64(x)).collect()
}

fn r(n: i64, d: i64) -> Rational {
    Rational::new(Int::from_i64(n), Int::from_i64(d))
}

fn sq(v: &[Int]) -> Int {
    v.iter().fold(Int::ZERO, |a, x| a.add(&x.mul(x)))
}

struct Rng(u64);
impl Rng {
    /// SplitMix64 (an LCG's linearly related outputs would plant short
    /// vectors in the lattices built from it).
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn signed(&mut self, range: i64) -> i64 {
        (self.next() % (2 * range + 1) as u64) as i64 - range
    }
    fn bits(&mut self, bits: u32) -> Int {
        let mut x = Int::ZERO;
        let mut left = bits;
        while left > 0 {
            let take = left.min(32);
            x = x
                .mul_2k(u64::from(take))
                .add(&Int::from_u64(self.next() & ((1u64 << take) - 1)));
            left -= take;
        }
        x
    }
}

/// Independent exact Gram–Schmidt: (μ, ‖b*ᵢ‖²).
fn gram_schmidt(b: &[Vec<Int>]) -> (Vec<Vec<Rational>>, Vec<Rational>) {
    let n = b.len();
    let dim = b[0].len();
    let mut mu = vec![vec![Rational::ZERO; n]; n];
    let mut norm = vec![Rational::ZERO; n];
    let mut bstar: Vec<Vec<Rational>> = Vec::new();
    for i in 0..n {
        let mut bi: Vec<Rational> = b[i]
            .iter()
            .map(|x| Rational::from_integer(x.clone()))
            .collect();
        for j in 0..i {
            let mut dot = Rational::ZERO;
            for t in 0..dim {
                dot = dot.add(&Rational::from_integer(b[i][t].clone()).mul(&bstar[j][t]));
            }
            mu[i][j] = dot.div(&norm[j]);
            for t in 0..dim {
                bi[t] = bi[t].sub(&mu[i][j].mul(&bstar[j][t]));
            }
        }
        norm[i] = bi.iter().fold(Rational::ZERO, |a, x| a.add(&x.mul(x)));
        bstar.push(bi);
    }
    (mu, norm)
}

fn assert_lll_reduced(b: &[Vec<Int>], delta: &Rational) {
    let (mu, norm) = gram_schmidt(b);
    let half = r(1, 2);
    for i in 0..b.len() {
        for j in 0..i {
            assert!(mu[i][j].abs() <= half, "not size-reduced at ({i},{j})");
        }
    }
    for k in 1..b.len() {
        let m = &mu[k][k - 1];
        assert!(
            norm[k] >= delta.sub(&m.mul(m)).mul(&norm[k - 1]),
            "Lovász fails at {k}"
        );
    }
}

fn gram_det(b: &[Vec<Int>]) -> Rational {
    gram_schmidt(b)
        .1
        .iter()
        .fold(Rational::ONE, |a, x| a.mul(x))
}

/// Same lattice: equal rank, and every row of each is an integer combination
/// of the rows of the other (solved exactly over ℚ via the Gram system).
fn assert_same_lattice(a: &[Vec<Int>], b: &[Vec<Int>]) {
    assert_eq!(a.len(), b.len(), "rank differs");
    assert_eq!(gram_det(a), gram_det(b), "volume differs");
    let n = a.len();
    let to_m = |rows: &[Vec<Int>]| {
        let dim = rows[0].len();
        let data: Vec<Rational> = rows
            .iter()
            .flatten()
            .map(|x| Rational::from_integer(x.clone()))
            .collect();
        Matrix::new(rows.len(), dim, data)
    };
    let (ma, mb) = (to_m(a), to_m(b));
    // U = (B·Aᵀ)(A·Aᵀ)⁻¹ expresses the rows of b in the basis a.
    let gram = ma.mul(&ma.transpose());
    let u = mb
        .mul(&ma.transpose())
        .mul(&gram.inverse().expect("independent"));
    for i in 0..n {
        for j in 0..n {
            assert!(u.get(i, j).denominator() == &Int::ONE, "U not integral");
        }
    }
    let d = u.determinant();
    assert!(
        d == Rational::ONE || d == Rational::from_integer(Int::from_i64(-1)),
        "det U = {d}"
    );
}

/// Goldstein–Mayer-style q-ary lattice: rows (q, 0, …), (xᵢ, eᵢ).
fn goldstein_mayer(rng: &mut Rng, n: usize, bits: u32) -> Vec<Vec<Int>> {
    let q = rng.bits(bits).add(&Int::ONE.mul_2k(u64::from(bits)));
    (0..n)
        .map(|i| {
            let mut row = vec![Int::ZERO; n];
            if i == 0 {
                row[0] = q.clone();
            } else {
                row[0] = rng.bits(bits).div_rem(&q).unwrap().1;
                row[i] = Int::ONE;
            }
            row
        })
        .collect()
}

/// Lagarias–Odlyzko subset-sum lattice: rows (2eᵢ, N·aᵢ) and (1,…,1, N·S),
/// whose ±(2s − 1, 0) has squared norm n.
fn knapsack(rng: &mut Rng, n: usize, bits: u32) -> (Vec<Vec<Int>>, Vec<Int>) {
    let big = Int::ONE.mul_2k(u64::from(bits / 2 + 8));
    let a: Vec<Int> = (0..n).map(|_| rng.bits(bits)).collect();
    let s: Vec<bool> = (0..n).map(|_| rng.next() & 1 == 1).collect();
    let sum = a
        .iter()
        .zip(&s)
        .fold(Int::ZERO, |acc, (x, &b)| if b { acc.add(x) } else { acc });
    let mut rows = Vec::new();
    for i in 0..n {
        let mut row = vec![Int::ZERO; n + 1];
        row[i] = Int::from_i64(2);
        row[n] = big.mul(&a[i]);
        rows.push(row);
    }
    let mut last = vec![Int::ONE; n + 1];
    last[n] = big.mul(&sum);
    rows.push(last);
    let mut sol: Vec<Int> = s
        .iter()
        .map(|&b| Int::from_i64(if b { 1 } else { -1 }))
        .collect();
    sol.push(Int::ZERO);
    (rows, sol)
}

fn random_square(rng: &mut Rng, n: usize, range: i64) -> Vec<Vec<Int>> {
    loop {
        let b: Vec<Vec<Int>> = (0..n)
            .map(|_| (0..n).map(|_| Int::from_i64(rng.signed(range))).collect())
            .collect();
        if gram_det(&b) != Rational::ZERO {
            return b;
        }
    }
}

#[test]
fn bkz_same_lattice_and_reduced() {
    let mut rng = Rng(7);
    let delta = r(99, 100);
    for &(n, beta) in &[(4usize, 2usize), (6, 3), (8, 4), (10, 6), (12, 12)] {
        for _ in 0..2 {
            let b = random_square(&mut rng, n, 50);
            let red = bkz_reduce(&b, beta);
            assert_same_lattice(&b, &red);
            assert_lll_reduced(&red, &delta);
            let lll = lll_reduce_delta(&b, &delta);
            assert!(sq(&red[0]) <= sq(&lll[0]), "BKZ b1 longer than LLL b1");
        }
    }
}

#[test]
fn bkz_beta2_is_lll_reduced() {
    let mut rng = Rng(8);
    for n in 2..=8 {
        let b = random_square(&mut rng, n, 1000);
        for delta in [r(3, 4), r(99, 100)] {
            let red = bkz_reduce_with(&b, &BkzParams::new(2).with_delta(delta.clone()));
            assert_same_lattice(&b, &red);
            assert_lll_reduced(&red, &delta);
            // β = 2 gives no worse a first vector than LLL itself.
            let lll = lll_reduce_delta(&b, &delta);
            assert!(sq(&red[0]) <= sq(&lll[0]));
        }
    }
}

#[test]
fn hkz_first_vector_is_shortest() {
    let mut rng = Rng(9);
    for n in 2..=10 {
        let b = random_square(&mut rng, n, 100);
        let hkz = bkz_reduce_with(&b, &BkzParams::new(n).with_delta(Rational::ONE));
        assert_same_lattice(&b, &hkz);
        let sv = shortest_vector(&b).unwrap();
        assert_eq!(sq(&hkz[0]), sq(&sv), "n={n}");
        // HKZ: each ‖b*_k‖² is λ1² of the projected lattice; for the last
        // 2-dimensional block that means it is Lagrange-reduced.
        let (mu, norm) = gram_schmidt(&hkz);
        let (k, m) = (n - 2, &mu[n - 1][n - 2]);
        assert!(m.abs() <= r(1, 2));
        assert!(norm[k + 1].add(&m.mul(m).mul(&norm[k])) >= norm[k]);
    }
}

#[test]
fn hkz_keeps_improvements_that_round_to_the_cutoff() {
    let long = Int::ONE.mul_2k(60);
    let short = long.sub(&Int::ONE);
    let basis = vec![vec![long, Int::ZERO], vec![Int::ZERO, short.clone()]];
    let reduced = bkz_reduce_with(&basis, &BkzParams::new(2).with_delta(Rational::ONE));
    assert_eq!(sq(&reduced[0]), short.mul(&short));
    assert_same_lattice(&basis, &reduced);
}

#[test]
fn svp_brute_force_small() {
    // Cross-check against a coefficient-box search over the LLL basis (a
    // generous box for these tiny dimensions; the unit tests also run a
    // provably complete ball search).
    let mut rng = Rng(10);
    for n in 2..=4 {
        for _ in 0..10 {
            let b = random_square(&mut rng, n, 9);
            let lll = lll_reduce_delta(&b, &r(99, 100));
            let mut best: Option<Int> = None;
            let k = 4i64;
            let total = (2 * k + 1).pow(n as u32);
            for idx in 0..total {
                let mut t = idx;
                let mut v = vec![Int::ZERO; n];
                let mut nz = false;
                for row in &lll {
                    let c = t % (2 * k + 1) - k;
                    t /= 2 * k + 1;
                    if c != 0 {
                        nz = true;
                        for (vi, bi) in v.iter_mut().zip(row) {
                            *vi = vi.add(&bi.mul(&Int::from_i64(c)));
                        }
                    }
                }
                if nz {
                    let s = sq(&v);
                    if best.as_ref().is_none_or(|b| s < *b) {
                        best = Some(s);
                    }
                }
            }
            let sv = shortest_vector(&b).unwrap();
            assert_eq!(Some(sq(&sv)), best, "n={n}");
        }
    }
}

#[test]
fn cvp_small() {
    let b = vec![iv(&[5, 1, 0]), iv(&[1, 5, 1]), iv(&[0, 1, 5])];
    // Brute force over a coefficient box.
    let t = iv(&[17, -9, 23]);
    let cv = closest_vector(&b, &t);
    let dist = |v: &[Int]| sq(&v.iter().zip(&t).map(|(a, b)| a.sub(b)).collect::<Vec<_>>());
    let mut best: Option<Int> = None;
    for x in -8..=8i64 {
        for y in -8..=8i64 {
            for z in -8..=8i64 {
                let v: Vec<Int> = (0..3)
                    .map(|c| {
                        b[0][c]
                            .mul(&Int::from_i64(x))
                            .add(&b[1][c].mul(&Int::from_i64(y)))
                            .add(&b[2][c].mul(&Int::from_i64(z)))
                    })
                    .collect();
                let d = dist(&v);
                if best.as_ref().is_none_or(|b| d < *b) {
                    best = Some(d);
                }
            }
        }
    }
    assert_eq!(Some(dist(&cv)), best);
}

#[test]
fn bkz_beats_lll_goldstein_mayer() {
    let mut rng = Rng(11);
    let delta = r(99, 100);
    let mut strictly_better = 0;
    for &(n, beta) in &[(20usize, 10usize), (24, 10)] {
        let b = goldstein_mayer(&mut rng, n, 10 * n as u32);
        let lll = lll_reduce_delta(&b, &delta);
        let bkz = bkz_reduce(&b, beta);
        assert_same_lattice(&b, &bkz);
        assert_lll_reduced(&bkz, &delta);
        assert!(sq(&bkz[0]) <= sq(&lll[0]));
        if sq(&bkz[0]) < sq(&lll[0]) {
            strictly_better += 1;
        }
    }
    assert_eq!(strictly_better, 2, "BKZ did not beat LLL");
}

#[test]
fn bkz_solves_knapsack_dim20() {
    let mut rng = Rng(12);
    let (b, sol) = knapsack(&mut rng, 20, 30);
    let bkz = bkz_reduce(&b, 10);
    let neg: Vec<Int> = sol.iter().map(Int::neg).collect();
    assert!(
        bkz.iter().any(|v| *v == sol || *v == neg),
        "knapsack solution not found"
    );
}

/// Timings and LLL-vs-BKZ first-vector comparison on harder instances.
/// Run with `cargo test --release --test lattice_bkz -- --ignored --nocapture`.
#[test]
#[ignore = "heavy; run in release with --ignored --nocapture"]
fn bench_bkz_hard_instances() {
    use std::time::Instant;
    let delta = r(99, 100);
    let mut rng = Rng(0xB12);
    for &(n, bits) in &[
        (20usize, 200u32),
        (30, 300),
        (40, 400),
        (50, 500),
        (60, 600),
    ] {
        let b = goldstein_mayer(&mut rng, n, bits);
        let t = Instant::now();
        let lll = lll_reduce_delta(&b, &delta);
        let tl = t.elapsed();
        println!(
            "GM n={n} bits={bits}: LLL ‖b1‖²={} ({:.3}s)",
            sq(&lll[0]),
            tl.as_secs_f64()
        );
        for beta in [10usize, 20, 30] {
            let t = Instant::now();
            let bkz = bkz_reduce(&b, beta);
            let tb = t.elapsed();
            println!(
                "  BKZ-{beta}: ‖b1‖²={} ({:.3}s)",
                sq(&bkz[0]),
                tb.as_secs_f64()
            );
            assert!(sq(&bkz[0]) <= sq(&lll[0]));
        }
        if n <= 50 {
            let t = Instant::now();
            let sv = shortest_vector(&b).unwrap();
            println!("  SVP: λ1²={} ({:.3}s)", sq(&sv), t.elapsed().as_secs_f64());
        }
    }
    for &(n, bits) in &[(24usize, 32u32), (30, 36), (36, 42)] {
        let (b, sol) = knapsack(&mut rng, n, bits);
        let neg: Vec<Int> = sol.iter().map(Int::neg).collect();
        let found = |m: &[Vec<Int>]| m.iter().any(|v| *v == sol || *v == neg);
        let t = Instant::now();
        let lll = lll_reduce_delta(&b, &delta);
        println!(
            "knapsack n={n} bits={bits}: LLL solved={} ‖b1‖²={} ({:.3}s)",
            found(&lll),
            sq(&lll[0]),
            t.elapsed().as_secs_f64()
        );
        for beta in [10usize, 20] {
            let t = Instant::now();
            let bkz = bkz_reduce(&b, beta);
            println!(
                "  BKZ-{beta}: solved={} ‖b1‖²={} ({:.3}s)",
                found(&bkz),
                sq(&bkz[0]),
                t.elapsed().as_secs_f64()
            );
        }
    }
}

/// Timing sweep over Goldstein–Mayer ranks and block sizes, plus the knapsack
/// instances: one line per configuration, so two runs can be diffed.
///
/// `BKZ_SWEEP_RANKS` / `BKZ_SWEEP_BETAS` (comma-separated) restrict the sweep.
/// Run with `cargo test --release --test lattice_bkz -- --ignored --nocapture
/// bench_bkz_sweep`.
#[test]
#[ignore = "heavy; run in release with --ignored --nocapture"]
fn bench_bkz_sweep() {
    use std::time::Instant;
    let list = |var: &str, def: &[usize]| -> Vec<usize> {
        match std::env::var(var) {
            Ok(s) => s.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
            Err(_) => def.to_vec(),
        }
    };
    let ranks = list("BKZ_SWEEP_RANKS", &[30, 40, 50, 60, 70]);
    let betas = list("BKZ_SWEEP_BETAS", &[10, 20, 30, 40]);
    // `BKZ_SWEEP_PARTS` selects among: `conv` (tours until convergence),
    // `tour1` (a single tour, a fixed amount of work) and `ks` (knapsacks).
    let parts = std::env::var("BKZ_SWEEP_PARTS").unwrap_or_else(|_| "conv,tour1,ks".to_string());
    let want = |p: &str| parts.split(',').any(|x| x.trim() == p);
    for &n in &ranks {
        if !want("conv") {
            break;
        }
        let mut rng = Rng(0x5117 + n as u64);
        let b = goldstein_mayer(&mut rng, n, 10 * n as u32);
        let t = Instant::now();
        let lll = lll_reduce_delta(&b, &r(99, 100));
        println!(
            "GM n={n} LLL      t={:8.3}s ‖b1‖²={}",
            t.elapsed().as_secs_f64(),
            sq(&lll[0])
        );
        for &beta in &betas {
            let t = Instant::now();
            let bkz = bkz_reduce(&b, beta);
            println!(
                "GM n={n} BKZ-{beta:<2}   t={:8.3}s ‖b1‖²={}",
                t.elapsed().as_secs_f64(),
                sq(&bkz[0])
            );
            assert!(sq(&bkz[0]) <= sq(&lll[0]));
        }
    }
    for &n in &ranks {
        if !want("tour1") {
            break;
        }
        let mut rng = Rng(0x5117 + n as u64);
        let b = goldstein_mayer(&mut rng, n, 10 * n as u32);
        for &beta in &betas {
            // One tour from the same input: the cost of a fixed amount of BKZ
            // work, independent of how many tours convergence happens to take.
            let params = BkzParams::new(beta).with_max_tours(1);
            let t = Instant::now();
            let bkz = bkz_reduce_with(&b, &params);
            println!(
                "GM n={n} tour1-{beta:<2} t={:8.3}s ‖b1‖²={}",
                t.elapsed().as_secs_f64(),
                sq(&bkz[0])
            );
        }
    }
    for &(n, bits) in &[(24usize, 32u32), (30, 36), (36, 42), (40, 48)] {
        if !want("ks") {
            break;
        }
        let mut rng = Rng(0x7117 + n as u64);
        let (b, sol) = knapsack(&mut rng, n, bits);
        let neg: Vec<Int> = sol.iter().map(Int::neg).collect();
        let found = |m: &[Vec<Int>]| m.iter().any(|v| *v == sol || *v == neg);
        for &beta in &betas {
            let t = Instant::now();
            let bkz = bkz_reduce(&b, beta);
            println!(
                "KS n={n} BKZ-{beta:<2}   t={:8.3}s solved={} ‖b1‖²={}",
                t.elapsed().as_secs_f64(),
                found(&bkz),
                sq(&bkz[0])
            );
        }
    }
}

#[test]
fn transforms_reconstruct_all_input_rows() {
    use puremp::lattice::{bkz_reduce_transform, bkz_reduce_transform_with, bkz_reduce_with_stats};
    let mut rng = Rng(0x9988);
    let mut cases = vec![
        vec![],
        vec![vec![], vec![]],
        vec![iv(&[0, 0]), iv(&[0, 0])],
        vec![
            iv(&[12, 3]),
            iv(&[0, 0]),
            iv(&[20, 5]),
            iv(&[4, -1]),
            iv(&[8, -2]),
        ],
    ];
    for n in [5, 12, 24] {
        let mut b: Vec<Vec<_>> = (0..n)
            .map(|_| (0..n).map(|_| rng.bits(16)).collect())
            .collect();
        cases.push(b.clone());
        b.push(b[0].iter().zip(&b[1]).map(|(x, y)| x.add(y)).collect());
        b.insert(3, vec![Int::ZERO; n]);
        cases.push(b);
    }
    let params = BkzParams::new(6).with_max_tours(2);
    let mut insertions = 0;
    for b in cases {
        let m = b.len();
        let (reduced, u) = bkz_reduce_transform_with(&b, &params);
        assert_eq!(u.len(), m);
        assert!(u.iter().all(|r| r.len() == m));
        let matrix = Matrix::<Int>::new(m, m, u.iter().flatten().cloned().collect());
        assert!(matrix.determinant().abs().is_one());
        let (plain, stats) = bkz_reduce_with_stats(&b, &params);
        insertions += stats.insertions;
        assert!(stats.tours <= 2);
        assert_eq!(plain, reduced);
        assert_eq!(reduced, bkz_reduce_with(&b, &params));
        for (i, r) in u.iter().enumerate() {
            let mut v = vec![Int::ZERO; b[0].len()];
            for (q, x) in r.iter().zip(&b) {
                for (t, y) in v.iter_mut().zip(x) {
                    t.addmul(q, y);
                }
            }
            if i < m - reduced.len() {
                assert!(v.iter().all(Int::is_zero));
            } else {
                assert_eq!(v, reduced[i - (m - reduced.len())]);
            }
        }
        if m < 10 {
            assert_eq!(
                bkz_reduce_transform(&b, 6),
                bkz_reduce_transform_with(&b, &BkzParams::new(6))
            );
        }
        #[cfg(feature = "parallel")]
        puremp::parallel::with_threads(3, || {
            use puremp::lattice::{
                bkz_reduce_transform_with_parallel, bkz_reduce_with_stats_parallel,
            };
            assert_eq!(
                bkz_reduce_transform_with_parallel(&b, &params),
                (reduced, u)
            );
            assert_eq!(bkz_reduce_with_stats_parallel(&b, &params), (plain, stats));
        });
    }
    assert!(insertions > 0);
}

#[test]
fn bkz_counts_swaps_visits_and_finished_tours() {
    use puremp::lattice::bkz_reduce_with_stats;
    let b = [iv(&[4, 0]), iv(&[0, 1])];
    let (_, stats) = bkz_reduce_with_stats(&b, &BkzParams::new(2));
    assert_eq!(stats.swaps, 1);
    assert_eq!(stats.tours, 1);
    assert_eq!(stats.insertions, 0);
    assert!(stats.visited_nodes > 0);
    let (_, stats) = bkz_reduce_with_stats(&b, &BkzParams::new(2).with_max_tours(0));
    assert_eq!(stats.swaps, 1);
    assert_eq!((stats.visited_nodes, stats.tours), (0, 0));
    let b = [
        vec![Int::ONE, Int::ZERO],
        vec![Int::ZERO, Int::ONE.mul_2k(1050)],
    ];
    let (_, stats) = bkz_reduce_with_stats(&b, &BkzParams::new(2));
    assert!(stats.visited_nodes > 0); // exact fallback
}
