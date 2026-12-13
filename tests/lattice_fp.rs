//! Floating-point LLL (`lll_reduce_fp`): verify with an independent exact
//! checker that the output spans the same lattice and is genuinely
//! `(δ', η')`-reduced for exact rational constants slightly looser than the
//! requested floating-point ones.
#![cfg(all(feature = "lattice", feature = "matrix"))]
#![allow(clippy::needless_range_loop)] // explicit indices track parallel arrays

use puremp::lattice::{
    lll_reduce_delta, lll_reduce_fp, lll_reduce_fp_transform, lll_reduce_fp_transform_with,
    lll_reduce_fp_with,
};
use puremp::{Int, Matrix, Rational, Sign};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = self.0;
        (x ^ (x >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (x >> 32)
    }
    fn big(&mut self, bits: u32) -> Int {
        let limbs: Vec<u64> = (0..bits.div_ceil(64)).map(|_| self.next()).collect();
        let x = Int::from_limbs(Sign::Positive, &limbs).mod_2k(u64::from(bits));
        if self.next() & 1 == 1 { x.neg() } else { x }
    }
}

fn q(num: i64, den: i64) -> Rational {
    Rational::new(Int::from_i64(num), Int::from_i64(den))
}

fn dot(a: &[Int], b: &[Int]) -> Int {
    a.iter()
        .zip(b)
        .fold(Int::ZERO, |s, (x, y)| s.add(&x.mul(y)))
}

/// Independent fraction-free Gram–Schmidt (Bareiss on the Gram matrix):
/// returns `d[0..=n]` (`d[i] = ∏_{j<i} ‖b*_j‖²`) and `λ[i][j] = d[j+1]·μ_{i,j}`,
/// or `None` for dependent rows.
fn bareiss(b: &[Vec<Int>]) -> Option<(Vec<Int>, Vec<Vec<Int>>)> {
    let n = b.len();
    let mut c: Vec<Vec<Int>> = (0..n)
        .map(|i| (0..n).map(|j| dot(&b[i], &b[j])).collect())
        .collect();
    let mut d = vec![Int::ONE; n + 1];
    let mut lam = vec![vec![Int::ZERO; n]; n];
    // Symmetric Bareiss elimination: before step k, c[i][k] (i > k) is λ_{i,k}
    // and c[k][k] is d_{k+1}.
    for k in 0..n {
        if c[k][k].is_zero() {
            return None;
        }
        d[k + 1] = c[k][k].clone();
        for i in k + 1..n {
            lam[i][k] = c[i][k].clone();
        }
        for i in k + 1..n {
            for j in k + 1..n {
                c[i][j] = c[k][k]
                    .mul(&c[i][j])
                    .sub(&c[i][k].mul(&c[k][j]))
                    .div_exact(&d[k]);
            }
        }
    }
    Some((d, lam))
}

/// Exact `(δ, η)`-reducedness with rational `δ`, `η`.
fn assert_reduced(b: &[Vec<Int>], delta: &Rational, eta: &Rational) {
    let (d, lam) = bareiss(b).expect("output must be independent");
    for i in 1..b.len() {
        for j in 0..i {
            // |μ_ij| = |λ_ij| / d_{j+1} ≤ η
            let mu = Rational::new(lam[i][j].abs(), d[j + 1].clone());
            assert!(mu <= *eta, "size reduction fails at ({i},{j}): |μ| = {mu}");
        }
        // δ·d_i² ≤ d_{i+1}·d_{i−1} + λ²
        let l = &lam[i][i - 1];
        let lhs = Rational::from_integer(d[i].mul(&d[i])).mul(delta);
        let rhs = Rational::from_integer(d[i + 1].mul(&d[i - 1]).add(&l.mul(l)));
        assert!(lhs <= rhs, "Lovász condition fails at k={i}");
    }
}

fn gram_det(b: &[Vec<Int>]) -> Int {
    bareiss(b).expect("independent").0[b.len()].clone()
}

/// Same lattice: equal Gram determinant and equal (canonical) row HNF.
fn assert_same_lattice(input: &[Vec<Int>], output: &[Vec<Int>]) {
    assert_eq!(input.len(), output.len());
    assert_eq!(
        gram_det(input),
        gram_det(output),
        "Gram determinant changed"
    );
    let m = |rows: &[Vec<Int>]| {
        Matrix::new(
            rows.len(),
            rows[0].len(),
            rows.iter().flatten().cloned().collect(),
        )
        .hermite_normal_form()
    };
    assert!(m(input) == m(output), "row lattices differ");
}

/// Knapsack membership: `v ∈ L([I | a])` iff `v_n = Σ v_i·a_i`.
fn assert_same_knapsack_lattice(input: &[Vec<Int>], output: &[Vec<Int>]) {
    let n = input.len();
    assert_eq!(
        gram_det(input),
        gram_det(output),
        "Gram determinant changed"
    );
    for v in output {
        let s = (0..n).fold(Int::ZERO, |s, i| s.add(&v[i].mul(&input[i][n])));
        assert_eq!(s, v[n], "output vector not in the lattice");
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

/// Rows `w + e_i·s_i`: all nearly parallel to one huge vector `w`.
fn near_dependent(rng: &mut Rng, n: usize, bits: u32) -> Vec<Vec<Int>> {
    let w: Vec<Int> = (0..n).map(|_| rng.big(bits)).collect();
    (0..n)
        .map(|i| {
            let mut row = w.clone();
            row[i] = row[i].add(&Int::from_u64(1 + rng.next() % 3));
            row
        })
        .collect()
}

// Requested (0.99, 0.51); checked exactly against slightly looser constants.
fn relaxed() -> (Rational, Rational) {
    (q(98, 100), q(52, 100))
}

#[test]
fn knapsack_bases() {
    let (delta, eta) = relaxed();
    let mut rng = Rng(1);
    for &(n, bits) in &[
        (10usize, 2000u32),
        (20, 500),
        (30, 200),
        (40, 100),
        (60, 30),
    ] {
        let b = knapsack(&mut rng, n, bits);
        let out = lll_reduce_fp(&b);
        assert_reduced(&out, &delta, &eta);
        assert_same_knapsack_lattice(&b, &out);
    }
}

#[test]
fn random_square_bases() {
    let (delta, eta) = relaxed();
    let mut rng = Rng(2);
    for &(n, bits) in &[(2usize, 8u32), (5, 20), (12, 64), (20, 40), (30, 10)] {
        let b = square(&mut rng, n, bits);
        if bareiss(&b).is_none() {
            continue;
        }
        let out = lll_reduce_fp(&b);
        assert_reduced(&out, &delta, &eta);
        assert_same_lattice(&b, &out);
    }
}

#[test]
fn near_dependent_bases() {
    let (delta, eta) = relaxed();
    let mut rng = Rng(3);
    for &(n, bits) in &[(4usize, 1200u32), (8, 300), (12, 100)] {
        let b = near_dependent(&mut rng, n, bits);
        let out = lll_reduce_fp(&b);
        assert_reduced(&out, &delta, &eta);
        assert_same_lattice(&b, &out);
    }
}

/// The nonzero rows of the (canonical) row HNF: equal iff same row lattice.
fn hnf_rows(rows: &[Vec<Int>], dim: usize) -> Vec<Vec<Int>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let h = Matrix::new(rows.len(), dim, rows.iter().flatten().cloned().collect())
        .hermite_normal_form();
    (0..h.rows())
        .map(|i| (0..dim).map(|j| h.get(i, j).clone()).collect::<Vec<Int>>())
        .filter(|r| r.iter().any(|x| !x.is_zero()))
        .collect()
}

fn mat_mul(a: &[Vec<Int>], b: &[Vec<Int>], cols: usize) -> Vec<Vec<Int>> {
    a.iter()
        .map(|row| {
            let mut out = vec![Int::ZERO; cols];
            for (x, br) in row.iter().zip(b) {
                for (o, y) in out.iter_mut().zip(br) {
                    *o = o.add(&x.mul(y));
                }
            }
            out
        })
        .collect()
}

/// `u` is unimodular and `u·b = [0; out]`.
fn assert_transform(b: &[Vec<Int>], out: &[Vec<Int>], u: &[Vec<Int>], dim: usize) {
    let m = b.len();
    assert_eq!(u.len(), m);
    if m > 0 {
        let det = Matrix::new(m, m, u.iter().flatten().cloned().collect()).determinant();
        assert_eq!(det.abs(), Int::ONE, "transform is not unimodular");
    }
    let ub = mat_mul(u, b, dim);
    let r = out.len();
    assert!(
        ub[..m - r].iter().flatten().all(Int::is_zero),
        "leading rows of u must be relations"
    );
    assert_eq!(&ub[m - r..], out, "u·basis must equal the reduced basis");
}

#[test]
fn dependent_input_gives_lattice_basis() {
    let (delta, eta) = relaxed();
    let iv = |v: &[i64]| -> Vec<Int> { v.iter().map(|&x| Int::from_i64(x)).collect() };
    for (b, rank) in [
        (vec![iv(&[2, 4, 6]), iv(&[1, 2, 3]), iv(&[0, 1, 1])], 2),
        (vec![iv(&[1, 0, 0]), iv(&[0, 0, 0]), iv(&[0, 1, 1])], 2),
        (vec![iv(&[3, 1]), iv(&[1, 7]), iv(&[5, 5])], 2),
        (vec![iv(&[6]), iv(&[10]), iv(&[15])], 1),
        (vec![iv(&[0, 0]), iv(&[0, 0])], 0),
    ] {
        let dim = b[0].len();
        let out = lll_reduce_fp(&b);
        assert_eq!(out.len(), rank);
        if rank > 0 {
            assert_reduced(&out, &delta, &eta);
        }
        assert_eq!(hnf_rows(&out, dim), hnf_rows(&b, dim), "lattice changed");
        let (out2, u) = lll_reduce_fp_transform(&b);
        assert_eq!(out2, out);
        assert_transform(&b, &out, &u, dim);
    }
    // Random generating sets: rank-r sublattices given by many combinations.
    let mut rng = Rng(7);
    for &(rank, dim, m, bits) in &[
        (3usize, 6usize, 9usize, 40u32),
        (6, 6, 12, 80),
        (10, 14, 16, 60),
    ] {
        let gens: Vec<Vec<Int>> = (0..rank)
            .map(|_| (0..dim).map(|_| rng.big(bits)).collect())
            .collect();
        let coeffs: Vec<Vec<Int>> = (0..m)
            .map(|_| (0..rank).map(|_| rng.big(4)).collect())
            .collect();
        let b = mat_mul(&coeffs, &gens, dim);
        let out = lll_reduce_fp(&b);
        assert!(out.len() <= rank);
        assert_reduced(&out, &delta, &eta);
        assert_eq!(hnf_rows(&out, dim), hnf_rows(&b, dim), "lattice changed");
        let (out2, u) = lll_reduce_fp_transform(&b);
        assert_eq!(out2, out);
        assert_transform(&b, &out, &u, dim);
    }
}

#[test]
fn transform_on_independent_bases() {
    let (delta, eta) = relaxed();
    let mut rng = Rng(8);
    for &(n, bits) in &[(8usize, 400u32), (20, 120), (30, 40)] {
        let b = knapsack(&mut rng, n, bits);
        let (out, u) = lll_reduce_fp_transform(&b);
        assert_eq!(out, lll_reduce_fp(&b));
        assert_eq!(out.len(), n);
        assert_reduced(&out, &delta, &eta);
        assert_transform(&b, &out, &u, n + 1);
    }
    for &(n, bits) in &[(6usize, 30u32), (12, 64)] {
        let b = near_dependent(&mut rng, n, bits);
        let (out, u) = lll_reduce_fp_transform_with(&b, 0.75, 0.5);
        assert_eq!(out, lll_reduce_fp_with(&b, 0.75, 0.5));
        assert_reduced(&out, &q(3, 4), &q(1, 2));
        assert_transform(&b, &out, &u, n);
    }
}

#[test]
fn custom_parameters() {
    let mut rng = Rng(4);
    let b = knapsack(&mut rng, 16, 300);
    for (d, e, dq, eq) in [
        (0.75, 0.5, q(3, 4), q(1, 2)),
        (0.75, 0.6, q(74, 100), q(61, 100)),
        (0.999, 0.501, q(998, 1000), q(502, 1000)),
    ] {
        let out = lll_reduce_fp_with(&b, d, e);
        assert_reduced(&out, &dq, &eq);
        assert_same_knapsack_lattice(&b, &out);
    }
}

#[test]
fn short_vector_quality_matches_exact() {
    // Both reductions at δ = 0.99 should find first vectors of comparable size.
    let mut rng = Rng(5);
    let b = knapsack(&mut rng, 20, 120);
    let fp = lll_reduce_fp(&b);
    let ex = lll_reduce_delta(&b, &q(99, 100));
    let nf = dot(&fp[0], &fp[0]);
    let ne = dot(&ex[0], &ex[0]);
    // Within the LLL approximation factor of each other.
    assert!(nf.bit_len() <= ne.bit_len() + 20 && ne.bit_len() <= nf.bit_len() + 20);
}

#[test]
#[should_panic(expected = "delta")]
fn rejects_bad_delta() {
    lll_reduce_fp_with(&[vec![Int::ONE]], 1.0, 0.51);
}

#[test]
#[ignore = "heavy; run with --release -- --ignored"]
fn heavy_bases() {
    let (delta, eta) = relaxed();
    let mut rng = Rng(6);
    for &(n, bits) in &[(40usize, 2000u32), (60, 500), (80, 100)] {
        let b = knapsack(&mut rng, n, bits);
        let out = lll_reduce_fp(&b);
        assert_reduced(&out, &delta, &eta);
        assert_same_knapsack_lattice(&b, &out);
    }
    for &(n, bits) in &[(40usize, 200u32), (60, 30)] {
        let b = square(&mut rng, n, bits);
        let out = lll_reduce_fp(&b);
        assert_reduced(&out, &delta, &eta);
        assert_same_lattice(&b, &out);
    }
}
