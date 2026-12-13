//! Deterministic floating-point lattice reduction with changing budgets.
#![cfg(all(feature = "lattice", feature = "parallel"))]

use puremp::lattice::{
    lll_reduce_fp, lll_reduce_fp_parallel, lll_reduce_fp_transform,
    lll_reduce_fp_transform_parallel, lll_reduce_fp_transform_with,
    lll_reduce_fp_transform_with_parallel, lll_reduce_fp_with, lll_reduce_fp_with_parallel,
};
use puremp::{Int, Nat, SeedRng, parallel};

fn dense(n: usize, columns: usize, bits: u64) -> Vec<Vec<Int>> {
    let mut rng = SeedRng::new(1001 + bits);
    (0..n)
        .map(|i| {
            (0..columns)
                .map(|j| {
                    let x = Int::from(Nat::random_bits(bits, &mut rng));
                    if (i + j) % 3 == 1 { -x } else { x }
                })
                .collect()
        })
        .collect()
}

fn verify(basis: &[Vec<Int>], delta: f64, eta: f64) {
    let expected = lll_reduce_fp_transform_with(basis, delta, eta);
    let check = || {
        let (out, transform) = lll_reduce_fp_transform_with_parallel(basis, delta, eta);
        assert_eq!(out, expected.0);
        assert_eq!(transform, expected.1);
        assert_eq!(out, lll_reduce_fp_with_parallel(basis, delta, eta));
        // Relations precede the independent rows in the transformed basis.
        for (i, row) in transform.iter().enumerate() {
            let mut product = vec![Int::ZERO; basis[0].len()];
            for (x, v) in row.iter().zip(basis) {
                for (dest, y) in product.iter_mut().zip(v) {
                    dest.addmul(x, y);
                }
            }
            if let Some(j) = i.checked_sub(basis.len() - out.len()) {
                assert_eq!(product, out[j]);
            } else {
                assert!(product.iter().all(Int::is_zero));
            }
        }
    };
    assert_eq!(expected.0, lll_reduce_fp_with(basis, delta, eta));
    for threads in [1, 3] {
        parallel::with_threads(threads, check);
    }
    #[cfg(feature = "parallel-pool")]
    parallel::ThreadPool::new(4).unwrap().install(check);
}

#[test]
fn dependent_and_exact_finish() {
    let mut b = dense(5, 6, 30);
    b.push(b[1].clone());
    b.push(vec![Int::ZERO; 6]);
    verify(&b, 0.75, 0.5);
    verify(&[vec![], vec![]], 0.99, 0.51);
    verify(&[], 0.99, 0.51);
    let prime = Int::ONE.mul_2k(61).sub_u64(1);
    verify(
        &[vec![prime, Int::ZERO], vec![Int::ZERO, Int::ONE]],
        0.99,
        0.51,
    );
}

#[test]
fn wide_and_extended_exponent_rows() {
    verify(&dense(12, 20, 512), 0.95, 0.54);
    // Rectangular input gives each independent dot product substantial work.
    let b = dense(18, 256, 640);
    let expected = lll_reduce_fp_transform(&b);
    let check = || assert_eq!(lll_reduce_fp_transform_parallel(&b), expected);
    parallel::with_threads(3, check);
    #[cfg(feature = "parallel-pool")]
    parallel::ThreadPool::new(4).unwrap().install(check);
}

#[test]
fn independent_batches_and_nested_calls() {
    let batch = [dense(7, 8, 24), dense(9, 9, 128), dense(4, 5, 768), vec![]];
    let serial: Vec<_> = batch.iter().map(|b| lll_reduce_fp(b)).collect();
    let check = || {
        assert_eq!(parallel::map(&batch, |b| lll_reduce_fp_parallel(b)), serial);
        assert_eq!(parallel::map(&batch, |b| lll_reduce_fp(b)), serial);
    };
    parallel::with_threads(3, check);
    #[cfg(feature = "parallel-pool")]
    parallel::ThreadPool::new(3).unwrap().install(check);
}

#[test]
#[should_panic(expected = "same dimension")]
fn validates_rows_before_starting() {
    lll_reduce_fp_parallel(&[vec![Int::ONE], vec![]]);
}

#[test]
#[should_panic(expected = "eta must lie")]
fn validates_parameters_on_empty_input() {
    lll_reduce_fp_transform_with_parallel(&[], 0.99, f64::NAN);
}
