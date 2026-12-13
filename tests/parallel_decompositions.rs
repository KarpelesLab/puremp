//! Cross-check arithmetic order, pivot failures, and reconstruction.
#![cfg(feature = "linalg")]

use puremp::{Error, Float, Matrix, RoundingMode::Nearest, linalg::*};

fn f(x: i32) -> Float {
    Float::from_f64(f64::from(x), 96, Nearest)
}

#[test]
fn guarded_inverse_handles_swaps_singularities_and_empty_matrices() {
    let a = Matrix::new(3, 3, [0, 1, 5, 1, 2, 4, 3, 7, 4].map(f).to_vec());
    let inv = inverse(&a, 112).unwrap();
    assert!(inv.as_slice().iter().all(|x| x.precision() == 112));
    let id = a.checked_mul(&inv, 112, Nearest).unwrap();
    for (i, x) in id.as_slice().iter().enumerate() {
        assert!((x - &f(i32::from(i % 4 == 0))).abs() < f(1).ldexp(-105));
    }
    let empty = Matrix::new(0, 0, vec![]);
    assert_eq!(inverse(&empty, 53), Ok(empty));
    assert_eq!(inverse(&a, 0), Err(Error::Domain));
    let singular = Matrix::new(2, 2, [3, 6, 1, 2].map(f).to_vec());
    assert_eq!(inverse(&singular, 53), Err(Error::Domain));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_direct_factors_and_inverses() {
    // A positive definite matrix and a row permutation that forces pivots.
    let n = 69;
    let entry = |i: usize, j: usize| {
        if i == j {
            f(4096)
        } else {
            f(((i + j * 2).max(j + i * 2) % 17) as i32 - 8)
        }
    };
    let a = Matrix::new(n, n, (0..n * n).map(|k| entry(k / n, k % n)).collect());
    let b = Matrix::new(
        n,
        n,
        (0..n * n).map(|k| entry((k / n + 9) % n, k % n)).collect(),
    );
    let c = cholesky(&a, 79).unwrap();
    let factors = lu(&b, 79).unwrap();
    let inv = inverse(&b, 79).unwrap();
    for t in [1, 3] {
        puremp::parallel::with_threads(t, || {
            assert_eq!(cholesky_parallel(&a, 79).unwrap(), c);
            assert_eq!(lu_parallel(&b, 79).unwrap(), factors);
            assert_eq!(inverse_parallel(&b, 79).unwrap(), inv);
        });
    }
    for a in [
        Matrix::new(0, 0, vec![]),
        Matrix::new(2, 2, [3, 6, 1, 2].map(f).to_vec()),
        Matrix::filled(Float::nan(96), 3, 3),
        Matrix::filled(f(1), 2, 3),
    ] {
        assert_eq!(lu_parallel(&a, 79), lu(&a, 79));
        assert_eq!(cholesky_parallel(&a, 79), cholesky(&a, 79));
        assert_eq!(inverse_parallel(&a, 79), inverse(&a, 79));
    }
}

#[cfg(feature = "parallel")]
#[test]
fn rectangular_qr_preserves_every_reflection() {
    for (m, n) in [(0, 0), (0, 7), (11, 0), (48, 51), (53, 41)] {
        let a = Matrix::new(
            m,
            n,
            (0..m * n)
                .map(|i| {
                    if i % n == 2 {
                        Float::neg_zero(97)
                    } else {
                        f(((i * 13 + i / n) % 71) as i32 - 35)
                    }
                })
                .collect(),
        );
        let serial = qr(&a, 89).unwrap();
        for workers in [1, 3, 8] {
            let parallel = puremp::parallel::with_threads(workers, || qr_parallel(&a, 89)).unwrap();
            assert_eq!(parallel, serial);
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn jacobi_rotations_preserve_sweep_order_and_limits() {
    let n = 19usize;
    let a = Matrix::new(
        n,
        n,
        (0..n * n)
            .map(|i| {
                let (r, c) = (i / n, i % n);
                f(if r == c {
                    191
                } else {
                    ((r + c + r * c) % 13) as i32 - 6
                })
            })
            .collect(),
    );
    for sweeps in [0, 32] {
        let eig = symmetric_eigen(&a, 79, sweeps);
        let singular = svd(&a, 79, sweeps);
        assert_eq!(eig.is_ok(), sweeps != 0);
        assert_eq!(singular.is_ok(), sweeps != 0);
        for threads in [1, 3] {
            puremp::parallel::with_threads(threads, || {
                assert_eq!(symmetric_eigen_parallel(&a, 79, sweeps), eig);
                assert_eq!(svd_parallel(&a, 79, sweeps), singular);
            });
        }
    }
    let empty = Matrix::new(0, 0, vec![]);
    assert_eq!(
        symmetric_eigen_parallel(&empty, 53, 0),
        symmetric_eigen(&empty, 53, 0)
    );
    assert_eq!(svd_parallel(&empty, 53, 0), svd(&empty, 53, 0));
}

#[cfg(all(feature = "complex", feature = "parallel"))]
#[test]
fn real_schur_block_order_and_residual_errors() {
    let n = 12;
    let mut a = Matrix::filled(f(0), n, n);
    for i in (0..n).step_by(2) {
        a.set(i, i + 1, f(-(i as i32 + 1)));
        a.set(i + 1, i, f(i as i32 + 1));
    }
    let serial = eigen(&a, 79, 0).unwrap();
    assert_eq!(eigen_parallel(&a, 79, 0).unwrap(), serial);
    let defective = Matrix::new(2, 2, [1, 1, 0, 1].map(f).to_vec());
    assert_eq!(eigen_parallel(&defective, 53, 0), Err(Error::NoConvergence));
}

#[cfg(feature = "parallel-pool")]
#[test]
fn pooled_uneven_trailing_blocks() {
    let n = 41usize;
    let a = Matrix::new(
        n,
        n,
        (0..n * n)
            .map(|i| {
                let (r, c) = (i / n, i % n);
                f(if r == c {
                    317
                } else {
                    ((r + c + r * c) % 11) as i32 - 5
                })
            })
            .collect(),
    );
    let pool = puremp::parallel::ThreadPool::new(5).unwrap();
    pool.install(|| {
        assert_eq!(lu_parallel(&a, 81).unwrap(), lu(&a, 81).unwrap());
        assert_eq!(
            cholesky_parallel(&a, 81).unwrap(),
            cholesky(&a, 81).unwrap()
        );
        assert_eq!(qr_parallel(&a, 81).unwrap(), qr(&a, 81).unwrap());
    });
}
