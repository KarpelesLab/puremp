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
