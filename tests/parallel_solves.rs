//! Parallel sparse products and dense and sparse triangular solves.
#![cfg(all(
    feature = "parallel",
    feature = "float",
    any(feature = "sparse", feature = "linalg")
))]
use puremp::{Error, Float, Matrix, RoundingMode::*, parallel::with_threads};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn shared_factors_match_each_solve() {
    let n = 32usize;
    let a = Matrix::new(
        n,
        n,
        (0..n * n)
            .map(|i| {
                f(match (i / n).abs_diff(i % n) {
                    0 => 4.,
                    1 => 1.,
                    _ => 0.,
                })
            })
            .collect(),
    );
    let rhs = Matrix::new(n, 12, (0..n * 12).map(|i| f((i % 31) as f64)).collect());
    macro_rules! check {
        ($factor:expr) => {{
            let factor = $factor.unwrap();
            let serial = factor.solve_matrix(&rhs, 71).unwrap();
            for threads in [1, 2, 4] {
                with_threads(threads, || {
                    let out = factor.solve_matrix_parallel(&rhs, 71).unwrap();
                    assert_eq!(out, serial);
                    assert!(out.as_slice().iter().all(|x| x.precision() == 71));
                    assert_eq!(
                        factor
                            .solve_matrix_parallel(&Matrix::new(n, 0, vec![]), 71)
                            .unwrap()
                            .cols(),
                        0
                    );
                    assert_eq!(
                        factor.solve_matrix_parallel(&Matrix::new(n + 1, 0, vec![]), 71),
                        Err(Error::Domain)
                    );
                    assert_eq!(factor.solve_matrix_parallel(&rhs, 0), Err(Error::Domain));
                });
            }
        }};
    }
    #[cfg(feature = "linalg")]
    {
        check!(puremp::lu(&a, 120));
        check!(puremp::cholesky(&a, 120));
    }
    #[cfg(feature = "sparse")]
    {
        let s = puremp::SparseMatrix::from_dense(&a);
        check!(puremp::sparse_lu(&s, 120));
        check!(puremp::sparse_cholesky(&s, 120));
    }
}
#[cfg(feature = "sparse")]
#[test]
fn parallel_products_preserve_implicit_zeros_and_round_once() {
    use puremp::SparseMatrix as S;
    let data = (0..600)
        .flat_map(|i| {
            [
                (3 * i, 0, f(1e100)),
                (3 * i, 1, f(1.25)),
                (3 * i, 2, f(-1e100)),
            ]
        })
        .collect::<Vec<_>>();
    let a = S::new(1800, 3, data.clone());
    let huge = S::new(usize::MAX, 3, data);
    let b = S::new(3, usize::MAX, (0..3).map(|i| (i, usize::MAX - 1, f(1.25))));
    with_threads(4, || {
        for mode in [
            Nearest,
            TowardPositive,
            TowardNegative,
            TowardZero,
            AwayFromZero,
        ] {
            let rhs = [f(1.25), f(1.25), f(1.25)];
            let out = a.checked_mul_vec_parallel(&rhs, 3, mode).unwrap();
            assert_eq!(out, a.checked_mul_vec(&rhs, 3, mode).unwrap());
            assert!(out[1799].is_zero() && !out[1799].is_sign_negative());
            assert_eq!(
                huge.checked_mul_parallel(&b, 3, mode),
                huge.checked_mul(&b, 3, mode)
            );
        }
        assert_eq!(
            a.checked_mul_vec_parallel(&[], 10, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(a.checked_mul_parallel(&a, 10, Nearest), Err(Error::Domain));
        assert_eq!(
            huge.checked_mul_vec_parallel(&[f(1.), f(2.), f(3.)], 3, Nearest),
            Err(Error::ResourceLimit)
        );
    });
}

#[cfg(feature = "sparse")]
#[test]
fn mixed_column_ranges_reuse_slots_without_carrying_terms() {
    use puremp::SparseMatrix as S;
    let far = usize::MAX - 1;
    let rows = 83;
    let cols = 102;
    let mut a = S::zeros(rows, cols);
    let mut b = S::zeros(cols, usize::MAX);
    for k in 0..cols {
        b.set(k, far, f(if k % 2 == 0 { 3. } else { -3. }));
        b.set(k, if k < 2 { 3 } else { 1 }, f((k % 17 + 1) as f64));
        b.set(k, 16384, f((k % 11 + 1) as f64));
    }
    for i in 0..rows {
        for k in if i % 3 == 0 { 0..cols } else { i..i + 2 } {
            a.set(i, k, f((i % 37 + 1) as f64));
        }
    }
    let mut expected = S::zeros(rows, usize::MAX);
    for i in 0..rows {
        let x: Vec<_> = a.row(i).map(|(_, x)| x.clone()).collect();
        for j in [1, 3, 16384, far] {
            let y: Vec<_> = a
                .row(i)
                .map(|(k, _)| b.get(k, j).cloned().unwrap_or_else(|| f(0.)))
                .collect();
            expected.set(i, j, Float::dot(&x, &y, 9, TowardPositive));
        }
    }
    assert_eq!(a.checked_mul(&b, 9, TowardPositive).unwrap(), expected);
    with_threads(4, || {
        assert_eq!(
            a.checked_mul_parallel(&b, 9, TowardPositive).unwrap(),
            expected
        )
    });
}
