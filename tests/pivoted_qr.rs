//! Column-pivoted, compact real Householder factorizations.
#![cfg(feature = "linalg")]

use puremp::{Error, Float, Int, Matrix, RoundingMode::Nearest, linalg::pivoted_qr};

type M = Matrix<Float>;
const P: u64 = 128;
fn f(n: i64) -> Float {
    Float::from_int(&Int::from(n), P, Nearest)
}
fn two(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, P, Nearest)
}
fn matrix(m: usize, n: usize, values: &[i64]) -> M {
    M::new(m, n, values.iter().copied().map(f).collect())
}
fn close(x: &Float, y: &Float) {
    assert_eq!(x.precision(), P);
    assert!((x - y).abs() < two(-104), "{x} != {y}");
}

fn check(a: &M, expected_rank: usize) {
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    let factor = pivoted_qr(a, P).unwrap();
    assert_eq!(
        (factor.rows(), factor.cols(), factor.precision()),
        (m, n, P)
    );
    assert_eq!(factor.rank(), expected_rank);
    let order = factor.permutation();
    let mut sorted = order.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..n).collect::<Vec<_>>());
    let q = factor.q().unwrap();
    let r = factor.r();
    assert_eq!((q.rows(), q.cols(), r.rows(), r.cols()), (m, k, k, n));
    let gram = q.transpose().mul(&q);
    for i in 0..k {
        for j in 0..k {
            close(gram.get(i, j), &f(i64::from(i == j)));
        }
        for j in 0..i {
            assert!(r.get(i, j).is_zero());
        }
    }
    let product = q.mul(&r);
    for (j, &source) in order.iter().enumerate() {
        let column: Vec<_> = (0..m).map(|i| a.get(i, source).clone()).collect();
        let transformed = factor.apply_q_transpose(&column).unwrap();
        for i in 0..m {
            close(product.get(i, j), &column[i]);
            if i < k {
                close(&transformed[i], r.get(i, j));
            } else {
                close(&transformed[i], &f(0));
            }
        }
    }
    let b: Vec<_> = (0..m).map(|i| f((i + 2) as i64)).collect();
    let restored = factor
        .apply_q(&factor.apply_q_transpose(&b).unwrap())
        .unwrap();
    for (x, y) in restored.iter().zip(&b) {
        close(x, y);
    }
}

#[test]
fn rectangular_reconstruction_and_orthogonality() {
    for (a, rank) in [
        (matrix(1, 1, &[-3]), 1),
        (matrix(4, 3, &[1, 5, 2, 2, -1, 1, 3, 0, 2, -1, 6, 2]), 3),
        (matrix(4, 3, &[0, 5, 2, 0, -1, 1, 0, 0, 2, 0, 6, 2]), 2),
        (matrix(4, 3, &[1, 5, 2, 2, -1, 4, 3, 0, 6, -1, 6, -2]), 2),
        (matrix(3, 3, &[1, 2, 3, 2, 4, 6, 3, 6, 9]), 1),
        (M::filled(f(0), 5, 3), 0),
    ] {
        check(&a, rank);
        check(&a.transpose(), rank);
    }
}

#[test]
fn norm_refresh_after_cancellation_and_relative_cutoffs() {
    // Both small squares vanish when added to 36 and 25 at working
    // precision. The two trailing norms need to be measured afresh.
    let mut a = matrix(3, 3, &[8, 6, 5, 0, 0, 0, 0, 0, 0]);
    a.set(1, 1, two(-100));
    a.set(2, 2, two(-99));
    let factor = pivoted_qr(&a, P).unwrap();
    assert_eq!(factor.permutation(), &[0, 2, 1]);
    assert_eq!(factor.rank(), 3);
    assert_eq!(factor.rank_with_rcond(&two(-102)).unwrap(), 1);
    assert_eq!(factor.rank_with_rcond(&two(-103)).unwrap(), 2);
    assert_eq!(factor.rank_with_rcond(&two(-104)).unwrap(), 3);
    assert_eq!(factor.rank_with_rcond(&f(1)).unwrap(), 0);
    let mut d = M::filled(f(0), 3, 3);
    d.set(0, 0, two(-5000));
    d.set(1, 1, two(5000));
    d.set(2, 2, f(1));
    let factor = pivoted_qr(&d, P).unwrap();
    assert_eq!(factor.permutation(), &[1, 2, 0]);
    assert_eq!(factor.rank(), 1);
    assert_eq!(factor.rank_with_rcond(&f(0)).unwrap(), 3);
    assert_eq!(factor.r().get(2, 2).abs(), two(-5000));
}

#[test]
fn empty_and_invalid_factorizations() {
    for (m, n) in [(0, 0), (0, 3), (4, 0), (usize::MAX, 0)] {
        let factor = pivoted_qr(&M::new(m, n, vec![]), P).unwrap();
        assert_eq!(factor.rank(), 0);
        assert_eq!(factor.permutation(), (0..n).collect::<Vec<_>>());
        assert_eq!(factor.q().unwrap(), M::new(m, 0, vec![]));
        assert_eq!(factor.r(), M::new(0, n, vec![]));
    }
    assert_eq!(
        pivoted_qr(&M::new(0, usize::MAX, vec![]), P),
        Err(Error::ResourceLimit)
    );
    let a = matrix(2, 1, &[1, 2]);
    assert_eq!(pivoted_qr(&a, 0), Err(Error::Domain));
    assert_eq!(pivoted_qr(&a, 1 << 30), Err(Error::ResourceLimit));
    assert_eq!(pivoted_qr(&a, u64::MAX), Err(Error::Overflow));
    let factor = pivoted_qr(&a, P).unwrap();
    assert_eq!(factor.apply_q(&[f(1)]), Err(Error::Domain));
    for (x, err) in [
        (Float::nan(P), Error::Domain),
        (Float::infinity(P), Error::Domain),
        (two(1 << 59), Error::Overflow),
    ] {
        assert_eq!(pivoted_qr(&M::new(1, 1, vec![x.clone()]), P), Err(err));
        assert_eq!(factor.apply_q_transpose(&[f(1), x]), Err(err));
    }
    for bad in [f(-1), f(2), Float::nan(P)] {
        assert_eq!(factor.rank_with_rcond(&bad), Err(Error::Domain));
    }
    assert_eq!(
        factor.rank_with_rcond(&two(-(1 << 59))),
        Err(Error::Overflow)
    );
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_pivot_selection_and_factors_are_identical() {
    use puremp::linalg::pivoted_qr_parallel;
    for (m, n) in [(0, 3), (20, 0), (61, 29), (42, 57)] {
        let a = M::new(
            m,
            n,
            (0..m * n)
                .map(|k| f(((k * 17 + k / n * 11) % 101) as i64 - 50))
                .collect(),
        );
        let serial = pivoted_qr(&a, P).unwrap();
        for threads in [1, 3] {
            let parallel =
                puremp::parallel::with_threads(threads, || pivoted_qr_parallel(&a, P)).unwrap();
            assert_eq!(serial, parallel);
        }
    }
}

#[test]
fn line_fit_and_residual_norm() {
    use puremp::linalg::qr_least_squares;
    let a = matrix(4, 2, &[1, 0, 1, 1, 1, 2, 1, 3]);
    let b = [2, 3, 3, 5].map(f);
    let factors = pivoted_qr(&a, P).unwrap();
    assert_eq!(factors.permutation(), [1, 0]);
    let (x, norm) = factors.solve_with_residual_norm(&b).unwrap();
    assert_eq!(x, qr_least_squares(&a, &b, P).unwrap());
    assert_eq!(x, factors.solve(&b).unwrap());
    close(&x[0], &(f(19) / f(10)));
    close(&x[1], &(f(9) / f(10)));
    close(&norm, &(f(7) / f(10)).sqrt(P, Nearest));
}

#[test]
fn batched_solutions_match_svd_and_normal_residuals() {
    use puremp::linalg::least_squares;
    let (m, n, s) = (17, 4, 5);
    let a = M::new(
        m,
        n,
        (0..m * n)
            .map(|k| f(((k * 13 + (k / n).pow(2)) % 23) as i64 - 11))
            .collect(),
    );
    let rhs = M::new(
        m,
        s,
        (0..m * s)
            .map(|k| f(((k * 17 + k / s) % 31) as i64 - 15))
            .collect(),
    );
    let factors = pivoted_qr(&a, P).unwrap();
    let solution = factors.solve_matrix(&rhs).unwrap();
    assert_eq!((solution.rows(), solution.cols()), (n, s));
    let residual = &a.mul(&solution) - &rhs;
    let projection = a.transpose().mul(&residual);
    for v in projection.as_slice() {
        close(v, &f(0));
    }
    for j in 0..s {
        let b: Vec<_> = (0..m).map(|i| rhs.get(i, j).clone()).collect();
        let reference = least_squares(&a, &b, P, 32).unwrap();
        let (x, norm) = factors.solve_with_residual_norm(&b).unwrap();
        let r: Vec<_> = (0..m).map(|i| residual.get(i, j).clone()).collect();
        close(&norm, &Float::checked_norm(&r, P, Nearest).unwrap());
        for i in 0..n {
            close(&x[i], &reference[i]);
            assert_eq!(&x[i], solution.get(i, j));
        }
    }
}

#[test]
fn cutoff_changes_and_minimum_norm_alternative() {
    use puremp::linalg::{least_squares, qr_least_squares};
    let mut a = matrix(2, 2, &[0, 0, 0, 1]);
    a.set(0, 0, two(-220));
    let b = [two(-219), f(3)];
    let rhs = M::new(2, 1, b.to_vec());
    let factor = pivoted_qr(&a, P).unwrap();
    assert_eq!(factor.rank(), 1);
    assert_eq!(factor.solve(&b), Err(Error::Domain));
    assert_eq!(factor.solve_matrix(&rhs), Err(Error::Domain));
    assert_eq!(factor.solve_with_rcond(&b, &f(0)).unwrap(), [f(2), f(3)]);
    assert_eq!(
        factor.solve_matrix_with_rcond(&rhs, &f(0)).unwrap(),
        matrix(2, 1, &[2, 3])
    );
    for a in [matrix(1, 2, &[1, 1]), matrix(3, 2, &[1, 1, 1, 1, 1, 1])] {
        let b = vec![f(6); a.rows()];
        assert_eq!(qr_least_squares(&a, &b, P), Err(Error::Domain));
        assert_eq!(least_squares(&a, &b, P, 32).unwrap(), [f(3), f(3)]);
    }
}

#[test]
fn empty_and_malformed_right_hand_sides() {
    use puremp::linalg::qr_least_squares;
    let a = M::new(2, 0, vec![]);
    let factor = pivoted_qr(&a, P).unwrap();
    assert_eq!(
        factor.solve_with_residual_norm(&[f(3), f(4)]).unwrap(),
        (vec![], f(5))
    );
    assert_eq!(
        factor.solve_matrix(&matrix(2, 2, &[1, 2, 3, 4])).unwrap(),
        M::new(0, 2, vec![])
    );
    let empty = M::new(0, 0, vec![]);
    assert_eq!(qr_least_squares(&empty, &[], P), Ok(vec![]));
    let a = matrix(3, 1, &[1, 2, 3]);
    let factor = pivoted_qr(&a, P).unwrap();
    assert_eq!(
        factor.solve_matrix(&M::new(3, 0, vec![])).unwrap(),
        M::new(1, 0, vec![])
    );
    assert_eq!(
        factor.solve_matrix(&M::new(2, 0, vec![])),
        Err(Error::Domain)
    );
    assert_eq!(factor.solve(&[f(1)]), Err(Error::Domain));
    assert_eq!(qr_least_squares(&a, &[f(1)], P), Err(Error::Domain));
    for (last, err) in [
        (Float::nan(P), Error::Domain),
        (Float::infinity(P), Error::Domain),
        (two(-(1 << 59)), Error::Overflow),
    ] {
        let b = [f(1), f(2), last];
        assert_eq!(factor.solve(&b), Err(err));
        assert_eq!(factor.solve_matrix(&M::new(3, 1, b.to_vec())), Err(err));
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_fits_match_serial_columns() {
    let (m, n, s) = (57, 17, 11);
    let a = M::new(
        m,
        n,
        (0..m * n)
            .map(|k| {
                let diag = if k / n == k % n { 127 } else { 0 };
                f(((k * 13 + (k / n).pow(2)) % 37) as i64 - 18 + diag)
            })
            .collect(),
    );
    let b = M::new(m, s, (0..m * s).map(|k| f((k % 13) as i64 - 6)).collect());
    let factor = pivoted_qr(&a, P).unwrap();
    let expected = factor.solve_matrix(&b).unwrap();
    for threads in [1, 3, 5] {
        let actual =
            puremp::parallel::with_threads(threads, || factor.solve_matrix_parallel(&b)).unwrap();
        assert_eq!(actual, expected);
    }
}
