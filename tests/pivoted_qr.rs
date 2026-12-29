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
