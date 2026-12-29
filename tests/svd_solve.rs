//! Filtered solves using previously computed thin singular vectors.
#![cfg(feature = "linalg")]

use puremp::{
    Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    linalg::{
        cholesky, condition_number_with_rcond, least_squares, least_squares_matrix,
        least_squares_with_rcond, pseudoinverse, ridge_least_squares, ridge_least_squares_matrix,
        svd,
    },
};

type M = Matrix<Float>;
const W: u64 = 192;
const P: u64 = 112;

fn f(x: i64) -> Float {
    Float::from_int(&Int::from(x), W, Nearest)
}
fn power(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, W, Nearest)
}
fn matrix<const N: usize>(m: usize, n: usize, v: [i64; N]) -> M {
    M::new(m, n, v.map(f).to_vec())
}
fn close(a: &M, b: &M) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    let tol = power(-102);
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert_eq!(x.precision(), P);
        assert!((x - y).abs() < tol, "{x} vs {y}");
    }
}

#[test]
fn reuse_for_tall_wide_and_deficient_systems() {
    for a in [
        matrix(4, 2, [1, 0, 1, 1, 1, 2, 1, 3]),
        matrix(2, 3, [1, 0, 1, 0, 1, 1]),
        matrix(3, 3, [1, 2, 3, 4, 2, 6, 2, 3, 5]),
        matrix(3, 2, [1, -2, 2, -4, 3, -6]),
        M::filled(f(0), 2, 3),
    ] {
        let (m, n) = (a.rows(), a.cols());
        let rhs = M::new(
            m,
            3,
            (0..m * 3).map(|i| f((i * 17 % 19) as i64 - 7)).collect(),
        );
        let factors = svd(&a, W, 32).unwrap();
        let pinv = factors.pseudoinverse(P).unwrap();
        close(&pinv, &pseudoinverse(&a, P, 32).unwrap());
        let fit = factors.solve_matrix(&rhs, P).unwrap();
        close(&fit, &pinv.mul(&rhs));
        let lambda = f(3);
        let ridge = factors.solve_matrix_ridge(&rhs, P, &lambda).unwrap();
        let batch = least_squares_matrix(&a, &rhs, P, 32).unwrap();
        let regularized_batch = ridge_least_squares_matrix(&a, &rhs, P, 32, &lambda).unwrap();
        assert_eq!(
            batch,
            ridge_least_squares_matrix(&a, &rhs, P, 32, &f(0)).unwrap()
        );
        // Independent high-precision normal equations for positive λ.
        let at = a.transpose();
        let system = at
            .mul(&a)
            .add(&M::identity_like(&lambda, n).scalar_mul(&f(9)));
        let expected = cholesky(&system, W)
            .unwrap()
            .solve_matrix(&at.mul(&rhs), W)
            .unwrap();
        close(&ridge, &expected);
        for j in 0..3 {
            let b: Vec<_> = (0..m).map(|i| rhs.get(i, j).clone()).collect();
            let x = factors.solve(&b, P).unwrap();
            let y = factors.solve_ridge(&b, P, &lambda).unwrap();
            assert_eq!(x, factors.solve_ridge(&b, P, &f(0)).unwrap());
            let single = least_squares(&a, &b, P, 32).unwrap();
            assert_eq!(
                single,
                ridge_least_squares(&a, &b, P, 32, &Float::neg_zero(W)).unwrap()
            );
            let regularized = ridge_least_squares(&a, &b, P, 32, &lambda).unwrap();
            for i in 0..n {
                assert_eq!(&single[i], batch.get(i, j));
                assert_eq!(&regularized[i], regularized_batch.get(i, j));
                // One-shot fits use fewer bits in their factors. At a
                // true zero this can leave different tiny residuals.
                assert!((&x[i] - &single[i]).abs() < power(-102));
                assert!((&y[i] - &regularized[i]).abs() < power(-102));
                assert_eq!(&x[i], fit.get(i, j));
                assert_eq!(&y[i], ridge.get(i, j));
            }
        }
    }
}

#[test]
fn cutoff_compares_stored_values_to_the_exact_product() {
    let a = matrix(2, 2, [4, 0, 0, -1]);
    let s = svd(&a, 53, 0).unwrap();
    let mut b = [f(4), f(2)];
    let limit = power(-2);
    assert_eq!(s.rank(2).unwrap(), 1);
    assert_eq!(s.rank(3).unwrap(), 2);
    assert_eq!(s.rank_with_rcond(&limit).unwrap(), 1);
    assert_eq!(s.condition_number(P).unwrap(), f(4));
    assert!(
        s.condition_number_with_rcond(P, &limit)
            .unwrap()
            .is_infinite()
    );
    assert_eq!(s.solve_with_rcond(&b, P, &limit).unwrap(), [f(1), f(0)]);
    assert_eq!(
        s.pseudoinverse_with_rcond(P, &limit).unwrap(),
        M::new(2, 2, vec![limit.clone(), f(0), f(0), f(0)])
    );
    let rhs = matrix(2, 2, [4, 8, 2, 3]);
    assert_eq!(
        s.solve_matrix_with_rcond(&rhs, P, &limit).unwrap(),
        matrix(2, 2, [1, 2, 0, 0])
    );
    // Rounding the supplied cutoff at either 53 or 112+34 bits
    // before multiplication would discard the second singular value.
    let lower = &limit - power(-178);
    assert_eq!(s.rank_with_rcond(&lower).unwrap(), 2);
    assert_eq!(s.solve_with_rcond(&b, P, &lower).unwrap(), [f(1), f(-2)]);
    assert_eq!(condition_number_with_rcond(&a, P, 0, &lower).unwrap(), f(4));
    assert_eq!(
        least_squares_with_rcond(&a, &b, P, 0, &lower).unwrap(),
        [f(1), f(-2)]
    );
    b[1] = f(12);
    assert_eq!(s.solve_with_rcond(&b, P, &f(1)).unwrap(), [f(0), f(0)]);
    let mut mixed = s;
    mixed.singular_values[1] = Float::zero(u64::MAX);
    assert_eq!(mixed.rank_with_rcond(&limit).unwrap(), 1);
}

#[test]
fn ridge_does_not_truncate_small_singular_values() {
    let b = [power(50_000), power(-50_000)];
    let a = M::new(2, 2, vec![b[0].clone(), f(0), f(0), b[1].clone()]);
    let s = svd(&a, W, 0).unwrap();
    assert_eq!(s.rank(P).unwrap(), 1);
    assert_eq!(s.rank_with_rcond(&f(0)).unwrap(), 2);
    assert_eq!(s.solve(&b, P).unwrap(), [f(1), f(0)]);
    assert_eq!(s.solve_ridge(&b, P, &b[1]).unwrap(), [f(1), power(-1)]);
    assert_eq!(
        s.solve_ridge(&b, P, &b[0]).unwrap(),
        [power(-1), power(-200_000)]
    );
}

#[test]
fn projection_retains_nested_cancellation() {
    let a = M::filled(f(1), 5, 1);
    let b = [
        power(50_000),
        power(25_000),
        f(1),
        -power(50_000),
        -power(25_000),
    ];
    let s = svd(&a, W, 0).unwrap();
    let expected = [f(1).div(&f(5), P, Nearest)];
    assert_eq!(s.solve(&b, P).unwrap(), expected);
    assert_eq!(least_squares(&a, &b, P, 0).unwrap(), expected);
    assert_eq!(
        s.solve_ridge(&b, P, &f(2)).unwrap(),
        [f(1).div(&f(9), P, Nearest)]
    );
}

#[test]
fn empty_shapes_and_limits() {
    for (m, n) in [(0, 0), (0, 4), (5, 0)] {
        let s = svd(&M::new(m, n, vec![]), W, 0).unwrap();
        assert_eq!(s.rank(P).unwrap(), 0);
        assert_eq!(s.condition_number(P), Err(Error::Domain));
        assert_eq!(s.solve(&vec![f(2); m], P).unwrap(), vec![f(0); n]);
        for count in [0, 1, 4] {
            let rhs = M::filled(f(1), m, count);
            assert_eq!(s.solve_matrix(&rhs, P).unwrap(), M::filled(f(0), n, count));
            assert_eq!(
                s.solve_matrix_ridge(&rhs, P, &f(1)).unwrap(),
                M::filled(f(0), n, count)
            );
        }
        assert_eq!(s.pseudoinverse(P).unwrap(), M::new(n, m, vec![]));
    }
    let s = svd(&M::new(0, usize::MAX, vec![]), W, 0).unwrap();
    assert_eq!(s.solve(&[], P), Err(Error::ResourceLimit));
    assert_eq!(
        s.solve_matrix(&M::new(0, 2, vec![]), P),
        Err(Error::Overflow)
    );
    let s = svd(&M::new(usize::MAX, 0, vec![]), W, 0).unwrap();
    assert_eq!(
        s.solve_matrix(&M::new(usize::MAX, 0, vec![]), P).unwrap(),
        M::new(0, 0, vec![])
    );
}

#[test]
fn invalid_factors_parameters_and_data() {
    let a = matrix(2, 2, [1, 2, 3, 4]);
    let s = svd(&a, W, 16).unwrap();
    let rhs = [f(1), f(2)];
    let empty = M::new(3, 0, vec![]);
    assert_eq!(least_squares_matrix(&a, &empty, P, 32), Err(Error::Domain));
    assert_eq!(
        ridge_least_squares_matrix(&a, &empty, P, 32, &f(1)),
        Err(Error::Domain)
    );
    for bad in [Float::nan(W), Float::infinity(W), f(-1)] {
        assert_eq!(
            ridge_least_squares(&a, &rhs, P, 0, &bad),
            Err(Error::Domain)
        );
        assert_eq!(s.solve_ridge(&rhs, P, &bad), Err(Error::Domain));
        assert_eq!(
            s.solve_matrix_ridge(&M::new(2, 0, vec![]), P, &bad),
            Err(Error::Domain)
        );
        assert_eq!(s.rank_with_rcond(&bad), Err(Error::Domain));
        let mut t = s.clone();
        t.singular_values[1] = bad;
        assert_eq!(t.solve(&rhs, P), Err(Error::Domain));
    }
    assert_eq!(
        s.solve_ridge(&rhs, P, &power(1 << 59)),
        Err(Error::Overflow)
    );
    assert_eq!(s.solve(&rhs, 0), Err(Error::Domain));
    assert_eq!(s.solve(&rhs, u64::MAX), Err(Error::Overflow));
    assert_eq!(s.pseudoinverse(1 << 30), Err(Error::ResourceLimit));
    assert_eq!(s.rank_with_rcond(&f(2)), Err(Error::Domain));
    assert_eq!(s.solve(&rhs[..1], P), Err(Error::Domain));
    assert_eq!(s.solve_matrix(&M::new(3, 0, vec![]), P), Err(Error::Domain));
    assert_eq!(s.solve(&[f(1), Float::nan(P)], P), Err(Error::Domain));
    assert_eq!(s.solve(&[f(1), power(1 << 59)], P), Err(Error::Overflow));
    assert_eq!(
        ridge_least_squares(&a, &rhs, P, 0, &f(1)),
        Err(Error::NoConvergence)
    );
    let mut t = s.clone();
    t.u.set(0, 1, Float::nan(W));
    assert_eq!(t.solve(&rhs, P), Err(Error::Domain));
    let mut t = s.clone();
    t.vt.set(0, 1, power(-(1 << 59)));
    assert_eq!(t.pseudoinverse(P), Err(Error::Overflow));
    let mut t = s.clone();
    t.singular_values.reverse();
    assert_eq!(t.rank(P), Err(Error::Domain));
    let mut t = s.clone();
    t.u = M::new(2, 0, vec![]);
    assert_eq!(t.solve(&rhs, P), Err(Error::Domain));
    let mut t = s;
    t.singular_values.clear();
    assert_eq!(t.condition_number(P), Err(Error::Domain));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_batches_are_identical() {
    use puremp::parallel;
    let a = M::new(
        77,
        8,
        (0..77 * 8).map(|k| f((k * 13 + k * k) % 89 - 44)).collect(),
    );
    let rhs = M::new(77, 96, (0..77 * 96).map(|k| f(k * 7 % 31)).collect());
    let s = svd(&a, W, 32).unwrap();
    let (cut, lambda) = (power(-2), f(3));
    let fit = s.solve_matrix(&rhs, P).unwrap();
    let truncated = s.solve_matrix_with_rcond(&rhs, P, &cut).unwrap();
    let ridge = s.solve_matrix_ridge(&rhs, P, &lambda).unwrap();
    let check = || {
        assert_eq!(s.solve_matrix_parallel(&rhs, P).unwrap(), fit);
        assert_eq!(
            s.solve_matrix_with_rcond_parallel(&rhs, P, &cut).unwrap(),
            truncated
        );
        assert_eq!(
            s.solve_matrix_ridge_parallel(&rhs, P, &lambda).unwrap(),
            ridge
        );
    };
    parallel::with_threads(3, check);
    #[cfg(feature = "parallel-pool")]
    parallel::ThreadPool::new(3).unwrap().install(check);
}
