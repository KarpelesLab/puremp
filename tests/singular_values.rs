//! Values-only sweeps, scaling and agreement with thin real SVD.
#![cfg(feature = "linalg")]

use puremp::{
    Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    linalg::{condition_number, condition_number_with_rcond, singular_values, svd},
};

const P: u64 = 113;

fn f(x: i64) -> Float {
    Float::from_int(&Int::from(x), P, Nearest)
}

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, P, Nearest)
}

fn sample(m: usize, n: usize) -> Matrix<Float> {
    Matrix::new(
        m,
        n,
        (0..m * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                f(
                    ((37 * i + 53 * j + 11 * i * j + 3 * i * i) % 127) as i64 - 63
                        + if i == j { 211 } else { 0 },
                )
            })
            .collect(),
    )
}

#[test]
fn same_as_thin_svd_including_zeros_and_repeats() {
    for a in [
        sample(9, 5),
        sample(6, 6),
        sample(5, 8),
        Matrix::new(3, 3, [3, 4, 0, 4, -3, 0, 0, 0, 0].map(f).to_vec()),
        Matrix::new(4, 3, [1, 2, 3, 2, 4, 6, 3, 6, 9, 4, 8, 12].map(f).to_vec()),
        Matrix::filled(f(0), 2, 7),
    ] {
        for p in [1, 53, P, 256] {
            let values = singular_values(&a, p, 32).unwrap();
            assert_eq!(values, svd(&a, p, 32).unwrap().singular_values);
            assert_eq!(values.len(), a.cols().min(a.rows()));
            assert!(values.windows(2).all(|s| s[0] >= s[1]));
            assert!(
                values
                    .iter()
                    .all(|s| s.precision() == p && !s.is_sign_negative())
            );
        }
    }
}

#[test]
fn cancellation_and_local_scaling() {
    // The first rotation cancels the large components exactly. The
    // remaining pair has a small, independent direction in row three.
    let big = pow2(70_000);
    let small = pow2(-70_000);
    let a = Matrix::new(
        3,
        2,
        vec![
            big.clone(),
            big.clone(),
            f(0),
            f(0),
            small.clone(),
            -small.clone(),
        ],
    );
    let root = f(2).sqrt(P, Nearest);
    for a in [&a, &a.transpose()] {
        assert_eq!(singular_values(a, P, 0), Err(Error::NoConvergence));
        assert_eq!(
            singular_values(a, P, 1).unwrap(),
            [&root * &big, &root * &small]
        );
        assert!(condition_number(a, P, 1).unwrap().is_infinite());
        assert_eq!(
            condition_number_with_rcond(a, P, 1, &f(0)).unwrap(),
            pow2(140_000)
        );
    }

    // Four identical nonzero rows after scaling, and one zero column.
    let a = Matrix::new(4, 4, (0..16).map(|k| &f((k % 4) as i64) * &small).collect());
    let s = singular_values(&a, P, 8).unwrap();
    assert_eq!(s[0], f(56).sqrt(P, Nearest) * small);
    assert!(s[1..].iter().all(Float::is_zero));
}

#[test]
fn invalid_data_and_empty_dimensions() {
    for (m, n) in [(0, 0), (0, usize::MAX), (usize::MAX, 0)] {
        let a = Matrix::new(m, n, vec![]);
        assert!(singular_values(&a, P, 0).unwrap().is_empty());
        assert_eq!(condition_number(&a, P, 0), Err(Error::Domain));
    }
    let a = sample(2, 2);
    assert_eq!(singular_values(&a, 0, 1), Err(Error::Domain));
    assert_eq!(singular_values(&a, u64::MAX, 1), Err(Error::Overflow));
    assert_eq!(singular_values(&a, 1 << 30, 1), Err(Error::ResourceLimit));
    for x in [Float::nan(P), Float::infinity(P), Float::neg_infinity(P)] {
        assert_eq!(
            singular_values(&Matrix::new(1, 1, vec![x]), P, 1),
            Err(Error::Domain)
        );
    }
    for x in [pow2(1 << 59), pow2(-(1 << 59))] {
        assert_eq!(
            singular_values(&Matrix::new(1, 1, vec![x]), P, 1),
            Err(Error::Overflow)
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn simultaneous_rotations_preserve_every_column_order() {
    use puremp::{
        linalg::{singular_values_parallel, svd_parallel},
        parallel,
    };
    // Four pairs of 384 entries reach the scoped worker threshold.
    let a = sample(384, 8);
    let check = |a: &Matrix<Float>| {
        let factors = svd(a, 53, 32).unwrap();
        let values = singular_values(a, 53, 32).unwrap();
        assert_eq!(factors.singular_values, values);
        assert_eq!(svd_parallel(a, 53, 32).unwrap(), factors);
        assert_eq!(singular_values_parallel(a, 53, 32).unwrap(), values);
        assert_eq!(
            singular_values_parallel(a, 53, 1),
            Err(Error::NoConvergence)
        );
    };
    parallel::with_threads(3, || check(&a));
    #[cfg(feature = "parallel-pool")]
    parallel::ThreadPool::new(3)
        .unwrap()
        .install(|| check(&sample(11, 97)));
}
