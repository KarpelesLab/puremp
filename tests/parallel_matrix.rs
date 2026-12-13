//! Parallel row products of exact and rounded matrices.
#![cfg(all(feature = "parallel", feature = "matrix"))]
use puremp::{Int, Matrix, parallel::with_threads};
#[test]
fn rectangular_products() {
    let a = Matrix::new(
        47,
        43,
        (0..47 * 43).map(|i| Int::from(i % 91 - 45)).collect(),
    );
    let b = Matrix::new(
        43,
        35,
        (0..43 * 35).map(|i| Int::from(i % 23 - 12)).collect(),
    );
    let expected = a.mul(&b);
    for n in [1, 2, 4, 11] {
        assert_eq!(with_threads(n, || a.mul_parallel(&b)), expected);
    }
    let empty = Matrix::new(0, 43, vec![]);
    assert_eq!(empty.mul_parallel(&b), empty.mul(&b));
}
#[cfg(feature = "float")]
#[test]
fn check_rounding_and_dimensions() {
    use puremp::{Error, Float, RoundingMode::*};
    let f = |x| Float::from_f64(x, 85, Nearest);
    let a = Matrix::new(
        33,
        51,
        [1e100, 1., -1e100]
            .into_iter()
            .cycle()
            .take(33 * 51)
            .map(f)
            .collect(),
    );
    let b = Matrix::filled(f(1.), 51, 12);
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let x = with_threads(4, || a.checked_mul_parallel(&b, 4, mode)).unwrap();
        assert_eq!(x, a.checked_mul(&b, 4, mode).unwrap());
    }
    assert_eq!(a.mul_parallel(&b), a.mul(&b));
    assert_eq!(a.checked_mul_parallel(&a, 60, Nearest), Err(Error::Domain));
    let c = Matrix::new(3, 0, vec![])
        .checked_mul_parallel(&Matrix::new(0, 2, vec![]), 80, Nearest)
        .unwrap();
    assert_eq!(c, Matrix::filled(f(0.), 3, 2));
}
