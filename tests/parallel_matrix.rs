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

#[cfg(feature = "float")]
#[test]
fn wide_products_and_single_output() {
    use puremp::{Float, RoundingMode::*};
    let entry = |i: usize| Float::from_f64((i % 37) as f64 / 11. - 1., 128, Nearest);
    // The split can land within a row, at a row boundary, or within a dot.
    for (m, k, n) in [
        (1, 16384, 1),
        (5, 4096, 1),
        (1, 79, 407),
        (3, 77, 83),
        (7, 49, 71),
    ] {
        let a = Matrix::new(m, k, (0..m * k).map(entry).collect());
        let b = Matrix::new(k, n, (0..k * n).map(|i| entry(7 * i)).collect());
        for mode in [
            Nearest,
            TowardZero,
            TowardPositive,
            TowardNegative,
            AwayFromZero,
        ] {
            let expected = a.checked_mul(&b, 37, mode).unwrap();
            let got = with_threads(4, || a.checked_mul_parallel(&b, 37, mode)).unwrap();
            assert_eq!(got, expected);
            for (r, c) in [(0, 0), (m - 1, n - 1)] {
                let col = (0..k).map(|i| b.get(i, c).clone()).collect::<Vec<_>>();
                assert_eq!(
                    got.get(r, c),
                    &Float::dot(&a.as_slice()[r * k..(r + 1) * k], &col, 37, mode)
                );
            }
        }
    }
}

#[test]
fn split_rows_retain_ring_order() {
    let v = |i: usize| Int::from((i % 53) as i32 - 15);
    for (m, k, n) in [(1, 129, 513), (3, 157, 199)] {
        let a = Matrix::new(m, k, (0..m * k).map(v).collect());
        let b = Matrix::new(k, n, (0..n * k).map(|i| v(7 * i)).collect());
        let expected = a.mul(&b);
        let got = with_threads(5, || a.mul_parallel(&b));
        assert_eq!(got, expected);
    }
}
