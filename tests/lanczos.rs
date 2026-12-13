//! Sparse symmetric eigenpairs with independently known spectra.
#![cfg(all(feature = "sparse", feature = "linalg"))]
use puremp::{Error, Float, RoundingMode::Nearest, SparseMatrix as S, sparse::lanczos};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
#[test]
fn largest_magnitudes_with_sign() {
    let d = [3., -7., 0., 5.];
    let a = S::new(4, 4, (0..4).map(|i| (i, i, f(d[i]))));
    let t = f(1e-25);
    let r = lanczos(&a, &vec![f(1.); 4], 3, 96, &t, 4).unwrap();
    for (j, value) in [-7., 5., 3.].iter().enumerate() {
        assert!((&r.values[j] - f(*value)).abs() < t);
        assert!(r.residuals[j] < t);
        let v = (0..4)
            .map(|i| r.vectors.get(i, j).clone())
            .collect::<Vec<_>>();
        assert!((Float::norm(&v, 96, Nearest) - f(1.)).abs() < t);
    }
}
#[test]
fn tridiagonal_and_breakdown() {
    let a = S::new(
        3,
        3,
        [
            (0, 0, f(2.)),
            (1, 1, f(2.)),
            (2, 2, f(2.)),
            (0, 1, f(-1.)),
            (1, 0, f(-1.)),
            (1, 2, f(-1.)),
            (2, 1, f(-1.)),
        ],
    );
    let t = f(1e-22);
    let x = [f(1.), f(0.), f(0.)];
    let r = lanczos(&a, &x, 2, 96, &t, 3).unwrap();
    assert!((&r.values[0] - f(2.) - f(2.).sqrt(96, Nearest)).abs() < t);
    assert!((&r.values[1] - f(2.)).abs() < t);
    assert_eq!(lanczos(&a, &x, 2, 96, &t, 2), Err(Error::NoConvergence));
    assert_eq!(
        lanczos(&a, &vec![f(0.); 3], 1, 96, &t, 3),
        Err(Error::Domain)
    );
    let b = S::new(2, 2, [(0, 1, f(1.))]);
    assert_eq!(lanczos(&b, &x[..2], 1, 96, &t, 2), Err(Error::Domain));
    let id = S::new(3, 3, (0..3).map(|i| (i, i, f(1.))));
    assert_eq!(lanczos(&id, &x, 2, 96, &t, 3), Err(Error::NoConvergence));
}
#[cfg(feature = "parallel")]
#[test]
fn parallel_many_rows() {
    let a = S::new(640, 640, (0..640).map(|i| (i, i, f((1 + i % 3) as f64))));
    let x = vec![f(1.); 640];
    let t = f(1e-20);
    let r = lanczos(&a, &x, 3, 96, &t, 4).unwrap();
    assert_eq!(
        puremp::sparse::lanczos_parallel(&a, &x, 3, 96, &t, 4).unwrap(),
        r
    );
}
