//! General complex spectra, including residuals and conditioning.
#![cfg(all(feature = "linalg", feature = "complex"))]
use puremp::{
    Complex, Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    linalg::{complex_eigen, complex_eigenvalues, complex_schur},
};
type M = Matrix<Complex<Float>>;
fn f(x: i32) -> Float {
    Float::from_int(&Int::from(x), 128, Nearest)
}
fn z(a: i32, b: i32) -> Complex<Float> {
    Complex::new(f(a), f(b))
}
fn adj(a: &M) -> M {
    Matrix::new(
        a.cols(),
        a.rows(),
        a.transpose().as_slice().iter().map(Complex::conj).collect(),
    )
}
fn close(a: &M, b: &M) {
    let tiny = Float::from_int_exp(&Int::ONE, -108, 128, Nearest);
    for e in a.sub(b).as_slice() {
        assert!(e.abs() < tiny, "{e:?}");
    }
}
fn check(a: &M) {
    let d = complex_schur(a, 128, 120).unwrap();
    let n = a.rows();
    close(&d.q.mul(&d.t).mul(&adj(&d.q)), a);
    close(&adj(&d.q).mul(&d.q), &M::identity_like(&z(1, 0), n));
    let eigen = complex_eigen(a, 128, 120).unwrap();
    assert_eq!(eigen.values, complex_eigenvalues(a, 128, 120).unwrap());
    let mut diag = M::filled(z(0, 0), n, n);
    for (j, v) in eigen.values.into_iter().enumerate() {
        for i in j + 1..n {
            assert_eq!(*d.t.get(i, j), z(0, 0));
        }
        assert_eq!(d.t.get(j, j), &v);
        diag.set(j, j, v);
    }
    close(&a.mul(&eigen.vectors), &eigen.vectors.mul(&diag));
    let identity = adj(&eigen.vectors).mul(&eigen.vectors);
    for i in 0..n {
        assert!((identity.get(i, i) - z(1, 0)).abs() < Float::from_f64(1e-33, 128, Nearest));
    }
}

#[test]
fn spectral_residuals() {
    for n in 2..=6 {
        let a = M::new(
            n,
            n,
            (0..(n * n) as i32)
                .map(|i| z(i * i % 7 - 2, i * 3 % 11 - 3))
                .collect(),
        );
        check(&a);
        assert_eq!(complex_schur(&a, 128, 0), Err(Error::NoConvergence));
    }
    // A cyclic shift has zero diagonal and requires breaking QR cycles.
    let mut cycle = M::filled(z(0, 0), 5, 5);
    for j in 0..5 {
        cycle.set((j + 1) % 5, j, z(0, 1));
    }
    check(&cycle);
}
#[test]
fn defective_triangular_and_zero() {
    let a = M::new(2, 2, vec![z(2, 3), z(1, 0), z(0, 0), z(2, 3)]);
    assert_eq!(complex_schur(&a, 128, 0).unwrap().t, a);
    assert_eq!(complex_eigenvalues(&a, 128, 0).unwrap(), vec![z(2, 3); 2]);
    assert_eq!(complex_eigen(&a, 128, 0), Err(Error::NoConvergence));
    check(&M::filled(z(0, 0), 3, 3));
    assert!(
        complex_eigen(&M::new(0, 0, vec![]), 128, 0)
            .unwrap()
            .values
            .is_empty()
    );
    assert_eq!(
        complex_schur(&M::new(1, 0, vec![]), 128, 100),
        Err(Error::Domain)
    );
}

#[test]
fn strong_coupling_from_tiny_subdiagonal() {
    let t = |e| {
        Complex::new(
            Float::zero(128),
            Float::from_int_exp(&Int::ONE, e, 128, Nearest),
        )
    };
    let a = M::new(2, 2, vec![z(1, 0), t(500), t(-500), z(1, 0)]);
    let values = complex_eigenvalues(&a, 128, 10).unwrap();
    for x in values {
        assert_eq!(x.re, f(1));
        assert_eq!(x.im.abs(), f(1));
    }
}
