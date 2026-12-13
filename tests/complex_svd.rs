//! Singular triplets, rank deficiency and independent tiny columns.
#![cfg(all(feature = "linalg", feature = "complex"))]
use puremp::{Complex, Error, Float, Int, Matrix, RoundingMode::Nearest, linalg::complex_svd};
type M = Matrix<Complex<Float>>;
fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}
fn z(a: f64, b: f64) -> Complex<Float> {
    Complex::new(f(a), f(b))
}
fn adj(a: &M) -> M {
    Matrix::new(
        a.cols(),
        a.rows(),
        a.transpose().as_slice().iter().map(Complex::conj).collect(),
    )
}
fn check(a: &M) {
    let d = complex_svd(a, 128, 32).unwrap();
    let k = a.rows().min(a.cols());
    let id = Matrix::identity_like(&z(1., 0.), k);
    let mut s = id.clone();
    for (i, sigma) in d.singular_values.iter().enumerate() {
        s.set(i, i, Complex::new(sigma.clone(), f(0.)));
    }
    assert!(d.singular_values.windows(2).all(|p| p[0] >= p[1]));
    let close = |a: &M, b: &M| {
        let r = a.sub(b);
        assert!(r.as_slice().iter().all(|v| v.abs() < f(1e-34)), "{r:?}");
    };
    close(&d.u.mul(&s).mul(&d.vh), a);
    close(&adj(&d.u).mul(&d.u), &id);
    close(&d.vh.mul(&adj(&d.vh)), &id);
}

#[test]
fn projections_and_reconstruction() {
    let a = M::new(
        4,
        3,
        (0..12)
            .map(|i| z((i * i % 7) as f64, (i * 3 % 11) as f64))
            .collect(),
    );
    check(&a);
    check(&adj(&a));
    check(&M::filled(z(3., -4.), 3, 2));
    check(&M::filled(z(0., 0.), 4, 3));
    assert_eq!(complex_svd(&a, 96, 0), Err(Error::NoConvergence));
    assert_eq!(complex_svd(&a, 0, 9), Err(Error::Domain));
}

#[test]
fn local_relative_threshold() {
    let tiny = Float::from_int_exp(&Int::ONE, -500, 128, Nearest);
    let mut a = M::identity_like(&z(1., 0.), 2);
    a.set(1, 1, Complex::new(f(0.), tiny.clone()));
    let d = complex_svd(&a, 128, 0).unwrap();
    assert_eq!(d.singular_values, [f(1.), tiny]);
    let d = complex_svd(&M::new(0, usize::MAX, vec![]), 128, 0).unwrap();
    assert_eq!(d.vh.cols(), usize::MAX);
}

#[test]
fn complex_phase_with_known_singular_values() {
    // A = diag(10, 5) V* with V = [3, 4i; 4i, 3] / 5. Neither
    // column alone determines a singular value before a rotation.
    let a = M::new(2, 2, vec![z(6., 0.), z(0., -8.), z(0., -4.), z(3., 0.)]);
    let d = complex_svd(&a, 128, 1).unwrap();
    assert_eq!(d.singular_values, [f(10.), f(5.)]);
    check(&a);
}
