//! Generalized and Hermitian eigenvalues, residuals and orthogonality.
#![cfg(feature = "linalg")]
use puremp::{Error, Float, Matrix, RoundingMode::Nearest, linalg::generalized_symmetric_eigen};
fn f(x: f64) -> Float {
    Float::from_f64(x, 112, Nearest)
}
fn m(values: [f64; 4]) -> Matrix<Float> {
    Matrix::new(2, 2, values.map(f).to_vec())
}
#[test]
fn symmetric_pencil() {
    // L=[2,0;1,1], C=[2,1;1,2], A=L C Lᵀ.
    let b = m([4., 2., 2., 2.]);
    let a = m([8., 6., 6., 6.]);
    let s = generalized_symmetric_eigen(&a, &b, 112, 40).unwrap();
    assert_eq!(s.values, [f(1.), f(3.)]);
    let q = s.vectors;
    let d = m([1., 0., 0., 3.]);
    for residual in [
        a.mul(&q).sub(&b.mul(&q).mul(&d)),
        q.transpose().mul(&b).mul(&q).sub(&m([1., 0., 0., 1.])),
    ] {
        assert!(residual.as_slice().iter().all(|x| x.abs() < f(1e-30)));
    }
    let bad = m([2., 1., 0., 1.]);
    assert_eq!(
        generalized_symmetric_eigen(&bad, &b, 96, 16),
        Err(Error::Domain)
    );
    assert_eq!(
        generalized_symmetric_eigen(&a, &m([1., 2., 2., 1.]), 96, 16),
        Err(Error::Domain)
    );
    assert_eq!(
        generalized_symmetric_eigen(&a, &b, 96, 0),
        Err(Error::NoConvergence)
    );
}
#[cfg(feature = "complex")]
mod complex {
    use super::*;
    use puremp::{
        Complex,
        linalg::{
            complex_generalized_eigen, generalized_eigen, generalized_hermitian_eigen,
            hermitian_eigen,
        },
    };
    type C = Complex<Float>;
    type M = Matrix<C>;
    fn z(x: i32, y: i32) -> C {
        C::new(f(x.into()), f(y.into()))
    }
    fn adj(a: &M) -> M {
        M::new(
            a.cols(),
            a.rows(),
            a.transpose().as_slice().iter().map(Complex::conj).collect(),
        )
    }
    fn close(a: &M, b: &M) {
        for r in a.sub(b).as_slice() {
            assert!(r.abs() < f(1e-27), "{r:?}");
        }
    }
    fn check(a: &M, b: &M, v: &M, values: &[Float]) {
        let mut d = M::filled(z(0, 0), a.rows(), a.rows());
        for (i, x) in values.iter().enumerate() {
            d.set(i, i, C::new(x.clone(), f(0.)));
        }
        close(&a.mul(v), &b.mul(v).mul(&d));
        close(&adj(v).mul(b).mul(v), &M::identity_like(&z(1, 0), a.rows()));
    }
    #[test]
    fn dense_hermitian_problems() {
        for n in 2..=6 {
            let raw = M::new(
                n,
                n,
                (0..(n * n) as i32)
                    .map(|i| z((i * i) % 7 - 3, (i * 3) % 13 - 6))
                    .collect(),
            );
            let a = raw.add(&adj(&raw));
            let id = M::identity_like(&z(1, 0), n);
            let b = raw.mul(&adj(&raw)).add(&id);
            let s = hermitian_eigen(&a, 112, 30).unwrap();
            assert!(s.values.is_sorted());
            check(&a, &id, &s.vectors, &s.values);
            let s = generalized_hermitian_eigen(&a, &b, 112, 30).unwrap();
            check(&a, &b, &s.vectors, &s.values);
            assert_eq!(hermitian_eigen(&raw, 112, 12), Err(Error::Domain));
            assert_eq!(hermitian_eigen(&a, 112, 0), Err(Error::NoConvergence));
        }
    }
    #[test]
    fn phases_and_degenerate_spectrum() {
        let a = M::new(2, 2, vec![z(2, 0), z(3, 4), z(3, -4), z(2, 0)]);
        let s = hermitian_eigen(&a, 112, 1).unwrap();
        assert_eq!(s.values, [f(-3.), f(7.)]);
        check(&a, &M::identity_like(&z(1, 0), 2), &s.vectors, &s.values);
        let id = M::identity_like(&z(1, 0), 3);
        let repeated = hermitian_eigen(&id, 112, 0).unwrap();
        assert_eq!(repeated.vectors, id);
        assert_eq!(
            generalized_hermitian_eigen(&a, &a, 112, 10),
            Err(Error::Domain)
        );
    }
    #[test]
    fn nonsymmetric_pencils() {
        let a = m([0., -2., 3., 0.]);
        let b = m([2., 0., 0., 3.]);
        let s = generalized_eigen(&a, &b, 112, 0).unwrap();
        assert_eq!(s.values, [z(0, 1), z(0, -1)]);
        assert_eq!(
            generalized_eigen(&a, &m([1., 1., 1., 1.]), 96, 5),
            Err(Error::Domain)
        );
        let b = M::new(2, 2, vec![z(2, 1), z(1, -1), z(2, 0), z(3, 2)]);
        let a = b.mul(&M::new(2, 2, vec![z(1, 2), z(2, 0), z(0, 0), z(2, -1)]));
        let s = complex_generalized_eigen(&a, &b, 112, 50).unwrap();
        let mut d = M::filled(z(0, 0), 2, 2);
        for (i, x) in s.values.into_iter().enumerate() {
            d.set(i, i, x);
        }
        close(&a.mul(&s.vectors), &b.mul(&s.vectors).mul(&d));
    }
}
