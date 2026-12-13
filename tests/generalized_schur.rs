//! QZ reconstruction, unitarity, convergence and infinite eigenvalues.
#![cfg(all(feature = "linalg", feature = "complex"))]
use puremp::{Complex, Error, Float, Matrix, RoundingMode::Nearest, linalg::*};
type M = Matrix<Complex<Float>>;
fn f(x: f64) -> Float {
    Float::from_f64(x, 104, Nearest)
}
fn z(x: f64, y: f64) -> Complex<Float> {
    Complex::new(f(x), f(y))
}
fn real(n: usize, xs: &[f64]) -> M {
    M::new(n, n, xs.iter().map(|&x| z(x, 0.)).collect())
}
fn check(a: &M, b: &M, ans: &GeneralizedSchur) {
    let c = |m: &M| {
        M::new(
            m.cols(),
            m.rows(),
            m.transpose().as_slice().iter().map(Complex::conj).collect(),
        )
    };
    let close = |m: &M, n: &M| {
        for d in m.sub(n).as_slice() {
            assert!(d.abs() < f(1e-25), "residual {:?}", d.abs());
        }
    };
    let n = a.rows();
    let id = M::identity_like(&z(1., 0.), n);
    close(&c(&ans.q).mul(&ans.q), &id);
    close(&ans.z.mul(&c(&ans.z)), &id);
    close(&ans.q.mul(&ans.s).mul(&c(&ans.z)), a);
    close(&ans.q.mul(&ans.t).mul(&c(&ans.z)), b);
    for i in 0..n {
        for j in 0..i {
            assert_eq!(*ans.s.get(i, j), z(0., 0.));
            assert_eq!(*ans.t.get(i, j), z(0., 0.));
        }
    }
}
#[test]
fn real_pencil_complex_roots() {
    let a = Matrix::new(2, 2, [0., -2., 3., 0.].map(f).to_vec());
    let b = Matrix::new(2, 2, [2., 0., 0., 3.].map(f).to_vec());
    let ans = generalized_schur(&a, &b, 104, 40).unwrap();
    for i in 0..2 {
        let lambda = ans
            .s
            .get(i, i)
            .checked_div(ans.t.get(i, i), 104, Nearest)
            .unwrap();
        assert!(lambda.re.abs() < f(1e-28));
        assert!((lambda.im.abs() - f(1.)).abs() < f(1e-28));
    }
    check(
        &real(2, &[0., -2., 3., 0.]),
        &real(2, &[2., 0., 0., 3.]),
        &ans,
    );
    assert_eq!(generalized_schur(&a, &b, 104, 0), Err(Error::NoConvergence));
}
#[test]
fn singular_and_regression() {
    let a = real(
        4,
        &[
            3., 2., 0., 5., 1., 3., 2., 0., 0., 1., 3., 2., 0., 0., 1., 3.,
        ],
    );
    for i in 0..4 {
        let mut b = M::identity_like(&z(1., 0.), 4);
        b.set(i, i, z(0., 0.));
        b.set(0, 2, z(0., 1.));
        b.set(1, 3, z(1., -2.));
        let ans = complex_generalized_schur(&a, &b, 104, 120).unwrap();
        check(&a, &b, &ans);
        assert!((0..4).any(|k| ans.t.get(k, k).abs().is_zero()));
    }
    let b = M::filled(z(0., 0.), 4, 4);
    let ans = complex_generalized_schur(&a, &b, 104, 8).unwrap();
    check(&a, &b, &ans);
    assert_eq!(
        complex_generalized_schur(&a, &M::new(2, 0, vec![]), 104, 0),
        Err(Error::Domain)
    );
}
#[test]
fn seeded_dense_complex() {
    let mut state = 103u64;
    let mut value = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 31) as f64 - 15.
    };
    for n in 0..=5 {
        let mut matrix = || M::new(n, n, (0..n * n).map(|_| z(value(), value())).collect());
        let a = matrix();
        let mut b = matrix();
        let ans = complex_generalized_schur(&a, &b, 104, 200).unwrap();
        check(&a, &b, &ans);
        if n > 1 {
            for i in 0..n {
                b.set(i, 1, b.get(i, 0).clone());
            }
            let ans = complex_generalized_schur(&a, &b, 104, 200).unwrap();
            check(&a, &b, &ans);
            assert!((0..n).any(|i| ans.t.get(i, i).abs() < f(1e-25)));
        }
    }
}
