//! Complex QR, Hermitian Cholesky and general real eigenpairs.
#![cfg(all(feature = "complex", feature = "linalg"))]
use puremp::{
    Complex, Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    linalg::{complex_cholesky, complex_qr, eigen, eigenvalues},
};
type C = Complex<Float>;
type M = Matrix<C>;
const P: u64 = 128;
fn f(n: i32) -> Float {
    Float::from_int(&Int::from(n), P, Nearest)
}
fn z(a: i32, b: i32) -> C {
    C::new(f(a), f(b))
}
fn tiny() -> Float {
    Float::from_int_exp(&Int::ONE, -102, P, Nearest)
}
fn adjoint(a: &M) -> M {
    let t = a.transpose();
    M::new(
        t.rows(),
        t.cols(),
        t.as_slice().iter().map(C::conj).collect(),
    )
}
fn near(x: &M, y: &M) {
    assert_eq!((x.rows(), x.cols()), (y.rows(), y.cols()));
    for (v, w) in x.as_slice().iter().zip(y.as_slice()) {
        assert!(v.sub(w).abs() < tiny(), "{v} vs {w}");
    }
}
fn check_precision(a: &M) {
    for v in a.as_slice() {
        assert_eq!(v.re.precision(), P);
        assert_eq!(v.im.precision(), P);
    }
}
#[test]
fn thin_qr() {
    for (m, n) in [(0, 3), (3, 0), (3, 3), (6, 3), (3, 5), (7, 7)] {
        let a = M::new(
            m,
            n,
            (0..m * n)
                .map(|i| z((i % 9) as i32, (i % 4) as i32))
                .collect(),
        );
        let f = complex_qr(&a, P).unwrap();
        let k = m.min(n);
        assert_eq!((f.q.rows(), f.q.cols()), (m, k));
        assert_eq!((f.r.rows(), f.r.cols()), (k, n));
        check_precision(&f.q);
        check_precision(&f.r);
        if k > 0 {
            near(&f.q.mul(&f.r), &a);
            near(&adjoint(&f.q).mul(&f.q), &M::identity_like(&z(1, 0), k));
        }
    }
    let a = M::filled(z(0, 0), 3, 2);
    let f = complex_qr(&a, P).unwrap();
    near(&f.q.mul(&f.r), &a);
    near(&adjoint(&f.q).mul(&f.q), &M::identity_like(&z(1, 0), 2));
}
#[test]
fn hermitian_solve() {
    let l = M::new(
        3,
        3,
        vec![
            z(3, 0),
            z(0, 0),
            z(0, 0),
            z(2, -1),
            z(4, 0),
            z(0, 0),
            z(0, 3),
            z(-2, 3),
            z(5, 0),
        ],
    );
    let a = l.mul(&adjoint(&l));
    let factor = complex_cholesky(&a, P).unwrap();
    check_precision(&factor.l);
    near(&factor.l, &l);
    near(&factor.l.mul(&adjoint(&factor.l)), &a);
    let x = M::new(3, 1, vec![z(1, 3), z(-2, 1), z(0, 2)]);
    let rhs = a.mul(&x);
    let got = factor.solve(rhs.as_slice(), P).unwrap();
    near(&M::new(3, 1, got), &x);
    assert_eq!(factor.solve(&[], P), Err(Error::Domain));
    for invalid in [
        M::new(2, 2, vec![z(1, 0), z(0, 1), z(0, 1), z(2, 0)]),
        M::new(2, 2, vec![z(1, 0), z(0, 1), z(0, -1), z(1, 0)]),
        M::new(1, 1, vec![z(1, 1)]),
        M::new(1, 1, vec![z(-1, 0)]),
    ] {
        assert_eq!(complex_cholesky(&invalid, P), Err(Error::Domain));
    }
}
fn check_eigen(a: &Matrix<Float>) {
    let n = a.rows();
    let e = eigen(a, P, 300).unwrap();
    assert_eq!(e.values, eigenvalues(a, P, 300).unwrap());
    check_precision(&e.vectors);
    let ac = M::new(
        n,
        n,
        a.as_slice()
            .iter()
            .map(|x| C::new(x.clone(), f(0)))
            .collect(),
    );
    if n == 0 {
        return;
    }
    let product = ac.mul(&e.vectors);
    for j in 0..n {
        let mut length = f(0);
        for i in 0..n {
            let x = e.vectors.get(i, j);
            length = length + x.norm_sqr();
            assert!(product.get(i, j).sub(&x.mul(&e.values[j])).abs() < tiny());
        }
        assert!((length - f(1)).abs() < tiny());
    }
}
#[test]
fn conjugate_pairs_and_real_blocks() {
    check_eigen(&Matrix::new(0, 0, vec![]));
    check_eigen(&Matrix::identity_like(&f(1), 4));
    check_eigen(&Matrix::new(
        4,
        4,
        [0, -1, 2, 4, 1, 0, 3, 2, 0, 0, 1, 3, 0, 0, -1, 1]
            .map(f)
            .to_vec(),
    ));
    let mut seed = 53u64;
    for n in 2..=8 {
        let d = (0..n * n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                f(((seed >> 32) % 31) as i32 - 15)
            })
            .collect();
        check_eigen(&Matrix::new(n, n, d));
    }
}
#[test]
fn domains_and_defective_eigenproblem() {
    let jordan = Matrix::new(2, 2, [2, 1, 0, 2].map(f).to_vec());
    assert_eq!(eigen(&jordan, P, 0), Err(Error::NoConvergence));
    let a = Matrix::new(3, 3, [0, 0, 6, 1, 0, -11, 0, 1, 6].map(f).to_vec());
    assert_eq!(eigen(&a, P, 0), Err(Error::NoConvergence));
    let a = M::filled(C::new(Float::nan(P), f(0)), 2, 2);
    assert_eq!(complex_qr(&a, P), Err(Error::Domain));
    assert_eq!(complex_cholesky(&a, P), Err(Error::Domain));
    assert_eq!(complex_qr(&M::new(0, 0, vec![]), 0), Err(Error::Domain));
}
