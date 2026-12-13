//! Real matrix powers and Sylvester equations across Schur block shapes.
#![cfg(feature = "linalg")]

use puremp::{
    Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    linalg::{matrix_pow, matrix_powi, matrix_sqrt, solve_sylvester},
};
type M = Matrix<Float>;
const P: u64 = 128;
fn f(i: i32) -> Float {
    Float::from_int(&Int::from(i), P, Nearest)
}
fn mat(rows: usize, v: &[i32]) -> M {
    M::new(rows, v.len() / rows, v.iter().copied().map(f).collect())
}
fn near(a: &M, b: &M) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert_eq!(x.precision(), P);
        assert!(
            (x - y).abs() < Float::from_int_exp(&Int::ONE, -105, P, Nearest),
            "{x} vs {y}"
        );
    }
}
#[test]
fn principal_square_root_and_fractions() {
    let half = Float::from_f64(0.5, P, Nearest);
    for a in [
        mat(2, &[0, 0, 0, 9]),
        mat(2, &[0, -1, 1, 0]),
        mat(3, &[3, 2, 1, 2, 4, 0, 1, 0, 2]),
        mat(3, &[1, 2, 1, 0, 1, 3, 0, 0, 1]),
        mat(4, &[0, -1, 3, -1, 1, 0, 2, 4, 0, 0, -1, -1, 0, 0, 1, -1]),
    ] {
        let x = matrix_sqrt(&a, P, 128).unwrap();
        near(&x.mul(&x), &a);
        near(&matrix_pow(&a, &half, P, 128).unwrap(), &x);
    }
    let shear = mat(2, &[1, 8, 0, 1]);
    near(
        &matrix_pow(&shear, &Float::from_f64(-0.375, P, Nearest), P, 32).unwrap(),
        &mat(2, &[1, -3, 0, 1]),
    );
}
#[test]
fn integer_exponents_and_singular_cases() {
    let id = mat(2, &[1, 0, 0, 1]);
    let shear = mat(2, &[1, 3, 0, 1]);
    for k in [-9, -3, 0, 1, 4, 7] {
        let want = mat(2, &[1, 3 * k, 0, 1]);
        assert_eq!(matrix_pow(&shear, &f(k), P, 0).unwrap(), want);
        assert_eq!(matrix_powi(&shear, k.into(), P).unwrap(), want);
    }
    let rot = mat(2, &[0, -1, 1, 0]);
    assert_eq!(matrix_powi(&rot, i64::MIN, P).unwrap(), id);
    let a = mat(2, &[1, 2, 2, 4]);
    assert_eq!(matrix_powi(&a, 0, P).unwrap(), id);
    assert_eq!(matrix_powi(&a, -1, P), Err(Error::Domain));
    assert_eq!(matrix_sqrt(&a, P, 16), Err(Error::Domain));
    assert_eq!(
        matrix_sqrt(&mat(2, &[-1, 3, 0, 2]), P, 16),
        Err(Error::Domain)
    );
    assert_eq!(matrix_pow(&id, &Float::nan(P), P, 16), Err(Error::Domain));
    let huge = Float::from_int_exp(&Int::ONE, 10000, 2, Nearest);
    assert_eq!(matrix_pow(&id, &huge, P, 16), Err(Error::ResourceLimit));
    assert_eq!(
        matrix_powi(&mat(1, &[4]), i64::MAX, P),
        Err(Error::Overflow)
    );
}
#[test]
fn rectangular_sylvester() {
    let a = mat(3, &[4, 2, -1, -1, 4, 0, 0, 0, 1]);
    let b = mat(2, &[0, 2, -1, 0]);
    let x = mat(3, &[2, 3, -5, 1, 4, 0]);
    for (a, b, x) in [
        (a.clone(), b.clone(), x.clone()),
        (b.clone(), a.clone(), x.transpose()),
        (mat(3, &[3, 2, 1, 2, 4, 0, 1, 0, 2]), b, x),
    ] {
        let c = a.mul(&x).add(&x.mul(&b));
        near(&solve_sylvester(&a, &b, &c, P, 128).unwrap(), &x);
    }
}
#[test]
fn empty_domain_and_step_limits() {
    let empty = M::filled(f(0), 0, 0);
    assert_eq!(matrix_sqrt(&empty, P, 0).unwrap(), empty);
    let a = mat(3, &[3, 2, 1, 2, 4, 0, 1, 0, 2]);
    let c = M::filled(f(1), 3, 0);
    assert_eq!(solve_sylvester(&a, &empty, &c, P, 0).unwrap(), c);
    assert_eq!(matrix_sqrt(&a, P, 0), Err(Error::NoConvergence));
    assert_eq!(matrix_powi(&c, 0, P), Err(Error::Domain));
    assert_eq!(solve_sylvester(&a, &a, &empty, P, 5), Err(Error::Domain));
    let a = mat(2, &[1, 1, 0, 1]);
    assert_eq!(
        solve_sylvester(&a, &a.scalar_mul(&f(-1)), &a, P, 0),
        Err(Error::Domain)
    );
    let rot = mat(2, &[0, -1, 1, 0]);
    assert_eq!(solve_sylvester(&rot, &rot, &rot, P, 0), Err(Error::Domain));
}
