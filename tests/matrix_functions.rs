//! Principal real matrix functions, branch cuts and round trips.
#![cfg(feature = "linalg")]
use puremp::{
    Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    linalg::{matrix_exp, matrix_log},
};
const P: u64 = 140;
type M = Matrix<Float>;
fn f(x: i32) -> Float {
    Float::from_int(&Int::from(x), P, Nearest)
}
fn bin(k: i64) -> Float {
    Float::from_int_exp(&Int::ONE, k, P, Nearest)
}
fn mat(n: usize, v: &[i32]) -> M {
    M::new(n, n, v.iter().copied().map(f).collect())
}
fn near(x: &M, y: &M) {
    assert_eq!(x.rows(), y.rows());
    assert_eq!(x.cols(), y.cols());
    for (a, b) in x.as_slice().iter().zip(y.as_slice()) {
        assert_eq!(a.precision(), P);
        assert!((a - b).abs() < bin(-108), "expected {b}, got {a}");
    }
}

#[test]
fn nilpotent_and_near_identity() {
    let a = mat(3, &[0, 2, 4, 0, 0, 5, 0, 0, 0]);
    let exp = matrix_exp(&a, P).unwrap();
    assert_eq!(exp, mat(3, &[1, 2, 9, 0, 1, 5, 0, 0, 1]));
    near(&matrix_log(&exp, P, 16).unwrap(), &a);
    let tiny = M::new(2, 2, vec![f(0), bin(-5000), f(0), f(0)]);
    let exp = matrix_exp(&tiny, P).unwrap();
    assert_eq!(matrix_log(&exp, P, 0).unwrap(), tiny);
}

#[test]
fn rotation_and_conjugate_pairs() {
    let rot = mat(2, &[0, -1, 1, 0]);
    let half_pi = Float::pi(P, Nearest) * bin(-1);
    let arg = rot.scalar_mul(&half_pi);
    near(&matrix_log(&rot, P, 16).unwrap(), &arg);
    near(&matrix_exp(&arg, P).unwrap(), &rot);
    // Avoid cancellation in the real part of the principal square root.
    let near_cut = M::new(2, 2, vec![f(-1), -bin(-500), bin(-500), f(-1)]);
    let pi = Float::pi(P, Nearest);
    near(&matrix_log(&near_cut, P, 16).unwrap(), &rot.scalar_mul(&pi));
    // Two conjugate blocks require a four-variable Sylvester solve.
    let a = mat(4, &[0, -1, 3, -1, 1, 0, 2, 4, 0, 0, -1, -1, 0, 0, 1, -1]);
    let log = matrix_log(&a, P, 32).unwrap();
    near(&matrix_exp(&log, P).unwrap(), &a);
}

#[test]
fn dense_and_defective() {
    for a in [
        mat(3, &[3, 2, 1, 2, 4, 0, 1, 0, 2]),
        mat(3, &[0, 0, 6, 1, 0, -11, 0, 1, 6]),
        mat(3, &[3, -4, 1, 2, 3, 2, 0, 0, 2]),
        mat(3, &[2, 1, -1, 0, 2, 1, 0, 0, 2]),
        mat(1, &[5]),
        mat(0, &[]),
    ] {
        let log = matrix_log(&a, P, 100).unwrap();
        near(&matrix_exp(&log, P).unwrap(), &a);
    }
}
#[test]
fn errors_and_budgets() {
    for a in [mat(1, &[-1]), mat(2, &[0, 0, 0, 1]), mat(2, &[3, 2, 0, -1])] {
        assert_eq!(matrix_log(&a, P, 32), Err(Error::Domain));
    }
    assert_eq!(
        matrix_log(&mat(2, &[1, 2, 0, 1]), P, 0),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        matrix_exp(&M::new(2, 2, vec![f(0), bin(5000), f(0), f(0)]), P),
        Err(Error::ResourceLimit)
    );
    assert_eq!(matrix_exp(&M::filled(f(0), 3, 2), P), Err(Error::Domain));
    assert_eq!(matrix_exp(&mat(0, &[]), 0), Err(Error::Domain));
    assert_eq!(
        matrix_log(&M::filled(Float::nan(P), 2, 2), P, 10),
        Err(Error::Domain)
    );
}

#[test]
fn exact_singularity_precedes_schur_roundoff() {
    // These Gram matrices have rank two. The second example can fill an
    // original zero and leave a small residual in the final LU pivot.
    for a in [
        mat(3, &[13, 9, 1, 9, 9, -3, 1, -3, 5]),
        mat(3, &[5, -6, 0, -6, 9, -3, 0, -3, 5]),
    ] {
        assert_eq!(matrix_log(&a, 80, 128), Err(Error::Domain));
        assert_eq!(puremp::linalg::lu(&a, 80), Err(Error::Domain));
    }
    // An unlucky modular image must trigger verification, not rejection.
    let a = mat(2, &[i32::MAX, 1, 0, 1]);
    let log = matrix_log(&a, P, 40).unwrap();
    assert_eq!(
        log.get(0, 0).round(96, Nearest),
        f(i32::MAX).ln(96, Nearest)
    );
}
