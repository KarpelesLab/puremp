//! Principal complex matrix functions and exact triangular identities.
#![cfg(all(feature = "complex", feature = "linalg"))]
use puremp::{
    Complex, Error, Float, Matrix,
    RoundingMode::Nearest,
    linalg::{complex_matrix_exp as exp, complex_matrix_log as log, complex_matrix_sqrt as sqrt},
};
type M = Matrix<Complex<Float>>;
fn f(x: f64) -> Float {
    Float::from_f64(x, 112, Nearest)
}
fn z(a: f64, b: f64) -> Complex<Float> {
    Complex::new(f(a), f(b))
}
fn close(a: &M, b: &M) {
    for d in a.sub(b).as_slice() {
        assert!(d.abs() < f(1e-29), "{d:?}");
    }
}
#[test]
fn triangular_jordan_blocks() {
    let mut n = M::filled(z(0., 0.), 3, 3);
    n.set(0, 1, z(1., 2.));
    n.set(1, 2, z(0., -2.));
    let i = M::identity_like(&z(1., 0.), 3);
    let half_square = n.mul(&n).scalar_mul(&z(0.5, 0.));
    let e = i.add(&n).add(&half_square);
    close(&exp(&n, 112).unwrap(), &e);
    close(&log(&e, 112, 16).unwrap(), &n);
    close(&log(&i.add(&n), 112, 16).unwrap(), &n.sub(&half_square));
    close(
        &sqrt(&e, 112, 0).unwrap(),
        &exp(&n.scalar_mul(&z(0.5, 0.)), 112).unwrap(),
    );
    assert_eq!(log(&e, 112, 0), Err(Error::NoConvergence));
    // Repeated complex diagonal entries exercise the Sylvester recurrence.
    let a = n.add(&i.scalar_mul(&z(-1., 1.)));
    let r = sqrt(&a, 112, 0).unwrap();
    close(&r.mul(&r), &a);
    close(&exp(&log(&a, 112, 32).unwrap(), 112).unwrap(), &a);
}
#[test]
fn dense_principal_roundtrip() {
    let a = M::new(
        3,
        3,
        vec![
            z(4., 2.),
            z(2., 0.),
            z(-1., 0.5),
            z(0., 1.),
            z(2., -1.),
            z(1., 0.),
            z(1., 0.),
            z(0., -1.),
            z(5., -1.),
        ],
    );
    let r = sqrt(&a, 112, 100).unwrap();
    close(&r.mul(&r), &a);
    let l = log(&a, 112, 100).unwrap();
    close(&exp(&l, 112).unwrap(), &a);
    close(&exp(&l.scalar_mul(&z(0.5, 0.)), 112).unwrap(), &r);
    assert_eq!(sqrt(&a, 112, 0), Err(Error::NoConvergence));
    let small = a.scalar_mul(&z(0.001, 0.));
    close(&log(&exp(&small, 112).unwrap(), 112, 0).unwrap(), &small);
}
#[test]
fn domain_and_diagonal_cases() {
    let a = M::new(2, 2, vec![z(-1., -0.), z(0., 0.), z(0., 0.), z(3., 4.)]);
    assert_eq!(*sqrt(&a, 112, 0).unwrap().get(0, 0), z(0., -1.));
    assert_eq!(
        *log(&a, 112, 0).unwrap().get(0, 0),
        z(-1., -0.).checked_ln(112, Nearest).unwrap()
    );
    let empty = M::new(0, 0, vec![]);
    assert_eq!(exp(&empty, 112), Ok(empty.clone()));
    assert_eq!(sqrt(&empty, 112, 0), Ok(empty.clone()));
    assert_eq!(log(&empty, 112, 0), Ok(empty.clone()));
    assert_eq!(exp(&empty, 0), Err(Error::Domain));
    let mut bad = M::filled(z(1., 0.), 2, 2);
    assert_eq!(log(&bad, 112, 40), Err(Error::Domain));
    assert_eq!(sqrt(&bad, 112, 40), Err(Error::Domain));
    bad.set(1, 0, z(0., 0.));
    bad.set(0, 0, z(-1., 0.));
    assert_eq!(sqrt(&bad, 112, 40), Err(Error::Domain));
    assert_eq!(log(&bad, 112, 40), Err(Error::Domain));
    assert_eq!(log(&M::filled(z(0., 0.), 1, 1), 112, 0), Err(Error::Domain));
}

#[test]
fn hermitian_branch_cut_and_structure() {
    // The negative eigenvalue is exactly real even if numerical Schur
    // iteration gives it a small imaginary component.
    let mut a = M::new(2, 2, vec![z(1., 0.), z(1., 2.), z(1., -2.), z(2., 0.)]);
    assert_eq!(sqrt(&a, 112, 100), Err(Error::Domain));
    assert_eq!(log(&a, 112, 100), Err(Error::Domain));
    a.set(0, 0, z(4., 0.));
    a.set(1, 1, z(5., 0.));
    let root = sqrt(&a, 112, 100).unwrap();
    let logarithm = log(&a, 112, 100).unwrap();
    close(&root.mul(&root), &a);
    close(&exp(&logarithm, 112).unwrap(), &a);
    let exponential = exp(&a, 112).unwrap();
    for m in [root, logarithm, exponential] {
        assert!(m.get(0, 0).im.is_zero() && m.get(1, 1).im.is_zero());
        assert_eq!(m.get(0, 1), &m.get(1, 0).conj());
    }
}

#[test]
fn exponential_of_a_banded_nilpotent_matrix() {
    // The k-th superdiagonal of exp(i N) is i^k / k! for a Jordan shift N.
    let n = 12;
    let a = M::from_fn(n, n, |i, j| if i + 1 == j { z(0., 1.) } else { z(0., 0.) });
    let mut expected = M::filled(z(0., 0.), n, n);
    let mut coeff = z(1., 0.);
    for k in 0..n {
        for i in 0..n - k {
            expected.set(i, i + k, coeff.clone());
        }
        coeff = coeff
            .mul(&z(0., 1.))
            .checked_div(&z((k + 1) as f64, 0.), 112, Nearest)
            .unwrap();
    }
    close(&exp(&a, 112).unwrap(), &expected);
}
