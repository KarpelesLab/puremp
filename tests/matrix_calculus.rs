//! Directional derivatives and matrix trigonometry at high precision.
#![cfg(feature = "linalg")]
use puremp::{Error, Float, Matrix, RoundingMode::Nearest, linalg::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 120, Nearest)
}
fn m(x: [f64; 4]) -> Matrix<Float> {
    Matrix::new(2, 2, x.map(f).to_vec())
}
fn close(a: &Matrix<Float>, b: &Matrix<Float>) {
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() < f(1e-31), "{x}, {y}");
    }
}

#[test]
fn matrix_pair_and_tangents() {
    let a = m([0., 1., -1., 0.]);
    let id = Matrix::identity_like(&f(1.), 2);
    let (s, c) = matrix_sin_cos(&a, 120).unwrap();
    close(&s, &a.scalar_mul(&f(1.).sinh(120, Nearest)));
    close(&c, &id.scalar_mul(&f(1.).cosh(120, Nearest)));
    close(
        &matrix_tan(&a, 120).unwrap(),
        &a.scalar_mul(&f(1.).tanh(120, Nearest)),
    );
    let (s, c) = matrix_sinh_cosh(&a, 120).unwrap();
    close(&s, &a.scalar_mul(&f(1.).sin(120, Nearest)));
    close(&c, &id.scalar_mul(&f(1.).cos(120, Nearest)));
    close(
        &matrix_tanh(&a, 120).unwrap(),
        &a.scalar_mul(&f(1.).tan(120, Nearest)),
    );
    assert_eq!(matrix_cos(&a, 0), Err(Error::Domain));
    assert!(matrix_sin(&Matrix::new(1, 2, vec![f(1.); 2]), 80).is_err());
    assert!(matrix_tanh(&Matrix::new(0, 0, vec![]), 90).is_ok());
}

#[test]
fn noncommuting_frechet() {
    let a = m([0., 1., 0., 0.]);
    let e = m([0., 0., 1., 0.]);
    let id = Matrix::identity_like(&f(1.), 2);
    let d = matrix_exp_frechet(&a, &e, 120).unwrap();
    let third = f(1.) / f(3.);
    close(
        &d,
        &m([0.5, 0., 1., 0.5]).add(&a.scalar_mul(&(&third / f(2.)))),
    );
    let d = matrix_log_frechet(&id.add(&a), &e, 120, 40).unwrap();
    close(&d, &m([-0.5, 0., 1., -0.5]).add(&a.scalar_mul(&third)));
    let x = matrix_sqrt_frechet(&m([4., 0., 0., 9.]), &e, 120, 16).unwrap();
    close(&x, &e.scalar_mul(&(f(1.) / f(5.))));
    assert_eq!(
        matrix_frechet(&a, &e, 120, |b, p| matrix_powi(b, 2, p)).unwrap(),
        id
    );
    assert_eq!(
        matrix_frechet(&a, &e, 120, |_, _| Ok(e.clone())),
        Err(Error::Domain)
    );
    assert!(matrix_exp_frechet(&a, &Matrix::new(0, 0, vec![]), 120).is_err());
}
