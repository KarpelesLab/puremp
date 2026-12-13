//! Limited-memory and bounded minimization, and nonlinear least squares.
#![cfg(feature = "numerics")]
use puremp::{
    Error, Float,
    RoundingMode::Nearest,
    numerics::{minimize_bounded, minimize_lbfgs},
};
fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}

#[test]
fn limited_memory_rosenbrock() {
    let obj = |x: &[Float]| {
        let a = f(1.) - &x[0];
        let b = &x[1] - &x[0] * &x[0];
        (
            &a * &a + f(100.) * &b * &b,
            vec![f(-2.) * a - f(400.) * &x[0] * &b, f(200.) * b],
        )
    };
    let x = [f(-1.2), f(1.)];
    let tol = f(1e-26);
    let out = minimize_lbfgs(obj, &x, 128, &tol, 250, 5).unwrap();
    assert!(out.gradient_norm <= tol && out.value < f(1e-51));
    assert_eq!(
        minimize_lbfgs(obj, &x, 128, &tol, 1, 5),
        Err(Error::ResourceLimit)
    );
    assert_eq!(minimize_lbfgs(obj, &x, 128, &tol, 1, 0), Err(Error::Domain));
}

#[test]
fn active_upper_and_fixed_coordinates() {
    let obj = |x: &[Float]| {
        assert!(x[0] >= f(0.) && x[0] <= f(1.) && x[1] >= f(-2.) && x[1] <= f(1.) && x[2] == f(3.));
        let a = &x[0] - f(4.);
        let b = &x[1] + f(1.);
        (
            &a * &a + f(3.) * &b * &b + &x[2],
            vec![f(2.) * a, f(6.) * b, f(1.)],
        )
    };
    let x = [f(0.5), f(0.), f(3.)];
    let tol = f(1e-22);
    let bounds = [(f(0.), f(1.)), (f(-2.), f(1.)), (f(3.), f(3.))];
    let out = minimize_bounded(obj, &x, &bounds, 128, &tol, 100).unwrap();
    assert_eq!(out.point[0], f(1.));
    assert!((&out.point[1] + f(1.)).abs() < tol);
    assert_eq!(out.point[2], f(3.));
    assert_eq!(out.value, f(12.));
    assert_eq!(
        minimize_bounded(obj, &x, &bounds[..2], 128, &tol, 10),
        Err(Error::Domain)
    );
    assert_eq!(
        minimize_bounded(obj, &[f(2.), f(0.), f(3.)], &bounds, 128, &tol, 10),
        Err(Error::Domain)
    );
}

#[cfg(feature = "linalg")]
#[test]
fn damped_least_squares() {
    use puremp::{Matrix, numerics::levenberg_marquardt};
    let obj = |x: &[Float]| {
        let u = &x[0] * &x[0];
        let d = &x[0] + &x[0];
        (
            vec![&u - f(3.), &u - f(5.)],
            Matrix::new(2, 1, vec![d.clone(), d]),
        )
    };
    let x = [f(0.01)];
    let tol = f(1e-25);
    let out = levenberg_marquardt(obj, &x, 128, &tol, 100).unwrap();
    assert!((&out.point[0] - f(2.)).abs() < tol);
    assert_eq!(out.value, f(1.));
    assert!(out.gradient_norm <= tol);
    assert_eq!(
        levenberg_marquardt(obj, &x, 128, &tol, 1),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        levenberg_marquardt(|_| (vec![], Matrix::new(0, 1, vec![])), &x, 128, &tol, 10),
        Err(Error::Domain)
    );
    let out = levenberg_marquardt(
        |x| {
            (
                vec![&x[0] + &x[1] - f(1.)],
                Matrix::new(1, 2, vec![f(1.), f(1.)]),
            )
        },
        &[f(0.), f(0.)],
        128,
        &tol,
        100,
    )
    .unwrap();
    assert!((&out.point[0] - f(0.5)).abs() < tol);
    assert!((&out.point[1] - f(0.5)).abs() < tol);
}
