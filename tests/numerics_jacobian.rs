//! Dual and finite difference Jacobians for nonlinear residuals.
#![cfg(all(feature = "linalg", feature = "numerics"))]
use puremp::{Dual, Error, Float, RoundingMode::Nearest, numerics::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 112, Nearest)
}
fn residual(x: &[Dual<Float>]) -> Vec<Dual<Float>> {
    x.iter()
        .enumerate()
        .map(|(i, t)| t.pow(2) - Dual::constant(f((i + 2) as f64)))
        .collect()
}
#[test]
fn auto_newton() {
    let x = vec![f(1.); 5];
    let t = f(1e-26);
    let r = solve_nonlinear(automatic_jacobian(residual), &x, 112, &t, 20).unwrap();
    for (i, v) in r.solution.iter().enumerate() {
        assert!((v * v - f((i + 2) as f64)).abs() < t);
    }
    #[cfg(feature = "parallel")]
    assert_eq!(
        r,
        solve_nonlinear(automatic_jacobian_parallel(residual), &x, 112, &t, 20).unwrap()
    );
}
#[test]
fn difference_scale_and_shape() {
    let x = [f(0.), f(0.3), f(1e100), f(13.)];
    let eval = |x: &[Float]| {
        vec![
            x[1].sin(x[1].precision(), Nearest),
            &x[2] * &x[3],
            &x[0] + &x[1],
        ]
    };
    let (v, j) = finite_difference_jacobian(eval, &x, 96).unwrap();
    assert_eq!(v.len(), 3);
    assert_eq!(j.rows(), 3);
    assert_eq!(j.cols(), 4);
    assert_eq!(*j.get(0, 1), x[1].cos(96, Nearest));
    assert_eq!(*j.get(1, 2), f(13.));
    assert_eq!(*j.get(1, 3), x[2].round(96, Nearest));
    assert_eq!(*j.get(2, 0), f(1.));
    #[cfg(feature = "parallel")]
    assert_eq!(
        (v, j),
        finite_difference_jacobian_parallel(eval, &x, 96).unwrap()
    );
    assert_eq!(
        finite_difference_jacobian(|x| if x[0].is_zero() { x.to_vec() } else { vec![] }, &x, 96),
        Err(Error::Domain)
    );
    assert_eq!(
        finite_difference_jacobian(|_| Err(Error::Overflow), &x, 96),
        Err(Error::Overflow)
    );
}
