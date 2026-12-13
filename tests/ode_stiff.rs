//! Adaptive implicit integration across fast and slow time scales.
#![cfg(all(feature = "numerics", feature = "linalg"))]
use puremp::{
    Float, Matrix,
    RoundingMode::Nearest,
    numerics::{NumericalError as E, ode_sdirk2, ode_sdirk2_system},
};
fn f(v: f64) -> Float {
    Float::from_f64(v, 96, Nearest)
}
#[test]
fn fast_relaxation() {
    let mut count = 0;
    let out = ode_sdirk2_system(
        |t, y| {
            count += 1;
            let k = f(-1e9);
            (
                vec![&k * &y[0], &k * (&y[1] - t) + f(1.)],
                Matrix::new(2, 2, vec![k.clone(), f(0.), f(0.), k]),
            )
        },
        &f(0.),
        &f(1.),
        &[f(1.), f(0.)],
        96,
        &f(1e-7),
        48,
    )
    .unwrap();
    assert_eq!(out.evaluations, count);
    assert!(out.value[0].abs() < f(1e-12));
    assert_eq!(out.value[1], f(1.));
    assert!(out.error < f(1e-7));
}
#[test]
fn nonlinear_bidirectional() {
    for (a, b, y, want) in [(0., 1., 1., 0.5), (1., 0., 0.5, 1.)] {
        let mut count = 0;
        let out = ode_sdirk2(
            |_, y| {
                count += 1;
                (-(y * y), -(y + y))
            },
            &f(a),
            &f(b),
            &f(y),
            96,
            &f(1e-5),
            20000,
        )
        .unwrap();
        assert_eq!(out.evaluations, count);
        assert!((out.value - f(want)).abs() < f(2e-5));
        assert!(out.error <= f(1e-5));
    }
}
#[test]
fn callback_errors_and_budget() {
    let init = [f(2.)];
    let tol = f(1e-6);
    let z = f(0.);
    let b = f(1.);
    let mut c = 0;
    let r = ode_sdirk2(
        |_, y| {
            c += 1;
            (-y, f(-1.))
        },
        &z,
        &b,
        &init[0],
        64,
        &tol,
        5,
    );
    assert_eq!(r, Err(E::EvaluationLimit));
    assert_eq!(c, 5);
    assert_eq!(
        ode_sdirk2_system(
            |_, _| (vec![f(0.)], Matrix::new(0, 0, vec![])),
            &z,
            &b,
            &init,
            64,
            &tol,
            7
        ),
        Err(E::DimensionMismatch)
    );
    assert_eq!(
        ode_sdirk2(|_, _| (f(0.), Float::nan(16)), &z, &b, &z, 64, &tol, 20),
        Err(E::NonFinite)
    );
    assert_eq!(
        ode_sdirk2(|_, _| panic!(), &z, &z, &init[0], 64, &tol, 0)
            .unwrap()
            .value,
        f(2.)
    );
}
