//! Step rejection, endpoint direction and diagnostics for adaptive RK.
#![cfg(feature = "numerics")]
use puremp::{
    Float,
    RoundingMode::Nearest,
    numerics::{NumericalError as E, ode_dopri5, ode_dopri5_system},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn accepted_and_rejected_steps_reuse_the_initial_derivative() {
    let mut calls = 0;
    let mut starts = 0;
    let out = ode_dopri5(
        |t, y| {
            calls += 1;
            if t.is_zero() {
                starts += 1;
            }
            y.clone()
        },
        &f(0.),
        &f(1.),
        &f(1.),
        80,
        &f(1e-9),
        5000,
    )
    .unwrap();
    assert_eq!(calls, out.evaluations);
    assert!(calls > 7);
    assert_eq!(starts, 1);
    assert_eq!((calls - 1) % 6, 0);
    assert!(out.error <= f(1e-9));
    assert!((out.value.to_f64() - core::f64::consts::E).abs() < 1e-9);

    let mut calls = 0;
    let e = ode_dopri5(
        |_, y| {
            calls += 1;
            y.clone()
        },
        &f(0.),
        &f(1.),
        &f(1.),
        80,
        &f(1e-9),
        12,
    );
    assert_eq!(e, Err(E::EvaluationLimit));
    assert_eq!(calls, 7);
}

#[test]
fn backwards_oscillator_and_time_dependent_polynomial() {
    let out = ode_dopri5_system(
        |_, x| vec![x[1].clone(), -x[0].clone()],
        &f(1.),
        &f(0.),
        &[f(0.), f(1.)],
        80,
        &f(1e-8),
        5000,
    )
    .unwrap();
    assert!((out.value[0].to_f64() + 1f64.sin()).abs() < 1e-8);
    assert!((out.value[1].to_f64() - 1f64.cos()).abs() < 1e-8);

    let out = ode_dopri5(|t, _| t * t * t, &f(2.), &f(0.), &f(4.), 80, &f(1e-22), 7).unwrap();
    assert!(out.value.abs() < f(1e-22));
    assert_eq!(out.evaluations, 7);
}

#[test]
fn diagnostics() {
    let (a, b, tol) = (f(0.), f(1.), f(1e-8));
    let result = ode_dopri5(|_, _| panic!(), &a, &a, &b, 80, &tol, 0).unwrap();
    assert_eq!(result.value, b);
    assert_eq!(result.evaluations, 0);
    assert_eq!(
        ode_dopri5(|_, _| panic!(), &a, &a, &f(1.25), 1, &tol, 0),
        Err(E::InsufficientPrecision)
    );
    assert_eq!(
        ode_dopri5_system(
            |_, _| vec![],
            &a,
            &b,
            core::slice::from_ref(&a),
            80,
            &tol,
            7
        ),
        Err(E::DimensionMismatch)
    );
    assert_eq!(
        ode_dopri5(|_, _| Float::nan(1), &a, &b, &b, 80, &tol, 7),
        Err(E::NonFinite)
    );
    assert_eq!(
        ode_dopri5(|_, _| panic!(), &a, &b, &b, 80, &a, 7),
        Err(E::InvalidTolerance)
    );
    assert_eq!(
        ode_dopri5(|_, _| panic!(), &a, &b, &b, u64::MAX, &tol, 7),
        Err(E::InvalidPrecision)
    );
}
