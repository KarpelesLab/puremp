//! Variable-step BDF integration including rejections and stiff relaxation.
#![cfg(all(feature = "numerics", feature = "linalg"))]
use puremp::{
    Float, Matrix,
    RoundingMode::Nearest,
    numerics::{NumericalError as E, ode_bdf2, ode_bdf2_system},
};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
#[test]
fn relaxation_and_startup() {
    let mut times = vec![];
    let out = ode_bdf2_system(
        |t, y| {
            times.push(t.clone());
            let k = f(-1e11);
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
        64,
    )
    .unwrap();
    assert_eq!(times.len(), out.evaluations);
    assert!(times.contains(&f(0.5)));
    assert!(times.contains(&f(0.75)));
    assert!(out.value[0].abs() < f(1e-10));
    assert!((&out.value[1] - f(1.)).abs() < f(1e-10));
    assert!(out.error < f(1e-7));
}
#[test]
fn bidirectional_and_nonlinear() {
    for (a, b, y, expected) in [(0., 1., 1., 0.5), (1., 0., 0.5, 1.)] {
        let mut calls = 0;
        let result = ode_bdf2(
            |_, y| {
                calls += 1;
                (-(y * y), -(y + y))
            },
            &f(a),
            &f(b),
            &f(y),
            96,
            &f(5e-5),
            50000,
        )
        .unwrap();
        assert!((result.value - f(expected)).abs() < f(1e-4));
        assert!(result.error <= f(5e-5));
        assert_eq!(result.evaluations, calls);
    }
}
#[test]
fn quadratic_forcing_and_error_paths() {
    let r = ode_bdf2(
        |t, _| (t + t, f(0.)),
        &f(0.),
        &f(1.),
        &f(0.),
        96,
        &f(1e-18),
        100,
    )
    .unwrap();
    assert!((r.value - f(1.)).abs() < f(1e-18));
    let r = ode_bdf2(|_, _| panic!(), &f(2.), &f(2.), &f(3.), 96, &f(1e-6), 0).unwrap();
    assert_eq!(r.evaluations, 0);
    assert_eq!(r.value, f(3.));
    let mut calls = 0;
    let r = ode_bdf2(
        |_, y| {
            calls += 1;
            (-y, f(-1.))
        },
        &f(0.),
        &f(1.),
        &f(1.),
        96,
        &f(1e-8),
        13,
    );
    assert_eq!(r, Err(E::EvaluationLimit));
    assert_eq!(calls, 13);
    let r = ode_bdf2_system(
        |_, _| (vec![f(0.)], Matrix::new(0, 0, vec![])),
        &f(0.),
        &f(1.),
        &[f(0.)],
        96,
        &f(1e-8),
        100,
    );
    assert_eq!(r, Err(E::DimensionMismatch));
}
