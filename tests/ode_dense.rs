//! Adaptive cubic interpolation and scalar event location.
#![cfg(feature = "numerics")]
use puremp::{
    Float,
    RoundingMode::Nearest,
    numerics::{EventDirection::*, NumericalError as E, ode_dopri5_dense, ode_dopri5_system},
};
fn f(x: f64) -> Float {
    Float::from_f64(x, 112, Nearest)
}
#[test]
fn constant_acceleration_both_directions() {
    for forward in [true, false] {
        let (a, b, y) = if forward {
            (f(0.), f(2.), [f(2.), f(0.)])
        } else {
            (f(2.), f(0.), [f(-2.), f(-4.)])
        };
        let rhs = |_: &Float, y: &[Float]| vec![y[1].clone(), f(-2.)];
        let tol = f(1e-18);
        let path = ode_dopri5_dense(rhs, &a, &b, &y, 112, &tol, 64).unwrap();
        assert_eq!(
            path.estimate,
            ode_dopri5_system(rhs, &a, &b, &y, 112, &tol, 64).unwrap()
        );
        for t in [0., 0.125, 0.75, 1.125, 2.] {
            let state = path.at(&f(t)).unwrap().unwrap();
            assert!((&state[0] - f(2. - t * t)).abs() < f(1e-32));
            assert!((&state[1] - f(-2. * t)).abs() < f(1e-32));
        }
        assert_eq!(path.at(&f(-1.)).unwrap(), None);
        assert_eq!(path.at(&f(3.)).unwrap(), None);
        let event = |_: &Float, y: &[Float]| y[0].clone();
        let hit = path
            .first_event(event, if forward { Falling } else { Rising }, &tol, 90)
            .unwrap()
            .unwrap();
        assert!(hit.bracket_width <= tol);
        assert!((&hit.time - f(2.).sqrt(112, Nearest)).abs() < tol);
        assert_eq!(
            path.first_event(event, if forward { Rising } else { Falling }, &tol, 90)
                .unwrap(),
            None
        );
        assert_eq!(
            path.first_event(event, Any, &tol, 3),
            Err(E::EvaluationLimit)
        );
    }
}
#[test]
fn accepted_nodes_and_singleton() {
    let zero = f(0.);
    let one = f(1.);
    let tol = f(1e-9);
    let path = ode_dopri5_dense(
        |_, _| panic!(),
        &one,
        &one,
        core::slice::from_ref(&zero),
        80,
        &tol,
        0,
    )
    .unwrap();
    assert_eq!(path.times().len(), 1);
    assert_eq!(path.at(&one).unwrap().unwrap(), [f(0.)]);
    assert_eq!(
        path.first_event(|_, y| y[0].clone(), Any, &tol, 1)
            .unwrap()
            .unwrap()
            .time,
        one
    );
    let p = ode_dopri5_dense(
        |_, y| vec![-&y[0]],
        &zero,
        &one,
        core::slice::from_ref(&one),
        96,
        &tol,
        5000,
    )
    .unwrap();
    assert!(p.times().len() > 2);
    assert_eq!(p.at(&one).unwrap().unwrap(), p.estimate.value);
    assert_eq!(
        p.first_event(|_, _| Float::nan(96), Any, &tol, 2),
        Err(E::NonFinite)
    );
    assert_eq!(
        p.first_event(|_, _| f(0.), Any, &zero, 2),
        Err(E::InvalidTolerance)
    );
}
