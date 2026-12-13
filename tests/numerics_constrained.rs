//! Constrained local optimization with nonlinear equalities and inequalities.
#![cfg(feature = "numerics")]
use puremp::{
    Error, Float,
    RoundingMode::Nearest,
    numerics::{Constraint::*, minimize_constrained},
};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn equality_active_and_slack() {
    // Minimize x² + y² subject to x+y=3, x >= 2 and y >= -10.
    let mut count = 0;
    let tol = f(1e-18);
    let ans = minimize_constrained(
        |x| {
            count += 1;
            let (x, y) = (&x[0], &x[1]);
            (
                x * x + y * y,
                vec![x + x, y + y],
                vec![
                    Equal(x + y - f(3.), vec![f(1.), f(1.)]),
                    LessEqual(f(2.) - x, vec![f(-1.), f(0.)]),
                    LessEqual(f(-10.) - y, vec![f(0.), f(-1.)]),
                ],
            )
        },
        &[f(0.), f(0.)],
        96,
        &tol,
        2000,
    )
    .unwrap();
    assert_eq!(count, ans.evaluations);
    assert!(ans.violation <= tol && ans.stationarity <= tol && ans.complementarity <= tol);
    assert!((&ans.point[0] - f(2.)).abs() < tol);
    assert!((&ans.point[1] - f(1.)).abs() < f(3e-18));
    assert!((&ans.multipliers[0] + f(2.)).abs() < f(1e-16));
    assert!((&ans.multipliers[1] - f(2.)).abs() < f(1e-16));
    assert!(ans.multipliers[2].is_zero());
}

#[test]
fn nonlinear_unit_disk() {
    // Minimize (x−3)² + (y−4)² on the unit disk.
    let ans = minimize_constrained(
        |x| {
            let (u, v) = (&x[0] - f(3.), &x[1] - f(4.));
            (
                &u * &u + &v * &v,
                vec![&u + &u, &v + &v],
                vec![LessEqual(
                    &x[0] * &x[0] + &x[1] * &x[1] - f(1.),
                    vec![&x[0] + &x[0], &x[1] + &x[1]],
                )],
            )
        },
        &[f(0.), f(0.)],
        96,
        &f(1e-14),
        1200,
    )
    .unwrap();
    assert!((&ans.point[0] - f(3.) / f(5.)).abs() < f(1e-13));
    assert!((&ans.point[1] - f(4.) / f(5.)).abs() < f(1e-13));
    assert!((&ans.value - f(16.)).abs() < f(1e-13));
}

#[test]
fn validation_and_budget() {
    let x = [f(0.)];
    let tol = f(1e-14);
    assert_eq!(
        minimize_constrained(
            |_| (f(0.), vec![f(0.)], vec![Equal(f(0.), vec![])]),
            &x,
            96,
            &tol,
            100
        ),
        Err(Error::Domain)
    );
    let mut calls = 0;
    let err = minimize_constrained(
        |_| {
            calls += 1;
            (f(0.), vec![f(0.)], vec![Equal(f(1.), vec![f(0.)])])
        },
        &x,
        96,
        &tol,
        9,
    );
    assert_eq!(err, Err(Error::ResourceLimit));
    assert_eq!(calls, 9);
    let ans = minimize_constrained(|_| (f(1.), vec![f(0.)], vec![]), &x, 96, &tol, 1).unwrap();
    assert_eq!(ans.evaluations, 1);
    let err = minimize_constrained(|_| Err(Error::Parse), &x, 96, &tol, 1);
    assert_eq!(err, Err(Error::Parse));
}
