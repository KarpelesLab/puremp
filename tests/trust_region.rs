//! Trust-region Newton steps and constrained nonlinear least squares.
#![cfg(all(feature = "numerics", feature = "linalg"))]
use puremp::{
    Error, Float, Matrix,
    RoundingMode::Nearest,
    numerics::{Constraint::*, constrained_least_squares, minimize_trust_region},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 112, Nearest)
}

#[test]
fn quadratic_radius_and_exact_newton_step() {
    let objective = |p: &[Float]| {
        let (u, v) = (&p[0] - f(1.), &p[1] + f(4.));
        let g = vec![&u * f(4.) + &v, &u + &v * f(3.)];
        (
            (&u * &g[0] + &v * &g[1]) * f(0.5),
            g,
            Matrix::new(2, 2, vec![f(4.), f(1.), f(1.), f(3.)]),
        )
    };
    let result =
        minimize_trust_region(objective, &[f(0.), f(0.)], &f(10.), 112, &f(1e-28), 3).unwrap();
    assert_eq!(result.point, [f(1.), f(-4.)]);
    assert!(result.value.is_zero());
    assert!(result.gradient_norm.is_zero());
    let mut calls = 0;
    let result = minimize_trust_region(
        |x| {
            calls += 1;
            objective(x)
        },
        &[f(0.), f(0.)],
        &f(0.01),
        112,
        &f(1e-28),
        30,
    )
    .unwrap();
    assert_eq!(calls, result.evaluations);
    assert!(calls > 3);
    assert_eq!(result.point, [f(1.), f(-4.)]);
}

#[test]
fn rosenbrock_narrow_valley() {
    let result = minimize_trust_region(
        |p| {
            let (x, y) = (&p[0], &p[1]);
            let u = x - f(1.);
            let v = y - x * x;
            let g = vec![&u + &u - x * &v * f(400.), &v * f(200.)];
            let cross = x * f(-400.);
            let h = Matrix::new(
                2,
                2,
                vec![
                    x * x * f(800.) - &v * f(400.) + f(2.),
                    cross.clone(),
                    cross,
                    f(200.),
                ],
            );
            Ok((&u * &u + &v * &v * f(100.), g, h))
        },
        &[f(-1.2), f(1.)],
        &f(1.),
        112,
        &f(1e-24),
        100,
    )
    .unwrap();
    assert!(result.gradient_norm <= f(1e-24));
    assert!((&result.point[0] - f(1.)).abs() < f(1e-22));
    assert!((&result.point[1] - f(1.)).abs() < f(1e-22));
}

#[test]
fn indefinite_hessian_and_rejected_trials() {
    // The initial negative curvature sends a long trial step to the boundary.
    let mut seen = Vec::new();
    let result = minimize_trust_region(
        |p| {
            let x = &p[0];
            seen.push(x.clone());
            let v = x * x - f(1.);
            (
                &v * &v,
                vec![x * &v * f(4.)],
                Matrix::new(1, 1, vec![x * x * f(12.) - f(4.)]),
            )
        },
        &[f(0.25)],
        &f(4.),
        112,
        &f(1e-25),
        50,
    )
    .unwrap();
    assert_eq!(seen[1], f(4.25));
    assert_eq!(seen[2], f(1.25));
    assert_eq!(seen.len(), result.evaluations);
    assert!((&result.point[0] - f(1.)).abs() < f(1e-25));
}

#[test]
fn invalid_models_and_evaluation_limit() {
    let tol = f(1e-18);
    let model = |_: &[Float]| (f(1.), vec![f(1.)], Matrix::new(1, 1, vec![f(1.)]));
    for bad in [f(0.), f(-1.), Float::nan(112)] {
        assert_eq!(
            minimize_trust_region(model, &[f(0.)], &bad, 112, &tol, 10),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        minimize_trust_region(model, &[f(0.), f(0.)], &f(1.), 112, &tol, 10),
        Err(Error::Domain)
    );
    let asym = |_: &[Float]| {
        (
            f(0.),
            vec![f(0.), f(0.)],
            Matrix::new(2, 2, vec![f(1.), f(0.), f(1.), f(1.)]),
        )
    };
    assert_eq!(
        minimize_trust_region(asym, &[f(0.), f(0.)], &f(1.), 112, &tol, 10),
        Err(Error::Domain)
    );
    for limit in [0, 1, 4] {
        let mut count = 0;
        assert_eq!(
            minimize_trust_region(
                |x| {
                    count += 1;
                    model(x)
                },
                &[f(0.)],
                &f(1.),
                112,
                &tol,
                limit
            ),
            Err(Error::ResourceLimit)
        );
        assert_eq!(count, limit);
    }
    let third = |p: &[Float]| {
        let x = &p[0];
        (
            x * x * f(1.5) - x,
            vec![x * f(3.) - f(1.)],
            Matrix::new(1, 1, vec![f(3.)]),
        )
    };
    assert_eq!(
        minimize_trust_region(third, &[f(0.)], &f(1.), 8, &tol, 10),
        Err(Error::NoConvergence)
    );
}

#[test]
fn nonlinear_residual_with_active_bound() {
    // Minimize ½(x²-4)² subject to x≤1.5 and x≥0.
    let tol = f(1e-15);
    let mut count = 0;
    let result = constrained_least_squares(
        |p| {
            count += 1;
            let x = &p[0];
            Ok((
                vec![x * x - f(4.)],
                Matrix::new(1, 1, vec![x + x]),
                vec![
                    LessEqual(x - f(1.5), vec![f(1.)]),
                    LessEqual(-x, vec![f(-1.)]),
                ],
            ))
        },
        &[f(1.)],
        112,
        &tol,
        2000,
    )
    .unwrap();
    assert_eq!(count, result.evaluations);
    assert!((&result.point[0] - f(1.5)).abs() < tol);
    assert!((&result.value - f(1.53125)).abs() < f(1e-14));
    assert!((&result.multipliers[0] - f(5.25)).abs() < f(1e-14));
    assert!(result.multipliers[1].is_zero());
    assert!(result.violation <= tol && result.complementarity <= tol && result.stationarity <= tol);
}

#[test]
fn rectangular_fit_with_equality() {
    // r=(x−1,y−2,x+y−3) with x+y=2 gives (0.5,1.5).
    let tol = f(1e-16);
    let result = constrained_least_squares(
        |p| {
            let (x, y) = (&p[0], &p[1]);
            (
                vec![x - f(1.), y - f(2.), x + y - f(3.)],
                Matrix::new(3, 2, vec![f(1.), f(0.), f(0.), f(1.), f(1.), f(1.)]),
                vec![Equal(x + y - f(2.), vec![f(1.), f(1.)])],
            )
        },
        &[f(1.), f(1.)],
        112,
        &tol,
        2000,
    )
    .unwrap();
    assert!((&result.point[0] - f(0.5)).abs() < tol && (&result.point[1] - f(1.5)).abs() < tol);
    assert!((&result.value - f(0.75)).abs() < f(1e-15));
}

#[test]
fn constrained_residual_contract() {
    let fit = |_: &[Float]| (vec![f(1.)], Matrix::new(1, 1, vec![f(1.)]), vec![]);
    assert_eq!(
        constrained_least_squares(fit, &[f(0.), f(0.)], 112, &f(1e-15), 10),
        Err(Error::Domain)
    );
    assert_eq!(
        constrained_least_squares(fit, &[f(0.)], 112, &f(1e-15), 1),
        Err(Error::ResourceLimit)
    );
    let mut calls = 0;
    let changed = constrained_least_squares(
        |_| {
            calls += 1;
            (
                vec![f(1.); calls],
                Matrix::new(calls, 1, vec![f(1.); calls]),
                vec![],
            )
        },
        &[f(0.)],
        112,
        &f(1e-15),
        10,
    );
    assert_eq!(changed, Err(Error::Domain));
    assert_eq!(calls, 2);
}

#[test]
fn cancellation_does_not_fake_least_squares_stationarity() {
    // At x = 0, Jᵀr = 2^1000 + 1 − 2^1000 = 1. Rounding the partial
    // sum instead of the full dot product would report a zero gradient.
    let large = f(1.).checked_ldexp(1000).unwrap();
    let model = |x: &[Float]| {
        (
            vec![&x[0] + &large, &x[0] + f(1.), &x[0] - &large],
            Matrix::new(3, 1, vec![f(1.); 3]),
        )
    };
    let lm = puremp::numerics::levenberg_marquardt(model, &[f(0.)], 112, &f(1.), 1).unwrap();
    assert_eq!(lm.gradient_norm, f(1.));
    let constrained = constrained_least_squares(
        |x| {
            let (r, j) = model(x);
            (r, j, vec![])
        },
        &[f(0.)],
        112,
        &f(1.),
        1,
    )
    .unwrap();
    assert_eq!(constrained.stationarity, f(1.));
}
