//! Arbitrary-precision numerical methods compared with analytic solutions.
#![cfg(feature = "numerics")]

use puremp::{
    Float, Int,
    RoundingMode::Nearest,
    numerics::{NumericalError::*, integrate, solve_ivp},
};

const P: u64 = 140;
fn f(x: f64) -> Float {
    Float::from_f64(x, P, Nearest)
}

#[test]
fn quadrature_pi_and_reverse() {
    let zero = f(0.);
    let one = f(1.);
    let tolerance = f(1e-28);
    let quarter_pi = Float::pi(200, Nearest).mul(&f(0.25), 200, Nearest);
    for (a, b, expected) in [
        (&zero, &one, quarter_pi.clone()),
        (&one, &zero, quarter_pi.neg()),
    ] {
        let mut calls = 0;
        let result = integrate(
            |x| {
                calls += 1;
                let w = x.precision();
                assert!(w > P);
                assert!(*x >= zero && *x <= one);
                one.div(&one.add(&x.mul(x, w, Nearest), w, Nearest), w, Nearest)
            },
            a,
            b,
            P,
            &tolerance,
            10000,
        )
        .unwrap();
        assert_eq!(result.value.precision(), P);
        assert!(result.value.sub(&expected, P, Nearest).abs() < tolerance);
        assert!(result.error <= tolerance);
        assert_eq!(result.evaluations, calls);
        assert!(calls <= 10000);
    }
}

#[test]
fn oscillation_hidden_on_first_dyadic_grids() {
    // The 1-, 2- and 4-panel grids sample only maxima of cos(8πx).
    let frequency = Float::pi(200, Nearest).mul(&f(8.), 200, Nearest);
    let tolerance = f(1e-20);
    let result = integrate(
        |x| {
            x.mul(&frequency, x.precision(), Nearest)
                .cos(x.precision(), Nearest)
        },
        &f(0.),
        &f(1.),
        P,
        &tolerance,
        5000,
    )
    .unwrap();
    assert!(result.value.abs() < tolerance);
}

#[test]
fn short_interval_far_from_zero() {
    let a = Float::from_int(&Int::ONE.mul_2k(400), 500, Nearest);
    let b = a.add(&f(1.), 500, Nearest);
    let result = integrate(
        |x| x.sub(&a, x.precision(), Nearest),
        &a,
        &b,
        P,
        &f(1e-30),
        100,
    )
    .unwrap();
    assert_eq!(result.value, f(0.5));
}

#[test]
fn oscillator_forward_and_backward() {
    let zero = f(0.);
    let one = f(1.);
    let tolerance = f(1e-28);
    let mut calls = 0;
    let mut rhs = |t: &Float, state: &[Float]| {
        calls += 1;
        assert_eq!(t.precision(), state[0].precision());
        vec![state[1].clone(), state[0].neg()]
    };
    let initial = [one.clone(), zero.clone()];
    let result = solve_ivp(&mut rhs, &zero, &one, &initial, P, &tolerance, 20000).unwrap();
    assert!(
        result.value[0]
            .sub(&one.cos(200, Nearest), P, Nearest)
            .abs()
            < tolerance
    );
    assert!(
        result.value[1]
            .add(&one.sin(200, Nearest), P, Nearest)
            .abs()
            < tolerance
    );
    let back = solve_ivp(&mut rhs, &one, &zero, &result.value, P, &tolerance, 20000).unwrap();
    assert_eq!(calls, result.evaluations + back.evaluations);
    assert!(back.value[0].sub(&one, P, Nearest).abs() < tolerance);
    assert!(back.value[1].abs() < tolerance);
    assert!(result.error <= tolerance && back.error <= tolerance);
}

#[test]
fn cancellation_in_initial_state() {
    // Rounding the initial state to output precision would erase the answer.
    let tiny = f(1.).div(
        &Float::from_int(&Int::ONE.mul_2k(250), 300, Nearest),
        300,
        Nearest,
    );
    let initial = f(1.).add(&tiny, 300, Nearest);
    let result = solve_ivp(
        |_, _| vec![f(-1.)],
        &f(0.),
        &f(1.),
        &[initial],
        P,
        &f(1e-90),
        100,
    )
    .unwrap();
    assert!(result.value[0].sub(&tiny, P, Nearest).abs() < f(1e-90));
}

#[test]
fn nonautonomous_equation() {
    // y' = t², y(-1) = 10, so y(2) = 13.
    let result = solve_ivp(
        |t, _| vec![t.mul(t, t.precision(), Nearest)],
        &f(-1.),
        &f(2.),
        &[f(10.)],
        P,
        &f(1e-25),
        1000,
    )
    .unwrap();
    assert!(result.value[0].sub(&f(13.), P, Nearest).abs() < f(1e-25));
}

#[test]
fn zero_length_and_limits() {
    let zero = f(0.);
    let one = f(1.);
    let tol = f(1e-25);
    let same = integrate(|_| unreachable!(), &one, &one, P, &tol, 0).unwrap();
    assert!(same.value.is_zero());
    assert_eq!(same.evaluations, 0);
    let same = solve_ivp(|_, _| unreachable!(), &one, &one, &[f(3.)], P, &tol, 0).unwrap();
    assert_eq!(same.value, [f(3.)]);
    assert_eq!(same.evaluations, 0);
    let mut calls = 0;
    let too_few = integrate(
        |x| {
            calls += 1;
            x.clone()
        },
        &zero,
        &one,
        P,
        &tol,
        4,
    );
    assert_eq!(too_few, Err(EvaluationLimit));
    assert!(calls <= 4);
    calls = 0;
    let too_few = solve_ivp(
        |_, y| {
            calls += 1;
            y.to_vec()
        },
        &zero,
        &one,
        &[f(1.)],
        P,
        &tol,
        10,
    );
    assert_eq!(too_few, Err(EvaluationLimit));
    assert!(calls <= 10);
    assert_eq!(
        integrate(
            |x| x.mul(x, x.precision(), Nearest),
            &zero,
            &one,
            4,
            &tol,
            100
        ),
        Err(InsufficientPrecision)
    );
}

#[test]
fn invalid_inputs_and_callbacks() {
    let zero = f(0.);
    let one = f(1.);
    let tol = f(1e-24);
    for bad in [zero.clone(), f(-1.), Float::infinity(P), Float::nan(P)] {
        assert_eq!(
            integrate(|_| unreachable!(), &zero, &one, P, &bad, 100),
            Err(InvalidTolerance)
        );
    }
    assert_eq!(
        integrate(|_| unreachable!(), &zero, &one, 0, &tol, 100),
        Err(InvalidPrecision)
    );
    assert_eq!(
        integrate(|_| unreachable!(), &zero, &Float::infinity(P), P, &tol, 100),
        Err(NonFinite)
    );
    assert_eq!(
        integrate(|_| Float::nan(P), &zero, &one, P, &tol, 100),
        Err(NonFinite)
    );
    assert_eq!(
        solve_ivp(|_, _| vec![], &zero, &one, &[f(1.)], P, &tol, 100),
        Err(DimensionMismatch)
    );
    assert_eq!(
        solve_ivp(|_, _| vec![], &zero, &one, &[], P, &tol, 100),
        Err(DimensionMismatch)
    );
    assert_eq!(
        solve_ivp(
            |_, _| vec![Float::infinity(P)],
            &zero,
            &one,
            &[f(1.)],
            P,
            &tol,
            100
        ),
        Err(NonFinite)
    );
}

#[test]
fn numerical_errors_propagate_through_crate_results() {
    use puremp::Error;
    fn square_integral(precision: u64, budget: usize) -> puremp::Result<Float> {
        Ok(integrate(
            |x| x.mul(x, x.precision(), Nearest),
            &f(0.),
            &f(1.),
            precision,
            &f(1e-20),
            budget,
        )?
        .value)
    }
    assert_eq!(square_integral(0, 100), Err(Error::Domain));
    assert_eq!(square_integral(100, 1), Err(Error::ResourceLimit));
    assert_eq!(square_integral(4, 100), Err(Error::NoConvergence));
    assert_eq!(square_integral(P, 100), Ok(f(1.).div(&f(3.), P, Nearest)));
}

#[test]
fn bfgs_rosenbrock_and_budget() {
    use puremp::{Error, numerics::minimize_bfgs};
    let mut calls = 0;
    let tol = f(1e-30);
    let result = minimize_bfgs(
        |x| {
            calls += 1;
            assert!(x[0].precision() > P);
            let a = f(1.) - x[0].clone();
            let b = x[1].clone() - &x[0] * &x[0];
            let value = &a * &a + f(100.) * (&b * &b);
            let grad = vec![f(-2.) * a - f(400.) * x[0].clone() * b.clone(), f(200.) * b];
            (value, grad)
        },
        &[f(-1.2), f(1.)],
        P,
        &tol,
        200,
    )
    .unwrap();
    assert_eq!(result.evaluations, calls);
    assert!(result.gradient_norm <= tol && result.value < f(1e-55));
    for x in result.point {
        assert_eq!(x.precision(), P);
        assert!((x - f(1.)).abs() < f(1e-28));
    }
    let x = [f(0.)];
    let linear = |x: &[Float]| (x[0].clone(), vec![f(1.)]);
    assert_eq!(
        minimize_bfgs(linear, &x, P, &tol, 4),
        Err(Error::ResourceLimit)
    );
    assert_eq!(minimize_bfgs(linear, &[], P, &tol, 10), Err(Error::Domain));
    assert_eq!(minimize_bfgs(linear, &x, 0, &tol, 10), Err(Error::Domain));
    assert_eq!(
        minimize_bfgs(linear, &x, 1 << 30, &tol, 10),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        minimize_bfgs(|_| (f(0.), vec![]), &x, P, &tol, 10),
        Err(Error::Domain)
    );
    assert_eq!(
        minimize_bfgs(|_| (Float::nan(P), vec![f(0.)]), &x, P, &tol, 10),
        Err(Error::Domain)
    );
    assert_eq!(
        minimize_bfgs(|_| Err(Error::Overflow), &x, P, &tol, 10),
        Err(Error::Overflow)
    );
}

#[cfg(feature = "linalg")]
#[test]
fn damped_newton_system_checks_rounded_solution() {
    use puremp::{Error, Matrix, numerics::solve_nonlinear};
    let system = |x: &[Float]| {
        let r = vec![&x[0] * &x[0] + &x[1] * &x[1] - f(4.), &x[0] - &x[1]];
        let j = Matrix::new(2, 2, vec![&x[0] + &x[0], &x[1] + &x[1], f(1.), f(-1.)]);
        Ok((r, j))
    };
    let x = [f(0.01), f(0.01)];
    let tol = f(1e-32);
    let out = solve_nonlinear(system, &x, P, &tol, 32).unwrap();
    assert!(out.residual <= tol);
    for v in out.solution {
        assert_eq!(v.precision(), P);
        assert!((v - f(2.).sqrt(P, Nearest)).abs() < tol);
    }
    assert_eq!(
        solve_nonlinear(system, &x, 12, &tol, 32),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        solve_nonlinear(system, &x, P, &tol, 1),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        solve_nonlinear(system, &[f(0.), f(0.)], P, &tol, 10),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        solve_nonlinear(
            |_| (vec![f(0.)], Matrix::new(1, 1, vec![f(1.)])),
            &x,
            P,
            &tol,
            10
        ),
        Err(Error::Domain)
    );
}
