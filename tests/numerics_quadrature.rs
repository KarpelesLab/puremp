//! Embedded quadrature exactness and double exponential endpoint singularities.
#![cfg(feature = "numerics")]
use puremp::{Error, Float, Int, RoundingMode::Nearest, numerics::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}
fn inverse_sqrt(x: &Float) -> Float {
    assert!(x > &f(0.) && x < &f(1.));
    x.recip_sqrt(x.precision(), Nearest)
}
#[test]
fn kronrod_moments() {
    let tol = Float::from_int_exp(&Int::ONE, -160, 192, Nearest);
    for power in 0..=13 {
        let mut calls = 0;
        let z = integrate_gauss_kronrod(
            |x| {
                calls += 1;
                x.pow(&f(power as f64), x.precision(), Nearest)
            },
            &f(0.),
            &f(1.),
            192,
            &tol,
            15,
        )
        .unwrap();
        let expected = Float::from_f64(1., 192, Nearest) / f((power + 1) as f64);
        assert_eq!(z.value, expected);
        assert_eq!(z.evaluations, calls);
        assert_eq!(calls, 15);
        assert!(z.error <= tol);
    }
    let x = integrate_gauss_kronrod(
        |x| x.exp(x.precision(), Nearest),
        &f(1.),
        &f(0.),
        128,
        &f(1e-26),
        4096,
    )
    .unwrap();
    assert!((x.value + f(1.).exp(128, Nearest) - f(1.)).abs() < f(1e-26));
    assert!(x.evaluations > 15);
}
#[test]
fn endpoint_singularities() {
    let mut count = 0;
    let x = integrate_tanh_sinh(
        |x| {
            count += 1;
            inverse_sqrt(x)
        },
        &f(0.),
        &f(1.),
        112,
        &f(1e-24),
        1000,
    )
    .unwrap();
    assert_eq!(x.evaluations, count);
    assert!((x.value - f(2.)).abs() < f(1e-24));
    let x = integrate_tanh_sinh(
        |x| (f(1.) - x).ln(x.precision(), Nearest),
        &f(1.),
        &f(0.),
        112,
        &f(1e-24),
        2000,
    )
    .unwrap();
    assert!((x.value - f(1.)).abs() < f(1e-24));
}
#[test]
fn invalid_inputs_and_budget() {
    let z = integrate_gauss_kronrod(|_| -> Float { panic!() }, &f(1.), &f(1.), 128, &f(1e-20), 0)
        .unwrap();
    assert!(z.value.is_zero());
    assert_eq!(
        integrate_gauss_kronrod(|x| x * x, &f(0.), &f(1.), 128, &f(1e-20), 14),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        integrate_tanh_sinh(|_| Float::nan(100), &f(0.), &f(1.), 128, &f(1e-20), 1),
        Err(Error::Domain)
    );
    assert_eq!(
        integrate_tanh_sinh(|x| x * x, &f(0.), &f(1.), 128, &f(1e-20), 4),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        integrate_gauss_kronrod(|x| x * x, &f(0.), &f(1.), 4, &f(1e-20), 20),
        Err(Error::NoConvergence)
    );
}
#[cfg(feature = "parallel")]
#[test]
fn ordered_parallel_samples() {
    let (a, b, t) = (f(0.), f(1.), f(1e-17));
    let eval = |x: &Float| x.exp(x.precision(), Nearest);
    let k = integrate_gauss_kronrod(eval, &a, &b, 100, &t, 1000).unwrap();
    let t_s = integrate_tanh_sinh(inverse_sqrt, &a, &b, 100, &t, 1000).unwrap();
    for n in [1, 2, 4] {
        puremp::parallel::with_threads(n, || {
            assert_eq!(
                integrate_gauss_kronrod_parallel(eval, &a, &b, 100, &t, 1000).unwrap(),
                k
            );
            assert_eq!(
                integrate_tanh_sinh_parallel(inverse_sqrt, &a, &b, 100, &t, 1000).unwrap(),
                t_s
            );
        });
    }
}
