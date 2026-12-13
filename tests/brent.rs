//! Bracket preservation, safeguarded steps and precision diagnostics.
#![cfg(feature = "numerics")]
use puremp::{
    Error, Float,
    RoundingMode::Nearest,
    numerics::{brent_root, minimize_brent},
};
fn f(x: f64) -> Float {
    Float::from_f64(x, 160, Nearest)
}
#[test]
fn roots_and_safeguards() {
    let t = f(1e-35);
    let mut calls = 0;
    let r = brent_root(
        |x| {
            calls += 1;
            x * x - f(2.)
        },
        &f(2.),
        &f(1.),
        150,
        &t,
        100,
    )
    .unwrap();
    assert!((&r.value - f(2.).sqrt(200, Nearest)).abs() <= t);
    assert_eq!(r.evaluations, calls);
    assert!(r.evaluations < 40);
    assert!(r.error <= t);
    let r = brent_root(|x| x.clone(), &f(0.), &f(1.), 100, &t, 1).unwrap();
    assert!(r.value.is_zero());
    let r = brent_root(
        |x| x.pow(&f(7.), x.precision(), Nearest),
        &f(-1.),
        &f(3.),
        150,
        &t,
        512,
    )
    .unwrap();
    assert!(r.value.abs() <= t);
    assert_eq!(
        brent_root(|x| x * x, &f(-1.), &f(2.), 100, &t, 30),
        Err(Error::Domain)
    );
    assert_eq!(
        brent_root(|x| x - f(0.3), &f(0.), &f(1.), 4, &t, 20),
        Err(Error::NoConvergence)
    );
}
#[test]
fn minimum_with_and_without_curvature() {
    let t = f(1e-35);
    let r = minimize_brent(
        |x| {
            let d = x - f(0.375);
            &d * &d + f(3.)
        },
        &f(5.),
        &f(-1.),
        150,
        &t,
        20,
    )
    .unwrap();
    assert!((&r.value - f(0.375)).abs() <= t);
    assert!(r.error <= t);
    let r = minimize_brent(|x| (x - f(-0.25)).abs(), &f(-1.), &f(2.), 150, &t, 300).unwrap();
    assert!((&r.value - f(-0.25)).abs() <= t);
    let r = minimize_brent(|x| -x, &f(-1.), &f(2.), 150, &t, 300).unwrap();
    assert_eq!(r.value, f(2.));
    let r = minimize_brent(|x| x.clone(), &f(2.), &f(2.), 150, &t, 1).unwrap();
    assert_eq!(r.evaluations, 1);
}
#[test]
fn errors_and_budget() {
    let t = f(1e-25);
    assert_eq!(
        brent_root(|x| x * x - f(2.), &f(0.), &f(2.), 96, &t, 2),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        minimize_brent(|x| x * x, &f(0.), &f(2.), 96, &t, 1),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        brent_root(|_| Float::nan(100), &f(-1.), &f(2.), 96, &t, 2),
        Err(Error::Domain)
    );
    assert_eq!(
        minimize_brent(|_| Err(Error::Overflow), &f(0.), &f(2.), 96, &t, 2),
        Err(Error::Overflow)
    );
}
