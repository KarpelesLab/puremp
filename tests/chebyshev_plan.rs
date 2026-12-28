//! Independent basis, moment, node and inverse checks.
#![cfg(all(feature = "numerics", feature = "fft"))]
use puremp::{ChebyshevPlan, ChebyshevSeries, Error, Float, RoundingMode::Nearest};

fn f(i: i32) -> Float {
    Float::from_f64(f64::from(i), 200, Nearest)
}
fn near(x: &Float, y: &Float) {
    assert!(
        (x - y).abs() < (y.abs() + f(1)).ldexp(-121),
        "{x:e} vs {y:e}"
    );
}

#[test]
fn reproduce_modes_and_quadrature_moments() {
    for n in [1usize, 2, 3, 4, 7, 8, 9, 12, 17, 24, 32, 33] {
        for closed in [false, true] {
            if n == 1 && closed {
                continue;
            }
            let (a, b) = (f(-1), f(1));
            let plan = if closed {
                ChebyshevPlan::lobatto(n, &a, &b, 128)
            } else {
                ChebyshevPlan::new(n, &a, &b, 128)
            }
            .unwrap();
            let weights = plan.quadrature_weights().unwrap();
            let nodes = plan.nodes();
            assert_eq!(plan.order(), n);
            assert_eq!(plan.interval(), (&a, &b));
            assert_eq!(nodes[0] == a, closed);
            assert_eq!(nodes[n - 1] == b, closed);
            assert!(nodes.windows(2).all(|p| p[0] < p[1]));
            for i in 0..n {
                assert_eq!(weights[i], weights[n - 1 - i]);
                assert!(weights[i] > f(0));
            }
            let mut powers = vec![f(1); n];
            for k in 0..n {
                let moment = if k % 2 == 0 {
                    f(2) / f(k as i32 + 1)
                } else {
                    f(0)
                };
                near(
                    &Float::checked_dot(&weights, &powers, 128, Nearest).unwrap(),
                    &moment,
                );
                for (x, v) in nodes.iter().zip(&mut powers) {
                    *v = &*v * x;
                }
            }
            // Independent analytic values of T_k for all basis vectors.
            for k in 0..n {
                let expected: Vec<_> = (0..n)
                    .rev()
                    .map(|j| {
                        let num = if closed { 2 * j } else { 2 * j + 1 };
                        let den = 2 * (n - usize::from(closed));
                        (f((k * num) as i32) / f(den as i32)).cospi(170, Nearest)
                    })
                    .collect();
                let s = plan.interpolate_values(&expected).unwrap();
                for (j, c) in s.coefficients().iter().enumerate() {
                    near(c, &f(i32::from(j == k)));
                }
                let mut c = vec![f(0); k + 1];
                c[k] = f(1);
                let mode = ChebyshevSeries::from_coefficients(&c, &a, &b, 128).unwrap();
                for (x, y) in plan.values(&mode).unwrap().iter().zip(expected) {
                    assert_eq!(x.precision(), 128);
                    near(x, &y);
                }
            }
        }
    }
}

#[test]
fn shifted_grid_and_endpoint_precision() {
    let (a, b) = (f(1).ldexp(-2000), f(7));
    let p = ChebyshevPlan::lobatto(17, &a, &b, 128).unwrap();
    assert_eq!(p.nodes()[0], a);
    assert_eq!(p.nodes()[16], b);
    let y = p.interpolate(|x| x * x).unwrap();
    assert_eq!(
        y,
        ChebyshevSeries::interpolate_lobatto(17, &a, &b, 128, |x| x * x).unwrap()
    );
    #[cfg(feature = "parallel")]
    assert_eq!(p.interpolate_parallel(|x| x * x).unwrap(), y);
    let d = p.values(&y.derivative().unwrap()).unwrap();
    for (x, dy) in p.nodes().iter().zip(d) {
        near(&dy, &x.ldexp(1));
    }
    near(&y.integral().unwrap(), &(f(343) / f(3)));
    let x = f(1).ldexp(700);
    let next = x.next_up();
    let width = &next - &x;
    let p = ChebyshevPlan::lobatto(33, &x, &next, 128).unwrap();
    let weights = p.quadrature_weights().unwrap();
    assert_eq!(Float::checked_sum(&weights, 128, Nearest).unwrap(), width);
    assert_eq!(
        p.interpolate(|v| (v - &x) / &width)
            .unwrap()
            .integral()
            .unwrap(),
        width.ldexp(-1)
    );
}

#[test]
fn check_limits_and_grid_compatibility() {
    let (a, b) = (f(0), f(1));
    assert!(matches!(
        ChebyshevPlan::lobatto(1, &a, &b, 128),
        Err(Error::Domain)
    ));
    assert!(matches!(
        ChebyshevPlan::lobatto(usize::MAX, &a, &b, 128),
        Err(Error::ResourceLimit)
    ));
    let plan = ChebyshevPlan::new(2, &a, &b, 128).unwrap();
    assert_eq!(plan.interpolate_values(&[]), Err(Error::Domain));
    assert_eq!(
        plan.interpolate_values(&[f(0), Float::nan(1)]),
        Err(Error::Domain)
    );
    assert_eq!(
        ChebyshevSeries::from_coefficients(&[], &a, &b, 128),
        Err(Error::Domain)
    );
    assert_eq!(
        ChebyshevSeries::from_coefficients(&[Float::infinity(16)], &a, &b, 128),
        Err(Error::Domain)
    );
    let s = ChebyshevSeries::from_coefficients(&[f(1), f(1), f(0)], &a, &b, 128).unwrap();
    assert_eq!(plan.values(&s), Err(Error::Domain));
    let s = ChebyshevSeries::from_coefficients(&[f(1)], &f(-1), &b, 128).unwrap();
    assert_eq!(plan.values(&s), Err(Error::Domain));
}
