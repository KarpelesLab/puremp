//! Chebyshev interpolants, their derivatives, and unweighted integrals.
#![cfg(all(feature = "numerics", feature = "fft"))]

use puremp::{ChebyshevSeries, Error, Float, Int, RoundingMode::Nearest};

fn f(n: i32) -> Float {
    Float::from_int(&Int::from(n), 192, Nearest)
}

fn close(value: Float, want: Float) {
    assert_eq!(value.precision(), 128);
    assert!(
        (&value - &want).abs() < f(1).ldexp(-112),
        "{value:e} vs {want:e}"
    );
}

#[test]
fn cubic_on_a_shifted_interval() {
    let a = f(-1);
    let b = f(3);
    for n in [4, 5, 8, 17] {
        let mut previous = a.clone();
        let mut count = 0;
        let p = ChebyshevSeries::interpolate(n, &a, &b, 128, |x| {
            assert!(x > &previous && x < &b);
            assert!(x.precision() > 128);
            previous = x.clone();
            count += 1;
            x * x * x - f(2) * x + f(5)
        })
        .unwrap();
        assert_eq!(count, n);
        assert_eq!((p.order(), p.precision()), (n, 128));
        assert_eq!(p.interval(), (&a, &b));
        // x = 1 + 2t makes x³ − 2x + 5 = 10 + 8T₁(t) + 6T₂(t) + 2T₃(t).
        for (k, c) in p.coefficients().iter().enumerate() {
            let expected = [10, 8, 6, 2].get(k).copied().unwrap_or_default();
            assert!(c.precision() > 128);
            assert!((c - f(expected)).abs() < f(1).ldexp(-145));
        }
        let first = p.derivative().unwrap();
        let second = first.derivative().unwrap();
        assert_eq!(first.order(), n - 1);
        for i in -4..=12 {
            let x = f(i).ldexp(-2);
            close(p.eval(&x).unwrap(), &x * &x * &x - f(2) * &x + f(5));
            close(first.eval(&x).unwrap(), f(3) * &x * &x - f(2));
            close(second.eval(&x).unwrap(), f(6) * &x);
        }
        close(p.integral().unwrap(), f(32));
        close(
            first.integral().unwrap(),
            p.eval(&b).unwrap() - p.eval(&a).unwrap(),
        );
    }
}

#[test]
fn order_one_uses_midpoint_and_has_zero_derivative() {
    let p = ChebyshevSeries::interpolate(1, &f(-2), &f(6), 128, |x| x * x).unwrap();
    close(p.eval(&f(-2)).unwrap(), f(4));
    close(p.integral().unwrap(), f(32));
    let d = p.derivative().unwrap();
    assert_eq!(d.order(), 1);
    assert!(d.coefficients()[0].is_zero());
    assert!(d.eval(&f(6)).unwrap().is_zero());
    assert!(d.integral().unwrap().is_zero());
}

#[test]
fn smooth_function_matches_analytic_derivative_and_integral() {
    let exp = |x: &Float| x.checked_exp(x.precision(), Nearest);
    let p = ChebyshevSeries::interpolate(32, &f(-1), &f(1), 128, exp).unwrap();
    let d = p.derivative().unwrap();
    for i in -16..=16 {
        let x = f(i).ldexp(-4);
        close(p.eval(&x).unwrap(), exp(&x).unwrap());
        close(d.eval(&x).unwrap(), exp(&x).unwrap());
    }
    close(
        p.integral().unwrap(),
        exp(&f(1)).unwrap() - exp(&f(-1)).unwrap(),
    );
}

#[test]
fn tight_interval_away_from_zero_preserves_displacements() {
    let a = f(1).ldexp(512);
    let b = a.next_up();
    let width = &b - &a;
    let p = ChebyshevSeries::interpolate(2, &a, &b, 128, |x| (x - &a) / &width).unwrap();
    close(p.eval(&a).unwrap(), f(0));
    close(p.eval(&b).unwrap(), f(1));
    assert_eq!(p.integral().unwrap(), width.ldexp(-1));
    assert_eq!(p.derivative().unwrap().eval(&a).unwrap(), f(1) / width);
}

#[test]
fn checked_errors_and_callback_order() {
    let fit = |n, a: &Float, b: &Float, p| ChebyshevSeries::interpolate(n, a, b, p, Float::clone);
    let a = f(-1);
    let b = f(1);
    assert_eq!(fit(0, &a, &b, 64), Err(Error::Domain));
    assert_eq!(fit(2, &a, &b, 0), Err(Error::Domain));
    assert_eq!(fit(2, &b, &a, 64), Err(Error::Domain));
    assert_eq!(fit(2, &a, &a, 64), Err(Error::Domain));
    assert_eq!(fit(2, &a, &Float::nan(32), 64), Err(Error::Domain));
    assert_eq!(fit(2, &a, &b, u64::MAX), Err(Error::Overflow));
    assert_eq!(fit(2, &a, &b, 1 << 30), Err(Error::ResourceLimit));
    assert_eq!(fit(usize::MAX, &a, &b, 64), Err(Error::ResourceLimit));
    let huge = Float::from_int_exp(&Int::ONE, 1 << 59, 32, Nearest);
    assert_eq!(fit(2, &a, &huge, 64), Err(Error::Overflow));
    let p = fit(2, &a, &b, 64).unwrap();
    for bad in [f(2), f(-2), Float::nan(64), Float::infinity(32)] {
        assert_eq!(p.eval(&bad), Err(Error::Domain));
    }
    let mut count = 0;
    let result = ChebyshevSeries::interpolate(7, &a, &b, 64, |x| {
        count += 1;
        if x.is_zero() {
            Err(Error::DivisionByZero)
        } else {
            Ok(x.clone())
        }
    });
    assert_eq!(result, Err(Error::DivisionByZero));
    assert_eq!(count, 4);
    assert_eq!(
        ChebyshevSeries::interpolate(2, &a, &b, 64, |_| Float::nan(64)),
        Err(Error::Domain)
    );
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_sampling_has_identical_results_and_reports_leftmost_error() {
    puremp::parallel::with_threads(3, || {
        let (a, b) = (f(-1), f(1));
        let exp = |x: &Float| x.checked_exp(x.precision(), Nearest);
        let p = ChebyshevSeries::interpolate(17, &a, &b, 128, exp).unwrap();
        assert_eq!(
            ChebyshevSeries::interpolate_parallel(17, &a, &b, 128, exp).unwrap(),
            p
        );
        let err =
            ChebyshevSeries::interpolate_parallel(17, &a, &b, 128, |x| -> puremp::Result<Float> {
                Err(if x.is_sign_negative() {
                    Error::DivisionByZero
                } else {
                    Error::NoConvergence
                })
            });
        assert_eq!(err, Err(Error::DivisionByZero));
    });
}

#[test]
fn primitive_derivative_and_oriented_integrals() {
    let (a, b) = (f(-3), f(5));
    for n in [1, 2, 3, 7, 18] {
        let c: Vec<_> = (0..n).map(|i| f(i % 9 - 3)).collect();
        let s = ChebyshevSeries::from_coefficients(&c, &a, &b, 128).unwrap();
        let primitive = s.antiderivative(&f(7)).unwrap();
        assert_eq!(primitive.order(), s.order() + 1);
        close(primitive.eval(&a).unwrap(), f(7));
        close(primitive.eval(&b).unwrap(), s.integral().unwrap() + f(7));
        let derivative = primitive.derivative().unwrap();
        for (actual, expected) in derivative.coefficients().iter().zip(&c) {
            assert!((actual - expected).abs() < f(1).ldexp(-128));
        }
        for i in -6..=10 {
            let x = f(i).ldexp(-1);
            let y = f(2) - &x;
            let area = s.integral_between(&x, &y).unwrap();
            assert_eq!(s.integral_between(&y, &x).unwrap(), -&area);
            close(
                area,
                primitive.eval(&y).unwrap() - primitive.eval(&x).unwrap(),
            );
        }
        assert_eq!(s.integral_between(&a, &f(6)), Err(Error::Domain));
        assert_eq!(s.antiderivative(&Float::infinity(128)), Err(Error::Domain));
    }
}

#[test]
fn narrow_interval_and_endpoint_cancellation() {
    let s = ChebyshevSeries::from_coefficients(&[f(2), f(1)], &f(-1), &f(1), 128).unwrap();
    let x = f(1).ldexp(-1);
    let h = f(1).ldexp(-4000);
    let y = x.add(&h, 4100, Nearest);
    assert_eq!(s.integral_between(&x, &y).unwrap(), f(5) * h.ldexp(-1));
    let huge = f(1).ldexp(2000);
    let p =
        ChebyshevSeries::from_coefficients(&[f(1), huge.clone(), f(0), -huge], &f(-1), &f(1), 128)
            .unwrap();
    assert_eq!(p.eval(&f(-1)).unwrap(), f(1));
    assert_eq!(p.eval(&f(1)).unwrap(), f(1));
}
