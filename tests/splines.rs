//! Analytic interpolation, endpoint and shape tests.
#![cfg(feature = "numerics")]
use puremp::{CubicSpline, Error, Float, RoundingMode::Nearest};
fn f(x: f64) -> Float {
    Float::from_f64(x, 192, Nearest)
}

fn near(x: Float, y: Float) {
    let err = (&x - &y).abs();
    assert!(err <= (f(1.) + y.abs()).ldexp(-120), "{x:e} vs {y:e}");
}

#[test]
fn clamped_and_hermite_reproduce_cubics() {
    let x = [-3., -1.25, 0., 0.5, 1., 4.].map(f);
    let y = |t: &Float| (t * t - f(3.)) * t + f(2.);
    let d = |t: &Float| f(3.) * t * t - f(3.);
    let primitive = |t: &Float| ((t * t * f(0.25) - f(1.5)) * t + f(2.)) * t;
    let values = x.each_ref().map(y);
    let slopes = x.each_ref().map(d);
    for spline in [
        CubicSpline::hermite(&x, &values, &slopes, 128).unwrap(),
        CubicSpline::not_a_knot(&x, &values, 128).unwrap(),
        CubicSpline::clamped(&x, &values, &slopes[0], &slopes[5], 128).unwrap(),
    ] {
        assert_eq!(spline.knots(), x);
        assert_eq!(spline.precision(), 128);
        for i in -48..=64 {
            let t = f(i as f64 / 16.);
            near(spline.eval(&t).unwrap(), y(&t));
            near(spline.derivative(&t).unwrap(), d(&t));
            near(spline.second_derivative(&t).unwrap(), f(6.) * &t);
            near(
                spline.integral(&x[1], &t).unwrap(),
                primitive(&t) - primitive(&x[1]),
            );
        }
    }
}

#[test]
fn natural_joins_and_linear_limit() {
    let x = [0., 1., 2.].map(f);
    let s = CubicSpline::natural(&x, &[0., 1., 0.].map(f), 130).unwrap();
    // On [0,1], S(x) = (3x - x^3)/2. Reflect about 1.
    near(s.second_derivative(&x[0]).unwrap(), f(0.));
    near(s.second_derivative(&x[2]).unwrap(), f(0.));
    near(s.derivative(&x[1]).unwrap(), f(0.));
    near(s.second_derivative(&x[1]).unwrap(), f(-3.));
    near(s.eval(&f(0.5)).unwrap(), f(0.6875));
    near(s.integral(&x[2], &x[0]).unwrap(), f(-1.25));
    let t = CubicSpline::natural(&x[..2], &[4., 7.].map(f), 130).unwrap();
    near(t.derivative(&f(0.1)).unwrap(), f(3.));
    near(t.integral(&x[0], &x[1]).unwrap(), f(5.5));
}

#[test]
fn narrow_intervals_and_near_endpoint_queries() {
    let base = f(1.).ldexp(500);
    let next = base.next_up();
    let width = &next - &base;
    let s = CubicSpline::natural(&[base.clone(), next.clone()], &[f(1.), f(3.)], 128).unwrap();
    let mid = base.add(&width.ldexp(-1), 256, Nearest);
    assert_eq!(s.eval(&mid).unwrap(), f(2.));
    assert_eq!(s.integral(&mid, &next).unwrap(), f(1.25) * width);

    let z = f(0.);
    let one = f(1.);
    let s = CubicSpline::hermite(
        &[z.clone(), one.clone()],
        &[one.clone(), z.clone()],
        &[f(-3.), z],
        128,
    )
    .unwrap();
    let t = one.sub(&one.ldexp(-1000), 1024, Nearest);
    // (1-x)^3 near the right endpoint.
    assert_eq!(s.eval(&t).unwrap(), one.ldexp(-3000));
    assert_eq!(s.integral(&t, &one).unwrap(), one.ldexp(-4002));
}

#[test]
fn rejects_bad_mesh_and_extrapolation() {
    let x = [f(0.), f(1.)];
    assert_eq!(CubicSpline::natural(&x, &x, 0), Err(Error::Domain));
    assert_eq!(CubicSpline::natural(&x, &x, u64::MAX), Err(Error::Overflow));
    assert_eq!(
        CubicSpline::natural(&x, &x, 1 << 30),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        CubicSpline::natural(&x[..1], &x[..1], 80),
        Err(Error::Domain)
    );
    assert_eq!(
        CubicSpline::hermite(&x, &x, &x[..1], 80),
        Err(Error::Domain)
    );
    assert_eq!(
        CubicSpline::clamped(&x, &x, &Float::infinity(80), &f(0.), 80),
        Err(Error::Domain)
    );
    for b in [f(0.), f(-1.), Float::nan(128)] {
        assert_eq!(
            CubicSpline::natural(&[f(0.), b], &x, 80),
            Err(Error::Domain)
        );
    }
    let s = CubicSpline::natural(&x, &x, 80).unwrap();
    assert_eq!(s.eval(&f(-0.1)), Err(Error::Domain));
    assert_eq!(s.derivative(&Float::nan(30)), Err(Error::Domain));
    assert_eq!(s.integral(&f(2.), &f(2.)), Err(Error::Domain));
}

#[test]
fn short_grids_and_periodic_joins() {
    let x = [0., 1., 3.].map(f);
    let y = [0., 1., 9.].map(f);
    for s in [
        CubicSpline::not_a_knot(&x[..2], &y[..2], 128).unwrap(),
        CubicSpline::pchip(&x[..2], &y[..2], 128).unwrap(),
    ] {
        assert_eq!(s.eval(&f(0.75)).unwrap(), f(0.75));
    }
    let q = CubicSpline::not_a_knot(&x, &y, 128).unwrap();
    assert_eq!(q.eval(&f(2.)).unwrap(), f(4.));
    assert_eq!(q.second_derivative(&x[0]).unwrap(), f(2.));
    assert_eq!(CubicSpline::periodic(&x, &y, 128), Err(Error::Domain));
    let constant = CubicSpline::periodic(&x[..2], &[f(7.), f(7.)], 128).unwrap();
    assert_eq!(constant.eval(&f(0.5)).unwrap(), f(7.));
    for (x, y) in [
        (vec![0., 1., 3.], vec![0., 1., 0.]),
        (vec![-5., -3., -1., 2.], vec![0., 2., 3., 0.]),
        (
            vec![0., 0.125, 1., 2.25, 3., 7.],
            vec![4., -1., 7., 2., 1.5, 4.],
        ),
    ] {
        let x: Vec<_> = x.into_iter().map(f).collect();
        let y: Vec<_> = y.into_iter().map(f).collect();
        let s = CubicSpline::periodic(&x, &y, 128).unwrap();
        let last = x.last().unwrap();
        assert_eq!(s.derivative(&x[0]), s.derivative(last));
        near(
            s.second_derivative(&x[0]).unwrap(),
            s.second_derivative(last).unwrap(),
        );
        for i in 1..x.len() {
            near(s.eval(&x[i]).unwrap(), y[i].clone());
            let prev = x[i].next_down();
            near(
                s.second_derivative(&prev).unwrap(),
                s.second_derivative(&x[i]).unwrap(),
            );
        }
        assert_eq!(s.eval(&last.next_up()), Err(Error::Domain));
    }
}

#[test]
fn pchip_limits_endpoints_and_preserves_monotone_sections() {
    let x = [-1., 0., 2., 3., 4., 5., 7., 8.].map(f);
    let y = [0., 1., 7., 7., 4., 9., -80., -79.].map(f);
    let s = CubicSpline::pchip(&x, &y, 128).unwrap();
    // The left tangent is the derivative of the local quadratic.
    near(s.derivative(&x[0]).unwrap(), f(1.) / f(3.));
    near(s.derivative(&x[1]).unwrap(), f(27.) / f(19.));
    for t in &x[2..7] {
        assert_eq!(s.derivative(t).unwrap(), f(0.));
    }
    assert_eq!(s.derivative(&x[7]).unwrap(), f(3.));
    for i in 0..x.len() - 1 {
        let mut prev = y[i].clone();
        for k in 1..=64 {
            let t = &x[i] + (&x[i + 1] - &x[i]) * f(k as f64 / 64.);
            let v = s.eval(&t).unwrap();
            if y[i] < y[i + 1] {
                assert!(prev <= v && v <= y[i + 1]);
            } else {
                assert!(prev >= v && v >= y[i + 1]);
            }
            prev = v;
        }
    }
}

#[test]
fn batched_queries_keep_order_and_errors() {
    let x: Vec<_> = (0..100).map(|i| f(i as f64)).collect();
    let y: Vec<_> = x.iter().map(|t| t * t).collect();
    let s = CubicSpline::pchip(&x, &y, 128).unwrap();
    assert!(s.eval_many(&[]).unwrap().is_empty());
    let mut points: Vec<_> = (0..=792).map(|i| f(i as f64 / 8.)).collect();
    points.extend(x.iter().rev().cloned());
    points.extend([f(0.), f(72.), f(72.), f(0.5), f(99.)]);
    let expected: Vec<_> = points.iter().map(|t| s.eval(t).unwrap()).collect();
    assert_eq!(s.eval_many(&points).unwrap(), expected);
    #[cfg(feature = "parallel")]
    assert_eq!(s.eval_many_parallel(&points).unwrap(), expected);
    for bad in [f(-0.5), f(100.), Float::nan(20), Float::infinity(20)] {
        points[299] = bad;
        assert_eq!(s.eval_many(&points), Err(Error::Domain));
        #[cfg(feature = "parallel")]
        assert_eq!(s.eval_many_parallel(&points), Err(Error::Domain));
    }
}

#[test]
fn combined_queries_and_complete_piece_integrals() {
    let x = [0., 0.25, 1., 1.5, 3., 4.].map(f);
    let y = [1., -4., 0., 2., 3., -1.].map(f);
    for s in [
        CubicSpline::natural(&x, &y, 96).unwrap(),
        CubicSpline::pchip(&x, &y, 96).unwrap(),
    ] {
        let mut points: Vec<_> = (0..=128).map(|j| f(j as f64 / 32.)).collect();
        points.extend(x.iter().rev().cloned());
        let batch = s.eval_many(&points).unwrap();
        for (v, t) in batch.iter().zip(&points) {
            let (a, b, c) = s.eval_with_derivatives(t).unwrap();
            assert_eq!(&a, v);
            assert_eq!(a, s.eval(t).unwrap());
            assert_eq!(b, s.derivative(t).unwrap());
            assert_eq!(c, s.second_derivative(t).unwrap());
        }
        assert_eq!(s.eval_with_derivatives(&f(-2.)), Err(Error::Domain));
        // Simpson's rule is exact on each cubic.
        let expected: Vec<_> = x
            .windows(2)
            .map(|q| {
                let m = (&q[0] + &q[1]).ldexp(-1);
                (s.eval(&q[0]).unwrap() + s.eval(&m).unwrap().ldexp(2) + s.eval(&q[1]).unwrap())
                    * (&q[1] - &q[0])
                    / f(6.)
            })
            .collect();
        let integral = s.integral(&x[0], x.last().unwrap()).unwrap();
        assert!((integral - Float::sum(&expected, 128, Nearest)).abs() < f(1.).ldexp(-90));
    }
}

#[test]
fn akima_slopes_and_plateaus() {
    let x = [0., 1., 3., 4., 7., 8., 12.].map(f);
    let y = [1., 4., -2., 0., 6., 7., -1.].map(f);
    for (s, expected) in [
        (
            CubicSpline::akima(&x, &y, 128).unwrap(),
            [(6, 1), (-3, 11), (2, 1), (2, 1), (2, 1), (1, 4), (-7, 2)],
        ),
        (
            CubicSpline::makima(&x, &y, 128).unwrap(),
            [
                (9, 2),
                (-39, 35),
                (3, 4),
                (2, 1),
                (18, 11),
                (1, 6),
                (-73, 26),
            ],
        ),
    ] {
        for (i, (num, den)) in expected.into_iter().enumerate() {
            assert_eq!(s.eval(&x[i]).unwrap(), y[i]);
            near(s.derivative(&x[i]).unwrap(), f(num as f64) / f(den as f64));
        }
    }
    let x = [-3., -2., -1., 0., 1., 2., 3.].map(f);
    let y = [-1., -1., -1., 0., 1., 1., 1.].map(f);
    let a = CubicSpline::akima(&x, &y, 128).unwrap();
    let b = CubicSpline::makima(&x, &y, 128).unwrap();
    assert_eq!(a.derivative(&x[2]).unwrap(), f(0.5));
    assert!(a.eval(&f(1.5)).unwrap() > f(1.));
    assert_eq!(b.eval(&f(1.5)).unwrap(), f(1.));
    assert_eq!(b.derivative(&x[2]).unwrap(), f(0.));
    for make in [CubicSpline::akima, CubicSpline::makima] {
        assert_eq!(make(&x[..1], &y[..1], 128), Err(Error::Domain));
        let line = make(&x[2..4], &y[2..4], 128).unwrap();
        assert_eq!(line.eval(&f(-0.5)).unwrap(), f(-0.5));
        let constant = make(&x[..3], &y[..3], 128).unwrap();
        assert_eq!(constant.eval(&f(-1.5)).unwrap(), f(-1.));
    }
}
