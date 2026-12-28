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
