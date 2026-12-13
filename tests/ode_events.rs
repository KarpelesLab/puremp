//! Multiple crossings of dense adaptive trajectories.
#![cfg(feature = "numerics")]
use puremp::{
    Float,
    RoundingMode::Nearest,
    numerics::{EventDirection::*, NumericalError as E, ode_dopri5_dense},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 112, Nearest)
}

#[test]
fn two_crossings_inside_a_single_accepted_step() {
    let tol = f(1e-20);
    for (a, b, first, second) in [(0., 1., 0.25, 0.75), (1., 0., 0.75, 0.25)] {
        let path =
            ode_dopri5_dense(|_, _| vec![f(0.)], &f(a), &f(b), &[f(2.)], 112, &tol, 7).unwrap();
        assert_eq!(path.times().len(), 2);
        let cross = |t: &Float, _: &[Float]| (t - f(0.25)) * (t - f(0.75));
        assert!(path.first_event(cross, Any, &tol, 2).unwrap().is_none());
        let hits = path.events(cross, Any, 1, &tol, 5).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].time, f(first));
        assert_eq!(hits[1].time, f(second));
        assert_eq!(hits[0].evaluations, 3);
        assert_eq!(hits[1].evaluations, 5);
        assert_eq!(hits[1].state, [f(2.)]);
        assert_eq!(path.events(cross, Any, 1, &tol, 4), Err(E::EvaluationLimit));
        for (direction, t) in [(Falling, first), (Rising, second)] {
            let hits = path.events(cross, direction, 1, &tol, 4).unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].time, f(t));
            assert!(hits[0].bracket_width.is_zero());
        }
    }
}

#[test]
fn sampled_zero_runs_and_budget_limits() {
    let tol = f(1e-20);
    let path =
        ode_dopri5_dense(|_, _| vec![f(0.)], &f(0.), &f(1.), &[f(0.)], 112, &tol, 7).unwrap();
    let flat = |_: &Float, _: &[Float]| f(0.);
    assert_eq!(path.events(flat, Any, 4, &tol, 6).unwrap().len(), 1);
    assert!(path.events(flat, Falling, 4, &tol, 6).unwrap().is_empty());
    assert_eq!(
        path.events(flat, Any, usize::MAX, &tol, 6),
        Err(E::EvaluationLimit)
    );
    assert_eq!(
        path.events(flat, Any, 4, &f(0.), 6),
        Err(E::InvalidTolerance)
    );
    let touch = |t: &Float, _: &[Float]| (t - f(0.5)) * (t - f(0.5));
    let hits = path.events(touch, Any, 3, &tol, 5).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].time, f(0.5));
    #[cfg(feature = "roots")]
    {
        assert_eq!(
            path.component_roots(0, &f(0.), 30, 200),
            Err(puremp::Error::Domain)
        );
        assert_eq!(
            path.component_roots(1, &f(1.), 30, 200),
            Err(puremp::Error::Domain)
        );
        assert!(path.component_roots(0, &f(1.), 30, 200).unwrap().is_empty());
    }
}

#[test]
#[cfg(feature = "roots")]
fn component_certificates_in_time_order() {
    use puremp::{Error, Rational};
    // y = (t-1)(t-3), with no sign change across the whole step.
    for (a, b, expected) in [(0., 4., [1, 3]), (4., 0., [3, 1])] {
        let path = ode_dopri5_dense(
            |t, _| vec![t * f(2.) - f(4.)],
            &f(a),
            &f(b),
            &[f(3.)],
            112,
            &f(1e-18),
            7,
        )
        .unwrap();
        assert_eq!(
            path.component_roots(0, &f(0.), 80, 0),
            Err(Error::ResourceLimit)
        );
        let roots = path.component_roots(0, &f(0.), 80, 3000).unwrap();
        assert_eq!(roots.len(), 2);
        for (r, expected) in roots.into_iter().zip(expected) {
            assert_eq!(r.multiplicity, 1);
            assert!(r.error <= Rational::power_of_two(-80));
            assert!((r.midpoint - Rational::from(expected)).abs() < Rational::power_of_two(-78));
            assert!(r.lower <= r.upper);
        }
    }
}

#[test]
#[cfg(feature = "roots")]
fn endpoint_multiplicity_survives_backward_integration() {
    use puremp::Rational;
    // The initial value and slope both vanish at t=1.
    let path = ode_dopri5_dense(
        |t, _| vec![t * f(2.) - f(2.)],
        &f(1.),
        &f(0.),
        &[f(0.)],
        112,
        &f(1e-18),
        7,
    )
    .unwrap();
    let roots = path.component_roots(0, &f(0.), 64, 1024).unwrap();
    assert_eq!(roots.len(), 1);
    assert_eq!(roots[0].midpoint, Rational::ONE);
    assert_eq!(roots[0].multiplicity, 2);
}
