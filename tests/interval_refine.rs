//! Adaptive rounding and root certification at representational boundaries.
#![cfg(feature = "interval")]
use puremp::{Error, Float, Int, Interval, RoundingMode::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 112, Nearest)
}
fn span(a: f64, b: f64) -> Interval {
    Interval::new(f(a), f(b), 112)
}

#[test]
fn rounding_requires_agreement() {
    let mut trials = vec![];
    for mode in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let x = Float::checked_adaptive(76, mode, 512, |w| {
            trials.push(w);
            let one = Interval::point(Float::from_int(&Int::ONE, w, Nearest));
            let tiny = Interval::point(Float::from_int_exp(&Int::ONE, -200, w, Nearest));
            Ok(one.add(&tiny).sub(&one))
        })
        .unwrap();
        assert_eq!(x, Float::from_int_exp(&Int::ONE, -200, 76, Nearest));
    }
    assert_eq!(&trials[..3], &[92, 184, 368]);
    assert_eq!(
        Float::checked_adaptive(10, Nearest, 100, |_| Ok(span(-0., 0.))),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Float::checked_adaptive(32, Nearest, 100, |_| Err(Error::Overflow)),
        Err(Error::Overflow)
    );
    assert_eq!(
        span(2., 1.).unique_rounding(64, Nearest),
        Err(Error::Domain)
    );
}
#[test]
fn newton_and_bisection_enclose_irrational_roots() {
    for s in [-1., 1.] {
        let x = if s > 0. { span(1., 2.) } else { span(-2., -1.) };
        let poly = |x: &Interval| Ok(x.checked_square()?.sub(&span(2., 2.)));
        let tol = f(1e-29);
        let a = x.bisect_root(poly, &tol, 130).unwrap();
        let b = x.newton_root(poly, |x| Ok(x.add(x)), &tol, 26).unwrap();
        assert!(b.unique && b.evaluations < a.evaluations);
        let root = f(2.).sqrt(200, Nearest).mul(&f(s), 200, Nearest);
        for r in [a, b] {
            assert!(r.enclosure.width() <= tol && r.enclosure.contains(&root));
        }
    }
}
#[test]
fn fallback_endpoints_and_failure_modes() {
    let x = span(-2., 2.);
    let identity = |v: &Interval| Ok(v.clone());
    let r = x
        .newton_root(
            |v| Ok(v.sub(&span(1., 1.))),
            |_| Ok(span(0., 2.)),
            &f(1e-9),
            10,
        )
        .unwrap();
    assert!(r.unique && r.enclosure.contains(&f(1.)));
    assert_eq!(
        span(0., 2.)
            .bisect_root(identity, &f(0.1), 1)
            .unwrap()
            .evaluations,
        1
    );
    assert!(matches!(
        x.bisect_root(identity, &f(1e-9), 2),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(
        x.bisect_root(|_| Ok(span(-1., 1.)), &f(1e-9), 20),
        Err(Error::NoConvergence)
    ));
    assert!(matches!(
        span(1., 2.).bisect_root(identity, &f(1e-9), 10),
        Err(Error::Domain)
    ));
}

#[test]
fn joint_newton_evaluations() -> puremp::Result<()> {
    let x = span(1., 2.);
    let two = Interval::point(f(2.));
    let value = |m: &Interval| Ok(m.square().sub(&two));
    let tol = f(1e-26);
    let separate = x.newton_root(value, |b| Ok(two.mul(b)), &tol, 64)?;
    let mut pairs = 0;
    let joint = x.newton_root_joint(
        value,
        |m, b| {
            pairs += 1;
            assert!(b.contains(m.lower()) && m.lower() == m.upper());
            Ok((value(m)?, two.mul(b)))
        },
        &tol,
        64,
    )?;
    assert!(joint.unique);
    assert_eq!(joint.evaluations, 2 * pairs + 2);
    assert_eq!(joint.evaluations, separate.evaluations);
    assert_eq!(joint.enclosure.lower(), separate.enclosure.lower());
    assert_eq!(joint.enclosure.upper(), separate.enclosure.upper());
    assert!(matches!(
        x.newton_root_joint(value, |_, _| panic!(), &tol, 3),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(
        x.newton_root_joint(value, |m, _| Ok((value(m)?, span(1., 0.))), &tol, 8),
        Err(Error::Domain)
    ));
    Ok(())
}
