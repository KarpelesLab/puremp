//! Full-window isolation and interval enclosures on Dirichlet critical lines.
#![cfg(all(feature = "lfunctions", feature = "interval"))]
use puremp::{
    Error, Float, Interval, RoundingMode::Nearest, lfunctions::DirichletCharacter as Chi,
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
fn window(l: f64, r: f64) -> Interval {
    Interval::new(f(l), f(r), 96)
}
fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

#[test]
fn beta_zeros_and_reflection() -> puremp::Result<()> {
    let beta = Chi::quadratic(-4)?;
    let tol = f(1.).checked_ldexp(-76)?;
    let bracket = window(6., 6.1);
    let zero = beta.hardy_z_zero(&bracket, &tol, 80)?;
    assert!(zero.unique && zero.enclosure.width() <= tol);
    let roots = beta.hardy_z_zeros(&window(-16., 16.), &tol, 1024)?;
    assert_eq!(roots.len(), 6);
    assert!(roots[3].intersect(&zero.enclosure).is_some());
    for (i, x) in [6.020948904697597, 10.243770304166555, 12.988098012312422]
        .into_iter()
        .enumerate()
    {
        let r = &roots[i + 3];
        assert_eq!(r.midpoint().to_f64(), x);
        assert_eq!(r.lower(), &roots[2 - i].upper().neg());
        assert_eq!(r.upper(), &roots[2 - i].lower().neg());
        assert!(r.width() <= tol);
        assert!(beta.checked_hardy_z_interval(r)?.contains_zero());
        assert!(!beta.checked_hardy_z_derivative_interval(r)?.contains_zero());
    }
    assert!(beta.hardy_z_zeros(&window(-5., 5.), &tol, 1024)?.is_empty());
    Ok(())
}

#[test]
fn asymmetric_zeros() -> puremp::Result<()> {
    let chi = quartic();
    let t = window(-10., 10.);
    let tol = f(1e-18);
    let roots = chi.hardy_z_zeros(&t, &tol, 1024)?;
    let other = chi.conjugate().hardy_z_zeros(&t, &tol, 1024)?;
    assert_eq!(roots.len(), 4);
    assert_eq!(other.len(), 4);
    for (i, x) in [
        -9.442931129728509,
        -4.132903705212851,
        6.1835781954508535,
        8.457229174423231,
    ]
    .into_iter()
    .enumerate()
    {
        let z = &roots[i];
        assert_eq!(z.midpoint().to_f64(), x);
        assert!(z.intersect(&other[3 - i].neg()).is_some());
        assert!(chi.checked_hardy_z_interval(z)?.contains_zero());
        assert!(!chi.checked_hardy_z_derivative_interval(z)?.contains_zero());
    }
    Ok(())
}

#[test]
fn encloses_samples_across_height_bands() -> puremp::Result<()> {
    for chi in [Chi::principal(1)?, Chi::quadratic(5)?, quartic()] {
        for (a, b) in [
            (-1024., -1023.9999),
            (-2048.001, -2047.999),
            (4095.9999, 4096.),
            (-8.1, -7.9),
            (-0.1, 0.2),
            (0., 0.),
            (0.99, 1.01),
            (30., 250.),
        ] {
            let t = window(a, b);
            let z = chi.checked_hardy_z_interval(&t)?;
            let d = chi.checked_hardy_z_derivative_interval(&t)?;
            for x in [t.lower(), &t.midpoint(), t.upper()] {
                let (v, s) = chi.checked_hardy_z_and_derivative(x, 113, Nearest)?;
                assert!(z.contains(&v));
                assert!(d.contains(&s));
            }
        }
    }
    Ok(())
}

#[test]
fn errors_do_not_return_a_partial_list() -> puremp::Result<()> {
    let chi = Chi::quadratic(-4)?;
    let t = window(0., 16.);
    let tol = f(1e-15);
    let search =
        |chi: &Chi, t: &Interval, tol: &Float, n| chi.hardy_z_zeros(t, tol, n).map(|r| r.len());
    assert_eq!(search(&chi, &t, &tol, 4), Err(Error::ResourceLimit));
    assert_eq!(search(&chi, &t, &f(0.), 96), Err(Error::Domain));
    assert_eq!(search(&chi, &window(1., 0.), &tol, 96), Err(Error::Domain));
    assert_eq!(
        search(&chi, &window(1., 65537.), &tol, 96),
        Err(Error::ResourceLimit)
    );
    assert_eq!(search(&chi.induce(12)?, &t, &tol, 96), Err(Error::Domain));
    assert_eq!(search(&chi, &window(1., 1.), &tol, 1)?, 0);
    assert!(matches!(
        chi.hardy_z_zero(&window(0., 5.), &tol, 96),
        Err(Error::Domain)
    ));
    Ok(())
}
