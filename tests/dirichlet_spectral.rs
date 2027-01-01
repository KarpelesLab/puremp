//! Finite spectral sums for primitive characters with signed heights.
#![cfg(all(feature = "lfunctions", feature = "interval"))]
use puremp::{
    Error, Float, Interval, Result,
    RoundingMode::Nearest,
    lfunctions::{DirichletCharacter as C, DirichletZeroTable as D, ZetaZeroTable as Z},
};

fn f(t: f64) -> Float {
    Float::from_f64(t, 96, Nearest)
}
fn span(a: f64, b: f64) -> Interval {
    Interval::new(f(a), f(b), 96)
}
fn quartic() -> C {
    C::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

#[test]
fn signed_normalization_and_exact_reflection() -> Result<()> {
    let chi = C::principal(1)?;
    let h = f(30.);
    let tol = f(1e-19);
    let d = D::isolate(&chi, &span(-30., 30.), &tol, 1024)?;
    let z = Z::isolate(&span(0., 30.), &tol, 1024)?;
    let pair = d.checked_exponential_sum(&f(1.25))?;
    let single = z.checked_exponential_sum(&f(1.25))?;
    assert!(pair.re.intersect(&single.re.add(&single.re)).is_some());
    assert!(pair.im.lower().is_zero() && pair.im.upper().is_zero());
    let total = d.checked_weighted_sum(|t| Ok(t.clone()))?;
    assert!(total.contains_zero());
    assert_eq!(d.checked_exponential_sum(&f(0.))?.re.lower(), &f(6.));
    for m in [2, 3, 16, 255, u64::MAX] {
        let value = d.checked_landau_sum(m, &h)?;
        assert!(value.im.lower().is_zero() && value.im.upper().is_zero());
        assert!(
            value
                .re
                .intersect(&z.checked_landau_sum(m, &h)?.re)
                .is_some()
        );
    }
    let a = d.checked_landau_coefficients(3, 10, &h)?;
    let b = z.checked_landau_coefficients(3, 10, &h)?;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.re.lower(), y.lower());
        assert_eq!(x.re.upper(), y.upper());
        assert!(x.im.lower().is_zero() && x.im.upper().is_zero());
    }
    Ok(())
}

#[test]
fn merge_signed_segments() -> Result<()> {
    let negative = D::isolate(&quartic(), &span(-10., 0.), &f(1e-18), 512)?.into_owned();
    let mut joined = {
        let chi = quartic();
        let positive = D::isolate(&chi, &span(0., 10.), &f(1e-18), 512)?;
        assert!(matches!(positive.merged(&positive), Err(Error::Domain)));
        let different = D::isolate(&chi.conjugate(), &span(0., 10.), &f(1e-18), 512)?.into_owned();
        assert!(matches!(negative.merged(&different), Err(Error::Domain)));
        negative.merged(&positive)?
    };
    assert!(joined.complete_through().is_none());
    assert!(joined.certify_through(&f(10.), 1024)?);
    let next = D::isolate(&quartic(), &span(10., 16.), &f(1e-18), 512)?.into_owned();
    let extended = next.merged(&joined)?;
    assert_eq!(extended.complete_through(), Some(&f(10.)));
    assert!(
        extended
            .ordinates()
            .windows(2)
            .all(|w| w[0].upper() < w[1].lower())
    );
    Ok(())
}

#[test]
fn phase_and_conjugate() -> Result<()> {
    let mut z = D::isolate(&quartic(), &span(-16., 16.), &f(1e-20), 1024)?.into_owned();
    assert!(z.certify_through(&f(16.), 1024)?);
    let z = z.into_owned();
    assert_eq!(z.complete_through(), Some(&f(16.)));
    assert_eq!(z.character(), &quartic());
    let t = z
        .ordinates()
        .iter()
        .rev()
        .map(Interval::neg)
        .collect::<Vec<_>>();
    let other = D::from_brackets(&quartic().conjugate(), &t)?.into_owned();
    let a = z.checked_exponential_sum(&f(1.25))?;
    let b = other.checked_exponential_sum(&f(1.25))?;
    assert!(a.re.intersect(&b.re).is_some());
    assert!(a.im.intersect(&b.im.neg()).is_some());
    assert!(!a.im.contains_zero());
    for prime in [2usize, 3, 5] {
        let log = Interval::point(f(prime as f64)).checked_ln()?;
        let row = z.checked_landau_coefficients(prime, 12, &f(16.))?;
        for (i, pair) in row.iter().enumerate() {
            let m = (prime as u64).pow(1 + i as u32);
            let value = z.checked_landau_sum(m, &f(16.))?;
            assert!(pair.re.mul(&log).intersect(&value.re).is_some());
            assert!(pair.im.mul(&log).intersect(&value.im).is_some());
        }
    }
    Ok(())
}

#[test]
fn negative_cutoff_and_invalid_inputs() -> Result<()> {
    let z = D::isolate(&quartic(), &span(-10., 0.), &f(1e-20), 1024)?.into_owned();
    assert_eq!(z.ordinates().len(), 2);
    assert!(!z.checked_exponential_sum(&f(1.))?.im.contains_zero());
    assert!(matches!(
        z.checked_landau_sum(3, &f(9.)),
        Err(Error::Domain)
    ));
    assert!(matches!(
        z.checked_landau_sum(1, &f(12.)),
        Err(Error::Domain)
    ));
    assert!(matches!(
        z.checked_landau_coefficients(2, 257, &f(10.)),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(
        z.checked_landau_coefficients(6, 3, &f(10.)),
        Err(Error::Domain)
    ));
    assert!(z.checked_landau_coefficients(3, 0, &f(10.))?.is_empty());
    assert!(matches!(
        z.checked_weighted_sum(|_| Ok(span(1., -1.))),
        Err(Error::Domain)
    ));
    Ok(())
}

#[test]
fn reload_reflected_and_uneven_tables() -> Result<()> {
    let beta = C::quadratic(-4)?;
    let tol = f(1e-20);
    let z = D::isolate(&beta, &span(-16., 16.), &tol, 1024)?;
    let t = z.ordinates();
    assert_eq!(t.len(), 6);
    let mut copy = D::from_brackets(&beta, t)?;
    assert!(copy.certify_through(&f(16.), 512)?);
    assert_eq!(D::from_brackets(&beta, &t[1..])?.ordinates().len(), 5);
    let mut broken = t.to_vec();
    let i = broken.len() - 1;
    broken[i] = Interval::new(t[i].lower().clone(), t[i].lower().clone(), 96);
    assert!(matches!(
        D::from_brackets(&beta, &broken),
        Err(Error::Domain)
    ));
    // Keep one reflected endpoint, with both endpoints now above the zero.
    broken[i] = Interval::new(t[i].upper().clone(), f(16.), 96);
    assert!(matches!(
        D::from_brackets(&beta, &broken),
        Err(Error::NoConvergence)
    ));
    let pair = [span(-65537., -65536.), span(65536., 65537.)];
    assert!(matches!(
        D::from_brackets(&beta, &pair),
        Err(Error::ResourceLimit)
    ));
    // A nonreal character does not imply the reflected zero.
    let chi = quartic();
    let v = D::isolate(&chi, &span(-5., 0.), &tol, 512)?;
    let first = &v.ordinates()[0];
    assert!(matches!(
        D::from_brackets(&chi, &[first.clone(), first.neg()]),
        Err(Error::NoConvergence)
    ));
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_reload_checks_the_whole_list() -> Result<()> {
    puremp::parallel::with_threads(3, || -> Result<()> {
        let z = Z::isolate(&span(0., 64.), &f(1e-17), 1024)?;
        let t = z.ordinates();
        let other = Z::from_brackets_parallel(t)?;
        assert_eq!(other.ordinates().len(), t.len());
        assert!(other.complete_through().is_none());
        let mut repeated = t.to_vec();
        repeated[t.len().div_ceil(3)] = t[t.len().div_ceil(3) - 1].clone();
        assert!(matches!(
            Z::from_brackets_parallel(&repeated),
            Err(Error::Domain)
        ));

        for chi in [C::quadratic(-4)?, quartic()] {
            let table = D::isolate(&chi, &span(-24., 24.), &f(1e-17), 2048)?;
            let saved = table.ordinates();
            let mut copy = D::from_brackets_parallel(&chi, saved)?;
            assert!(copy.certify_through(&f(24.), 1024)?);
            for (x, y) in saved.iter().zip(copy.ordinates()) {
                assert_eq!(x.lower(), y.lower());
                assert_eq!(x.upper(), y.upper());
            }
            let mut damaged = saved.to_vec();
            let i = damaged.len() - 1;
            damaged[i] = span(25., 25.00001);
            assert!(matches!(
                D::from_brackets_parallel(&chi, &damaged),
                Err(Error::NoConvergence)
            ));
        }
        Ok(())
    })
}
