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
