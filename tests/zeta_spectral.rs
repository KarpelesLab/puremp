//! Certified positive zero tables and finite Landau sums.
#![cfg(all(feature = "lfunctions", feature = "interval"))]
use puremp::{Error, Float, Interval, RoundingMode::Nearest, lfunctions::ZetaZeroTable as Table};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
fn span(a: f64, b: f64) -> Interval {
    Interval::new(f(a), f(b), 96)
}
fn small() -> puremp::Result<Table> {
    Table::isolate(&span(0., 30.), &f(1e-20), 512)
}

#[test]
fn certify_and_weight() -> puremp::Result<()> {
    let table = small()?;
    let zeros = table.ordinates();
    assert_eq!(zeros.len(), 3);
    assert_eq!(table.precision(), 96);
    let subset = Table::from_brackets(&[zeros[0].clone(), zeros[2].clone()])?;
    let count = subset.checked_exponential_sum(&f(0.))?;
    assert_eq!(count.re.lower(), &f(2.));
    assert_eq!(count.re.upper(), &f(2.));
    assert!(count.im.contains_zero());
    let a = table.checked_exponential_sum(&f(1.25))?;
    let b = table.checked_exponential_sum(&f(-1.25))?;
    assert!(a.re.intersect(&b.re).is_some());
    assert!(a.im.intersect(&b.im.neg()).is_some());
    let sum = table.checked_weighted_sum(|t| t.mul(&Interval::point(f(1.25))).checked_cos())?;
    assert!(sum.intersect(&a.re).is_some());
    let empty = Table::isolate(&span(0., 10.), &f(1e-9), 256)?;
    assert!(empty.ordinates().is_empty());
    assert!(empty.checked_weighted_sum(|_| panic!())?.upper().is_zero());
    Ok(())
}

#[test]
fn merge_interleaved_certificates() -> puremp::Result<()> {
    let all = small()?;
    let roots = all.ordinates();
    let mut outer = Table::from_brackets(&[roots[0].clone(), roots[2].clone()])?;
    let inner = Table::from_brackets(&roots[1..2])?;
    assert!(outer.certify_through(&f(16.), 512)?);
    for mut merged in [outer.merged(&inner)?, inner.merged(&outer)?] {
        assert_eq!(merged.complete_through(), Some(&f(16.)));
        assert_eq!(merged.ordinates().len(), 3);
        for (x, y) in merged.ordinates().iter().zip(roots) {
            assert_eq!((x.lower(), x.upper()), (y.lower(), y.upper()));
        }
        assert!(merged.certify_through(&f(30.), 512)?);
    }
    assert!(matches!(inner.merged(&all), Err(Error::Domain)));
    assert!(inner.complete_through().is_none());
    assert_eq!(outer.complete_through(), Some(&f(16.)));
    let mut empty = Table::isolate(&Interval::new(f(0.), f(10.), 128), &f(1e-12), 128)?;
    assert!(empty.certify_through(&f(10.), 512)?);
    let joined = empty.merged(&outer)?;
    assert_eq!(joined.precision(), 128);
    assert_eq!(joined.complete_through(), Some(&f(16.)));
    assert!(empty.merged(&empty)?.ordinates().is_empty());
    Ok(())
}

#[test]
fn landau_finite_terms() -> puremp::Result<()> {
    let table = small()?;
    let h = f(30.);
    let z = table.checked_landau_sum(2, &h)?;
    // Direct evaluation using 110-digit ordinates.
    assert_eq!(z.re.midpoint().to_f64(), 0.3834595052077103);
    assert_eq!(z.im.midpoint().to_f64(), 0.13483983382480924);
    for prime in [2, 3, 11] {
        let log = Interval::point(f(prime as f64)).checked_ln()?;
        let row = table.checked_landau_coefficients(prime, 12, &h)?;
        assert_eq!(row.len(), 12);
        for (k, x) in row.iter().enumerate() {
            let m = (prime as u64).pow(1 + k as u32);
            let direct = table.checked_landau_sum(m, &h)?;
            assert!(x.mul(&log).intersect(&direct.re).is_some());
        }
    }
    Ok(())
}

#[test]
fn reject_unverified_data() -> puremp::Result<()> {
    let table = small()?;
    assert!(matches!(Table::from_brackets(&[]), Err(Error::Domain)));
    assert!(matches!(
        Table::from_brackets(&[span(10., 11.)]),
        Err(Error::NoConvergence)
    ));
    assert!(matches!(
        Table::from_brackets(&[span(14., 15.), span(14.5, 16.)]),
        Err(Error::Domain)
    ));
    assert!(matches!(
        Table::isolate(&span(-1., 4.), &f(1.), 32),
        Err(Error::Domain)
    ));
    assert!(matches!(
        table.checked_exponential_sum(&Float::nan(32)),
        Err(Error::Domain)
    ));
    assert!(matches!(
        table.checked_weighted_sum(|_| Ok(span(2., 1.))),
        Err(Error::Domain)
    ));
    assert!(matches!(
        table.checked_landau_sum(1, &f(30.)),
        Err(Error::Domain)
    ));
    assert!(matches!(
        table.checked_landau_sum(2, &f(24.)),
        Err(Error::Domain)
    ));
    assert!(matches!(
        table.checked_landau_coefficients(4, 3, &f(30.)),
        Err(Error::Domain)
    ));
    assert!(matches!(
        table.checked_landau_coefficients(7, 257, &f(30.)),
        Err(Error::ResourceLimit)
    ));
    Ok(())
}

#[test]
fn asymmetric_bracket_and_mixed_precision() -> puremp::Result<()> {
    let roots = small()?;
    // Taylor remainder at the right endpoint exceeds its distance
    // from zero. A direct endpoint check still certifies the bracket.
    let hi = roots.ordinates()[0].upper().clone();
    let first = Interval::new(f(14.13), hi, 96);
    let second = Interval::new(f(21.02), f(21.03), 160);
    let table = Table::from_brackets(&[first, second])?;
    assert_eq!(table.precision(), 160);
    assert_eq!(table.ordinates().len(), 2);
    assert!(matches!(
        Table::from_brackets(&[span(65536., 65537.)]),
        Err(Error::ResourceLimit)
    ));
    Ok(())
}
