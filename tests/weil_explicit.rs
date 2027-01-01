//! Arithmetic and spectral enclosures against independent zeta derivatives.
#![cfg(all(feature = "lfunctions", feature = "interval"))]
use puremp::{
    Error, Float, Interval, Rational,
    RoundingMode::Nearest,
    lfunctions::{DirichletSeries as Series, WeilKernel as Kernel, ZetaZeroTable as Table},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
fn zeros(h: f64) -> puremp::Result<Table> {
    Table::isolate(&Interval::new(f(0.), f(h), 96), &f(1e-21), 1024)
}

#[test]
fn both_remainders_cover_log_derivatives() -> puremp::Result<()> {
    let table = zeros(30.)?;
    // Independent Taylor coefficients of −ζ′(σ−x)/ζ(σ−x) using
    // derivatives of ζ at σ, computed at 210 decimal digits.
    for (sigma, k, expected) in [
        (2, 1, "0.88448183396352388519653615387065116858866733263871"),
        (3, 3, "0.06010963520020800931727368760168124922207965633543"),
        (6, 5, "0.00005849451224851530851714433885278794586862459262"),
        (3, 9, "0.00097645622385642153761500564690667393463101458494"),
    ] {
        let kernel = Kernel::new(sigma, k)?;
        let value = Float::from_rational(&expected.parse::<Rational>()?, 160, Nearest);
        for n in [1, 13, 512] {
            let c = kernel.compare(&table, n)?;
            assert!(c.arithmetic().contains(&value));
            assert!(c.spectral().contains(&value));
            assert!(c.intersection()?.contains(&value));
            let other = kernel.series_sum(&Series::zeta(n)?, 96)?;
            assert_eq!(c.primes.lower(), other.lower());
            assert_eq!(c.primes.upper(), other.upper());
        }
    }
    Ok(())
}

#[test]
fn omitted_zeros_and_sparse_samples() -> puremp::Result<()> {
    let t = zeros(30.)?;
    let partial = Table::from_brackets(&t.ordinates()[1..])?;
    let empty = zeros(3.)?;
    let k = Kernel::new(4, 7)?;
    let full = empty.remaining_reciprocal_mass()?;
    let one = f(1.);
    let exact = one
        .checked_riemann_xi_derivative(160, Nearest)?
        .checked_ldexp(1)?;
    assert!(full.contains(&exact));
    assert!(partial.remaining_reciprocal_mass()?.lower() > t.remaining_reciprocal_mass()?.upper());
    assert!(k.zero_tail_bound(&partial)? > k.zero_tail_bound(&t)?);
    let x = k.compare(&t, 2048)?;
    for set in [&partial, &empty] {
        let y = k.compare(set, 2048)?;
        assert!(y.spectral().intersect(&x.spectral()).is_some());
        y.intersection()?;
    }
    Ok(())
}

#[test]
fn prime_power_weights_and_additivity() -> puremp::Result<()> {
    let k = Kernel::new(3, 2)?;
    let p = 96;
    let two = Interval::point(f(2.));
    // Only m=4 contributes to the difference. The outer log is log 2.
    let d = k.prime_sum(4, p)?.sub(&k.prime_sum(3, p)?);
    let log = two.checked_ln()?;
    let expected = log.mul(&log.square()).div(&Interval::point(f(32.)));
    assert!(d.intersect(&expected).is_some());
    let zeta = Series::zeta(64)?;
    let a = k.series_sum(&zeta, p)?;
    let b = k.series_sum(&zeta.pow(2)?, p)?;
    let c = k.series_sum(&zeta.pow(-1)?, p)?;
    assert!(a.add(&a).intersect(&b).is_some());
    assert!(a.add(&c).contains_zero());
    Ok(())
}

#[test]
fn kernel_limits() -> puremp::Result<()> {
    assert_eq!(Kernel::new(1, 1), Err(Error::Domain));
    assert_eq!(Kernel::new(2, 0), Err(Error::Domain));
    assert_eq!(Kernel::new(2, 257), Err(Error::ResourceLimit));
    let k = Kernel::new(256, 256)?;
    assert_eq!(k.power(), 256);
    assert_eq!(k.sigma(), 256);
    assert!(matches!(k.prime_sum(0, 53), Err(Error::Domain)));
    assert!(matches!(
        k.prime_tail_bound(usize::MAX, 53),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(k.archimedean_term(0), Err(Error::Domain)));
    assert!(matches!(k.pole_term(u64::MAX), Err(Error::ResourceLimit)));
    k.compare(&zeros(15.)?, 5)?.intersection()?;
    Ok(())
}

#[test]
fn signed_complex_formula() -> puremp::Result<()> {
    use puremp::lfunctions::{DirichletCharacter as Chi, DirichletZeroTable as D};
    let chi = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    let t = Interval::new(f(-10.), f(10.), 96);
    let mut a = D::isolate(&chi, &t, &f(1e-18), 1024)?;
    assert_eq!(a.ordinates().len(), 4);
    assert_eq!(a.character(), &chi);
    assert_eq!(a.precision(), 96);
    let mut subset = D::from_brackets(&chi, &a.ordinates()[1..])?;
    let k = Kernel::new(3, 4)?;
    let before = k.compare_character(&a, 512)?;
    assert!(a.certify_through(&f(10.), 512)?);
    assert_eq!(a.complete_through(), Some(&f(10.)));
    assert!(!subset.certify_through(&f(10.), 512)?);
    assert!(subset.remaining_reciprocal_mass()?.lower() > a.remaining_reciprocal_mass()?.upper());
    let after = k.compare_character(&a, 512)?;
    assert!(after.zero_tail < before.zero_tail);
    // Taylor coefficient of −L′(3−x,χ)/L(3−x,χ) with a Hurwitz zeta reference.
    for v in [before, after, k.compare_character(&subset, 512)?] {
        let both = v.intersection()?;
        let reference =
            |r: &str| Float::from_rational(&r.parse::<Rational>().unwrap(), 128, Nearest);
        assert!(
            both.re
                .contains(&reference("-0.001420856936940547220772640587685022721"))
        );
        assert!(
            both.im
                .contains(&reference("-0.000319552999928951745420689986207464592"))
        );
        assert!(v.poles.contains_zero());
    }
    let conjugate = chi.conjugate();
    let b = D::isolate(&conjugate, &t, &f(1e-18), 1024)?;
    let x = k.character_zero_sum(&a)?;
    let y = k.character_zero_sum(&b)?;
    assert!(x.re.intersect(&y.re).is_some());
    assert!(x.im.intersect(&y.im.neg()).is_some());
    Ok(())
}

#[test]
fn character_prime_weights_and_trivial_character() -> puremp::Result<()> {
    use puremp::lfunctions::{DirichletCharacter as Chi, DirichletZeroTable as D};
    let k = Kernel::new(2, 3)?;
    let beta = Chi::quadratic(-4)?;
    let weighted = k.character_prime_sum(&beta, 128, 96)?;
    assert!(weighted.im.contains_zero());
    let direct = k.series_sum(&Series::from_character(&beta, 128)?, 96)?;
    assert!(weighted.re.intersect(&direct).is_some());
    let chi = Chi::principal(1)?;
    let window = Interval::new(f(-16.), f(16.), 96);
    let table = D::isolate(&chi, &window, &f(1e-18), 512)?;
    let a = k.compare_character(&table, 128)?;
    let b = k.compare(&zeros(16.)?, 128)?;
    assert!(a.intersection()?.im.contains_zero());
    assert!(a.intersection()?.re.intersect(&b.intersection()?).is_some());
    assert!(a.zeros.re.intersect(&b.zeros).is_some());
    assert!(a.zeros.im.contains_zero());
    Ok(())
}

#[test]
fn consecutive_powers_share_work() -> puremp::Result<()> {
    use puremp::lfunctions::{DirichletCharacter as C, DirichletZeroTable as D};
    let mut t = zeros(30.)?;
    assert!(t.certify_through(&f(30.), 512)?);
    let chi = C::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    let mut d = D::isolate(&chi, &Interval::new(f(-16.), f(16.), 96), &f(1e-20), 1024)?;
    assert!(d.certify_through(&f(16.), 512)?);
    let series = Series::zeta(128)?.pow(-1)?;
    for (sigma, first, last) in [(2, 1, 12), (5, 7, 11), (17, 15, 15), (256, 253, 256)] {
        let k = Kernel::new(sigma, first)?;
        let z = k.compare_powers(&t, 128, last)?;
        let complex = k.compare_character_powers(&d, 128, last)?;
        let row = k.series_sums(&series, last, 96)?;
        assert_eq!(z.len(), (last - first + 1) as usize);
        assert_eq!(z.len(), complex.len());
        assert_eq!(z.len(), row.len());
        for ((i, x), y) in z.iter().enumerate().zip(complex) {
            let one = Kernel::new(sigma, first + i as u32)?;
            let a = one.compare(&t, 128)?;
            let b = one.compare_character(&d, 128)?;
            assert!(row[i].add(&x.primes).contains_zero());
            assert!(x.primes.intersect(&a.primes).is_some());
            assert!(x.zeros.intersect(&a.zeros).is_some());
            assert_eq!(x.zero_tail, a.zero_tail);
            assert_eq!(x.prime_tail, a.prime_tail);
            assert!(x.intersection()?.intersect(&a.intersection()?).is_some());
            assert_eq!(y.zero_tail, b.zero_tail);
            assert_eq!(y.prime_tail, b.prime_tail);
            for (u, v) in [
                (&y.zeros, &b.zeros),
                (&y.primes, &b.primes),
                (&y.intersection()?, &b.intersection()?),
            ] {
                assert!(u.re.intersect(&v.re).is_some());
                assert!(u.im.intersect(&v.im).is_some());
            }
        }
    }
    let k = Kernel::new(3, 5)?;
    assert!(matches!(k.prime_sums(10, 4, 96), Err(Error::Domain)));
    assert!(matches!(
        k.compare_character_powers(&d, 16, 257),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(
        k.zero_sums(&t, u32::MAX),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(k.series_sums(&series, 1, 96), Err(Error::Domain)));
    Ok(())
}
