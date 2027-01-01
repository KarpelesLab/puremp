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
