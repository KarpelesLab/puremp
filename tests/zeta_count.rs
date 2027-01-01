//! Count all nontrivial zeros by a contour independent of critical-line isolation.
#![cfg(all(feature = "lfunctions", feature = "interval"))]
use puremp::{
    Error, Float, Interval, Rational,
    RoundingMode::*,
    lfunctions::{WeilKernel, ZetaZeroTable, zeta_zero_count as count},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn horizontal_contours() -> puremp::Result<()> {
    for (t, n) in [
        (1., 0),
        (14., 0),
        (15., 1),
        (30., 3),
        (100., 29),
        (282., 126),
        (284., 128),
        (1024., 668),
        (1536., 1101),
        (2048., 1561),
        (3072., 2539),
        (4095., 3572),
        (4096., 3573),
        (8192., 8049),
        (16384., 17905),
        (32768., 39424),
        (65536., 86078),
    ] {
        assert_eq!(count(&f(t), 256)?, n);
    }
    // The first ordinate at 160 bits, with opposite rounding directions.
    let r = "14.1347251417346937904572519835624702707842571156992431756855674601499"
        .parse::<Rational>()?;
    assert_eq!(
        count(&Float::from_rational(&r, 160, TowardNegative), 512)?,
        0
    );
    assert_eq!(
        count(&Float::from_rational(&r, 160, TowardPositive), 512)?,
        1
    );
    Ok(())
}

#[test]
fn near_zero_count_with_a_small_budget() -> puremp::Result<()> {
    // The two inputs are equal after truncation to 96 bits. A sample
    // on the line needs the remaining bits to resolve its sign.
    let r = concat!(
        "14.1347251417346937904572519835624702707842571156992431756855674601499",
        "6342980925676494901039317156101277920297154879743676614269146988225458250536323944713778041",
    ).parse::<Rational>()?;
    let a = Float::from_rational(&r, 512, TowardNegative);
    let b = Float::from_rational(&r, 512, TowardPositive);
    assert_eq!(a.round(96, TowardZero), b.round(96, TowardZero));
    assert_eq!(count(&a, 96)?, 0);
    assert_eq!(count(&b, 96)?, 1);
    Ok(())
}

#[test]
fn complete_and_incomplete_samples() -> puremp::Result<()> {
    let mut z = ZetaZeroTable::isolate(&Interval::new(f(0.), f(30.), 96), &f(1e-20), 512)?;
    let mut subset = ZetaZeroTable::from_brackets(&z.ordinates()[..2])?;
    let kernel = WeilKernel::new(3, 7)?;
    let before = kernel.zero_tail_bound(&z)?;
    assert!(z.complete_through().is_none());
    assert!(z.certify_through(&f(30.), 256)?);
    assert!(z.certify_through(&f(15.), 256)?);
    assert_eq!(z.complete_through(), Some(&f(30.)));
    let after = kernel.zero_tail_bound(&z)?;
    assert!(after < before);
    kernel.compare(&z, 256)?.intersection()?;
    assert!(!subset.certify_through(&f(30.), 256)?);
    assert!(subset.complete_through().is_none());
    assert!(subset.certify_through(&f(24.), 256)?);
    assert!(!subset.certify_through(&f(100.), 256)?);
    assert_eq!(subset.complete_through(), Some(&f(24.)));
    Ok(())
}

#[test]
fn invalid_or_inconclusive() {
    assert_eq!(count(&f(0.), 64), Err(Error::Domain));
    assert_eq!(count(&Float::nan(32), 64), Err(Error::Domain));
    assert_eq!(count(&f(65537.), 64), Err(Error::ResourceLimit));
    assert_eq!(count(&f(15.), 1), Err(Error::ResourceLimit));
}

#[test]
fn count_dirichlet_zeros_across_entire_strip() -> puremp::Result<()> {
    use puremp::lfunctions::DirichletCharacter as Chi;
    let window = |x, y| Interval::new(f(x), f(y), 96);
    let beta = Chi::quadratic(-4)?;
    let quartic = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    for c in [
        Chi::principal(1)?,
        beta.clone(),
        quartic.clone(),
        quartic.conjugate(),
    ] {
        for t in [
            window(-10., 10.),
            window(-16., 0.),
            window(0., 16.),
            window(-7., 9.),
        ] {
            let n = c.critical_strip_zero_count(&t, 512)?;
            assert_eq!(n, c.hardy_z_zeros(&t, &f(1e-14), 2048)?.len());
        }
    }
    assert_eq!(quartic.critical_strip_zero_count(&window(-5., 0.), 512)?, 1);
    assert_eq!(quartic.critical_strip_zero_count(&window(0., 5.), 512)?, 0);
    assert_eq!(beta.critical_strip_zero_count(&window(6., 6.), 256)?, 0);
    assert_eq!(
        beta.induce(12)?
            .critical_strip_zero_count(&window(0., 10.), 256),
        Err(Error::Domain)
    );
    assert_eq!(
        beta.critical_strip_zero_count(&window(-1., 65537.), 256),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        beta.critical_strip_zero_count(&window(0., 12.), 1),
        Err(Error::ResourceLimit)
    );
    Ok(())
}
