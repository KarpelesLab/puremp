//! Individual terms in the explicit formula from a compact window.
#![cfg(all(feature = "lfunctions", feature = "interval"))]
use puremp::{
    Error, Float, Interval, Result,
    RoundingMode::Nearest,
    lfunctions::{DirichletCharacter, DirichletZeroTable, ZetaZeroTable},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

fn window(a: f64, b: f64) -> Interval {
    Interval::new(f(a), f(b), 96)
}

#[test]
fn isolate_one_term() -> Result<()> {
    let mut z = ZetaZeroTable::isolate(&window(0., 128.), &f(1e-19), 4096)?;
    let loose = z.mangoldt_plan()?.zero_tail_bound(2, 14)?;
    assert!(z.certify_through(&f(128.), 512)?);
    let plan = z.mangoldt_plan()?;
    let tight = plan.zero_tail_bound(2, 14)?;
    assert!(tight < loose && tight < f(0.000001));
    let ln2 = f(2.).checked_ln(160, Nearest)?;
    for (m, n) in [(2, 14), (4, 8), (8, 4)] {
        let r = plan.recover(m, n)?;
        assert!(r.value().re.contains(&ln2));
        assert!(r.value().im.lower().is_zero() && r.value().im.upper().is_zero());
        assert_eq!(r.zero_tail(), &plan.zero_tail_bound(m, n)?);
        assert!(r.pole().lower() > &f(0.) && r.trivial_zeros().lower() > &f(0.));
        assert!(r.zeros().im.lower().is_zero() && r.zeros().im.upper().is_zero());
    }
    // Exercise both halves of the first lobe and the next extremum.
    // The corresponding cutoffs uT are about 1.30, 2.25 and 3.71.
    for (m, n, bound) in [(16, 6, 9.34), (9, 6, 0.091), (2, 14, 3.25e-8)] {
        assert!(plan.zero_tail_bound(m, n)? < f(bound));
    }
    // At order eight, uT lies just below π. The bound after the
    // first zero of sinc now controls the error.
    let near = plan.recover(6, 8)?;
    assert!(near.value().re.contains_zero());
    assert!(near.zero_tail() < &f(0.00081));
    let six = plan.recover(6, 6)?;
    assert!(six.value().re.contains_zero());
    assert!(six.value().re.width() < f(0.16));
    // A finite Landau average can miss the target. Subtraction of
    // the recovered interval bounds the discrepancy of that average.
    let a = z.checked_landau_sum(2, &f(128.))?.re;
    let error = a.sub(&plan.recover(2, 14)?.value().re);
    assert!(error.contains(&a.midpoint().sub(&ln2, 160, Nearest)));
    assert!(!error.contains_zero());
    Ok(())
}

#[test]
fn signed_characters_and_trivial_zeros() -> Result<()> {
    let quartic =
        DirichletCharacter::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    let q = f(2.).checked_ln(160, Nearest)?;
    for (chi, sign) in [
        (quartic.clone(), 1),
        (quartic.conjugate(), -1),
        (DirichletCharacter::quadratic(5)?, 0),
    ] {
        let mut d = DirichletZeroTable::isolate(&chi, &window(-72., 72.), &f(1e-18), 8192)?;
        assert!(d.certify_through(&f(72.), 512)?);
        let plan = d.mangoldt_plan()?;
        let terms = plan.recover(2, 10)?;
        let b = terms.value();
        assert!(terms.pole().upper().is_zero());
        assert!(terms.trivial_zeros().lower() > &f(0.));
        assert!(b.re.width() < f(0.01));
        if sign == 0 {
            assert!(b.re.contains(&q.neg()) && b.im.width().is_zero());
        } else {
            assert!(b.re.contains_zero());
            assert!(b.im.contains(&q.mul(&f(f64::from(sign)), 160, Nearest)));
        }
        for m in [5, 6, 10, 12, 14, 15, 25] {
            let r = plan.recover(m, 6)?;
            assert!(r.value().re.contains_zero() && r.value().im.contains_zero());
        }
    }
    Ok(())
}

#[test]
fn gaps_small_cutoffs_and_large_indices() -> Result<()> {
    let z = ZetaZeroTable::isolate(&window(0., 30.), &f(1e-18), 512)?;
    let empty = ZetaZeroTable::isolate(&window(0., 1.), &f(1e-18), 512)?;
    let mut gap = ZetaZeroTable::from_brackets(&z.ordinates()[1..])?;
    assert!(!gap.certify_through(&f(30.), 512)?);
    let ln3 = f(3.).checked_ln(160, Nearest)?;
    for table in [&gap, &empty] {
        let plan = table.mangoldt_plan()?;
        for n in [2, 6, 12, 26, 128, 256] {
            assert!(plan.recover(9, n)?.value().re.contains(&ln3));
            assert!(plan.recover(u64::MAX, n)?.value().re.contains_zero());
        }
        for (m, n) in [(1, 4), (2, 0), (2, 3), (0, 2)] {
            assert!(matches!(plan.recover(m, n), Err(Error::Domain)));
        }
        assert_eq!(plan.zero_tail_bound(3, 258), Err(Error::ResourceLimit));
    }
    Ok(())
}

#[test]
fn discrete_decisions() -> Result<()> {
    use puremp::lfunctions::SpectralCoefficient::{RootOfUnity, Zero};
    let empty = ZetaZeroTable::isolate(&window(0., 1.), &f(1e-16), 512)?;
    let plan = empty.mangoldt_plan()?;
    assert_eq!(plan.suggested_order(1), Err(Error::Domain));
    assert_eq!(plan.suggested_order(2)?, 2);
    assert_eq!(plan.recover_auto(2)?.identify_prime_power(2)?, None);
    let chi =
        DirichletCharacter::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    let mut z = DirichletZeroTable::isolate(&chi, &window(-128., 128.), &f(1e-17), 8192)?;
    assert!(z.certify_through(&f(128.), 512)?);
    let plan = z.mangoldt_plan()?;
    for (m, prime, expected) in [
        (
            2,
            2,
            RootOfUnity {
                exponent: 1,
                order: 4,
            },
        ),
        (
            3,
            3,
            RootOfUnity {
                exponent: 3,
                order: 4,
            },
        ),
        (
            4,
            2,
            RootOfUnity {
                exponent: 2,
                order: 4,
            },
        ),
        (5, 5, Zero),
    ] {
        let a = plan.recover_auto(m)?;
        assert_eq!(a.index(), m);
        assert_eq!(a.certifies_zero()?, expected == Zero);
        assert_eq!(a.identify_prime_power(prime)?, Some(expected));
    }
    let six = plan.recover_auto(6)?;
    for p in [0, 1, 2, 3, 4, 5, 6] {
        assert!(matches!(six.identify_prime_power(p), Err(Error::Domain)));
    }
    Ok(())
}

#[test]
fn paired_transform_and_one_sided_table() -> Result<()> {
    let chi = DirichletCharacter::principal(1)?;
    let d = DirichletZeroTable::isolate(&chi, &window(-30., 30.), &f(1e-18), 1024)?;
    let half = &d.ordinates()[3..];
    let z = ZetaZeroTable::from_brackets(half)?;
    let side = DirichletZeroTable::from_brackets(&chi, half)?;
    let paired = d.mangoldt_plan()?.into_owned().recover(2, 8)?;
    // The reciprocal mass at 2 is the same type for both tables.
    // Reflection of the stored ordinates never changes its denominator.
    assert!(paired.zero_tail() < side.mangoldt_plan()?.recover(2, 8)?.zero_tail());
    let positive = side.mangoldt_plan()?.recover(2, 8)?;
    let expected = z.mangoldt_plan()?.recover(2, 8)?;
    assert_eq!(paired.zeros().re.lower(), expected.zeros().re.lower());
    assert_eq!(paired.zeros().re.upper(), expected.zeros().re.upper());
    assert!(paired.zeros().im.width().is_zero());
    assert!(!positive.zeros().im.contains_zero());
    assert!(
        positive
            .zeros()
            .re
            .add(&positive.zeros().re)
            .intersect(&paired.zeros().re)
            .is_some()
    );
    Ok(())
}

#[test]
fn exact_or_spectral_decisions() -> Result<()> {
    use puremp::lfunctions::{MangoldtSource::*, SpectralCoefficient::*, von_mangoldt};
    let chi =
        DirichletCharacter::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    let plan = {
        let mut z = DirichletZeroTable::isolate(&chi, &window(-128., 128.), &f(1e-17), 8192)?;
        assert!(z.certify_through(&f(128.), 512)?);
        z.mangoldt_plan()?.into_owned()
    };
    for index in [2, 3, 4, 5, 6] {
        let v = plan.recover_auto(index)?;
        let c = v.identify()?.unwrap();
        assert_eq!(c, plan.resolve(index)?);
        assert_eq!(c.source(), Spectral);
        let direct = chi.von_mangoldt(index)?;
        assert_eq!(direct.source(), Arithmetic);
        assert_eq!(c.index(), index);
        assert_eq!(
            (c.prime(), c.power(), c.phase()),
            (direct.prime(), direct.power(), direct.phase())
        );
        let exact = c.enclosure(176)?;
        assert!(exact.re.intersect(&v.value().re).is_some());
        assert!(exact.im.intersect(&v.value().im).is_some());
    }
    assert_eq!(plan.resolve(0), Err(Error::Domain));
    assert!(plan.resolve(1)?.is_zero());
    let first = plan.resolve(2)?;
    assert_eq!(
        first.phase(),
        RootOfUnity {
            exponent: 1,
            order: 4
        }
    );
    assert!(matches!(first.enclosure(0), Err(Error::Domain)));
    assert!(matches!(first.enclosure(8161), Err(Error::ResourceLimit)));
    let empty = ZetaZeroTable::isolate(&window(0., 1.), &f(1e-12), 32)?;
    let plan = empty.mangoldt_plan()?;
    assert_eq!(plan.recover_auto(2)?.identify()?, None);
    for index in [1, 2, 27, 36, 81, 121, 1 << 63, u64::MAX - 58, u64::MAX] {
        assert_eq!(plan.resolve(index)?, von_mangoldt(index)?);
    }
    let partial = DirichletZeroTable::isolate(&chi, &window(0., 1.), &f(1e-12), 32)?;
    let plan = partial.mangoldt_plan()?.into_owned();
    for index in [5, 6, 9, 25, 81, 1 << 63, u64::MAX - 58, u64::MAX] {
        assert_eq!(plan.resolve(index)?, chi.von_mangoldt(index)?);
    }
    Ok(())
}
