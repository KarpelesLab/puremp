//! Critical-line values, phases and derivatives for primitive characters.
#![cfg(feature = "lfunctions")]
use puremp::{
    Error, Float,
    RoundingMode::*,
    lfunctions::{DirichletCharacter as Chi, DirichletHardyPlan as Plan},
};

fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}
fn height(t: f64) -> Float {
    Float::from_f64(t, 32, Nearest)
}

#[test]
fn agrees_with_riemann_siegel() -> puremp::Result<()> {
    let zeta = Chi::principal(1)?;
    for p in [1, 86] {
        let plan = Plan::new(&zeta, p)?;
        assert_eq!(plan.precision(), p);
        assert_eq!(plan.character(), &zeta);
        for t in [-18.125, -0., 0., 14.125] {
            let t = height(t);
            for m in [
                Nearest,
                TowardPositive,
                TowardNegative,
                TowardZero,
                AwayFromZero,
            ] {
                let (z, d) = plan.checked_value_and_derivative(&t, m)?;
                assert_eq!(z, t.checked_hardy_z(p, m)?);
                assert_eq!(d, t.checked_hardy_z_derivative(p, m)?);
                assert_eq!(
                    plan.checked_theta(&t, m)?,
                    t.checked_riemann_siegel_theta(p, m)?
                );
                assert_eq!(
                    plan.checked_theta_derivative(&t, m)?,
                    t.checked_riemann_siegel_theta_derivative(p, m)?
                );
                if t.is_zero() {
                    assert_eq!(d.is_sign_negative(), t.is_sign_negative());
                    assert_eq!(
                        plan.checked_theta(&t, m)?.is_sign_negative(),
                        t.is_sign_negative()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn nonreal_character() -> puremp::Result<()> {
    let chi = quartic();
    let conjugate = chi.conjugate();
    let p = 80;
    let a = Plan::new(&chi, p)?;
    let b = Plan::new(&conjugate, p)?;
    // Independent reference from the Hurwitz zeta sum and the Gauss sum.
    let (z, d) = chi.checked_hardy_z_and_derivative(&height(0.), 53, Nearest)?;
    assert_eq!(z.to_f64(), 0.793967590477195);
    assert_eq!(d.to_f64(), 0.0720372801388279);
    let (z, d) = chi.checked_hardy_z_and_derivative(&height(1024.), 53, Nearest)?;
    assert_eq!(z.to_f64(), -0.43823979248132733);
    assert_eq!(d.to_f64(), 4.7566697353210206);
    let (z, d) = chi.checked_hardy_z_and_derivative(&height(4096.), 53, Nearest)?;
    assert_eq!(z.to_f64(), 0.4065068811952113);
    assert_eq!(d.to_f64(), 3.590712675296363);
    let (z, d) = chi.checked_hardy_z_and_derivative(&height(-65536.), 53, Nearest)?;
    assert_eq!(z.to_f64(), 8.121523360069318);
    assert_eq!(d.to_f64(), -15.213010853398503);
    for t in [height(0.), height(2.5), height(17.75).round(153, Nearest)] {
        let (z, d) = a.checked_value_and_derivative(&t, TowardPositive)?;
        assert_eq!(chi.checked_hardy_z(&t, p, TowardPositive)?, z);
        assert_eq!(chi.checked_hardy_z_derivative(&t, p, TowardPositive)?, d);
        assert_eq!(b.checked_value(&t.neg(), TowardPositive)?, z);
        assert_eq!(b.checked_derivative(&t.neg(), TowardNegative)?, d.neg());
        assert_eq!(
            b.checked_theta(&t.neg(), TowardPositive)?,
            a.checked_theta(&t, TowardNegative)?.neg()
        );
        assert_eq!(
            b.checked_theta_derivative(&t.neg(), TowardPositive)?,
            a.checked_theta_derivative(&t, TowardPositive)?
        );
    }
    Ok(())
}

#[test]
fn primitive_character_required() -> puremp::Result<()> {
    let chi = Chi::quadratic(-4)?;
    let t = height(6.);
    assert!(matches!(
        Plan::new(&chi.induce(12)?, 80),
        Err(Error::Domain)
    ));
    assert!(matches!(Plan::new(&chi, 0), Err(Error::Domain)));
    assert!(matches!(
        Plan::new(&chi, u64::MAX),
        Err(Error::ResourceLimit)
    ));
    let plan = Plan::new(&chi, 64)?;
    assert_eq!(
        plan.checked_value(&Float::nan(2), Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        plan.checked_derivative(&height(-65537.), Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        plan.checked_theta(&t.round(8161, Nearest), Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        plan.checked_derivative(&t.checked_ldexp(-66_000)?, Nearest),
        Err(Error::ResourceLimit)
    );
    assert!(plan.checked_value(&t, Nearest)? > Float::zero(1));
    assert!(plan.checked_value(&height(6.1), Nearest)? < Float::zero(1));
    Ok(())
}
