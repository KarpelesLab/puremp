//! Removing principal Euler factors, including finite parts at the pole.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Float, Int, Rational,
    RoundingMode::*,
    lfunctions::{DirichletCharacter as Chi, PeriodicDirichletSeries as Series},
};
const MODES: [puremp::RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

#[test]
fn principal_regular_terms() -> puremp::Result<()> {
    let w = 320;
    let f = |x: i32| Float::from_int(&Int::from(x), w, Nearest);
    let gamma = Float::checked_euler_gamma(w, Nearest)?;
    let g1 = Float::checked_stieltjes(1, w, Nearest)?;
    let c = &gamma + &f(3).checked_ln(w, Nearest)? / &f(2);
    let slope =
        (&(&gamma - &f(3).checked_ln(w, Nearest)? / &f(2)) * (&c - &gamma) - g1) * f(2) / f(3);
    for q in [3, 9, 81, 6561] {
        let chi = Chi::principal(q)?;
        assert_eq!(chi.l_residue(), Rational::new(2.into(), 3.into()));
        let series = Series::from_character(&chi)?;
        for mode in MODES {
            for p in [1, 53, 128] {
                let v = (&c * f(2) / f(3)).round(p, mode);
                assert_eq!(chi.checked_euler_kronecker(p, mode)?, c.round(p, mode));
                assert_eq!(chi.checked_l_finite_part(p, mode)?, v);
                assert_eq!(series.checked_regularized(&f(1), p, mode)?, v);
                assert_eq!(
                    series.checked_regularized_derivative(&f(1), p, mode)?,
                    slope.round(p, mode)
                );
            }
        }
    }
    Ok(())
}

#[test]
fn missing_primes_and_nonprincipal_periods() -> puremp::Result<()> {
    let one = Float::from_f64(1., 53, Nearest);
    let p = 76;
    let principal = Chi::principal(30)?;
    assert_eq!(principal.l_residue(), "4/15".parse()?);
    assert_eq!(principal.checked_l(&one, p, Nearest), Err(Error::Domain));
    assert_eq!(
        principal.checked_l_finite_part(0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        principal.checked_l_finite_part(u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
    let beta = Chi::quadratic(-4)?;
    assert_eq!(beta.l_residue(), Rational::ZERO);
    assert_eq!(
        beta.checked_l_finite_part(p, Nearest)?,
        beta.checked_l(&one, p, Nearest)?
    );
    assert_eq!(beta.checked_euler_kronecker(p, Nearest), Err(Error::Domain));
    let chi = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    assert_eq!(chi.checked_l_finite_part(p, Nearest), Err(Error::Domain));
    assert_eq!(
        chi.checked_complex_l_finite_part(p, Nearest)?,
        chi.checked_complex_l(&Complex::new(one.clone(), Float::zero(53)), p, Nearest)?
    );
    // Same number of active residues as a principal period, different support.
    let even = Series::new(vec![Int::ZERO, Int::ONE])?;
    let half = (Float::checked_euler_gamma(160, Nearest)?
        - Float::from_f64(2., 160, Nearest).checked_ln(160, Nearest)?)
    .ldexp(-1);
    assert_eq!(
        even.checked_regularized(&one, p, Nearest)?,
        half.round(p, Nearest)
    );
    Ok(())
}
