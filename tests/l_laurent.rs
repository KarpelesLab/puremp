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

#[test]
fn regular_rows_and_induction() -> puremp::Result<()> {
    let one = Float::from_f64(1., 53, Nearest);
    let p = 97;
    let chi = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    for ch in [
        chi.clone(),
        chi.induce(30)?,
        Chi::quadratic(-4)?.induce(12)?,
    ] {
        let period = Series::from_character(&ch)?;
        let z = Complex::new(one.clone(), Float::zero(1));
        let row = ch.checked_complex_l_laurent(5, p, Nearest)?;
        assert_eq!(row.len(), 6);
        assert_eq!(row, period.checked_complex_laurent(5, p, Nearest)?);
        assert_eq!(row[0], ch.checked_complex_l(&z, p, Nearest)?);
        assert_eq!(row[1], ch.checked_complex_l_derivative(&z, p, Nearest)?);
        let reflected = ch.conjugate().checked_complex_l_laurent(5, p, Nearest)?;
        for (x, y) in row.iter().zip(&reflected) {
            assert_eq!(&x.conj(), y);
        }
    }
    assert_eq!(chi.checked_l_laurent(3, p, Nearest), Err(Error::Domain));
    let a = Series::new(vec![Int::from(2), Int::from(-1), Int::ONE])?;
    let row = a.checked_laurent(4, p, TowardNegative)?;
    assert_eq!(row[0], a.checked_regularized(&one, p, TowardNegative)?);
    assert_eq!(
        row[1],
        a.checked_regularized_derivative(&one, p, TowardNegative)?
    );
    assert_eq!(
        a.checked_laurent(usize::MAX, p, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(a.checked_laurent(0, 0, Nearest), Err(Error::Domain));
    Ok(())
}

#[test]
fn factorials_and_quadratic_fields() -> puremp::Result<()> {
    use puremp::lfunctions::QuadraticZeta;
    let zeta = Chi::principal(1)?;
    let row = zeta.checked_l_laurent(18, 80, Nearest)?;
    for (j, v) in row.iter().enumerate() {
        let x = Float::checked_stieltjes(j as u64, 180, Nearest)?;
        let d = Float::from_int(&Int::factorial(j as u64), 180, Nearest);
        let y = if j % 2 == 0 { x } else { -x };
        assert_eq!(v, &y.div(&d, 80, Nearest));
    }
    let k = QuadraticZeta::new(-4)?;
    assert_eq!(
        k.checked_laurent(4, 97, Nearest)?[0],
        k.checked_finite_part(97, Nearest)?
    );
    assert_eq!(
        k.checked_laurent(256, 64, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        zeta.checked_l_laurent(257, 64, Nearest),
        Err(Error::ResourceLimit)
    );
    Ok(())
}

#[test]
fn regularized_principal_values_and_slopes() -> puremp::Result<()> {
    let f = |n: i32| Float::from_int(&Int::from(n), 128, Nearest);
    let one = f(1);
    let zeta = Chi::principal(1)?;
    let chi = Chi::principal(30)?;
    let beta = Chi::quadratic(-4)?;
    let p = 100;
    let terms = chi.checked_l_laurent(1, p, Nearest)?;
    assert_eq!(chi.checked_l_regularized(&one, p, Nearest)?, terms[0]);
    assert_eq!(
        chi.checked_l_regularized_derivative(&one, p, Nearest)?,
        terms[1]
    );
    assert_eq!(
        chi.checked_l_regularized(&f(0), p, Nearest)?,
        Float::from_rational(&chi.l_residue(), p, Nearest)
    );
    assert_eq!(
        chi.checked_l_regularized_derivative(&f(0), p, Nearest)?,
        Float::from_rational(&chi.l_residue(), p, Nearest)
    );
    for m in MODES {
        let s = Complex::new(one.clone(), one.ldexp(-2048));
        assert_eq!(
            zeta.checked_complex_l_regularized(&s, p, m)?,
            s.checked_zeta_regularized(p, m)?
        );
        assert_eq!(
            zeta.checked_complex_l_regularized_derivative(&s, p, m)?,
            s.checked_zeta_regularized_derivative(p, m)?
        );
        assert_eq!(
            beta.checked_complex_l_regularized(&s, p, m)?,
            beta.checked_complex_l(&s, p, m)?
        );
        let x = f(3);
        let r = Float::from_rational(&chi.l_residue(), 256, Nearest);
        assert_eq!(
            chi.checked_l_regularized(&x, p, m)?,
            (chi.checked_l(&x, 256, Nearest)? - r.ldexp(-1)).round(p, m)
        );
        assert_eq!(
            chi.checked_l_regularized_derivative(&x, p, m)?,
            (chi.checked_l_derivative(&x, 256, Nearest)? + r.ldexp(-2)).round(p, m)
        );
    }
    // A period this large would exhaust a full residue class expansion.
    let big = Chi::principal(65521)?;
    let period = Series::from_character(&big)?;
    let value = period.checked_value(&f(2), p, Nearest)?;
    assert_eq!(value, big.checked_l(&f(2), p, Nearest)?);
    Ok(())
}
