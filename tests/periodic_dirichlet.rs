//! Exact periodic Dirichlet data and independent Hurwitz comparisons.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Int, Rational,
    lfunctions::{DirichletCharacter as Chi, PeriodicDirichletSeries as Periodic},
};

type Q = Complex<Rational>;
fn period(a: &[i32]) -> Periodic {
    Periodic::new(a.iter().copied().map(Int::from).collect()).unwrap()
}

#[test]
fn period_residue_and_indices() {
    let p = period(&[1, -1, 3].repeat(12));
    assert_eq!(p.period(), 3);
    assert_eq!(p, period(&[1, -1, 3]));
    assert_eq!(p.coefficient(0), None);
    assert_eq!(p.coefficient(6), Some(&Q::from_real(Rational::from(3))));
    assert_eq!(p.coefficient(7), Some(&Q::from_real(Rational::ONE)));
    assert_eq!(
        p.coefficient(usize::MAX),
        Some(&p.coefficients()[(usize::MAX - 1) % 3])
    );
    assert!(p.is_real());
    assert_eq!(p.residue(), &Q::from_real(Rational::ONE));
    let zero = period(&[0; 125]);
    assert_eq!(zero.period(), 1);
    assert!(zero.residue().is_zero());
    assert_eq!(zero.value_at_nonpositive(512), Ok(Q::default()));
}

#[test]
fn gaussian_bernoulli_sums() {
    let p = Periodic::from_complex(vec![
        Q::new("1/3".parse().unwrap(), "1/8".parse().unwrap()),
        Q::from_real("-5/17".parse().unwrap()),
        Q::imaginary("1/2".parse().unwrap()),
        Q::default(),
        Q::new("2/7".parse().unwrap(), "-7/16".parse().unwrap()),
    ])
    .unwrap();
    assert!(!p.is_real());
    assert_eq!(
        p.residue(),
        &Q::new("116/1785".parse().unwrap(), "3/80".parse().unwrap())
    );
    for n in [0, 1, 2, 3, 4, 5, 16, 31, 50] {
        let mut total = Q::default();
        for j in 1..=5 {
            let ratio = Rational::new(Int::from(j), Int::from(5));
            let y = ratio
                .hurwitz_zeta_at_nonpositive(n)
                .unwrap()
                .mul(&Rational::from(Int::from(5).pow(n)));
            total = total.add(&p.coefficient(j).unwrap().mul(&Q::from_real(y)));
        }
        assert_eq!(p.value_at_nonpositive(n), Ok(total));
    }
}

#[test]
fn periodic_characters() {
    for d in [-4, -3, 5, 8, 12] {
        let chi = Chi::quadratic(d).unwrap();
        let p = Periodic::from_character(&chi).unwrap();
        for n in 0..=12 {
            assert_eq!(
                p.value_at_nonpositive(n),
                Ok(Q::from_real(chi.l_at_nonpositive(n).unwrap()))
            );
        }
    }
    let chi = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap();
    let p = Periodic::from_character(&chi).unwrap();
    assert_eq!(
        p.value_at_nonpositive(0),
        Ok(Q::new("3/5".parse().unwrap(), "1/5".parse().unwrap()))
    );
    let cubic = Chi::from_exponents(
        7,
        3,
        &[None, Some(0), Some(2), Some(1), Some(1), Some(2), Some(0)],
    )
    .unwrap();
    assert_eq!(Periodic::from_character(&cubic), Err(Error::Domain));
}

#[test]
fn periodic_limits() {
    assert_eq!(Periodic::new(vec![]), Err(Error::Domain));
    assert_eq!(
        Periodic::new(vec![Int::ZERO; 65537]),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Periodic::new(vec![Int::ONE << 131_072u64]),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        period(&[1]).value_at_nonpositive(u64::MAX),
        Err(Error::ResourceLimit)
    );
}
