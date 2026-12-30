//! Isolated coefficients on and beyond the Fourier and Hecke table limits.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Poly, Rational,
    lfunctions::{LevelOneCuspForm, ModularFormBasis, ramanujan_tau},
};

fn sample(weight: u32) -> LevelOneCuspForm {
    let b = ModularFormBasis::new(weight, (weight / 12) as usize).unwrap();
    let mut coords = vec![Rational::ZERO];
    coords.extend((1..=b.cusp_dimension()).map(|i| Rational::new(Int::from(i), Int::from(i + 2))));
    b.cusp_form(&b.compose(&coords).unwrap()).unwrap()
}

#[test]
fn isolated_coefficients_agree_with_expansion_and_large_translates() {
    for k in [12, 24, 36, 50, 96] {
        let f = sample(k);
        let q = f.q_expansion(180).unwrap();
        for n in [0, 1, 2, 3, 4, 6, 9, 12, 27, 60, 101, 125, 128, 179, 180] {
            assert_eq!(
                &f.coefficient(n).unwrap(),
                q.coefficient(n as i32).unwrap(),
                "k={k} n={n}"
            );
        }
        // T_{2^16} T_15 = T_{15·2^16} by coprimality.
        let g = f
            .hecke(65536)
            .unwrap()
            .hecke(15)
            .unwrap()
            .q_expansion(1)
            .unwrap();
        assert_eq!(
            &f.coefficient(15 * 65536).unwrap(),
            g.coefficient(1).unwrap()
        );
    }
}

#[test]
fn machine_sized_smooth_indices_and_large_prime_squares() {
    let f = LevelOneCuspForm::discriminant();
    let family = ModularFormBasis::new(12, 1)
        .unwrap()
        .cusp_eigenforms()
        .unwrap();
    for n in [
        0,
        1,
        65521,
        65521 * 65521,
        1usize << (usize::BITS - 1),
        3usize.pow(16) * 25,
    ] {
        let t = ramanujan_tau(n).unwrap();
        assert_eq!(f.coefficient(n).unwrap(), Rational::from(t.clone()));
        assert_eq!(family.coefficient_numerator(n).unwrap(), Poly::constant(t));
    }
    let p = 65521;
    let f = sample(24);
    let translated = f.hecke(p).unwrap().hecke(p).unwrap();
    let scale = Rational::from(Int::from(p).pow(23));
    assert_eq!(
        f.coefficient(p * p).unwrap(),
        translated.coefficient(1).unwrap() - scale * f.coefficient(1).unwrap()
    );
}

#[test]
fn normalized_coefficients_remain_multiplicative_at_high_indices() {
    let b = ModularFormBasis::new(36, 3).unwrap();
    let f = b.cusp_eigenforms().unwrap();
    let (den, chi) = (f.denominator(), f.polynomial());
    let a = |n| f.coefficient_numerator(n).unwrap();
    for (m, n) in [(65536, 3), (65521, 65519), (2usize.pow(14), 3usize.pow(11))] {
        assert_eq!(a(m).mul(&a(n)).rem(chi), den.mul(&a(m * n)).rem(chi));
    }
    let p = 65521;
    let q = Poly::constant(Int::from(p).pow(35));
    assert_eq!(
        a(p).mul(&a(p)).rem(chi),
        den.mul(&a(p * p).add(&q.mul(den))).rem(chi)
    );
}

#[test]
fn zero_spaces_and_unsupported_primes() {
    for k in [2, 4, 14, 24] {
        let b = ModularFormBasis::new(k, 2).unwrap();
        let zero = b.compose(&vec![Rational::ZERO; b.dimension()]).unwrap();
        let f = b.cusp_form(&zero).unwrap();
        assert_eq!(f.coefficient(0), Ok(Rational::ZERO));
        assert_eq!(f.coefficient(65536 * 9), Ok(Rational::ZERO));
        assert_eq!(f.coefficient(65537), Err(Error::ResourceLimit));
    }
    let f = sample(24);
    let family = ModularFormBasis::new(24, 2)
        .unwrap()
        .cusp_eigenforms()
        .unwrap();
    for n in [65537, 2 * 65537, usize::MAX] {
        assert_eq!(f.coefficient(n), Err(Error::ResourceLimit));
        assert_eq!(family.coefficient_numerator(n), Err(Error::ResourceLimit));
    }
}

#[test]
#[ignore = "release timing of isolated high-weight coefficients"]
fn first_row_timing() {
    use std::time::Instant;
    for k in [48, 240, 512] {
        let f = sample(k);
        let start = Instant::now();
        let x = f.coefficient(65521).unwrap();
        let isolated = start.elapsed();
        let start = Instant::now();
        let y = f.hecke(65521).unwrap().q_expansion(1).unwrap();
        println!(
            "weight {k}, isolated {isolated:?}, full action {:?}",
            start.elapsed()
        );
        assert_eq!(&x, y.coefficient(1).unwrap());
    }
}
