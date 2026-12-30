//! Independent checks of the simultaneous normalized level-one eigenforms.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Poly,
    lfunctions::{ModularFormBasis, ramanujan_tau},
};

#[test]
fn one_dimensional_spaces_give_the_normalized_basis_vector() {
    for k in [12, 16, 18, 20, 22, 26] {
        let b = ModularFormBasis::new(k, 32).unwrap();
        let f = b.cusp_eigenforms().unwrap();
        assert_eq!(f.weight(), k);
        assert_eq!(f.dimension(), 1);
        assert_eq!(f.through(), 32);
        assert_eq!(f.denominator(), &Poly::constant(Int::ONE));
        assert_eq!(f.polynomial(), &b.cusp_hecke_polynomial(2).unwrap());
        for (i, c) in b.forms()[1].coefficients().iter().enumerate() {
            assert_eq!(
                f.coefficient_numerator(i).unwrap(),
                Poly::constant(c.to_integer().unwrap())
            );
        }
    }
    let f = ModularFormBasis::new(12, 1)
        .unwrap()
        .cusp_eigenforms()
        .unwrap();
    assert_eq!(
        f.coefficient_numerator(65536).unwrap(),
        Poly::constant(ramanujan_tau(65536).unwrap())
    );
}

#[test]
fn weight_twenty_four_eigenlines_from_the_two_by_two_matrix() {
    let b = ModularFormBasis::new(24, 96).unwrap();
    let f = b.cusp_eigenforms().unwrap();
    assert_eq!(
        f.polynomial().coeffs(),
        [-20468736, -1080, 1].map(Int::from)
    );
    assert_eq!(f.denominator().coeffs(), [-1080, 2].map(Int::from));
    assert_eq!(
        f.coefficient_numerators()[2].coeffs(),
        [40937472, 1080].map(Int::from)
    );
    // The first row of T₂ is (696, 1), so the normalized eigenform is
    // E₄³Δ + (α−696)Δ². Check every coefficient as a polynomial modulo χ.
    for (n, p) in f.coefficient_numerators().iter().enumerate() {
        let a = b.forms()[1].coefficients()[n].numerator();
        let c = b.forms()[2].coefficients()[n].numerator();
        let expected = Poly::new(vec![a - c.mul_u64(696), c.clone()]);
        assert_eq!(p, &expected.mul(f.denominator()).rem(f.polynomial()));
    }
}

#[test]
fn all_conjugates_satisfy_hecke_relations_and_projection() {
    for k in [24, 36, 48, 62, 96] {
        let b = ModularFormBasis::new(k, 72).unwrap();
        let f = b.cusp_eigenforms().unwrap();
        let d = f.dimension();
        let chi = f.polynomial();
        let coeff = f.coefficient_numerators();
        let den = f.denominator();
        assert_eq!(den, &chi.derivative());
        assert_eq!(coeff.len(), 73);
        assert!(coeff[0].is_zero());
        assert_eq!(coeff[2], den.mul(&Poly::monomial(Int::ONE, 1)).rem(chi));
        for (n, p) in coeff.iter().enumerate().skip(1) {
            assert_eq!(p.coeff(d - 1), b.cusp_hecke_trace(n).unwrap());
        }
        for m in 2..=8 {
            for n in 1..=9 {
                let mut sum = Poly::zero();
                for a in 1..=m.min(n) {
                    if m % a == 0 && n % a == 0 {
                        let scale = Int::from(a).pow(u64::from(k - 1));
                        sum = sum.add(&coeff[(m / a) * (n / a)].mul(&Poly::constant(scale)));
                    }
                }
                assert_eq!(
                    coeff[m].mul(&coeff[n]).rem(chi),
                    den.mul(&sum).rem(chi),
                    "k={k} m={m} n={n}"
                );
            }
            let t = b.hecke_matrix(m).unwrap();
            let v: Vec<_> = f
                .coordinate_numerators()
                .as_slice()
                .chunks_exact(d)
                .map(|r| Poly::new(r.to_vec()))
                .collect();
            for i in 0..d {
                let mut image = Poly::zero();
                for (j, p) in v.iter().enumerate() {
                    let c = t.get(i + 1, j + 1).to_integer().unwrap();
                    image = image.add(&p.mul(&Poly::constant(c)));
                }
                assert_eq!(image.mul(den).rem(chi), v[i].mul(&coeff[m]).rem(chi));
            }
        }
    }
}

#[test]
fn isolated_coefficients_match_longer_prefixes_and_check_limits() {
    for k in [12, 24, 48, 128] {
        let d = (k / 12) as usize;
        let short = ModularFormBasis::new(k, d)
            .unwrap()
            .cusp_eigenforms()
            .unwrap();
        let full = ModularFormBasis::new(k, 160)
            .unwrap()
            .cusp_eigenforms()
            .unwrap();
        assert_eq!(short.polynomial(), full.polynomial());
        assert_eq!(short.coordinate_numerators(), full.coordinate_numerators());
        for n in [0, 1, 2, 11, 16, 27, 48, 127, 160] {
            assert_eq!(
                short.coefficient_numerator(n).unwrap(),
                full.coefficient_numerators()[n]
            );
        }
        for n in [65537, usize::MAX] {
            assert_eq!(short.coefficient_numerator(n), Err(Error::ResourceLimit));
        }
    }
    for k in [0, 1, 2, 8, 14, 511] {
        assert_eq!(
            ModularFormBasis::new(k, 0).unwrap().cusp_eigenforms(),
            Err(Error::Domain)
        );
    }
}

#[test]
#[ignore = "certify every supported nonzero cusp space and benchmark maximal weight"]
fn all_weights_and_largest_space() {
    use std::time::Instant;
    let all = Instant::now();
    for k in (12..=512).step_by(2).filter(|&k| k != 14) {
        let b = ModularFormBasis::new(k, (k / 12) as usize).unwrap();
        let f = b.cusp_eigenforms().unwrap();
        assert_eq!(f.dimension(), b.cusp_dimension());
        assert_eq!(f.denominator(), &f.polynomial().derivative());
        assert_eq!(
            f.coefficient_numerator(2).unwrap(),
            f.denominator()
                .mul(&Poly::monomial(Int::ONE, 1))
                .rem(f.polynomial())
        );
    }
    println!("Certified every nonempty space in {:?}", all.elapsed());
    for (k, n) in [(24, 256), (128, 256), (512, 42), (512, 256)] {
        let b = ModularFormBasis::new(k, n).unwrap();
        let start = Instant::now();
        let f = b.cusp_eigenforms().unwrap();
        println!("Weight {k}, order {n}, eigenforms in {:?}", start.elapsed());
        let last = f.coefficient_numerator(n).unwrap();
        assert_eq!(
            last.coeff(f.dimension() - 1),
            b.cusp_hecke_trace(n).unwrap()
        );
    }
}
