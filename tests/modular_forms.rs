//! Exact level-one q expansions, with independent formal series identities.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Rational,
    lfunctions::{DirichletSeries, QExpansion},
};

fn q(values: &[i64]) -> Vec<Rational> {
    values.iter().copied().map(Rational::from).collect()
}

fn e(k: u32, n: usize) -> QExpansion {
    QExpansion::eisenstein(k, n).unwrap()
}

#[test]
fn normalized_eisenstein_series() {
    for (weight, terms) in [
        (2, [1, -24, -72, -96, -168]),
        (4, [1, 240, 2160, 6720, 17520]),
        (6, [1, -504, -16632, -122976, -532728]),
        (8, [1, 480, 61920, 1050240, 7926240]),
    ] {
        let f = e(weight, 4);
        assert_eq!(f.first_exponent(), 0);
        assert_eq!(f.through(), 4);
        assert_eq!(f.coefficients(), q(&terms));
        assert_eq!(f.truncate(0).unwrap(), e(weight, 0));
    }
    let e12 = e(12, 10);
    assert_eq!(e12.coefficient(1), Some(&"65520/691".parse().unwrap()));
    assert_eq!(e12.to_dirichlet_series(), Err(Error::Domain));
    let e4 = e(4, 100);
    let e6 = e(6, 100);
    assert_eq!(e4.mul(&e4).unwrap(), e(8, 100));
    assert_eq!(e4.mul(&e6).unwrap(), e(10, 100));
    assert_eq!(e6.mul(&e(8, 100)).unwrap(), e(14, 100));
}

#[test]
fn ramanujan_differential_identities() {
    let n = 128;
    let (e2, e4, e6) = (e(2, n), e(4, n), e(6, n));
    assert_eq!(
        e2.theta().unwrap().scale(&Rational::from(12)).unwrap(),
        e2.mul(&e2).unwrap().sub(&e4).unwrap()
    );
    assert_eq!(
        e4.theta().unwrap().scale(&Rational::from(3)).unwrap(),
        e2.mul(&e4).unwrap().sub(&e6).unwrap()
    );
    assert_eq!(
        e6.theta().unwrap().scale(&Rational::from(2)).unwrap(),
        e2.mul(&e6).unwrap().sub(&e4.mul(&e4).unwrap()).unwrap()
    );
    let delta = QExpansion::discriminant(n).unwrap();
    assert_eq!(delta.theta().unwrap(), e2.mul(&delta).unwrap());
    let scaled = e4
        .mul(&e4)
        .unwrap()
        .mul(&e4)
        .unwrap()
        .sub(&e6.mul(&e6).unwrap())
        .unwrap();
    assert_eq!(scaled, delta.scale(&Rational::from(1728)).unwrap());
}

#[test]
fn eta_product_and_ramanujan_coefficients() {
    let n = 120;
    // Direct product q ∏(1−q^m)^24 modulo q^(n+1).
    let mut expected = vec![Int::ZERO; n + 1];
    expected[1] = Int::ONE;
    for m in 1..n {
        for _ in 0..24 {
            for j in (m..=n).rev() {
                let a = expected[j - m].clone();
                expected[j] -= &a;
            }
        }
    }
    let delta = QExpansion::discriminant(n).unwrap();
    let tau = DirichletSeries::ramanujan_tau(n).unwrap();
    assert_eq!(tau.coefficients(), &expected[1..]);
    assert_eq!(delta.to_dirichlet_series().unwrap(), tau);
    assert!(tau.is_multiplicative());
    assert_eq!(
        delta.truncate(8).unwrap().coefficients(),
        q(&[0, 1, -24, 252, -1472, 4830, -6048, -16744, 84480])
    );
    assert_eq!(QExpansion::discriminant(0).unwrap().coefficients(), q(&[0]));
}

#[test]
fn j_invariant_laurent_principal_part_and_identity() {
    let j = QExpansion::j_invariant(255).unwrap();
    assert_eq!(j.first_exponent(), -1);
    assert_eq!(j.through(), 255);
    assert_eq!(j.truncate(0).unwrap(), QExpansion::j_invariant(0).unwrap());
    assert_eq!(
        j.truncate(10).unwrap().coefficients(),
        q(&[
            1,
            744,
            196884,
            21493760,
            864299970,
            20245856256,
            333202640600,
            4252023300096,
            44656994071935,
            401490886656000,
            3176440229784420,
            22567393309593600,
        ])
    );
    assert_eq!(
        j.theta().unwrap().truncate(2).unwrap().coefficients(),
        q(&[-1, 0, 196884, 42987520])
    );
    let j_delta = j.mul(&QExpansion::discriminant(260).unwrap()).unwrap();
    let e4 = e(4, 256);
    let e4_cube = e4.mul(&e4).unwrap().mul(&e4).unwrap();
    assert_eq!(j_delta.first_exponent(), -1);
    assert_eq!(j_delta.through(), 256);
    assert_eq!(j_delta.coefficient(-1), Some(&Rational::ZERO));
    assert_eq!(&j_delta.coefficients()[1..], e4_cube.coefficients());
    let short_delta = QExpansion::discriminant(50).unwrap();
    assert_eq!(short_delta.mul(&j).unwrap().through(), 49);
}

#[test]
fn laurent_algebra_includes_implicit_zeros_and_reduced_fractions() {
    let a = QExpansion::new(-2, q(&[1, 2, 0, 1, 2])).unwrap();
    let b = QExpansion::new(1, q(&[4, 0, 5, 7])).unwrap();
    assert_eq!(a.add(&b).unwrap().coefficients(), q(&[1, 2, 0, 5, 2]));
    assert_eq!(b.sub(&a).unwrap().coefficients(), q(&[-1, -2, 0, 3, -2]));
    assert_eq!(
        b.to_dirichlet_series().unwrap().coefficients(),
        [4, 0, 5, 7].map(Int::from)
    );
    let c = a.mul(&b).unwrap();
    assert_eq!((c.first_exponent(), c.through()), (-1, 2));
    assert_eq!(c.coefficients(), q(&[4, 8, 5, 21]));
    let zero = QExpansion::new(-2, q(&[0, 0, 0, 0])).unwrap();
    assert_eq!(zero.mul(&zero).unwrap().through(), 3);
    let r = QExpansion::new(
        -1,
        ["1/2", "-2/3", "5/6"].map(|s| s.parse().unwrap()).to_vec(),
    )
    .unwrap();
    assert_eq!(
        r.mul(&r).unwrap().coefficients(),
        ["1/4", "-2/3", "23/18"].map(|s| s.parse::<Rational>().unwrap())
    );
    let leading = QExpansion::new(3, q(&[1, 2])).unwrap();
    assert_eq!(
        leading.to_dirichlet_series().unwrap().coefficients(),
        [0, 0, 1, 2].map(Int::from)
    );
}

#[test]
fn invalid_weights_ranges_and_size_limits() {
    for weight in [0, 1, 3, 13] {
        assert_eq!(QExpansion::eisenstein(weight, 10), Err(Error::Domain));
    }
    assert_eq!(QExpansion::eisenstein(514, 10), Err(Error::ResourceLimit));
    assert_eq!(
        QExpansion::eisenstein(2, usize::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        QExpansion::discriminant(usize::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(QExpansion::j_invariant(8193), Err(Error::ResourceLimit));
    assert_eq!(QExpansion::new(1, Vec::new()), Err(Error::Domain));
    for first in [i32::MIN, i32::MAX, -65537, 65536] {
        assert_eq!(
            QExpansion::new(first, q(&[1, 1])),
            Err(Error::ResourceLimit)
        );
    }
    let high = QExpansion::new(65536, q(&[1])).unwrap();
    assert_eq!(high.mul(&high), Err(Error::ResourceLimit));
    let j = QExpansion::j_invariant(0).unwrap();
    assert_eq!(j.truncate(-2), Err(Error::Domain));
    assert_eq!(j.truncate(1), Err(Error::Domain));
    for index in [i32::MIN, i32::MAX, -2, 1] {
        assert_eq!(j.coefficient(index), None);
    }
    let large_denominator = Rational::new(Int::ONE, Int::ONE.mul_2k(262144));
    let x = QExpansion::new(0, vec![large_denominator]).unwrap();
    assert_eq!(x.mul(&x), Err(Error::ResourceLimit));
    let mut xs = vec![Rational::ONE; 1024];
    xs[0] = Rational::from(Int::ONE.mul_2k(1 << 16));
    let x = QExpansion::new(0, xs).unwrap();
    assert_eq!(x.mul(&x), Err(Error::ResourceLimit));
}
