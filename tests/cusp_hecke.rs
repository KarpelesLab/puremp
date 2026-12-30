//! Independent checks of the level-one Hecke algebra.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int,
    lfunctions::{DirichletSeries, ModularFormBasis},
};

#[test]
fn trace_agrees_with_fourier_coefficients() {
    for weight in [12, 16, 18, 20, 22, 24, 26, 28, 36, 48, 50, 72] {
        let short = ModularFormBasis::new(weight, (weight / 12) as usize).unwrap();
        let d = short.cusp_dimension();
        assert_eq!(d + 1, short.dimension());
        let full = ModularFormBasis::new(weight, 16 * d).unwrap();
        for m in 1..=16 {
            let matrix = full.hecke_matrix(m).unwrap();
            let expected: Int = (1..=d)
                .map(|i| matrix.get(i, i).to_integer().unwrap())
                .sum();
            assert_eq!(
                short.cusp_hecke_trace(m).unwrap(),
                expected,
                "weight {weight}, m={m}"
            );
        }
    }
}

#[test]
fn weight_twelve_traces_recover_ramanujan_tau() {
    let b = ModularFormBasis::new(12, 1).unwrap();
    let tau = DirichletSeries::ramanujan_tau(4096).unwrap();
    for n in (1..=128).chain([361, 997, 1024, 1210, 1927, 2520, 4096]) {
        assert_eq!(b.cusp_hecke_trace(n).unwrap(), *tau.coefficient(n).unwrap());
    }
}

#[test]
fn trace_indices_and_empty_spaces() {
    for k in [0, 1, 2, 4, 6, 8, 10, 11, 14, 511] {
        let b = ModularFormBasis::new(k, 0).unwrap();
        assert_eq!(b.cusp_dimension(), 0);
        assert_eq!(b.cusp_hecke_trace(65_536), Ok(Int::ZERO));
        assert_eq!(b.cusp_hecke_trace(0), Err(Error::Domain));
        assert_eq!(b.cusp_hecke_trace(usize::MAX), Err(Error::ResourceLimit));
    }
    let b = ModularFormBasis::new(512, 42).unwrap();
    assert_eq!(b.cusp_hecke_trace(1), Ok(Int::from(42)));
}

#[test]
#[ignore = "manual checks at the maximum weight and index"]
fn cusp_trace_limits() {
    use puremp::lfunctions::ramanujan_tau;
    use std::time::Instant;
    let small = ModularFormBasis::new(12, 1).unwrap();
    let big = ModularFormBasis::new(512, 42).unwrap();
    for m in [65_521, 65_536] {
        assert_eq!(small.cusp_hecke_trace(m), ramanujan_tau(m));
        let start = Instant::now();
        let x = big.cusp_hecke_trace(m).unwrap();
        println!("trace weight 512 m={m} in {:?}", start.elapsed());
        assert!(x.bit_len() <= 4105);
    }
}

#[test]
fn matrix_columns_agree_with_the_full_basis() {
    use puremp::{Matrix, Rational};
    let b = ModularFormBasis::new(24, 2).unwrap();
    assert_eq!(
        b.cusp_hecke_matrix(2).unwrap(),
        Matrix::new(2, 2, [696, 1, 20_736_000, 384].map(Int::from).to_vec())
    );
    for weight in [12, 24, 36, 48, 64, 98] {
        let short = ModularFormBasis::new(weight, (weight / 12) as usize).unwrap();
        let d = short.cusp_dimension();
        let full = ModularFormBasis::new(weight, 25 * d).unwrap();
        for m in [1, 2, 3, 4, 6, 9, 11, 12, 25] {
            let matrix = short.cusp_hecke_matrix(m).unwrap();
            assert_eq!(full.cusp_hecke_matrix(m).unwrap(), matrix);
            assert_eq!((matrix.rows(), matrix.cols()), (d, d));
            let expected = full.hecke_matrix(m).unwrap();
            for i in 0..d {
                for j in 0..d {
                    assert_eq!(
                        &Rational::from(matrix.get(i, j).clone()),
                        expected.get(i + 1, j + 1)
                    );
                }
            }
        }
    }
}

#[test]
fn hecke_relations_and_large_prime_trace_pairing() {
    let b = ModularFormBasis::new(48, 4).unwrap();
    let t = |m| b.cusp_hecke_matrix(m).unwrap();
    assert_eq!(t(9).mul(&t(16)), t(144));
    assert_eq!(t(27).mul(&t(80)), t(2160));
    for (m, n) in [(6, 8), (18, 12), (256, 256)] {
        let mut expected = t(m * n);
        for a in 2..=m.min(n) {
            if m % a == 0 && n % a == 0 {
                let scale = Int::from(a).pow(47);
                let term = t((m / a) * (n / a));
                for (x, y) in expected.as_mut_slice().iter_mut().zip(term.as_slice()) {
                    x.addmul(&scale, y);
                }
            }
        }
        assert_eq!(t(m).mul(&t(n)), expected);
    }
    // Beyond the maximum basis precision the trace pairing alone
    // determines the action. Test all d pairings and commutativity.
    let p = 8209;
    let large = t(p);
    for m in 1..=b.cusp_dimension() {
        let pair = t(m).mul(&large);
        assert_eq!(pair, large.mul(&t(m)));
        let trace: Int = (0..pair.rows()).map(|i| pair.get(i, i)).sum();
        assert_eq!(trace, b.cusp_hecke_trace(p * m).unwrap());
    }
}

#[test]
fn rational_forms_can_be_expanded_after_hecke_action() {
    use puremp::Rational;
    for weight in [12, 24, 36, 50] {
        let d = (weight / 12) as usize;
        let b = ModularFormBasis::new(weight, d).unwrap();
        let mut c = vec![Rational::ZERO];
        c.extend((1..=b.cusp_dimension()).map(|j| Rational::new(Int::from(j), Int::from(j + 1))));
        let f = b.cusp_form(&b.compose(&c).unwrap()).unwrap();
        assert_eq!(f.hecke(1).unwrap(), f);
        for m in [2, 3, 4, 6, 9, 25, 37] {
            let expected = f.q_expansion(9 * m).unwrap().hecke(weight, m).unwrap();
            let g = f.hecke(m).unwrap();
            assert_eq!(g.weight(), weight);
            assert_eq!(g.q_expansion(9).unwrap(), expected);
        }
        assert_eq!(f.hecke(5).unwrap().hecke(6).unwrap(), f.hecke(30).unwrap());
        assert_eq!(f.hecke(0), Err(Error::Domain));
        assert_eq!(f.hecke(65_537), Err(Error::ResourceLimit));
    }
}

#[test]
fn zero_forms_empty_matrices_and_indices() {
    use puremp::{Matrix, Rational};
    for k in [0, 2, 10, 14, 511] {
        let b = ModularFormBasis::new(k, 0).unwrap();
        assert_eq!(b.cusp_hecke_matrix(2).unwrap(), Matrix::zeros(0, 0));
        assert_eq!(b.cusp_hecke_matrix(0), Err(Error::Domain));
        assert_eq!(b.cusp_hecke_matrix(usize::MAX), Err(Error::ResourceLimit));
    }
    for k in [2, 14, 36] {
        let b = ModularFormBasis::new(k, 3).unwrap();
        let f = b.compose(&vec![Rational::ZERO; b.dimension()]).unwrap();
        let zero = b.cusp_form(&f).unwrap();
        assert_eq!(zero.hecke(65_521).unwrap(), zero);
    }
}

#[test]
#[ignore = "manual upper bound and large-prime pairing check"]
fn cusp_matrix_limits() {
    use std::time::Instant;
    let b = ModularFormBasis::new(512, 42).unwrap();
    let t2 = b.cusp_hecke_matrix(2).unwrap();
    for m in [65_521, 65_536] {
        let start = Instant::now();
        let a = b.cusp_hecke_matrix(m).unwrap();
        println!("matrix weight 512 m={m} in {:?}", start.elapsed());
        let trace: Int = (0..a.rows()).map(|i| a.get(i, i)).sum();
        assert_eq!(trace, b.cusp_hecke_trace(m).unwrap());
        assert_eq!(t2.mul(&a), a.mul(&t2));
    }
}
