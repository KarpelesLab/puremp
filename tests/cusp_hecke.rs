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
    use puremp::lfunctions::{EulerFactor, ramanujan_tau};
    use std::time::Instant;
    let small = ModularFormBasis::new(12, 1).unwrap();
    let big = ModularFormBasis::new(512, 42).unwrap();
    // The coefficient table uses Jacobi's identity independently of
    // both the scalar τ method and the Eichler–Selberg trace.
    let start = Instant::now();
    let tau = DirichletSeries::ramanujan_tau(65_536).unwrap();
    println!("Full τ table in {:?}", start.elapsed());
    for m in [65_521, 65_536] {
        let start = Instant::now();
        let value = ramanujan_tau(m).unwrap();
        println!("Isolated τ({m}) in {:?}", start.elapsed());
        assert_eq!(tau.coefficient(m), Some(&value));
        assert_eq!(small.cusp_hecke_trace(m).unwrap(), value);
        if m == 65_521 {
            let local = EulerFactor::ramanujan(m).unwrap();
            assert_eq!(local.coefficients(1).unwrap()[1], value);
            assert_eq!(
                ramanujan_tau(m * m).unwrap(),
                value.square() - Int::from(m).pow(11)
            );
        }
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

#[test]
fn characteristic_polynomials_and_euler_denominators() {
    use puremp::lfunctions::EulerFactor;
    let b = ModularFormBasis::new(24, 2).unwrap();
    assert_eq!(
        b.cusp_hecke_polynomial(2).unwrap().coeffs(),
        [-20_468_736, -1080, 1].map(Int::from)
    );
    assert_eq!(
        b.cusp_euler_factor(2).unwrap().polynomial().coeffs(),
        [1i64, -1080, -3691520, -9059696640, 70368744177664].map(Int::from)
    );
    let delta = ModularFormBasis::new(12, 1).unwrap();
    for p in [2, 3, 11, 97, 257] {
        assert_eq!(delta.cusp_euler_factor(p), EulerFactor::ramanujan(p));
    }
    for k in [0, 2, 10, 14, 511] {
        let empty = ModularFormBasis::new(k, 0).unwrap();
        assert_eq!(empty.cusp_hecke_polynomial(6).unwrap().coeffs(), [Int::ONE]);
        assert_eq!(
            empty.cusp_euler_factor(37).unwrap().polynomial().coeffs(),
            [Int::ONE]
        );
        assert_eq!(empty.cusp_euler_factor(4), Err(Error::Domain));
    }
    for n in [0, 1, 4, 9, 121, 65536] {
        assert_eq!(b.cusp_euler_factor(n), Err(Error::Domain));
    }
    assert_eq!(b.cusp_hecke_polynomial(0), Err(Error::Domain));
    assert_eq!(b.cusp_euler_factor(usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(b.cusp_hecke_polynomial(65537), Err(Error::ResourceLimit));
}

#[test]
fn local_factors_match_block_matrix_and_prime_power_traces() {
    use puremp::{Matrix, lfunctions::EulerFactor};
    for k in [12, 24, 36, 48, 98] {
        let b = ModularFormBasis::new(k, 64).unwrap();
        let d = b.cusp_dimension();
        for p in [2, 3, 7] {
            let t = b.cusp_hecke_matrix(p).unwrap();
            let q = Int::from(p).pow(u64::from(k - 1));
            let local = b.cusp_euler_factor(p).unwrap();
            let mut block = Matrix::<Int>::zeros(2 * d, 2 * d);
            for i in 0..d {
                for j in 0..d {
                    block.set(i, j, t.get(i, j).clone());
                }
                block.set(i, i + d, -&q);
                block.set(i + d, i, Int::ONE);
            }
            assert_eq!(EulerFactor::from_matrix(&block).unwrap(), local);
            let sums = local.power_sums(4).unwrap();
            assert_eq!(sums[0], Int::from(2 * d));
            assert_eq!(sums[1], b.cusp_hecke_trace(p).unwrap());
            for (j, s) in sums.iter().enumerate().skip(2) {
                let n = p.pow(j as u32);
                let u = b.cusp_hecke_trace(n).unwrap();
                let v = b.cusp_hecke_trace(n / (p * p)).unwrap();
                assert_eq!(*s, u - &q * v);
            }
        }
    }
}

#[test]
fn characteristic_polynomial_matches_ring_algorithm() {
    use puremp::RingMatrix;
    for (k, m) in [(24, 1), (120, 6), (240, 1), (240, 2), (252, 3)] {
        let b = ModularFormBasis::new(k, 64).unwrap();
        let a = b.cusp_hecke_matrix(m).unwrap();
        assert_eq!(b.cusp_hecke_polynomial(m).unwrap().coeffs(), a.charpoly());
    }
}

#[test]
#[ignore = "manual check against the integer ring algorithm at maximum index"]
fn cusp_polynomial_limits() {
    use puremp::RingMatrix;
    use std::time::Instant;
    let b = ModularFormBasis::new(512, 84).unwrap();
    let start = Instant::now();
    let polynomial = b.cusp_hecke_polynomial(65536).unwrap();
    println!("weight 512 T_65536 polynomial in {:?}", start.elapsed());
    let start = Instant::now();
    let reference = b.cusp_hecke_matrix(65536).unwrap().charpoly();
    println!(
        "weight 512 T_65536 via ring algorithm in {:?}",
        start.elapsed()
    );
    assert_eq!(polynomial.coeffs(), reference);
    let p = 65_521;
    let local = b.cusp_euler_factor(p).unwrap();
    assert_eq!(local.degree(), 84);
    let c = local.polynomial().coeffs();
    assert_eq!(c[1], -b.cusp_hecke_trace(p).unwrap());
    assert_eq!(c[84], Int::from(p).pow(511 * 42));
    for j in 1..=42 {
        assert_eq!(c[42 + j], &c[42 - j] * Int::from(p).pow(511 * j as u64));
    }
}
