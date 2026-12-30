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
