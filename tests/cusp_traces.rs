//! Traces and moments on the level-one cusp space.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Matrix, Rational,
    lfunctions::{LevelOneCuspForm, ModularFormBasis},
};

fn trace(a: &Matrix<Int>) -> Int {
    (0..a.rows()).map(|i| a.get(i, i)).sum()
}

#[test]
fn trace_form_agrees_with_independent_fourier_matrices() {
    for weight in [12, 16, 24, 36, 50, 72] {
        let short = ModularFormBasis::new(weight, (weight / 12) as usize).unwrap();
        let form = short.cusp_trace_form().unwrap();
        assert_eq!(form.weight(), weight);
        if weight == 12 {
            assert_eq!(form, LevelOneCuspForm::discriminant());
        }
        let d = short.cusp_dimension();
        let full = ModularFormBasis::new(weight, 20 * d).unwrap();
        let q = form.q_expansion(20).unwrap();
        assert_eq!(q.coefficient(0), Some(&Rational::ZERO));
        for m in 1..=20 {
            let a = full.hecke_matrix(m).unwrap();
            let expected: Rational = (1..=d).map(|i| a.get(i, i)).sum();
            assert_eq!(
                q.coefficient(m as i32),
                Some(&expected),
                "k={weight}, m={m}"
            );
        }
        let translated = form.hecke(6).unwrap().q_expansion(20).unwrap();
        for n in 1..=20 {
            let expected = short.cusp_hecke_product_trace(6, n).unwrap();
            assert_eq!(
                translated.coefficient(n as i32),
                Some(&Rational::from(expected))
            );
        }
    }
}

#[test]
fn moments_match_matrix_powers_and_prime_square_relation() {
    for k in [12, 24, 48, 74, 240] {
        let b = ModularFormBasis::new(k, 64).unwrap();
        let d = b.cusp_dimension();
        for m in [1, 2, 3, 4, 6] {
            let a = b.cusp_hecke_matrix(m).unwrap();
            let mut power = Matrix::<Int>::identity(d);
            let sums = b.cusp_hecke_power_traces(m, 8).unwrap();
            assert_eq!(sums.len(), 9);
            assert_eq!(b.cusp_hecke_power_traces(m, 0).unwrap(), sums[..1]);
            assert_eq!(b.cusp_hecke_power_traces(m, 1).unwrap(), sums[..2]);
            for s in &sums {
                assert_eq!(*s, trace(&power));
                power = power.mul(&a);
            }
            assert_eq!(sums[2], b.cusp_hecke_product_trace(m, m).unwrap());
            if m == 2 || m == 3 {
                let q = Int::from(m).pow(u64::from(k - 1));
                assert_eq!(
                    sums[2],
                    b.cusp_hecke_trace(m * m).unwrap() + q * Int::from(d)
                );
            }
        }
    }
}

#[test]
fn large_products_do_not_require_the_product_index() {
    let b = ModularFormBasis::new(24, 2).unwrap();
    for (m, n) in [
        (1, 65536),
        (256, 256),
        (256, 257),
        (65536, 65536),
        (2187, 1024),
    ] {
        let a = b.cusp_hecke_matrix(m).unwrap();
        let c = b.cusp_hecke_matrix(n).unwrap();
        let expected = trace(&a.mul(&c));
        assert_eq!(b.cusp_hecke_product_trace(m, n).unwrap(), expected);
        assert_eq!(b.cusp_hecke_product_trace(n, m).unwrap(), expected);
    }
}

#[test]
fn empty_spaces_and_limits() {
    for k in [0, 2, 4, 11, 14] {
        let b = ModularFormBasis::new(k, 0).unwrap();
        if k == 0 || k % 2 == 1 {
            assert_eq!(b.cusp_trace_form(), Err(Error::Domain));
        } else {
            let q = b.cusp_trace_form().unwrap().q_expansion(8).unwrap();
            assert!(q.coefficients().iter().all(Rational::is_zero));
        }
        assert_eq!(b.cusp_hecke_product_trace(65536, 65536), Ok(Int::ZERO));
        assert_eq!(b.cusp_hecke_power_traces(2, 3).unwrap(), vec![Int::ZERO; 4]);
        assert_eq!(b.cusp_hecke_product_trace(1, 0), Err(Error::Domain));
        assert_eq!(
            b.cusp_hecke_product_trace(65537, 1),
            Err(Error::ResourceLimit)
        );
        assert_eq!(b.cusp_hecke_power_traces(0, 0), Err(Error::Domain));
        assert_eq!(
            b.cusp_hecke_power_traces(usize::MAX, 0),
            Err(Error::ResourceLimit)
        );
        assert_eq!(
            b.cusp_hecke_power_traces(1, 65537),
            Err(Error::ResourceLimit)
        );
    }
}

#[test]
#[ignore = "release timing of a full trace table and independent pointwise verification"]
fn trace_series_benchmark() {
    use std::time::Instant;
    for (weight, through) in [(12, 4096), (48, 2048), (128, 1024), (512, 256)] {
        let b = ModularFormBasis::new(weight, (weight / 12) as usize).unwrap();
        let start = Instant::now();
        let series = b.cusp_trace_form().unwrap().q_expansion(through).unwrap();
        let batch = start.elapsed();
        let start = Instant::now();
        for m in 1..=through {
            let t = b.cusp_hecke_trace(m).unwrap();
            assert_eq!(series.coefficient(m as i32), Some(&Rational::from(t)));
        }
        println!(
            "weight {weight}, N={through}, trace form {batch:?}, individual {:?}",
            start.elapsed()
        );
    }
}
