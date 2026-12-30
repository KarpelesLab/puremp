//! Traces and moments on the level-one cusp space.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Matrix, Rational,
    lfunctions::{DirichletSeries, LevelOneCuspForm, ModularFormBasis},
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
        let traces = short.cusp_hecke_traces(20).unwrap();
        assert_eq!(traces, full.cusp_hecke_traces(20).unwrap());
        assert_eq!(traces, q.to_dirichlet_series().unwrap());
        assert_eq!(q.coefficient(0), Some(&Rational::ZERO));
        for m in 1..=20 {
            let a = full.hecke_matrix(m).unwrap();
            let expected: Rational = (1..=d).map(|i| a.get(i, i)).sum();
            assert_eq!(traces.coefficient(m), Some(expected.numerator()));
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
fn trace_tables_agree_across_sieves_and_fourier_expansions() {
    for (k, n) in [
        (12, 128),
        (16, 128),
        (26, 257),
        (24, 257),
        (48, 128),
        (512, 84),
    ] {
        let b = ModularFormBasis::new(k, (k / 12) as usize).unwrap();
        let d = b.cusp_dimension();
        let table = b.cusp_hecke_traces(n).unwrap();
        assert_eq!(table.through(), n);
        assert_eq!(table.coefficient(0), None);
        for i in 1..=n {
            assert_eq!(table.coefficient(i), Some(&b.cusp_hecke_trace(i).unwrap()));
        }
        let full = ModularFormBasis::new(k, n + 1).unwrap();
        for end in [0, 1, d, d + 1, n] {
            assert_eq!(full.cusp_hecke_traces(end), table.truncate(end));
        }
        // Compose against the full Fourier basis, independently of
        // the trace form's choice of expansion algorithm.
        let form = b.cusp_trace_form().unwrap();
        let coordinates = b.decompose(&form.q_expansion(d).unwrap()).unwrap();
        let expected = full
            .compose(&coordinates)
            .unwrap()
            .truncate(n as i32)
            .unwrap();
        assert_eq!(table, expected.to_dirichlet_series().unwrap());
        assert_eq!(form.q_expansion(n).unwrap(), expected);
        if d > 1 {
            // A different form agreeing through q^(d−1) must still use
            // its own last coordinate, even when its leading term is d q.
            let other = expected.add(&full.forms()[d]).unwrap();
            let perturbed = full.cusp_form(&other).unwrap();
            assert_eq!(perturbed.q_expansion(n).unwrap(), other);
            for m in [47, 94].into_iter().filter(|&m| m <= n) {
                assert_eq!(
                    &form.coefficient(m).unwrap(),
                    expected.coefficient(m as i32).unwrap()
                );
                assert_eq!(
                    &perturbed.coefficient(m).unwrap(),
                    other.coefficient(m as i32).unwrap()
                );
            }
        }
    }
}

#[test]
fn trace_table_limits_and_long_prefixes() {
    for k in [0, 2, 4, 11, 12, 14, 24, 512] {
        let b = ModularFormBasis::new(k, (k / 12) as usize).unwrap();
        assert_eq!(b.cusp_hecke_traces(0).unwrap().through(), 0);
        assert_eq!(b.cusp_hecke_traces(65_537), Err(Error::ResourceLimit));
        assert_eq!(b.cusp_hecke_traces(usize::MAX), Err(Error::ResourceLimit));
        if b.cusp_dimension() == 0 {
            assert_eq!(
                b.cusp_hecke_traces(4),
                DirichletSeries::new(vec![Int::ZERO; 4])
            );
        }
    }
    let b = ModularFormBasis::new(12, 1).unwrap();
    let table = b.cusp_hecke_traces(65_536).unwrap();
    assert_eq!(
        table.coefficient(65_536),
        Some(&b.cusp_hecke_trace(65_536).unwrap())
    );
    let b = ModularFormBasis::new(24, 2).unwrap();
    let f = b.cusp_trace_form().unwrap();
    for m in [2 * 32_749, 65_521, 65_536] {
        assert_eq!(
            f.coefficient(m).unwrap(),
            Rational::from(b.cusp_hecke_trace(m).unwrap())
        );
    }
    assert_eq!(f.coefficient(65_537), Err(Error::ResourceLimit));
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
        let series = b.cusp_hecke_traces(through).unwrap();
        let batch = start.elapsed();
        let start = Instant::now();
        let q = b.cusp_trace_form().unwrap().q_expansion(through).unwrap();
        let expanded = start.elapsed();
        assert_eq!(series, q.to_dirichlet_series().unwrap());
        let start = Instant::now();
        let full = ModularFormBasis::new(weight, through).unwrap();
        let built = start.elapsed();
        let start = Instant::now();
        let reused = full.cusp_hecke_traces(through).unwrap();
        let reuse = start.elapsed();
        assert_eq!(series, reused);
        let start = Instant::now();
        for m in 1..=through {
            let t = b.cusp_hecke_trace(m).unwrap();
            assert_eq!(series.coefficient(m), Some(&t));
        }
        println!(
            "weight {weight}, N={through}, table {batch:?}, trace form {expanded:?}, \
            build basis {built:?}, reuse {reuse:?}, individual {:?}",
            start.elapsed()
        );
    }
}
