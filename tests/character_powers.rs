//! Exact finite character sums with power weights.
#![cfg(feature = "lfunctions")]

use puremp::{Error, Int, lfunctions::DirichletCharacter as Chi};

fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

fn explicit(chi: &Chi, n: usize, k: u64) -> Vec<Int> {
    let mut sums = vec![Int::ZERO; chi.order()];
    for a in 1..=n {
        if let Some(e) = chi.exponent(a) {
            sums[e] += Int::from(a).pow(k);
        }
    }
    sums
}

fn check(chi: &Chi, n: &Int, k: u64, expected: &[Int]) {
    let actual = chi.power_sum_coefficients(n, k).unwrap();
    assert_eq!(actual, expected, "q={}, n={n}, k={k}", chi.modulus());
    let scalar = if chi.is_real() {
        Ok(expected[0].sub(expected.get(1).unwrap_or(&Int::ZERO)))
    } else {
        Err(Error::Domain)
    };
    assert_eq!(chi.power_sum(n, k), scalar);
}

#[test]
fn period_boundaries_and_partial_periods() {
    for chi in [
        Chi::principal(1).unwrap(),
        Chi::principal(2).unwrap(),
        Chi::principal(15).unwrap(),
        Chi::quadratic(-3).unwrap(),
        Chi::quadratic(5).unwrap(),
        Chi::quadratic(-4).unwrap().induce(36).unwrap(),
        quartic(),
        quartic().induce(120).unwrap(),
    ] {
        let q = chi.modulus();
        for k in [0, 1, 2, 3, 4, 7, 16, 31] {
            for n in [0, 1, q - 1, q, q + 1, 2 * q, 4 * q - 1, 13 * q + 229] {
                check(&chi, &Int::from(n), k, &explicit(&chi, n, k));
            }
        }
    }
}

// Holding the remainder fixed gives a polynomial of degree at most
// k+1 in the number of periods. Interpolate from small explicit sums
// via forward differences without Bernoulli polynomials or power sums.
fn interpolate(chi: &Chi, periods: &Int, last: usize, k: u64) -> Vec<Int> {
    let mut table: Vec<_> = (0..=k + 1)
        .map(|j| explicit(chi, j as usize * chi.modulus() + last, k))
        .collect();
    let mut result = vec![Int::ZERO; chi.order()];
    for j in 0..table.len() {
        let weight = Int::binomial_int(periods, j as u64);
        for (sum, delta) in result.iter_mut().zip(&table[0]) {
            sum.addmul(&weight, delta);
        }
        for i in 1..table.len() - j {
            let (head, tail) = table.split_at_mut(i);
            for (x, y) in head[i - 1].iter_mut().zip(&tail[0]) {
                *x = y.sub(x);
            }
        }
    }
    result
}

#[test]
fn large_endpoints_via_finite_differences() {
    let periods = Int::from(10).pow(100).add_u64(123);
    for chi in [
        Chi::quadratic(-4).unwrap(),
        quartic(),
        quartic().induce(45).unwrap(),
    ] {
        let q = chi.modulus();
        for last in [0, 1, q / 2, q - 1] {
            let n = periods.mul_u64(q as u64).add_u64(last as u64);
            for k in [0, 1, 2, 5, 12, 25] {
                check(&chi, &n, k, &interpolate(&chi, &periods, last, k));
            }
        }
    }
}

#[test]
fn large_degrees_and_maximum_modulus() {
    let chi = quartic();
    for k in [511, 512] {
        check(&chi, &Int::from(2088), k, &explicit(&chi, 2088, k));
    }
    let large = Chi::quadratic(-4).unwrap().induce(65536).unwrap();
    check(&large, &Int::from(97), 512, &explicit(&large, 97, 512));
    let n = Int::ONE.mul_2k(44).add_u64(347);
    for k in [1, 2, 5, 7, 19] {
        let expected = Chi::quadratic(-4)
            .unwrap()
            .power_sum_coefficients(&n, k)
            .unwrap();
        check(&large, &n, k, &expected);
    }
}

#[test]
fn endpoint_bit_limits() {
    let chi = Chi::quadratic(-4).unwrap();
    let n = Int::ONE.mul_2k((1 << 17) - 2);
    // 1 − 3 + 5 − 7 + … + (N−3) − (N−1) = −N/2.
    assert_eq!(chi.power_sum(&n, 1), Ok(-n.div_2k_trunc(1)));
    assert_eq!(chi.power_sum(&n.mul_2k(1), 1), Err(Error::ResourceLimit));
    let n = Int::ONE.mul_2k(30000).add_u64(17);
    let expected = chi.power_sum_coefficients(&n, 7).unwrap();
    check(&chi.induce(65536).unwrap(), &n, 7, &expected);
}

#[test]
fn invalid_inputs_and_work_limits() {
    let chi = Chi::quadratic(-4).unwrap();
    for k in [0, 1, 2, u64::MAX] {
        assert_eq!(chi.power_sum(&-Int::ONE, k), Err(Error::Domain));
        assert_eq!(
            quartic().power_sum_coefficients(&-Int::ONE, k),
            Err(Error::Domain)
        );
    }
    for k in [513, u64::MAX] {
        assert_eq!(chi.power_sum(&Int::ZERO, k), Err(Error::ResourceLimit));
    }
    let huge = Int::ONE.mul_2k(1 << 18).add_u64(1);
    assert_eq!(chi.power_sum(&huge, 0), chi.summatory(&huge));
    assert_eq!(
        chi.power_sum_coefficients(&huge, 0),
        chi.summatory_coefficients(&huge)
    );
    assert_eq!(chi.power_sum(&huge, 1), Err(Error::ResourceLimit));
    let large = Chi::principal(65536).unwrap();
    assert_eq!(
        large.power_sum(&Int::from(65536), 22),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        large.power_sum(&Int::ONE.mul_2k(8000), 19),
        Err(Error::ResourceLimit)
    );
}

#[test]
#[ignore = "compare explicit sums and period translation"]
fn power_sum_timings() {
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };
    fn median(f: impl Fn() -> Vec<Int>) -> Duration {
        let mut samples = [(); 7].map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed()
        });
        samples.sort_unstable();
        samples[3]
    }
    let n = 65536;
    for q in [5, 120, 4095] {
        let chi = quartic().induce(q).unwrap();
        for k in [1, 3, 12] {
            let end = Int::from(n);
            let huge = Int::from(10).pow(100).add_u64(123);
            let direct = || explicit(&chi, black_box(n), k);
            let grouped = |n| chi.power_sum_coefficients(black_box(n), k).unwrap();
            assert_eq!(direct(), grouped(&end));
            println!(
                "q={q} k={k} N={n} explicit {:?}, grouped {:?}, N=10^100+123 grouped {:?}",
                median(direct),
                median(|| grouped(&end)),
                median(|| grouped(&huge))
            );
        }
    }
}
