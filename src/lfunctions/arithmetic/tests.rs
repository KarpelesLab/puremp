//! Compare each arithmetic path with the general divisor-pair recurrences.

use super::{DirichletSeries as Series, Error, Int, Operation, native, prime_counts};
use alloc::vec;

fn fixture(n: usize, mut seed: u32, stride: usize, bits: u64) -> Series {
    let mut a = vec![Int::ZERO; n];
    a[0] = Int::ONE;
    for x in a[1..].iter_mut().step_by(stride) {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *x = Int::from((seed % 13) as i32 - 6).mul_2k(bits);
    }
    Series::new(a).unwrap()
}

fn check(a: &Series, b: &Series) {
    let omega = prime_counts(a.through());
    let expected = a.general_product(b).unwrap();
    assert_eq!(a.convolve(b).unwrap(), expected);
    assert_eq!(b.convolve(a).unwrap(), expected);
    assert_eq!(a.pow(2).unwrap(), a.general_product(a).unwrap());
    let c = a.coefficient(1).unwrap();
    if c.is_one() || c.is_minus_one() {
        assert_eq!(a.inverse().unwrap(), a.general_inverse(c).unwrap());
        for r in [-3, i64::MIN, i64::MAX] {
            assert_eq!(a.pow(r).unwrap(), a.general_power(r, 1, &omega).unwrap());
        }
    }
    assert_eq!(a.pow(5).unwrap(), a.general_power(5, 1, &omega).unwrap());
}

#[test]
fn dense_sparse_and_wide_inputs() {
    for n in [31, 32, 33, 127, 256, 601] {
        let dense = fixture(n, 42, 1, 0);
        check(&dense, &fixture(n, 77, 1, 0));
        check(&fixture(n, 71, 37, 0), &dense);
        assert_eq!(Series::unit(n).unwrap().pow(i64::MIN), Series::unit(n));
        let mut wide = fixture(n, 65, 1, 100);
        wide.coefficients[0] = -Int::ONE;
        check(&wide, &fixture(n, 12, 3, 71));
        let mut nonunit = dense.clone();
        nonunit.coefficients[0] = Int::from(-7);
        check(&nonunit, &wide);
    }
}

#[test]
fn checked_arithmetic_retries_on_overflow() {
    let mut a = fixture(96, 71, 1, 0);
    let mut b = fixture(96, 24, 1, 0);
    for v in [i64::MIN, i64::MAX] {
        a.coefficients[1] = Int::from(v);
        b.coefficients[1] = Int::from(2);
        assert!(native::convolve(&a, &b).is_none());
        assert!(native::convolve(&a, &a).is_none());
        assert!(native::inverse(&a).is_none());
        assert!(native::power(&a, 5, 1, &prime_counts(96)).is_none());
        check(&a, &b);
    }
    // Each product fits, but the sum at index 2 overflows.
    a.coefficients[1] = Int::from(i64::MAX);
    b.coefficients.fill(Int::ONE);
    assert!(native::convolve(&a, &b).is_none());
    check(&a, &b);
}

#[test]
fn local_operations_verify_every_mixed_index() {
    let n = 510;
    let a = Series::divisor_sigma(23, n).unwrap();
    let b = Series::divisor_sigma(11, n).unwrap();
    check(&a, &b);
    assert_eq!(
        a.local(Operation::Product(&b)).unwrap().unwrap(),
        a.general_product(&b).unwrap()
    );
    let mut bad = a.clone();
    bad.coefficients[n - 1] += &Int::ONE;
    assert!(bad.local(Operation::Inverse).is_none());
    assert!(bad.local(Operation::Power(11, 1)).is_none());
    assert!(b.local(Operation::Product(&bad)).is_none());
    check(&bad, &b);
    let mut low = a.clone();
    low.coefficients[5] += Int::ONE.mul_2k(64);
    assert!(low.local(Operation::Power(-3, 1)).is_none());
    check(&low, &a);
}

#[test]
#[ignore = "exercise the full 32 MiB coefficient budget"]
fn mixed_outputs_obey_limb_budget() {
    let n = 65536;
    // Only four nonzero powers of 2 and two powers of 11. Multiplying
    // by zeta spreads a(11) to every multiple of 11.
    let mut c = vec![Int::ZERO; n];
    for d in [1, 2, 4, 8] {
        c[d - 1] = Int::ONE;
        c[11 * d - 1] = Int::ONE.mul_2k(65536);
    }
    let a = Series::new(c).unwrap();
    assert!(a.is_multiplicative());
    let z = Series::zeta(n).unwrap();
    assert_eq!(a.convolve(&z), Err(Error::ResourceLimit));
    assert_eq!(a.general_product(&z), Err(Error::ResourceLimit));
}

#[test]
#[ignore = "compare general and optimized Dirichlet arithmetic"]
fn series_arithmetic_timings() {
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };

    fn pair(name: &str, general: impl Fn() -> Series, fast: impl Fn() -> Series) {
        assert_eq!(general(), fast());
        let time = |f: &dyn Fn() -> Series| {
            let start = Instant::now();
            black_box(f());
            start.elapsed()
        };
        let mut a = [Duration::ZERO; 7];
        let mut b = a;
        for i in 0..a.len() {
            if i % 2 == 0 {
                a[i] = time(&general);
                b[i] = time(&fast);
            } else {
                b[i] = time(&fast);
                a[i] = time(&general);
            }
        }
        a.sort_unstable();
        b.sort_unstable();
        std::println!("{name} general {:?}, selected {:?}", a[3], b[3]);
    }
    for (name, a, b) in [
        ("dense", fixture(65536, 42, 1, 0), fixture(65536, 17, 1, 0)),
        (
            "sparse",
            fixture(65536, 42, 101, 0),
            fixture(65536, 17, 113, 0),
        ),
        ("wide", fixture(8192, 42, 1, 105), fixture(8192, 17, 1, 77)),
        (
            "multiplicative",
            Series::divisor_sigma(11, 65536).unwrap(),
            Series::divisor_sigma(5, 65536).unwrap(),
        ),
    ] {
        std::println!("{name} N={}", a.through());
        pair(
            "product",
            || a.general_product(&b).unwrap(),
            || a.convolve(&b).unwrap(),
        );
        pair(
            "square",
            || a.general_product(&a).unwrap(),
            || a.pow(2).unwrap(),
        );
        pair(
            "inverse",
            || a.general_inverse(&Int::ONE).unwrap(),
            || a.inverse().unwrap(),
        );
        pair(
            "power",
            || a.general_power(5, 1, &prime_counts(a.through())).unwrap(),
            || a.pow(5).unwrap(),
        );
    }
}
