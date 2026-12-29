//! Real FFT products against direct linear convolution and lag sums.
#![cfg(feature = "fft")]
use puremp::{
    Error, Float, Int,
    RoundingMode::Nearest,
    fft::{autocorrelate_real, convolve_real, correlate_real},
};

fn f(x: i64) -> Float {
    Float::from_int(&Int::from(x), 160, Nearest)
}

fn close(actual: &[Float], expected: &[i64], scale: i64) {
    assert_eq!(actual.len(), expected.len());
    let tol = f(1).ldexp(scale - 90);
    for (i, (x, &n)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(x.precision(), 112);
        assert!(
            (x - &f(n).ldexp(scale)).abs() < tol,
            "sample {i}, expected {n} * 2^{scale}"
        );
    }
}

#[test]
fn unequal_lengths_and_separated_scales() {
    for (n, m) in [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (2, 3),
        (5, 9),
        (11, 6),
        (17, 13),
        (64, 65),
        (75, 71),
    ] {
        let a: Vec<_> = (0..n).map(|i| (i as i64 * 23 + 11) % 17 - 8).collect();
        let b: Vec<_> = (0..m).map(|i| (i as i64 * 5 + 2) % 31 - 15).collect();
        let mut conv = vec![0; n + m - 1];
        let mut corr = vec![0; n + m - 1];
        let mut auto = vec![0; n];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                conv[i + j] += x * y;
                corr[i + m - 1 - j] += x * y;
            }
            for (lag, y) in a[i..].iter().enumerate() {
                auto[lag] += x * y;
            }
        }
        for (scale_a, scale_b) in [(0, 0), (5000, -5000), (-7000, 4000)] {
            let x = a.iter().map(|&v| f(v).ldexp(scale_a)).collect::<Vec<_>>();
            let y = b.iter().map(|&v| f(v).ldexp(scale_b)).collect::<Vec<_>>();
            close(
                &convolve_real(&x, &y, 112).unwrap(),
                &conv,
                scale_a + scale_b,
            );
            close(
                &correlate_real(&x, &y, 112).unwrap(),
                &corr,
                scale_a + scale_b,
            );
            close(&autocorrelate_real(&x, 112).unwrap(), &auto, 2 * scale_a);
            let all = correlate_real(&x, &x, 112).unwrap();
            assert_eq!(all[n - 1..], autocorrelate_real(&x, 112).unwrap());
            assert_eq!(all, correlate_real(&x, &x.clone(), 112).unwrap());
        }
    }
}

#[test]
fn lag_orientation_and_degenerate_signals() {
    let x = [0, 0, 3].map(f);
    let y = [2, 0].map(f);
    assert_eq!(correlate_real(&x, &y, 112).unwrap(), [0, 0, 0, 6].map(f));
    assert_eq!(correlate_real(&y, &x, 112).unwrap(), [6, 0, 0, 0].map(f));
    assert_eq!(autocorrelate_real(&x, 112).unwrap(), [9, 0, 0].map(f));
    let zero = vec![Float::neg_zero(1); 13];
    assert!(
        correlate_real(&x, &zero, 112)
            .unwrap()
            .iter()
            .all(Float::is_zero)
    );
    assert!(correlate_real(&[], &y, 112).unwrap().is_empty());
    assert!(correlate_real(&x, &[], 112).unwrap().is_empty());
    assert!(autocorrelate_real(&[], 112).unwrap().is_empty());
    assert_eq!(autocorrelate_real(&[], 0), Err(Error::Domain));
    assert_eq!(
        correlate_real(&x, &[Float::nan(42)], 112),
        Err(Error::Domain)
    );
    assert_eq!(
        autocorrelate_real(&[Float::infinity(1)], 112),
        Err(Error::Domain)
    );
    let large = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    assert_eq!(correlate_real(&[large], &y, 112), Err(Error::Overflow));
    assert_eq!(correlate_real(&x, &y, 1 << 30), Err(Error::ResourceLimit));
    assert_eq!(convolve_real(&x, &y, u64::MAX), Err(Error::Overflow));
}

#[test]
fn short_products_retain_small_terms_after_cancellation() {
    let x = [f(1).ldexp(5000), f(3), f(-1).ldexp(5000)];
    let y = [1, 1, 1].map(f);
    for (a, b) in [(&x, &y), (&y, &x)] {
        for v in [convolve_real(a, b, 96), correlate_real(a, b, 96)] {
            let result = v.unwrap();
            assert_eq!(result[2], f(3));
            assert_eq!(result[2].precision(), 96);
        }
    }
    let mixed = [f(1).ldexp(5000), f(1), f(-1).ldexp(5000), f(1).ldexp(-5000)];
    let auto = autocorrelate_real(&mixed, 96).unwrap();
    assert_eq!(auto[1], f(-1));
    assert_eq!(auto, correlate_real(&mixed, &mixed, 96).unwrap()[3..]);
}

#[cfg(feature = "parallel")]
#[test]
fn serial_and_parallel_have_identical_samples() {
    use puremp::fft::{
        autocorrelate_real_parallel, convolve_real_parallel, correlate_real_parallel,
    };
    for (n, m) in [(201, 181), (531, 509)] {
        let x = (0..n).map(|i| f(i * 11 % 63 - 30)).collect::<Vec<_>>();
        let y = (0..m).map(|i| f(i * 7 % 59 - 21)).collect::<Vec<_>>();
        let c = convolve_real(&x, &y, 96).unwrap();
        let r = correlate_real(&x, &y, 96).unwrap();
        let a = autocorrelate_real(&x, 96).unwrap();
        for threads in [1, 3, 4] {
            puremp::parallel::with_threads(threads, || {
                assert_eq!(convolve_real_parallel(&x, &y, 96).unwrap(), c);
                assert_eq!(correlate_real_parallel(&x, &y, 96).unwrap(), r);
                assert_eq!(autocorrelate_real_parallel(&x, 96).unwrap(), a);
            });
        }
    }
}
