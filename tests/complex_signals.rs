//! Complex linear products against sums in the time domain.
#![cfg(feature = "fft")]

use puremp::{
    Complex, Error, Float, Int, RoundingMode::Nearest, autocorrelate, convolve, correlate,
};

type C = Complex<Float>;
const P: u64 = 112;
fn num(x: i64) -> Float {
    Float::from_int(&Int::from(x), P, Nearest)
}
fn sample(n: usize, offset: i64) -> Vec<C> {
    (0..n)
        .map(|k| {
            let j = k as i64 + offset;
            C::new(num(j * 13 % 37 - 18), num(j * 17 % 41 - 20))
        })
        .collect()
}

fn close(actual: &C, expected: &C) {
    let tol = num(1).ldexp(-83);
    assert_eq!((actual.re.precision(), actual.im.precision()), (P, P));
    assert!((&actual.re - &expected.re).abs() < tol);
    assert!((&actual.im - &expected.im).abs() < tol);
}

#[test]
fn unequal_lengths_conjugate_second_operand() {
    for (m, n) in [(1, 1), (1, 5), (7, 1), (3, 8), (11, 4), (13, 18)] {
        let a = sample(m, 5);
        let b = sample(n, 7);
        let mut r = vec![C::new(num(0), num(0)); m + n - 1];
        let mut c = r.clone();
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                r[i + n - 1 - j] += x.mul(&y.conj());
                c[i + j] += x.mul(y);
            }
        }
        assert_eq!(correlate(&a, &b, P).unwrap(), r);
        assert_eq!(convolve(&a, &b, P).unwrap(), c);
        let full = correlate(&a, &a, P).unwrap();
        assert_eq!(autocorrelate(&a, P).unwrap(), full[m - 1..]);
    }
}

#[test]
fn fft_lags_including_wrapped_tail_and_autocorrelation() {
    let (a, b) = (sample(500, 4), sample(453, 1));
    let (m, n) = (a.len(), b.len());
    let r = correlate(&a, &b, P).unwrap();
    let c = convolve(&a, &b, P).unwrap();
    let swapped = correlate(&b, &a, P).unwrap();
    assert_eq!(r.len(), m + n - 1);
    for k in 0..r.len() {
        let lo = k.saturating_sub(n - 1);
        let hi = (k + 1).min(m);
        let start = (n - 1).saturating_sub(k);
        let expected =
            C::checked_inner_product(&b[start..start + hi - lo], &a[lo..hi], P, Nearest).unwrap();
        close(&r[k], &expected);
        close(&swapped[r.len() - 1 - k], &expected.conj());
        let reversed: Vec<_> = (lo..hi).map(|i| b[k - i].clone()).collect();
        close(
            &c[k],
            &C::checked_dot(&a[lo..hi], &reversed, P, Nearest).unwrap(),
        );
    }
    let full = correlate(&a, &a, P).unwrap();
    let auto = autocorrelate(&a, P).unwrap();
    assert_eq!(auto.len(), m);
    assert!(auto[0].im.is_zero());
    assert_eq!(auto, full[m - 1..]);
    for k in 0..m {
        let expected = C::checked_inner_product(&a[..m - k], &a[k..], P, Nearest).unwrap();
        assert_eq!(auto[k], full[m - 1 - k].conj());
        close(&auto[k], &expected);
    }
}

#[test]
fn short_windows_preserve_cancellation_and_precision() {
    let huge = C::new(num(1).ldexp(5000), num(-1).ldexp(5000));
    let tiny = C::new(num(1).ldexp(-5000), num(3).ldexp(-5000));
    let x = [huge.clone(), tiny.clone(), huge.neg()];
    let ones = vec![C::new(num(1), num(0)); 3];
    assert_eq!(correlate(&x, &ones, P).unwrap()[2], tiny);
    assert_eq!(convolve(&x, &ones, P).unwrap()[2], tiny);
    assert_eq!(correlate(&ones, &x, P).unwrap()[2], tiny.conj());
}

#[test]
fn invalid_signals_and_empty_products() {
    let a = sample(1, 0);
    assert!(correlate(&a, &[], P).unwrap().is_empty());
    assert!(autocorrelate(&[], P).unwrap().is_empty());
    assert_eq!(correlate(&a, &a, 0), Err(Error::Domain));
    assert_eq!(autocorrelate(&a, 1 << 30), Err(Error::ResourceLimit));
    let b = [C::new(num(0), Float::infinity(P))];
    assert_eq!(correlate(&a, &b, P), Err(Error::Domain));
    assert_eq!(autocorrelate(&b, P), Err(Error::Domain));
}

#[cfg(feature = "parallel")]
#[test]
fn exact_and_fft_paths_match_parallel_execution() {
    use puremp::{
        autocorrelate_parallel, convolve_parallel, correlate_parallel, parallel::with_threads,
    };
    for n in [128, 500] {
        let (a, b) = (sample(n, 4), sample(n - 11, 9));
        let r = correlate(&a, &b, P);
        let c = convolve(&a, &b, P);
        let auto = autocorrelate(&a, P);
        for threads in [1, 3, 6] {
            with_threads(threads, || {
                assert_eq!(correlate_parallel(&a, &b, P), r);
                assert_eq!(convolve_parallel(&a, &b, P), c);
                assert_eq!(autocorrelate_parallel(&a, P), auto);
            });
        }
    }
}
