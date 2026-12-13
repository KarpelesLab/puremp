//! Real half spectra, normalization, validation and exact worker parity.
#![cfg(feature = "fft")]
use puremp::{Complex, Error, Float, Int, RoundingMode::Nearest, fft, irfft, rfft};

fn value(n: i32) -> Float {
    Float::from_int(&Int::from(n), 162, Nearest)
}

#[test]
fn packed_matches_full_transform() {
    let tol = value(1).ldexp(-104);
    for n in [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 16, 17, 64, 128, 256, 1024, 2048,
    ] {
        let x: Vec<_> = (0..n).map(|i| value((i * 31 % 57) as i32 - 28)).collect();
        let full = fft(
            &x.iter()
                .map(|v| Complex::new(v.clone(), value(0)))
                .collect::<Vec<_>>(),
            162,
        )
        .unwrap();
        let y = rfft(&x, 128).unwrap();
        assert_eq!(y.len(), if n == 0 { 0 } else { n / 2 + 1 });
        for (a, b) in y.iter().zip(full) {
            assert_eq!((a.re.precision(), a.im.precision()), (128, 128));
            assert!(
                (&a.re - &b.re).abs() < tol && (&a.im - &b.im).abs() < tol,
                "n={n}"
            );
        }
        let z = irfft(&y, n, 128).unwrap();
        assert_eq!(z.len(), n);
        for (a, b) in z.iter().zip(&x) {
            assert_eq!(a.precision(), 128);
            assert!((a - b).abs() < tol, "n={n}");
        }
        #[cfg(feature = "parallel")]
        puremp::parallel::with_threads(3, || {
            assert_eq!(puremp::rfft_parallel(&x, 128).unwrap(), y);
            assert_eq!(puremp::irfft_parallel(&y, n, 128).unwrap(), z);
        });
    }
}

#[test]
fn reject_bad_bins_and_nonfinite_real_samples() {
    assert_eq!(rfft(&[], 0), Err(Error::Domain));
    assert_eq!(rfft(&[Float::nan(32), value(0)], 64), Err(Error::Domain));
    assert_eq!(irfft(&[], 2, 64), Err(Error::Domain));
    let mut bins = vec![Complex::new(value(1), value(0)); 3];
    bins[2].im = value(1);
    assert_eq!(irfft(&bins, 4, 64), Err(Error::Domain));
    assert!(irfft(&bins, 5, 64).is_ok());
    bins[0].im = value(1);
    assert_eq!(irfft(&bins, 5, 64), Err(Error::Domain));
}
