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
        0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 14, 16, 17, 22, 26, 30, 34, 38, 44, 46, 58, 60, 62, 64, 74,
        98, 128, 210, 256, 286, 296, 366, 514, 1024, 1536, 2048, 2928,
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

#[test]
fn real_plans_reuse_storage_across_lengths_and_scales() {
    use puremp::{FftPlan, FftWorkspace};
    let mut work = FftWorkspace::new();
    let mut bins = Vec::new();
    let mut back = Vec::new();
    for n in [16, 0, 1, 2, 3, 4, 6, 7, 32, 22, 17, 1024, 44, 5] {
        let plan = FftPlan::new(n, 96).unwrap();
        for scale in [5000, -5000] {
            let input = (0..n)
                .map(|i| value((i * 31 % 57) as i32 - 28).ldexp(scale))
                .collect::<Vec<_>>();
            plan.rfft_into(&input, &mut bins, &mut work).unwrap();
            assert_eq!(bins, rfft(&input, 96).unwrap());
            assert_eq!(bins, plan.rfft(&input).unwrap());
            plan.irfft_into(&bins, &mut back, &mut work).unwrap();
            assert_eq!(back, plan.irfft(&bins).unwrap());
            for (x, y) in input.iter().zip(&back) {
                assert!((x - y).abs() < value(1).ldexp(scale - 72));
            }
            #[cfg(feature = "parallel")]
            puremp::parallel::with_threads(3, || {
                let mut out = Vec::new();
                let mut samples = Vec::new();
                plan.rfft_into_parallel(&input, &mut out, &mut work)
                    .unwrap();
                plan.irfft_into_parallel(&out, &mut samples, &mut work)
                    .unwrap();
                assert_eq!(out, bins);
                assert_eq!(samples, back);
                assert_eq!(plan.rfft_parallel(&input).unwrap(), bins);
                assert_eq!(plan.irfft_parallel(&out).unwrap(), back);
            });
        }
    }
}

#[test]
fn real_plan_validation_leaves_outputs_unchanged() {
    use puremp::FftPlan;
    let plan = FftPlan::new(4, 80).unwrap();
    let mut work = plan.workspace();
    let mut signal = vec![value(1); 4];
    let mut bins = plan.rfft(&signal).unwrap();
    let before = bins.clone();
    assert_eq!(
        plan.rfft_into(&signal[..3], &mut bins, &mut work),
        Err(Error::Domain)
    );
    signal[1] = Float::infinity(16);
    assert_eq!(
        plan.rfft_into(&signal, &mut bins, &mut work),
        Err(Error::Domain)
    );
    signal[1] = Float::from_int_exp(&Int::ONE, i64::MIN, 1, Nearest);
    assert_eq!(
        plan.rfft_into(&signal, &mut bins, &mut work),
        Err(Error::Overflow)
    );
    assert_eq!(bins, before);
    let before = signal.clone();
    bins[2].im = value(1);
    assert_eq!(
        plan.irfft_into(&bins, &mut signal, &mut work),
        Err(Error::Domain)
    );
    assert_eq!(
        plan.irfft_into(&bins[..2], &mut signal, &mut work),
        Err(Error::Domain)
    );
    assert_eq!(signal, before);
}

#[test]
fn planned_bins_match_high_precision_direct_formula() {
    use puremp::FftPlan;
    for n in [1, 2, 3, 4, 5, 6, 8, 11, 16, 18, 22, 28, 32, 44, 50, 70, 105] {
        let samples = (0..n)
            .map(|i| value((17 * i % 19) as i32 - 8))
            .collect::<Vec<_>>();
        let bins = FftPlan::new(n, 104).unwrap().rfft(&samples).unwrap();
        let roots = (0..n)
            .map(|i| {
                let angle = value(-2 * i as i32).div(&value(n as i32), 162, Nearest);
                angle.sin_cospi(162, Nearest)
            })
            .collect::<Vec<_>>();
        for (k, bin) in bins.iter().enumerate() {
            let mut re = value(0);
            let mut im = value(0);
            for (j, x) in samples.iter().enumerate() {
                let (s, c) = &roots[k * j % n];
                re = x.fma(c, &re, 162, Nearest);
                im = x.fma(s, &im, 162, Nearest);
            }
            let tol = value(1).ldexp(-94);
            assert!(
                (&bin.re - re).abs() < tol && (&bin.im - im).abs() < tol,
                "n={n}, k={k}"
            );
        }
    }
}
