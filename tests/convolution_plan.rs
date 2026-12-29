//! Reuse and block boundaries of real convolution and correlation plans.
#![cfg(feature = "fft")]
use puremp::{
    Error, FftPlan, FftWorkspace, Float, Int,
    RoundingMode::Nearest,
    fft::{RealConvolutionPlan, convolve_real, correlate_real},
};

fn f(x: i64) -> Float {
    Float::from_int(&Int::from(x), 128, Nearest)
}

fn sequence(n: usize, stride: i64) -> Vec<i64> {
    (0..n).map(|i| (i as i64 * stride + 3) % 23 - 11).collect()
}

fn scaled(values: &[i64], shift: i64) -> Vec<Float> {
    values.iter().map(|&x| f(x).ldexp(shift)).collect()
}

fn expected(x: &[i64], h: &[i64], correlation: bool) -> Vec<i64> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut result = vec![0; x.len() + h.len() - 1];
    for (i, a) in x.iter().enumerate() {
        for (j, b) in h.iter().enumerate() {
            let k = if correlation { h.len() - 1 - j } else { j };
            result[i + k] += a * b;
        }
    }
    result
}

fn close(actual: &[Float], expected: &[i64], shift: i64) {
    assert_eq!(actual.len(), expected.len());
    let tol = f(1).ldexp(shift - 80);
    for (i, (sample, &correct)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(sample.precision(), 96);
        assert!(
            (sample - &f(correct).ldexp(shift)).abs() < tol,
            "sample {i}, expected {correct} * 2^{shift}"
        );
    }
}

#[test]
fn all_edges_and_partial_blocks_match_direct_sums() {
    let mut work = FftWorkspace::new();
    let mut out = vec![Float::nan(1); 80];
    for (n, taps) in [
        (2, 1),
        (2, 2),
        (4, 3),
        (8, 4),
        (8, 5),
        (8, 8),
        (16, 11),
        (32, 6),
    ] {
        let h = sequence(taps, 7);
        let plan = RealConvolutionPlan::with_fft_len(&scaled(&h, -5000), n, 96).unwrap();
        let block = n - taps + 1;
        assert_eq!(plan.precision(), 96);
        assert_eq!(plan.kernel_len(), taps);
        assert_eq!(plan.fft_len(), n);
        assert_eq!(plan.block_len(), block);
        assert_eq!(plan.workspace_len(), n / 2);
        for len in [
            0,
            1,
            block - 1,
            block,
            block + 1,
            2 * block - 1,
            2 * block,
            2 * block + 1,
            n + 1,
        ] {
            let x = sequence(len, 17);
            let input = scaled(&x, 3500);
            plan.convolve_into(&input, &mut out, &mut work).unwrap();
            close(&out, &expected(&x, &h, false), -1500);
            let cap = (out.capacity(), work.capacity());
            plan.correlate_into(&input, &mut out, &mut work).unwrap();
            close(&out, &expected(&x, &h, true), -1500);
            assert_eq!(cap, (out.capacity(), work.capacity()));
        }
    }
}

#[test]
fn automatic_selection_owns_the_kernel_and_reuses_workspace() {
    let mut work = FftPlan::new(11, 65).unwrap().workspace();
    let mut out = vec![Float::infinity(2); 90];
    for taps in [5, 311] {
        let h = sequence(taps, 3);
        let mut kernel = scaled(&h, 0);
        let plan = RealConvolutionPlan::new(&kernel, 96).unwrap();
        assert_eq!(plan.fft_len() == 0, taps == 5);
        assert!(plan.workspace().capacity() >= plan.workspace_len());
        kernel.fill(Float::nan(1));
        let x = sequence(59, 11);
        let input = scaled(&x, 0);
        plan.correlate_into(&input, &mut out, &mut work).unwrap();
        close(&out, &expected(&x, &h, true), 0);
        assert_eq!(out, plan.correlate(&input).unwrap());
        plan.convolve_into(&input, &mut out, &mut work).unwrap();
        close(&out, &expected(&x, &h, false), 0);
        assert_eq!(out, plan.convolve(&input).unwrap());
        let zeros = vec![Float::neg_zero(13); 17];
        plan.convolve_into(&zeros, &mut out, &mut work).unwrap();
        assert!(out.iter().all(Float::is_zero));
        plan.correlate_into(&[], &mut out, &mut work).unwrap();
        assert!(out.is_empty());
    }
}

#[test]
fn changing_precision_across_blocks_preserves_low_bits() {
    // Full-width significands, including values beyond binary64 range.
    let values = |count, scale| {
        (1..=count)
            .map(|i| f(1).div(&f(i), 383, Nearest).ldexp(scale))
            .collect::<Vec<_>>()
    };
    let x = values(73, 4200);
    let h = values(9, -4200);
    let mut out = Vec::new();
    let mut work = FftWorkspace::new();
    for p in [65, 257, 129] {
        let plan = RealConvolutionPlan::with_fft_len(&h, 32, p).unwrap();
        let tol = f(1).ldexp(3 - p as i64);
        for (correlate, kernel) in [
            (true, h.clone()),
            (false, h.iter().rev().cloned().collect()),
        ] {
            if correlate {
                plan.correlate_into(&x, &mut out, &mut work).unwrap();
            } else {
                plan.convolve_into(&x, &mut out, &mut work).unwrap();
            }
            for (k, value) in out.iter().enumerate() {
                let window: Vec<_> = (0..h.len())
                    .map(|j| {
                        (k + j)
                            .checked_sub(h.len() - 1)
                            .and_then(|i| x.get(i))
                            .cloned()
                            .unwrap_or_else(|| Float::zero(1))
                    })
                    .collect();
                let reference = Float::dot(&window, &kernel, 384, Nearest);
                assert_eq!(value.precision(), p);
                assert!((value - &reference).abs() < tol);
            }
        }
    }
}

#[test]
fn long_signal_with_the_kernel_on_either_side() {
    let x = sequence(2061, 7);
    let h = sequence(191, 13);
    let a = scaled(&x, 2000);
    let b = scaled(&h, -2000)
        .iter()
        .map(|v| v.round(192, Nearest))
        .collect::<Vec<_>>();
    let conv = expected(&x, &h, false);
    let mut corr = expected(&x, &h, true);
    for (left, right) in [(&a, &b), (&b, &a)] {
        let c = convolve_real(left, right, 96).unwrap();
        let r = correlate_real(left, right, 96).unwrap();
        close(&c, &conv, 0);
        close(&r, &corr, 0);
        #[cfg(feature = "parallel")]
        puremp::parallel::with_threads(3, || {
            assert_eq!(
                puremp::fft::convolve_real_parallel(left, right, 96).unwrap(),
                c
            );
            assert_eq!(
                puremp::fft::correlate_real_parallel(left, right, 96).unwrap(),
                r
            );
        });
        corr.reverse();
    }
}

#[test]
fn invalid_dimensions_and_inputs_do_not_mutate_output() {
    let h = [f(1), f(2), f(3)];
    for n in [0, 1, 2, 3, 5, 6] {
        assert!(matches!(
            RealConvolutionPlan::with_fft_len(&h, n, 96),
            Err(Error::Domain)
        ));
    }
    assert!(matches!(
        RealConvolutionPlan::with_fft_len(&h, 1 << (usize::BITS - 1), 96),
        Err(Error::Overflow)
    ));
    for kernel in [&[][..], &[Float::infinity(3)], &[Float::nan(5)]] {
        assert!(matches!(
            RealConvolutionPlan::new(kernel, 96),
            Err(Error::Domain)
        ));
    }
    for (precision, error) in [
        (0, Error::Domain),
        (1 << 30, Error::ResourceLimit),
        (u64::MAX, Error::Overflow),
    ] {
        assert_eq!(RealConvolutionPlan::new(&h, precision).err(), Some(error));
        assert_eq!(
            RealConvolutionPlan::with_fft_len(&h, 4, precision).err(),
            Some(error)
        );
    }
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    assert!(matches!(
        RealConvolutionPlan::new(core::slice::from_ref(&huge), 96),
        Err(Error::Overflow)
    ));
    for plan in [
        RealConvolutionPlan::new(&h, 96).unwrap(),
        RealConvolutionPlan::with_fft_len(&h, 8, 96).unwrap(),
    ] {
        let mut out = vec![f(42)];
        let mut work = plan.workspace();
        assert_eq!(
            plan.convolve_into(&[f(2), Float::nan(2)], &mut out, &mut work),
            Err(Error::Domain)
        );
        assert_eq!(
            plan.correlate_into(core::slice::from_ref(&huge), &mut out, &mut work),
            Err(Error::Overflow)
        );
        assert_eq!(out, [f(42)]);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn different_worker_counts_produce_identical_samples() {
    let input = scaled(&sequence(2061, 7), 2000);
    let h = scaled(&sequence(31, 11), -2000);
    for threads in [1, 3, 7] {
        puremp::parallel::with_threads(threads, || {
            for fft_len in [0, 128, 1024] {
                let serial = if fft_len == 0 {
                    RealConvolutionPlan::new(&h, 96)
                } else {
                    RealConvolutionPlan::with_fft_len(&h, fft_len, 96)
                }
                .unwrap();
                let plan = if fft_len == 0 {
                    RealConvolutionPlan::new_parallel(&h, 96)
                } else {
                    RealConvolutionPlan::with_fft_len_parallel(&h, fft_len, 96)
                }
                .unwrap();
                let mut out = Vec::new();
                let mut work = plan.workspace();
                plan.convolve_into_parallel(&input, &mut out, &mut work)
                    .unwrap();
                assert_eq!(out, serial.convolve(&input).unwrap());
                let cap = work.capacity();
                plan.correlate_into_parallel(&input, &mut out, &mut work)
                    .unwrap();
                assert_eq!(out, serial.correlate(&input).unwrap());
                assert_eq!(work.capacity(), cap);
                let short = &input[..83];
                assert_eq!(
                    plan.convolve_parallel(short).unwrap(),
                    serial.convolve(short).unwrap()
                );
                assert_eq!(
                    plan.correlate_parallel(short).unwrap(),
                    serial.correlate(short).unwrap()
                );
            }
        });
    }
}
