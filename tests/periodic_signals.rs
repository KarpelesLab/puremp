//! Periodic resampling, quadrature phase, and spectral projection.
#![cfg(feature = "fft")]

use puremp::{
    Complex, Error, FftPlan, Float, FourierResampler, Int, RoundingMode::Nearest, SignalWorkspace,
    analytic_signal, fft, hilbert_transform, resample_real,
};

const P: u64 = 128;
const W: u64 = 188;

fn num(n: i64) -> Float {
    Float::from_int(&Int::from(n), W, Nearest)
}

fn wave(n: usize, k: usize) -> Vec<(Float, Float)> {
    (0..n)
        .map(|j| {
            num((2 * j * k) as i64)
                .div(&num(n as i64), W, Nearest)
                .checked_sin_cospi(W, Nearest)
                .unwrap()
        })
        .collect()
}

fn sample(n: usize) -> Vec<Float> {
    (0..n).map(|i| num((i * 271 % 487) as i64 - 186)).collect()
}

fn close(a: &Float, b: &Float) {
    assert_eq!(a.precision(), P);
    assert!((a - b).abs() < num(1).ldexp(-103), "{a:?} {b:?}");
}

#[test]
fn mode_amplitudes_and_nyquist_split_merge() {
    for (n, m) in [
        (2, 3),
        (3, 2),
        (4, 9),
        (9, 4),
        (5, 6),
        (6, 5),
        (7, 12),
        (12, 7),
        (15, 17),
        (18, 10),
        (26, 37),
        (37, 26),
    ] {
        for k in 0..=n / 2 {
            let x = wave(n, k)
                .into_iter()
                .map(|(s, c)| num(2) + c + s * num(3))
                .collect::<Vec<_>>();
            let y = resample_real(&x, m, P).unwrap();
            assert_eq!(y.len(), m);
            for (value, (s, c)) in y.iter().zip(wave(m, k)) {
                let expected = if k > m / 2 {
                    num(2)
                } else if 2 * k == n {
                    num(2) + c
                } else {
                    num(2) + c + s * num(3)
                };
                close(value, &expected);
            }
        }
    }
}

#[test]
fn hilbert_phase_and_analytic_spectrum() {
    for n in [3, 4, 5, 8, 11, 12, 17, 37, 74, 143, 183, 296] {
        let modes = wave(n, 1);
        let x = modes.iter().map(|(s, c)| c + s).collect::<Vec<_>>();
        let h = hilbert_transform(&x, P).unwrap();
        let z = analytic_signal(&x, P).unwrap();
        for (i, (s, c)) in modes.iter().enumerate() {
            close(&h[i], &(s - c));
            assert_eq!(z[i].re, x[i].round(P, Nearest));
            assert_eq!(z[i].im, h[i]);
        }
        for (i, bin) in fft(&z, P).unwrap().iter().enumerate() {
            let expected = if i == 1 { num(n as i64) } else { num(0) };
            close(&bin.re, &expected);
            close(&bin.im, &expected.neg());
        }
    }
}

#[test]
fn dc_nyquist_and_shared_samples_survive() {
    for n in [0, 1, 2, 3, 4, 11, 22, 38, 73] {
        let x = (0..n)
            .map(|j| num(if n % 2 == 0 && j % 2 == 0 { 7 } else { 3 }))
            .collect::<Vec<_>>();
        let h = hilbert_transform(&x, P).unwrap();
        assert_eq!(h.len(), n);
        assert!(h.iter().all(|v| v.is_zero() && v.precision() == P));
        let z = analytic_signal(&x, P).unwrap();
        assert_eq!(z.len(), n);
        for (z, a) in z.iter().zip(&x) {
            assert_eq!(*z, Complex::new(a.clone(), num(0)));
        }
    }
    let tiny = num(1).ldexp(-5000);
    let huge = num(1).ldexp(5000);
    let x = [tiny.clone(), huge.clone(), tiny.neg(), huge.neg()];
    let up = resample_real(&x, 6, P).unwrap();
    assert_eq!(up[0], tiny);
    assert_eq!(up[3], tiny.neg());
    assert_eq!(resample_real(&x, 4, P).unwrap(), x);
    assert_eq!(
        resample_real(&[huge.clone(), huge.clone()], 7, P).unwrap(),
        vec![huge; 7]
    );
    assert_eq!(
        resample_real(&[num(4), num(9), num(-1)], 1, P).unwrap(),
        [num(4)]
    );
    assert_eq!(
        resample_real(&[num(2)], 3, P).unwrap(),
        [num(2), num(2), num(2)]
    );
}

#[test]
fn reuse_across_scales_and_even_odd_combinations() {
    let mut work = SignalWorkspace::new();
    let mut output = Vec::new();
    for (n, m, p) in [
        (7, 13, 64),
        (16, 23, 128),
        (37, 74, 88),
        (74, 143, 112),
        (183, 296, 96),
        (296, 366, 128),
    ] {
        let plan = FourierResampler::new(n, m, p).unwrap();
        assert_eq!(
            (plan.input_len(), plan.output_len(), plan.precision()),
            (n, m, p)
        );
        let fft = FftPlan::new(n, p).unwrap();
        for scale in [-5000, 5000] {
            let x = sample(n)
                .into_iter()
                .map(|v| v.ldexp(scale))
                .collect::<Vec<_>>();
            plan.resample_into(&x, &mut output, &mut work).unwrap();
            let cap = work.capacity();
            assert_eq!(output, resample_real(&x, m, p).unwrap());
            let back = resample_real(&output, n, p).unwrap();
            let tol = num(1).ldexp(scale - (p as i32) + 20);
            assert!(x.iter().zip(back).all(|(a, b)| (a - b).abs() < tol));
            fft.hilbert_transform_into(&x, &mut output, &mut work)
                .unwrap();
            assert_eq!(output, fft.hilbert_transform(&x).unwrap());
            plan.resample_into(&x, &mut output, &mut work).unwrap();
            assert_eq!(work.capacity(), cap);
            assert!(output.iter().all(|v| v.precision() == p));
        }
    }
}

#[test]
fn validation_precedes_mutation() {
    assert!(resample_real(&[], 0, P).unwrap().is_empty());
    assert!(resample_real(&sample(5), 0, P).unwrap().is_empty());
    assert_eq!(resample_real(&[], 1, P), Err(Error::Domain));
    assert_eq!(resample_real(&sample(3), 6, 0), Err(Error::Domain));
    assert_eq!(
        resample_real(&sample(3), usize::MAX, P),
        Err(Error::Overflow)
    );
    assert_eq!(
        hilbert_transform(&sample(1), 1 << 30),
        Err(Error::ResourceLimit)
    );
    let mut output = sample(6);
    let mut work = SignalWorkspace::new();
    let fft = FftPlan::new(1, P).unwrap();
    let resampler = FourierResampler::new(1, 4, P).unwrap();
    let extreme = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    for (x, err) in [
        (sample(2), Error::Domain),
        (vec![Float::nan(P)], Error::Domain),
        (vec![extreme], Error::Overflow),
    ] {
        assert_eq!(
            resampler.resample_into(&x, &mut output, &mut work),
            Err(err)
        );
        assert_eq!(
            fft.hilbert_transform_into(&x, &mut output, &mut work),
            Err(err)
        );
        assert_eq!(output, sample(6));
        assert_eq!(work.capacity(), 0);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn worker_count_preserves_samples() {
    use puremp::parallel::with_threads;
    for (n, m) in [(1024, 1184), (1184, 592), (777, 1536)] {
        let x = sample(n);
        let z = analytic_signal(&x, P).unwrap();
        let y = resample_real(&x, m, P).unwrap();
        for threads in [1, 3, 7] {
            with_threads(threads, || {
                let mut work = SignalWorkspace::new();
                let mut out = Vec::new();
                let fft = FftPlan::new_parallel(n, P).unwrap();
                let plan = FourierResampler::new_parallel(n, m, P).unwrap();
                plan.resample_into_parallel(&x, &mut out, &mut work)
                    .unwrap();
                assert_eq!(out, y);
                fft.hilbert_transform_into_parallel(&x, &mut out, &mut work)
                    .unwrap();
                assert!(out.iter().zip(&z).all(|(h, z)| *h == z.im));
                assert_eq!(fft.analytic_signal_parallel(&x).unwrap(), z);
                assert_eq!(puremp::resample_real_parallel(&x, m, P).unwrap(), y);
            });
        }
    }
}
