//! Equality of serial and threaded transforms at both radix-two and arbitrary lengths.
#![cfg(all(feature = "parallel", feature = "fft"))]
use puremp::{
    Complex, FftPlan, Float, RoundingMode::Nearest, fft, fft_parallel, ifft, ifft_parallel,
    parallel::with_threads,
};

fn samples(n: usize) -> Vec<Complex<Float>> {
    let f = |i| Float::from_f64(i as f64 / 11., 100, Nearest);
    (0..n).map(|i| Complex::new(f(i % 29), f(i % 19))).collect()
}

#[test]
fn forward_inverse_and_workspace() {
    for n in [0, 1, 129, 256, 385, 945, 1024, 1536] {
        let x = samples(n);
        let p = FftPlan::new(n, 84).unwrap();
        let mut work = p.workspace();
        let expected = fft(&x, 84).unwrap();
        let back = ifft(&expected, 84).unwrap();
        with_threads(if n == 1024 { 8 } else { 3 }, || {
            let threaded_plan = FftPlan::new_parallel(n, 84).unwrap();
            assert_eq!(threaded_plan.fft(&x).unwrap(), expected);
            assert_eq!(threaded_plan.ifft_parallel(&expected).unwrap(), back);
            assert_eq!(fft_parallel(&x, 84).unwrap(), expected);
            assert_eq!(ifft_parallel(&expected, 84).unwrap(), back);
            assert_eq!(p.fft_parallel(&x).unwrap(), expected);
            assert_eq!(p.ifft_parallel(&expected).unwrap(), back);
            let mut data = x.clone();
            p.fft_in_place_parallel(&mut data, &mut work).unwrap();
            assert_eq!(data, expected);
            p.ifft_in_place_parallel(&mut data, &mut work).unwrap();
            assert_eq!(data, back);
            data.push(Complex::new(Float::nan(16), Float::zero(16)));
            assert!(p.fft_in_place_parallel(&mut data, &mut work).is_err());
            assert_eq!(&data[..n], &back);
        });
    }
}

#[test]
fn convolutions() {
    let x = samples(267);
    // Distinct slices force independent spectra even with equal contents.
    let copy = x.clone();
    assert_eq!(
        puremp::convolve_parallel(&x, &x, 96),
        puremp::convolve(&x, &copy, 96)
    );
    let real = x.iter().map(|z| z.re.clone()).collect::<Vec<_>>();
    assert_eq!(
        puremp::convolve_real_parallel(&real, &real, 96),
        puremp::convolve_real(&real, &real.clone(), 96)
    );
    assert_eq!(
        puremp::convolve_parallel(&x, &x, 64),
        puremp::convolve(&x, &x, 64)
    );
    assert_eq!(
        puremp::convolve_real_parallel(&real, &real, 64),
        puremp::convolve_real(&real, &real, 64)
    );
    #[cfg(feature = "poly")]
    {
        use puremp::{Int, Poly};
        let a = Poly::new(x);
        let b = Poly::new(real);
        assert_eq!(a.mul_fft_parallel(&a, 64), a.mul_fft(&a, 64));
        assert_eq!(b.mul_fft_parallel(&b, 64), b.mul_fft(&b, 64));
        let c = Poly::new(
            (0..400)
                .map(|i| Int::from(i - 200).mul_2k((i % 155) as u64))
                .collect(),
        );
        let d = Poly::new((0..233).map(|i| Int::from(124 - i).mul_2k(90)).collect());
        for n in [1, 2, 7] {
            assert_eq!(
                with_threads(n, || c.mul_fft_parallel(&d)).unwrap(),
                c.mul(&d)
            );
        }
    }
}

#[test]
fn late_stages_with_different_worker_limits() {
    let x = samples(2048);
    let plan = FftPlan::new(x.len(), 96).unwrap();
    let serial = plan.fft(&x).unwrap();
    for threads in [1, 2, 5, 8] {
        let parallel = with_threads(threads, || plan.fft_parallel(&x).unwrap());
        assert_eq!(parallel, serial);
    }
}

#[test]
fn mixed_radix_strips_and_groups_match_across_worker_limits() {
    // Exercise both early independent groups and the final long strips,
    // including a packed real transform with an odd half length.
    for n in [
        592, 704, 832, 961, 1088, 1184, 1216, 1472, 1575, 1856, 1890, 2400, 2928,
    ] {
        let x = samples(n);
        let real = x.iter().map(|z| z.re.clone()).collect::<Vec<_>>();
        let plan = FftPlan::new(n, 84).unwrap();
        let serial = plan.fft(&x).unwrap();
        let bins = plan.rfft(&real).unwrap();
        let back = plan.irfft(&bins).unwrap();
        for threads in [1, 3, 7] {
            with_threads(threads, || {
                assert_eq!(plan.fft_parallel(&x).unwrap(), serial);
                assert_eq!(plan.rfft_parallel(&real).unwrap(), bins);
                assert_eq!(plan.irfft_parallel(&bins).unwrap(), back);
            });
        }
    }
}
