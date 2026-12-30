//! Interior-grid sine transforms against direct sums and the odd extension.
#![cfg(feature = "fft")]
use puremp::{
    Error, FftPlan, FftWorkspace, Float, Int,
    RoundingMode::Nearest,
    fft::{DstIPlan, dst_i, idst_i, rfft},
};

const REF: u64 = 232;
fn f(n: i32) -> Float {
    Float::from_int(&Int::from(n), REF, Nearest)
}

fn signal(n: usize) -> Vec<Float> {
    (0..n).map(|j| f((j * 7 % 43) as i32 - 21)).collect()
}

#[test]
fn sine_sums_and_normalized_inverses() {
    for n in [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 19, 20, 21, 27, 31, 45,
    ] {
        let x = signal(n);
        let m = n + 1;
        let den = f(m as i32);
        let forward = dst_i(&x, 128).unwrap();
        let inverse = idst_i(&x, 128).unwrap();
        let sine: Vec<_> = (0..2 * m)
            .map(|j| f(j as i32).div(&den, REF, Nearest).sinpi(REF, Nearest))
            .collect();
        let tol = f(1).ldexp(-109);
        for k in 1..=n {
            let exact = (1..=n).fold(f(0), |sum, j| {
                x[j - 1].fma(&sine[j * k % (2 * m)], &sum, REF, Nearest)
            });
            assert!((&forward[k - 1] - &exact).abs() < tol, "n={n}, k={k}");
            assert!(
                (&inverse[k - 1] - exact.ldexp(1) / &den).abs() < tol,
                "inverse n={n}, k={k}"
            );
        }
    }
}

#[test]
fn odd_extension_and_orthogonality() {
    for n in [8, 22, 34, 59, 127, 256, 511] {
        let x = signal(n);
        let mut odd = vec![f(0)];
        odd.extend_from_slice(&x);
        odd.push(f(0));
        odd.extend(x.iter().rev().map(Float::neg));
        let spectrum = rfft(&odd, 192).unwrap();
        let y = dst_i(&x, 140).unwrap();
        for (sample, bin) in y.iter().zip(&spectrum[1..]) {
            assert!(
                (sample.ldexp(1) + &bin.im).abs() < f(1).ldexp(-115),
                "n={n}"
            );
        }
        let expected = Float::dot(&x, &x, REF, Nearest) * f((n + 1) as i32);
        let actual = Float::dot(&y, &y, REF, Nearest).ldexp(1);
        assert!((expected - actual).abs() < f(1).ldexp(-104));
    }
}

#[test]
fn reuse_buffers_for_different_lengths_precisions_and_scales() {
    let mut shared = FftWorkspace::new();
    for (n, p) in [
        (0, 96),
        (1, 65),
        (9, 200),
        (10, 80),
        (24, 113),
        (21, 256),
        (182, 101),
        (295, 96),
        (1023, 96),
    ] {
        let plan = DstIPlan::new(n, p).unwrap();
        let mut work = plan.workspace();
        let before = work.capacity();
        assert_eq!(
            (plan.len(), plan.precision(), plan.is_empty()),
            (n, p, n == 0)
        );
        assert!(before >= plan.workspace_len());
        for scale in [-5000, 5000] {
            let x: Vec<_> = signal(n).iter().map(|v| v.ldexp(scale)).collect();
            let y = plan.dst_i(&x).unwrap();
            let z = plan.idst_i(&y).unwrap();
            assert!(y.iter().chain(&z).all(|v| v.precision() == p));
            for (sample, orig) in z.iter().zip(&x) {
                assert!((sample - orig).abs() < f(1).ldexp(scale + 20 - p as i64));
            }
            for storage in [&mut work, &mut shared] {
                let mut data = x.clone();
                plan.dst_i_in_place(&mut data, storage).unwrap();
                assert_eq!(data, y);
                plan.idst_i_in_place(&mut data, storage).unwrap();
                assert_eq!(data, z);
            }
            assert_eq!(work.capacity(), before);
            let fft = FftPlan::new(n, p).unwrap();
            let mut bins = Vec::new();
            fft.rfft_into(&x, &mut bins, &mut shared).unwrap();
            assert_eq!(bins, fft.rfft(&x).unwrap());
        }
    }
}

#[test]
fn validation_before_in_place_execution() {
    assert_eq!(dst_i(&[], 0), Err(Error::Domain));
    assert_eq!(idst_i(&[f(1)], u64::MAX), Err(Error::Overflow));
    assert!(matches!(
        DstIPlan::new(usize::MAX, 32),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        DstIPlan::new(1, 1 << 30),
        Err(Error::ResourceLimit)
    ));
    let plan = DstIPlan::new(2, 64).unwrap();
    let mut work = plan.workspace();
    for (mut data, error) in [
        (vec![f(1)], Error::Domain),
        (vec![f(1), Float::infinity(8)], Error::Domain),
        (
            vec![f(1), Float::from_int_exp(&Int::ONE, 1 << 59, 96, Nearest)],
            Error::Overflow,
        ),
    ] {
        let saved = data.clone();
        assert_eq!(plan.dst_i_in_place(&mut data, &mut work), Err(error));
        assert_eq!(data, saved);
        assert_eq!(plan.idst_i_in_place(&mut data, &mut work), Err(error));
        assert_eq!(data, saved);
    }
    assert_eq!(plan.dst_i(&[f(1), Float::nan(32)]), Err(Error::Domain));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_and_serial_have_identical_rounding() {
    use puremp::fft::{dst_i_parallel, idst_i_parallel};
    puremp::parallel::with_threads(3, || {
        for n in [0, 1, 256, 1535, 2047] {
            let x = signal(n);
            let y = dst_i(&x, 96).unwrap();
            let z = idst_i(&y, 96).unwrap();
            let plan = DstIPlan::new_parallel(n, 96).unwrap();
            let mut work = plan.workspace();
            assert_eq!(dst_i_parallel(&x, 96).unwrap(), y);
            assert_eq!(idst_i_parallel(&y, 96).unwrap(), z);
            let mut data = x.clone();
            plan.dst_i_in_place_parallel(&mut data, &mut work).unwrap();
            assert_eq!(data, y);
            plan.idst_i_in_place_parallel(&mut data, &mut work).unwrap();
            assert_eq!(data, z);
        }
    });
}
