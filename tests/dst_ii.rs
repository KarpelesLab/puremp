//! Midpoint sine transforms with the endpoint mode weighted separately.
#![cfg(feature = "fft")]
use puremp::{
    Error, Float, Int,
    RoundingMode::Nearest,
    fft::{DctPlan, dst_ii, idst_ii},
};

fn f(n: i32) -> Float {
    Float::from_int(&Int::from(n), 212, Nearest)
}

fn samples(n: usize) -> Vec<Float> {
    (0..n).map(|j| f((19 * j % 53) as i32 - 24)).collect()
}

fn basis(n: usize) -> impl Fn(usize, usize) -> Float {
    let denom = f((2 * n) as i32);
    let values = (0..4 * n)
        .map(|k| (f(k as i32) / &denom).sinpi(212, Nearest))
        .collect::<Vec<_>>();
    move |j, k| values[(2 * j + 1) * (k + 1) % (4 * n)].clone()
}

#[test]
fn both_directions_match_the_midpoint_sine_basis() {
    for n in [
        1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 15, 16, 17, 22, 31, 35, 44, 60,
    ] {
        let sine = basis(n);
        let x = samples(n);
        let y = dst_ii(&x, 128).unwrap();
        let z = idst_ii(&x, 128).unwrap();
        let tol = f(1).ldexp(-110);
        for k in 0..n {
            let mut forward = f(0);
            let mut inverse = f(0);
            for (j, sample) in x.iter().enumerate() {
                forward = sample.fma(&sine(j, k), &forward, 212, Nearest);
                let weight = i32::from(j + 1 < n);
                inverse = sample
                    .ldexp(weight)
                    .fma(&sine(k, j), &inverse, 212, Nearest);
            }
            inverse = inverse / f(n as i32);
            assert!((&y[k] - forward).abs() < tol, "n={n} k={k}");
            assert!((&z[k] - inverse).abs() < tol, "inverse n={n} k={k}");
        }
    }
}

#[test]
fn midpoint_phases_match_direct_trigonometry_at_high_modes() {
    // The second sample is a unit pulse. Its high modes exercise
    // the last few steps of the phase recurrence and the reflected bins.
    for (n, p) in [(31, 1024), (1536, 128), (2048, 128), (2056, 160)] {
        let plan = DctPlan::new(n, p).unwrap();
        let mut x = vec![f(0); n];
        x[1] = f(1);
        let cosine = plan.dct(&x).unwrap();
        let sine = plan.dst_ii(&x).unwrap();
        let w = p + 96;
        let den = f((2 * n) as i32);
        let tol = f(1).ldexp(3 - p as i64);
        for k in [1, n / 2 - 1, n / 2, n / 2 + 1, n - 1] {
            let angle = f(3 * k as i32).div(&den, w, Nearest);
            let (s, c) = angle.sin_cospi(w, Nearest);
            assert!((&cosine[k] - c).abs() < tol, "cosine n={n}, k={k}");
            assert!((&sine[k - 1] - s).abs() < tol, "sine n={n}, k={k}");
        }
    }
}

#[test]
fn cosine_plans_share_phases_across_bases_and_scales() {
    for n in [0, 1, 2, 7, 8, 11, 22, 257, 1024] {
        let plan = DctPlan::new(n, 96).unwrap();
        for scale in [-5000, 5000] {
            let x = samples(n)
                .iter()
                .map(|v| v.ldexp(scale))
                .collect::<Vec<_>>();
            let y = plan.dst_ii(&x).unwrap();
            let z = plan.idst_ii(&y).unwrap();
            let mut signed = x.clone();
            for v in signed.iter_mut().skip(1).step_by(2) {
                v.neg_assign();
            }
            let mut cosine = plan.dct(&signed).unwrap();
            cosine.reverse();
            assert_eq!(y, cosine);
            assert!(y.iter().chain(&z).all(|v| v.precision() == 96));
            for (orig, reconstructed) in x.iter().zip(&z) {
                assert!((orig - reconstructed).abs() < f(1).ldexp(scale - 76));
            }
        }
    }
}

#[test]
fn invalid_samples_and_dimensions() {
    assert_eq!(dst_ii(&[], 0), Err(Error::Domain));
    assert_eq!(idst_ii(&[f(1)], u64::MAX), Err(Error::Overflow));
    let plan = DctPlan::new(2, 96).unwrap();
    assert_eq!(plan.dst_ii(&[f(1)]), Err(Error::Domain));
    assert_eq!(plan.idst_ii(&[f(1), Float::nan(32)]), Err(Error::Domain));
    let huge = Float::from_int_exp(&Int::ONE, 1 << 59, 96, Nearest);
    assert_eq!(plan.dst_ii(&[huge, f(1)]), Err(Error::Overflow));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_and_serial_rounding_match() {
    use puremp::fft::{dst_ii_parallel, idst_ii_parallel};
    puremp::parallel::with_threads(3, || {
        for n in [0, 1, 257, 514, 1536, 2048] {
            let x = samples(n);
            let y = dst_ii(&x, 96).unwrap();
            let z = idst_ii(&y, 96).unwrap();
            assert_eq!(dst_ii_parallel(&x, 96).unwrap(), y);
            assert_eq!(idst_ii_parallel(&y, 96).unwrap(), z);
        }
    });
}

#[cfg(feature = "matrix")]
mod plane {
    use super::*;
    use puremp::{
        Matrix,
        fft::{Dct2Plan, dst_ii2, idst_ii2},
    };

    #[test]
    fn tensor_sums_and_shared_cosine_workspace() {
        for (m, n) in [(1, 1), (1, 8), (7, 1), (3, 3), (4, 8), (5, 11), (3, 22)] {
            let (a, b) = (basis(m), basis(n));
            let x = Matrix::new(m, n, samples(m * n));
            let y = dst_ii2(&x, 128).unwrap();
            let z = idst_ii2(&x, 128).unwrap();
            let tol = f(1).ldexp(-108);
            for u in 0..m {
                for v in 0..n {
                    let mut forward = f(0);
                    let mut inverse = f(0);
                    for j in 0..m {
                        for k in 0..n {
                            forward = forward + x.get(j, k) * a(j, u) * b(k, v);
                            let shift = i32::from(j + 1 < m) + i32::from(k + 1 < n);
                            inverse = inverse + x.get(j, k).ldexp(shift) * a(u, j) * b(v, k);
                        }
                    }
                    inverse = inverse / f((m * n) as i32);
                    assert!((y.get(u, v) - forward).abs() < tol);
                    assert!((z.get(u, v) - inverse).abs() < tol);
                }
            }
            let plan = Dct2Plan::new(m, n, 128).unwrap();
            let mut work = plan.workspace();
            let cap = (work.capacity(), work.real_capacity());
            let mut data = x.clone();
            plan.dst_ii2_in_place(&mut data, &mut work).unwrap();
            assert_eq!(data, y);
            plan.idst_ii2_in_place(&mut data, &mut work).unwrap();
            for (orig, sample) in x.as_slice().iter().zip(data.as_slice()) {
                assert!((orig - sample).abs() < tol);
            }
            plan.dct2_in_place(&mut data, &mut work).unwrap();
            assert_eq!(cap, (work.capacity(), work.real_capacity()));
        }
    }

    #[test]
    fn invalid_or_empty_matrix() {
        let empty = Matrix::new(usize::MAX, 0, vec![]);
        assert_eq!(dst_ii2(&empty, 128).unwrap(), empty);
        assert_eq!(idst_ii2(&empty, 128).unwrap(), empty);
        let plan = Dct2Plan::new(3, 4, 128).unwrap();
        let mut data = Matrix::new(4, 3, samples(12));
        let saved = data.clone();
        assert_eq!(
            plan.dst_ii2_in_place(&mut data, &mut plan.workspace()),
            Err(Error::Domain)
        );
        assert_eq!(data, saved);
        let mut data = Matrix::new(3, 4, samples(12));
        data.set(2, 3, Float::infinity(3));
        let saved = data.clone();
        assert_eq!(
            plan.idst_ii2_in_place(&mut data, &mut plan.workspace()),
            Err(Error::Domain)
        );
        assert_eq!(data, saved);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_matrix_execution() {
        use puremp::fft::{dst_ii2_parallel, idst_ii2_parallel};
        for (m, n) in [(1, 1024), (32, 32), (22, 35)] {
            let x = Matrix::new(m, n, samples(m * n));
            let y = dst_ii2(&x, 96).unwrap();
            let z = idst_ii2(&y, 96).unwrap();
            let plan = Dct2Plan::new_parallel(m, n, 96).unwrap();
            let mut work = plan.workspace();
            for threads in [1, 3, 5] {
                puremp::parallel::with_threads(threads, || {
                    let mut data = x.clone();
                    plan.dst_ii2_in_place_parallel(&mut data, &mut work)
                        .unwrap();
                    assert_eq!(data, y);
                    plan.idst_ii2_in_place_parallel(&mut data, &mut work)
                        .unwrap();
                    assert_eq!(data, z);
                    if threads == 3 {
                        assert_eq!(dst_ii2_parallel(&x, 96).unwrap(), y);
                        assert_eq!(idst_ii2_parallel(&y, 96).unwrap(), z);
                    }
                });
            }
        }
    }
}
