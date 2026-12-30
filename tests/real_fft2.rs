//! Two-dimensional real half spectra and exact boundary symmetries.
#![cfg(all(feature = "fft", feature = "matrix"))]
use puremp::{
    Complex, Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    fft::{Fft2Plan, Fft2Workspace, irfft2, rfft2},
};

type C = Complex<Float>;
const REF: u64 = 216;
const P: u64 = 128;

fn f(n: i32) -> Float {
    Float::from_int(&Int::from(n), REF, Nearest)
}

fn samples(m: usize, n: usize) -> Matrix<Float> {
    Matrix::new(
        m,
        n,
        (0..m * n).map(|i| f((17 * i % 39) as i32 - 17)).collect(),
    )
}

fn close(x: &Float, y: &Float, scale: i64) {
    assert_eq!(x.precision(), P);
    assert!((x - y).abs() < f(1).ldexp(scale - 108), "{x:e} vs {y:e}");
}

fn arbitrary_bins(m: usize, n: usize) -> Matrix<C> {
    let b = n / 2 + 1;
    let mut bins = Matrix::new(
        m,
        b,
        (0..m * b)
            .map(|i| C::new(f((19 * i % 23) as i32 - 11), f((11 * i % 31) as i32 - 17)))
            .collect(),
    );
    for k in 0..b {
        if k != 0 && 2 * k != n {
            continue;
        }
        bins.try_get_mut(0, k).unwrap().im = f(0);
        for i in 1..=m / 2 {
            if 2 * i == m {
                bins.try_get_mut(i, k).unwrap().im = f(0);
            } else {
                bins.set(m - i, k, bins.get(i, k).conj());
            }
        }
    }
    bins
}

#[test]
fn independent_forward_and_inverse_defining_sums() {
    for (m, n) in [
        (1, 1),
        (1, 7),
        (4, 1),
        (5, 2),
        (2, 5),
        (3, 3),
        (4, 6),
        (5, 11),
        (11, 7),
        (6, 10),
    ] {
        let x = samples(m, n);
        let y = rfft2(&x, P).unwrap();
        assert_eq!((y.rows(), y.cols()), (m, n / 2 + 1));
        let size = f((m * n) as i32);
        let roots: Vec<_> = (0..m * n)
            .map(|i| {
                let (sin, cos) = f((2 * i) as i32)
                    .div(&size, REF, Nearest)
                    .sin_cospi(REF, Nearest);
                C::new(cos, sin)
            })
            .collect();
        let freq = |u, v, j, k| &roots[(u * j * n + v * k * m) % (m * n)];
        for u in 0..m {
            for v in 0..y.cols() {
                let mut sum = C::new(f(0), f(0));
                for j in 0..m {
                    for k in 0..n {
                        let phase: &C = freq(u, v, j, k);
                        sum.re = x.get(j, k).fma(&phase.re, &sum.re, REF, Nearest);
                        sum.im = x.get(j, k).fma(&phase.im, &sum.im, REF, Nearest);
                    }
                }
                close(&y.get(u, v).re, &sum.re, 0);
                close(&y.get(u, v).im, &(-sum.im), 0);
                if v == 0 || 2 * v == n {
                    assert_eq!(y.get(u, v), &y.get((m - u) % m, v).conj());
                }
            }
        }

        // Start from a separate spectrum with arbitrary interior bins.
        let z = arbitrary_bins(m, n);
        let back = irfft2(&z, n, P).unwrap();
        for j in 0..m {
            for k in 0..n {
                let mut value = f(0);
                for u in 0..m {
                    for v in 0..n {
                        let bin = if v < z.cols() {
                            z.get(u, v).clone()
                        } else {
                            z.get((m - u) % m, n - v).conj()
                        };
                        value = value + bin.mul(freq(u, v, j, k)).re;
                    }
                }
                close(back.get(j, k), &value.div(&size, REF, Nearest), 0);
            }
        }
    }
}

#[test]
fn validates_both_axes_before_modifying_output() {
    let plan = Fft2Plan::new(4, 6, P).unwrap();
    let mut work = plan.workspace();
    let mut output = samples(4, 6);
    let before = output.clone();
    for k in [0, 3] {
        for i in 0..4 {
            let mut z = arbitrary_bins(4, 6);
            z.try_get_mut(i, k).unwrap().im = &z.get(i, k).im + f(1);
            assert_eq!(
                plan.irfft2_into(&z, &mut output, &mut work),
                Err(Error::Domain)
            );
            assert_eq!(output, before);
        }
        let mut z = arbitrary_bins(4, 6);
        z.try_get_mut(1, k).unwrap().re = &z.get(1, k).re + f(1);
        assert_eq!(plan.irfft2(&z), Err(Error::Domain));
        if k > 0 {
            // The same final column is unrestricted for odd widths.
            assert!(irfft2(&z, 7, P).is_ok());
        }
    }
    let mut z = arbitrary_bins(4, 6);
    assert_eq!(irfft2(&z, 5, P), Err(Error::Domain));
    assert_eq!(irfft2(&z, usize::MAX, P), Err(Error::Domain));
    assert_eq!(
        plan.irfft2_into(&z, &mut samples(3, 8), &mut work),
        Err(Error::Domain)
    );
    z.try_get_mut(1, 1).unwrap().re = Float::infinity(32);
    assert_eq!(
        plan.irfft2_into(&z, &mut output, &mut work),
        Err(Error::Domain)
    );
    assert_eq!(output, before);
    let mut z = arbitrary_bins(4, 6);
    let original = z.clone();
    let mut bad = before.clone();
    bad.set(3, 5, Float::nan(32));
    assert_eq!(plan.rfft2_into(&bad, &mut z, &mut work), Err(Error::Domain));
    bad.set(3, 5, Float::from_int_exp(&Int::ONE, 1 << 59, 32, Nearest));
    assert_eq!(
        plan.rfft2_into(&bad, &mut z, &mut work),
        Err(Error::Overflow)
    );
    assert_eq!(z, original);
    assert_eq!(plan.rfft2(&samples(6, 4)), Err(Error::Domain));
    assert_eq!(rfft2(&before, 0), Err(Error::Domain));
}

#[test]
fn empty_dimensions_retain_their_axis_information() {
    for (m, n, b) in [
        (0, 0, 0),
        (0, 6, 4),
        (9, 0, 0),
        (0, usize::MAX, usize::MAX / 2 + 1),
        (usize::MAX, 0, 0),
    ] {
        let x = samples(m, n);
        let y = rfft2(&x, P).unwrap();
        assert_eq!((y.rows(), y.cols()), (m, b));
        assert_eq!(irfft2(&y, n, P).unwrap(), x);
    }
}

#[test]
fn reusable_workspace_and_round_trip_across_scales() {
    let mut work = Fft2Workspace::new();
    for (m, n) in [
        (1, 16),
        (11, 1),
        (4, 8),
        (7, 9),
        (12, 22),
        (23, 17),
        (30, 14),
        (183, 2),
        (3, 296),
        (2, 3),
    ] {
        let plan = Fft2Plan::new(m, n, P).unwrap();
        assert_eq!(plan.spectrum_cols(), n / 2 + 1);
        let mut bins = arbitrary_bins(m, n);
        let mut back = samples(m, n);
        for scale in [5000, -5000] {
            let mut x = samples(m, n);
            for y in x.as_mut_slice() {
                *y = y.ldexp(scale);
            }
            plan.rfft2_into(&x, &mut bins, &mut work).unwrap();
            assert_eq!(bins, plan.rfft2(&x).unwrap());
            plan.irfft2_into(&bins, &mut back, &mut work).unwrap();
            assert_eq!(back, plan.irfft2(&bins).unwrap());
            let capacity = work.capacity();
            plan.rfft2_into(&x, &mut bins, &mut work).unwrap();
            plan.irfft2_into(&bins, &mut back, &mut work).unwrap();
            assert_eq!(work.capacity(), capacity);
            for (a, b) in back.as_slice().iter().zip(x.as_slice()) {
                close(a, b, scale);
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_column_ranges_match_serial_exactly() {
    use puremp::{
        fft::{irfft2_parallel, rfft2_parallel},
        parallel::with_threads,
    };
    let mut work = Fft2Workspace::new();
    for (m, n) in [(1, 1536), (770, 2), (24, 32), (27, 35), (31, 34), (64, 48)] {
        let x = samples(m, n);
        let z = rfft2(&x, P).unwrap();
        let y = irfft2(&z, n, P).unwrap();
        let plan = Fft2Plan::new_parallel(m, n, P).unwrap();
        for jobs in [1, 3, 7] {
            with_threads(jobs, || {
                let mut out = arbitrary_bins(m, n);
                let mut back = samples(m, n);
                plan.rfft2_into_parallel(&x, &mut out, &mut work).unwrap();
                plan.irfft2_into_parallel(&out, &mut back, &mut work)
                    .unwrap();
                assert_eq!(out, z);
                assert_eq!(back, y);
                if jobs == 3 {
                    assert_eq!(rfft2_parallel(&x, P).unwrap(), z);
                    assert_eq!(irfft2_parallel(&z, n, P).unwrap(), y);
                }
            });
        }
    }
}
