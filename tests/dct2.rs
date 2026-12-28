//! Matrix cosine transforms against the unseparated defining sums.
#![cfg(all(feature = "fft", feature = "matrix"))]

use puremp::{
    Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    fft::{Dct2Plan, Fft2Plan, Fft2Workspace, dct2, idct2},
};

const REF: u64 = 218;
const P: u64 = 128;
fn f(i: i32) -> Float {
    Float::from_int(&Int::from(i), REF, Nearest)
}

fn input(m: usize, n: usize) -> Matrix<Float> {
    Matrix::new(
        m,
        n,
        (0..m * n).map(|j| f((j * 37 % 43) as i32 - 21)).collect(),
    )
}

fn basis(size: usize) -> Matrix<Float> {
    let den = f((size * 2) as i32);
    Matrix::new(
        size,
        size,
        (0..size * size)
            .map(|i| {
                let (sample, freq) = (i / size, i % size);
                f(((2 * sample + 1) * freq) as i32)
                    .div(&den, REF, Nearest)
                    .cospi(REF, Nearest)
            })
            .collect(),
    )
}

#[test]
fn both_directions_match_their_double_sums() {
    for (m, n) in [
        (1, 1),
        (1, 7),
        (4, 1),
        (2, 3),
        (3, 3),
        (4, 8),
        (5, 11),
        (6, 10),
        (13, 3),
    ] {
        let (a, b) = (basis(m), basis(n));
        let x = input(m, n);
        let y = dct2(&x, P).unwrap();
        let z = idct2(&x, P).unwrap();
        for u in 0..m {
            for v in 0..n {
                let (mut forward, mut inverse) = (f(0), f(0));
                for j in 0..m {
                    for k in 0..n {
                        forward = forward + x.get(j, k) * a.get(j, u) * b.get(k, v);
                        let weight = i32::from(j != 0) + i32::from(k != 0);
                        inverse = inverse + x.get(j, k).ldexp(weight) * a.get(u, j) * b.get(v, k);
                    }
                }
                inverse = inverse / f((m * n) as i32);
                let tol = f(1).ldexp(-108);
                assert!(
                    (y.get(u, v) - forward).abs() < tol,
                    "forward ({m},{n}) ({u},{v})"
                );
                assert!(
                    (z.get(u, v) - inverse).abs() < tol,
                    "inverse ({m},{n}) ({u},{v})"
                );
            }
        }
    }
}

#[test]
fn preserve_dc_guard_bits_across_the_two_passes() {
    let big = f(1).ldexp(105);
    let x = Matrix::new(2, 2, vec![big.clone(), f(1), -big, f(0)]);
    let y = dct2(&x, 96).unwrap();
    assert_eq!(y.get(0, 0), &f(1));
}

#[test]
fn reusable_workspace_including_fourier_storage() {
    let mut shared = Fft2Workspace::new();
    for (m, n, p) in [
        (1, 23, 65),
        (31, 1, 80),
        (3, 5, P),
        (11, 11, 160),
        (8, 12, 96),
        (35, 22, 206),
    ] {
        let plan = Dct2Plan::new(m, n, p).unwrap();
        assert_eq!((plan.rows(), plan.cols(), plan.precision()), (m, n, p));
        let mut work = plan.workspace();
        let before = (work.capacity(), work.real_capacity());
        for scale in [-4096, 4096] {
            let mut x = input(m, n);
            for v in x.as_mut_slice() {
                *v = v.ldexp(scale);
            }
            let y = plan.dct2(&x).unwrap();
            let z = plan.idct2(&y).unwrap();
            for s in [&mut work, &mut shared] {
                let mut data = x.clone();
                plan.dct2_in_place(&mut data, s).unwrap();
                assert_eq!(data, y);
                plan.idct2_in_place(&mut data, s).unwrap();
                assert_eq!(data, z);
            }
            assert_eq!((work.capacity(), work.real_capacity()), before);
            let tol = f(1).ldexp(scale + 20 - p as i64);
            for (a, b) in z.as_slice().iter().zip(x.as_slice()) {
                assert_eq!(a.precision(), p);
                assert!((a - b).abs() < tol);
            }
            let fft = Fft2Plan::new(m, n, p).unwrap();
            let bins = fft.rfft2(&x).unwrap();
            let mut out = x.clone();
            fft.irfft2_into(&bins, &mut out, &mut shared).unwrap();
            assert_eq!(out, fft.irfft2(&bins).unwrap());
        }
    }
}

#[test]
fn empty_dimensions_and_input_validation() {
    for (m, n) in [(0, 0), (0, usize::MAX), (9, 0)] {
        let x = input(m, n);
        assert_eq!(dct2(&x, P).unwrap(), x);
        assert_eq!(idct2(&x, P).unwrap(), x);
    }
    assert!(matches!(
        Dct2Plan::new(usize::MAX, 2, P),
        Err(Error::Overflow)
    ));
    assert!(matches!(Dct2Plan::new(1, 1, 0), Err(Error::Domain)));
    assert!(matches!(
        Dct2Plan::new(1, 1, 1 << 30),
        Err(Error::ResourceLimit)
    ));
    let plan = Dct2Plan::new(3, 5, P).unwrap();
    let mut work = plan.workspace();
    let mut x = input(5, 3);
    let before = x.clone();
    assert_eq!(plan.dct2_in_place(&mut x, &mut work), Err(Error::Domain));
    assert_eq!(before, x);
    let mut x = input(3, 5);
    x.set(2, 4, Float::infinity(64));
    let before = x.clone();
    assert_eq!(plan.idct2_in_place(&mut x, &mut work), Err(Error::Domain));
    assert_eq!(before, x);
    x.set(2, 4, Float::from_int_exp(&Int::ONE, 1 << 59, 64, Nearest));
    assert_eq!(plan.dct2(&x), Err(Error::Overflow));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_plans_agree_with_serial() {
    use puremp::{
        fft::{dct2_parallel, idct2_parallel},
        parallel::with_threads,
    };
    let mut work = Fft2Workspace::new();
    for (m, n) in [(1, 1024), (32, 32), (24, 35), (17, 36)] {
        let x = input(m, n);
        let y = dct2(&x, 96).unwrap();
        let back = idct2(&y, 96).unwrap();
        let plan = Dct2Plan::new_parallel(m, n, 96).unwrap();
        for threads in [1, 3, 6] {
            with_threads(threads, || {
                let mut data = x.clone();
                plan.dct2_in_place_parallel(&mut data, &mut work).unwrap();
                assert_eq!(data, y);
                plan.idct2_in_place_parallel(&mut data, &mut work).unwrap();
                assert_eq!(data, back);
                if threads == 3 {
                    assert_eq!(dct2_parallel(&x, 96).unwrap(), y);
                    assert_eq!(idct2_parallel(&y, 96).unwrap(), back);
                }
            });
        }
    }
}
