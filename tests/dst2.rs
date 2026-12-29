//! Separable sine transforms against independent tensor-product sums.
#![cfg(all(feature = "fft", feature = "matrix"))]
use puremp::{
    Error, Fft2Workspace, Float, Int, Matrix,
    RoundingMode::Nearest,
    fft::{DstI2Plan, dst_i2, idst_i2},
};

fn f(i: i32) -> Float {
    Float::from_int(&Int::from(i), 216, Nearest)
}

fn input(m: usize, n: usize) -> Matrix<Float> {
    Matrix::new(
        m,
        n,
        (0..m * n).map(|j| f((j * 37 % 43) as i32 - 21)).collect(),
    )
}

fn basis(n: usize) -> Matrix<Float> {
    let den = f((n + 1) as i32);
    Matrix::new(
        n,
        n,
        (0..n * n)
            .map(|i| {
                let angle = f(((i / n + 1) * (i % n + 1)) as i32) / &den;
                angle.sinpi(216, Nearest)
            })
            .collect(),
    )
}

#[test]
fn defining_sums_on_rectangles_and_squares() {
    for (m, n) in [(1, 1), (1, 7), (6, 1), (3, 3), (4, 8), (5, 10), (11, 4)] {
        let (a, b) = (basis(m), basis(n));
        let x = input(m, n);
        let y = dst_i2(&x, 128).unwrap();
        let z = idst_i2(&x, 128).unwrap();
        let tol = f(1).ldexp(-108);
        for u in 0..m {
            for v in 0..n {
                let mut total = f(0);
                for j in 0..m {
                    for k in 0..n {
                        total = total + x.get(j, k) * a.get(j, u) * b.get(k, v);
                    }
                }
                let inverse = total.ldexp(2) / f(((m + 1) * (n + 1)) as i32);
                assert!(
                    (y.get(u, v) - total).abs() < tol,
                    "forward {m}x{n} ({u},{v})"
                );
                assert!(
                    (z.get(u, v) - inverse).abs() < tol,
                    "inverse {m}x{n} ({u},{v})"
                );
            }
        }
    }
}

#[test]
fn guard_bits_between_axes_and_reusable_storage() {
    let mut data = Matrix::filled(f(0), 3, 3);
    data.set(0, 0, f(1).ldexp(100));
    data.set(0, 2, f(-1));
    data.set(2, 0, f(1).ldexp(100));
    assert_eq!(dst_i2(&data, 96).unwrap().get(1, 1), &f(1));
    let mut shared = Fft2Workspace::new();
    for (m, n, p) in [
        (1, 3, 80),
        (9, 1, 129),
        (8, 10, 132),
        (10, 10, 96),
        (15, 19, 96),
    ] {
        let plan = DstI2Plan::new(m, n, p).unwrap();
        assert_eq!((plan.rows(), plan.cols(), plan.precision()), (m, n, p));
        let mut storage = plan.workspace();
        let before = (storage.capacity(), storage.real_capacity());
        let x = input(m, n);
        let y = plan.dst_i2(&x).unwrap();
        let z = plan.idst_i2(&y).unwrap();
        for work in [&mut storage, &mut shared] {
            let mut data = x.clone();
            plan.dst_i2_in_place(&mut data, work).unwrap();
            assert_eq!(data, y);
            plan.idst_i2_in_place(&mut data, work).unwrap();
            assert_eq!(data, z);
        }
        assert_eq!(before, (storage.capacity(), storage.real_capacity()));
        for (sample, orig) in z.as_slice().iter().zip(x.as_slice()) {
            assert_eq!(sample.precision(), p);
            assert!((sample - orig).abs() < f(1).ldexp(20 - p as i64));
        }
    }
}

#[test]
fn empty_dimensions_and_validation() {
    for (m, n) in [(0, 0), (3, 0), (0, usize::MAX)] {
        let x = input(m, n);
        assert_eq!(dst_i2(&x, 96).unwrap(), x);
        assert_eq!(idst_i2(&x, 96).unwrap(), x);
    }
    assert!(matches!(
        DstI2Plan::new(usize::MAX, 2, 96),
        Err(Error::Overflow)
    ));
    assert!(matches!(DstI2Plan::new(1, 1, 0), Err(Error::Domain)));
    let plan = DstI2Plan::new(2, 3, 96).unwrap();
    let mut work = plan.workspace();
    let mut x = input(3, 2);
    assert_eq!(plan.dst_i2_in_place(&mut x, &mut work), Err(Error::Domain));
    assert_eq!(x, input(3, 2));
    let mut x = input(2, 3);
    x.set(1, 2, Float::infinity(42));
    let saved = x.clone();
    assert_eq!(plan.idst_i2_in_place(&mut x, &mut work), Err(Error::Domain));
    assert_eq!(x, saved);
    x.set(1, 2, Float::from_int_exp(&Int::ONE, 1 << 59, 96, Nearest));
    assert_eq!(plan.dst_i2(&x), Err(Error::Overflow));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_transforms_match_across_worker_counts() {
    use puremp::fft::{dst_i2_parallel, idst_i2_parallel};
    let mut work = Fft2Workspace::new();
    for (m, n) in [(1, 1023), (31, 31), (20, 29), (10, 63)] {
        let x = input(m, n);
        let y = dst_i2(&x, 96).unwrap();
        let z = idst_i2(&y, 96).unwrap();
        let plan = DstI2Plan::new_parallel(m, n, 96).unwrap();
        for threads in [1, 3, 6] {
            puremp::parallel::with_threads(threads, || {
                let mut data = x.clone();
                plan.dst_i2_in_place_parallel(&mut data, &mut work).unwrap();
                assert_eq!(data, y);
                plan.idst_i2_in_place_parallel(&mut data, &mut work)
                    .unwrap();
                assert_eq!(data, z);
                if threads == 3 {
                    assert_eq!(dst_i2_parallel(&x, 96).unwrap(), y);
                    assert_eq!(idst_i2_parallel(&y, 96).unwrap(), z);
                }
            });
        }
    }
}
