//! Separable matrix transforms against the defining two-dimensional sum.
#![cfg(all(feature = "fft", feature = "matrix"))]
use puremp::{
    Complex, Error, Float, Int, Matrix,
    RoundingMode::Nearest,
    fft::{Fft2Plan, Fft2Workspace, fft2, ifft2},
};

type C = Complex<Float>;
const REF: u64 = 208;
const P: u64 = 128;

fn f(n: i32) -> Float {
    Float::from_int(&Int::from(n), REF, Nearest)
}

fn input(m: usize, n: usize) -> Matrix<C> {
    Matrix::new(
        m,
        n,
        (0..m * n)
            .map(|i| C::new(f((i * 31 % 53) as i32 - 24), f((i * 17 % 41) as i32 - 22)))
            .collect(),
    )
}

fn assert_near(x: &C, y: &C, p: u64, scale: i64) {
    assert_eq!((x.re.precision(), x.im.precision()), (p, p));
    let tol = f(1).ldexp(scale + 20 - p as i64);
    assert!(
        (&x.re - &y.re).abs() < tol && (&x.im - &y.im).abs() < tol,
        "{x:?} vs {y:?}"
    );
}

#[test]
fn both_signs_and_normalization_match_direct_sums() {
    for (m, n) in [
        (1, 1),
        (1, 7),
        (5, 1),
        (2, 3),
        (3, 5),
        (4, 4),
        (6, 7),
        (11, 3),
    ] {
        let x = input(m, n);
        let size = f((m * n) as i32);
        for (inverse, result) in [(false, fft2(&x, P).unwrap()), (true, ifft2(&x, P).unwrap())] {
            let factor = if inverse { 2 } else { -2 };
            let roots = (0..m * n)
                .map(|i| {
                    let angle = f(factor * i as i32).div(&size, REF, Nearest);
                    let (sin, cos) = angle.sin_cospi(REF, Nearest);
                    C::new(cos, sin)
                })
                .collect::<Vec<_>>();
            for u in 0..m {
                for v in 0..n {
                    let mut sum = C::new(f(0), f(0));
                    for j in 0..m {
                        for k in 0..n {
                            let index = (j * u * n + k * v * m) % (m * n);
                            sum += x.get(j, k).mul(&roots[index]);
                        }
                    }
                    if inverse {
                        sum.re = sum.re.div(&size, REF, Nearest);
                        sum.im = sum.im.div(&size, REF, Nearest);
                    }
                    assert_near(result.get(u, v), &sum, P, 0);
                }
            }
        }
    }
}

#[test]
fn guard_bits_survive_the_first_axis() {
    let big = f(1).ldexp(105);
    let x = Matrix::new(
        2,
        2,
        [big.clone(), f(1), -big, f(0)]
            .map(|re| C::new(re, f(0)))
            .to_vec(),
    );
    let y = fft2(&x, 96).unwrap();
    assert_eq!(y.get(0, 0).re, f(1));
    assert_eq!(y.get(0, 1).re, f(-1));
}

#[test]
fn reuse_storage_across_shapes_and_precisions() {
    let mut shared = Fft2Workspace::new();
    for (m, n, p) in [
        (7, 11, 120),
        (12, 10, 65),
        (11, 11, 192),
        (1, 32, 80),
        (64, 1, 128),
        (16, 16, 96),
        (35, 21, 240),
    ] {
        let plan = Fft2Plan::new(m, n, p).unwrap();
        assert_eq!((plan.rows(), plan.cols(), plan.precision()), (m, n, p));
        let mut local = plan.workspace();
        let capacity = local.capacity();
        assert!(capacity >= plan.workspace_len());
        for scale in [-4096, 4096] {
            let mut x = input(m, n);
            for z in x.as_mut_slice() {
                z.re = z.re.ldexp(scale);
                z.im = z.im.ldexp(scale);
            }
            let bins = plan.fft2(&x).unwrap();
            let back = plan.ifft2(&bins).unwrap();
            for workspace in [&mut local, &mut shared] {
                let mut data = x.clone();
                plan.fft2_in_place(&mut data, workspace).unwrap();
                assert_eq!(data, bins);
                plan.ifft2_in_place(&mut data, workspace).unwrap();
                assert_eq!(data, back);
            }
            assert_eq!(local.capacity(), capacity);
            for (a, b) in back.as_slice().iter().zip(x.as_slice()) {
                assert_near(a, b, p, scale);
            }
        }
    }
}

#[test]
fn empty_shapes_and_validation_before_any_writes() {
    for (m, n) in [(0, 0), (0, 7), (5, 0), (0, usize::MAX)] {
        let x = Matrix::new(m, n, Vec::new());
        assert_eq!(fft2(&x, 80).unwrap(), x);
        assert_eq!(ifft2(&x, 80).unwrap(), x);
        assert_eq!(Fft2Plan::new(m, n, 80).unwrap().workspace_len(), 0);
    }
    assert!(matches!(
        Fft2Plan::new(usize::MAX, 2, 80),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        Fft2Plan::new(1, usize::MAX, 80),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        Fft2Plan::new(1, 1, u64::MAX),
        Err(Error::Overflow)
    ));
    assert!(matches!(
        Fft2Plan::new(1, 1, 1 << 30),
        Err(Error::ResourceLimit)
    ));
    assert!(matches!(Fft2Plan::new(0, 1, 0), Err(Error::Domain)));
    let plan = Fft2Plan::new(3, 4, 80).unwrap();
    let mut work = plan.workspace();
    let mut x = input(4, 3);
    let before = x.clone();
    assert_eq!(plan.fft2_in_place(&mut x, &mut work), Err(Error::Domain));
    assert_eq!(x, before);
    let mut x = input(3, 4);
    assert_eq!(plan.workspace_len(), 6);
    for (bad, err) in [
        (Float::infinity(32), Error::Domain),
        (
            Float::from_int_exp(&Int::ONE, 1 << 59, 64, Nearest),
            Error::Overflow,
        ),
    ] {
        x.as_mut_slice().last_mut().unwrap().im = bad;
        let before = x.clone();
        assert_eq!(plan.ifft2_in_place(&mut x, &mut work), Err(err));
        assert_eq!(x, before);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_rows_and_column_strips_preserve_serial_order() {
    use puremp::fft::{fft2_parallel, ifft2_parallel};
    let mut work = Fft2Workspace::new();
    for (m, n) in [(0, 3), (1, 1024), (32, 32), (35, 27), (33, 23), (7, 128)] {
        let x = input(m, n);
        let y = fft2(&x, P).unwrap();
        let back = ifft2(&y, P).unwrap();
        let plan = Fft2Plan::new_parallel(m, n, P).unwrap();
        for threads in [1, 3, 6] {
            puremp::parallel::with_threads(threads, || {
                let mut data = x.clone();
                plan.fft2_in_place_parallel(&mut data, &mut work).unwrap();
                assert_eq!(data, y);
                plan.ifft2_in_place_parallel(&mut data, &mut work).unwrap();
                assert_eq!(data, back);
                if threads == 3 {
                    assert_eq!(fft2_parallel(&x, P).unwrap(), y);
                    assert_eq!(ifft2_parallel(&y, P).unwrap(), back);
                    assert_eq!(plan.fft2_parallel(&x).unwrap(), y);
                    assert_eq!(plan.ifft2_parallel(&y).unwrap(), back);
                }
            });
        }
    }
}
